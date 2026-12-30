"""Tests for internal <=4,096-token two-way full attention on hybrid and pure decoders."""

from __future__ import annotations

import contextlib
import math
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from opendecision.backends.catalog import MODEL_SPECS, backend_options
from opendecision.backends.decision_mlx import DecisionMLXBackend
from opendecision.backends.decoder import (
    SAIF_WIDE_LABELS,
    TWO_WAY_MAX_TOKENS,
    WIDE_LABELS,
    DecoderBackend,
    _two_way_full_attention,
)
from opendecision.backends.mlx_decoder import MLXDecoderBackend
from opendecision.errors import BackendError
from opendecision.registry import create_backend
from opendecision.schemas import DecisionRequest
from opendecision.systemone import SystemOneRequest


class _WordTokenizer:
    """Deterministic whitespace/character hybrid tokenizer with single-token WIDE_LABELS."""

    def __init__(self) -> None:
        self.vocab: dict[str, int] = {label: idx for idx, label in enumerate(WIDE_LABELS)}
        for label in SAIF_WIDE_LABELS:
            self.vocab.setdefault(label, len(self.vocab))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        tokens: list[int] = []
        for piece in text.replace("\n", " \n ").split(" "):
            if not piece:
                continue
            tokens.append(self.vocab.setdefault(piece, len(self.vocab)))
        return tokens

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        rev = {idx: tok for tok, idx in self.vocab.items()}
        return " ".join(rev[i] for i in ids)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        enable_thinking: bool = False,
    ) -> list[int]:
        rendered = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        return self.encode(rendered)


class _ToyTensor3D:
    """Pure-Python (1, S, D) tensor stand-in that forbids 2D/4D [S, S] mask allocations."""

    def __init__(self, grid: list[list[list[float]]]) -> None:
        self.grid = grid
        self.shape = (len(grid), len(grid[0]), len(grid[0][0]))

    def __getitem__(self, item: Any) -> Any:
        if (
            isinstance(item, tuple)
            and len(item) == 3
            and item[0] == slice(None)
            and item[1] == slice(-1, None)
            and item[2] == slice(None)
        ):
            return _ToyTensor3D([[row[-1]] for row in self.grid])
        if item == (0, -1):
            return _ToyVector(self.grid[0][-1])
        raise AssertionError(f"Unexpected tensor slice {item!r}")


class _ToyVector:
    def __init__(self, values: list[float]) -> None:
        self.values = [float(v) for v in values]
        self.shape = (len(self.values),)

    def astype(self, _dtype: Any) -> _ToyVector:
        return _ToyVector(self.values)

    def __sub__(self, other: Any) -> _ToyVector:
        if isinstance(other, _ToyVector):
            return _ToyVector([a - b for a, b in zip(self.values, other.values)])
        return _ToyVector([a - float(other) for a in self.values])

    def __getitem__(self, indices: list[int]) -> _ToyVector:
        return _ToyVector([self.values[i] for i in indices])

    def tolist(self) -> list[float]:
        return list(self.values)


class _ToyMX:
    """Minimal MLX stand-in that guards against any [S, S] mask array construction."""

    float32 = float

    def __init__(self) -> None:
        self.array_shapes: list[tuple[int, ...]] = []

    def array(self, data: Any) -> Any:
        if isinstance(data, list) and data and isinstance(data[0], list):
            if data[0] and isinstance(data[0][0], list):
                raise AssertionError("3D/4D explicit mask array allocation is forbidden")
            shape = (len(data), len(data[0]))
            if shape[0] > 1 and shape[0] == shape[1]:
                raise AssertionError(f"Explicit [S, S] mask allocation is forbidden: {shape}")
            self.array_shapes.append(shape)
            return [list(row) for row in data]
        self.array_shapes.append((len(data),))
        return list(data)

    @staticmethod
    def abs(vec: _ToyVector) -> _ToyVector:
        return _ToyVector([abs(v) for v in vec.values])

    @staticmethod
    def max(vec: _ToyVector) -> float:
        return max(vec.values)

    @staticmethod
    def logsumexp(vec: _ToyVector) -> float:
        peak = max(vec.values)
        return peak + math.log(math.fsum(math.exp(v - peak) for v in vec.values))

    @staticmethod
    def eval(*_args: Any) -> None:
        return None


class _ToyHybridLayer:
    """Numerical layer: full attention (bidirectional when mask is None) or causal linear scan."""

    def __init__(
        self,
        *,
        is_linear: bool = False,
        is_attention_layer: bool | None = None,
        ignore_bidirectional: bool = False,
        weight: float = 0.35,
    ) -> None:
        self.is_linear = is_linear
        if is_attention_layer is not None:
            self.is_attention_layer = is_attention_layer
        self.ignore_bidirectional = ignore_bidirectional
        self.weight = weight
        self.calls: list[tuple[Any, Any, tuple[int, ...]]] = []

    def __call__(self, x: _ToyTensor3D, mask: Any = None, cache: Any = None) -> _ToyTensor3D:
        self.calls.append((mask, cache, x.shape))
        seq = x.grid[0]
        dim = len(seq[0])
        recurrent = self.is_linear or (
            hasattr(self, "is_attention_layer") and not self.is_attention_layer
        )
        out: list[list[float]] = []
        if recurrent:
            running = [0.0] * dim
            for pos, token_vec in enumerate(seq):
                running = [0.6 * running[d] + 0.4 * token_vec[d] for d in range(dim)]
                out.append([token_vec[d] + self.weight * running[d] for d in range(dim)])
        else:
            causal = mask == "causal" or self.ignore_bidirectional
            for q_idx, q_vec in enumerate(seq):
                visible = seq[: q_idx + 1] if causal else seq
                ctx = [
                    sum((k_idx + 1) * k_vec[d] for k_idx, k_vec in enumerate(visible))
                    / len(visible)
                    for d in range(dim)
                ]
                out.append([q_vec[d] + self.weight * ctx[d] for d in range(dim)])
        return _ToyTensor3D([out])


class _ToyInnerMLXModel:
    """Fake inner MLX text model matching Qwen3_5TextModel / Qwen3Model contracts."""

    def __init__(
        self,
        layers: list[_ToyHybridLayer],
        *,
        vocab_size: int = 300,
        use_pipeline_layers: bool = True,
        ssm_idx: int | None = 1,
    ) -> None:
        self.vocab_size = vocab_size
        self.ssm_idx = ssm_idx
        if use_pipeline_layers:
            self.pipeline_layers = layers
        else:
            self.layers = layers
        self.norm_shapes: list[tuple[int, ...]] = []
        self.projected_shapes: list[tuple[int, ...]] = []

    def embed_tokens(self, batch_ids: list[list[int]]) -> _ToyTensor3D:
        row = batch_ids[0]
        return _ToyTensor3D(
            [
                [
                    [
                        math.sin((tok + 1) * 0.17),
                        math.cos((tok + 1) * 0.31),
                        ((tok % 11) - 5.0) * 0.1,
                        ((pos + 1) * 0.05),
                    ]
                    for pos, tok in enumerate(row)
                ]
            ]
        )

    def as_linear(self, hidden: _ToyTensor3D) -> _ToyTensor3D:
        self.projected_shapes.append(hidden.shape)
        vec = hidden.grid[0][-1]
        logits = [
            vec[0] * math.sin(v + 1)
            + vec[1] * math.cos(v + 1)
            + vec[2] * ((v % 7) - 3) * 0.2
            + vec[3] * ((v % 5) - 2) * 0.15
            for v in range(self.vocab_size)
        ]
        return _ToyTensor3D([[logits]])

    def norm(self, hidden: _ToyTensor3D) -> _ToyTensor3D:
        self.norm_shapes.append(hidden.shape)
        return hidden

    def __call__(self, batch_ids: list[list[int]], cache: Any = None) -> _ToyTensor3D:
        h = self.embed_tokens(batch_ids)
        layers = getattr(self, "pipeline_layers", None) or self.layers
        for layer in layers:
            recurrent = layer.is_linear or (
                hasattr(layer, "is_attention_layer") and not layer.is_attention_layer
            )
            mask = "ssm_causal" if recurrent else "causal"
            h = layer(h, mask=mask, cache=cache)
        return self.norm(h)


def _build_fake_mlx_backend(
    *,
    two_way: bool = True,
    max_length: int = 8192,
    permutations: int = 1,
    layers: list[_ToyHybridLayer] | None = None,
    use_lm_head: bool = True,
    use_pipeline_layers: bool = True,
    ssm_idx: int | None = 1,
) -> tuple[MLXDecoderBackend, _ToyInnerMLXModel, list[Any]]:
    backend = create_backend(
        "qwen35",
        two_way=two_way,
        max_length=max_length,
        permutations=permutations,
    )
    assert isinstance(backend, MLXDecoderBackend)
    tok = _WordTokenizer()
    if layers is None:
        layers = [
            _ToyHybridLayer(is_linear=False, weight=0.45),
            _ToyHybridLayer(is_linear=True, weight=0.35),
            _ToyHybridLayer(is_linear=False, weight=0.40),
        ]
    inner = _ToyInnerMLXModel(
        layers,
        vocab_size=max(tok.vocab.values()) + 64,
        use_pipeline_layers=use_pipeline_layers,
        ssm_idx=ssm_idx,
    )
    inner.embed_tokens = SimpleNamespace(  # type: ignore[assignment]
        __call__=inner.embed_tokens,
        as_linear=inner.as_linear,
    )
    # Callable wrapper for embed_tokens while retaining .as_linear for tied-embedding models.

    class _Embed:
        def __init__(self, target: _ToyInnerMLXModel) -> None:
            self._target = target

        def __call__(self, batch_ids: list[list[int]]) -> _ToyTensor3D:
            return _ToyInnerMLXModel.embed_tokens(self._target, batch_ids)

        def as_linear(self, hidden: _ToyTensor3D) -> _ToyTensor3D:
            return self._target.as_linear(hidden)

    inner.embed_tokens = _Embed(inner)  # type: ignore[assignment]
    if use_lm_head:
        lm = SimpleNamespace(model=inner, lm_head=inner.as_linear)
    else:
        lm = SimpleNamespace(model=inner)

    ssm_calls: list[Any] = []

    def fake_create_ssm_mask(hidden: _ToyTensor3D, cache: Any = None) -> str:
        ssm_calls.append((hidden.shape, cache))
        return "ssm_sentinel"

    backend._tokenizer = tok
    backend._letter_ids = [tok.vocab[label] for label in backend.labels]
    backend._mx = _ToyMX()
    backend._lm = lm
    backend._create_ssm_mask = fake_create_ssm_mask
    backend._make_cache = lambda _lm: [SimpleNamespace(state=()) for _ in layers]
    backend._model = lm
    return backend, inner, ssm_calls


def test_mlx_two_way_passes_none_to_full_attn_and_ssm_mask_to_linear_layers() -> None:
    layers = [
        _ToyHybridLayer(is_linear=False),
        _ToyHybridLayer(is_linear=True),
        _ToyHybridLayer(is_linear=False, is_attention_layer=False),  # LFM2 ShortConv style
        _ToyHybridLayer(is_linear=False, is_attention_layer=True),
    ]
    backend, inner, ssm_calls = _build_fake_mlx_backend(
        two_way=True,
        layers=layers,
        use_lm_head=False,  # exercises tied embed_tokens.as_linear
    )
    logits = backend._two_way_last_logits([0, 1, 2, 3, 4, 5])
    assert isinstance(logits, _ToyVector)
    assert ssm_calls == [((1, 6, 4), None)]
    assert [layer.calls[0][0] for layer in layers] == [
        None,
        "ssm_sentinel",
        "ssm_sentinel",
        None,
    ]
    assert all(layer.calls[0][1] is None for layer in layers)
    # Only the final token (1, 1, D) is projected to vocabulary logits, never (1, S, V).
    assert inner.projected_shapes == [(1, 1, 4)]


def test_mlx_pure_full_attention_model_skips_ssm_mask_and_passes_none() -> None:
    layers = [_ToyHybridLayer(is_linear=False), _ToyHybridLayer(is_linear=False)]
    backend, inner, ssm_calls = _build_fake_mlx_backend(
        two_way=True,
        layers=layers,
        use_pipeline_layers=False,
        ssm_idx=None,
    )
    logits = backend._two_way_last_logits([1, 2, 3, 4])
    assert len(logits.values) == inner.vocab_size
    assert ssm_calls == []
    assert [layer.calls[0][0] for layer in layers] == [None, None]
    assert inner.projected_shapes == [(1, 1, 4)]


def test_mlx_two_way_logits_diverge_and_probe_catches_silent_causal_fallback() -> None:
    backend, _, _ = _build_fake_mlx_backend(two_way=True)
    backend._verify_two_way_probe()
    assert backend.two_way_probe_ms is not None
    assert backend.two_way_probe_ms >= 0.0

    # Changing an option token changes earlier token representations in two-way mode.
    ow_a = backend._one_way_nocache_last_logits([1, 2, 3, 4, 5]).values
    tw_a = backend._two_way_last_logits([1, 2, 3, 4, 5]).values
    assert max(abs(a - b) for a, b in zip(ow_a, tw_a)) > 1e-3

    # If a runtime silently ignores mask=None and stays causal, the startup probe fails closed.
    broken_layers = [
        _ToyHybridLayer(is_linear=False, ignore_bidirectional=True),
        _ToyHybridLayer(is_linear=True),
        _ToyHybridLayer(is_linear=False, ignore_bidirectional=True),
    ]
    broken, _, _ = _build_fake_mlx_backend(two_way=True, layers=broken_layers)
    with pytest.raises(BackendError, match="Two-way attention startup probe failed"):
        broken._verify_two_way_probe()


def test_mlx_two_way_forbids_kv_prefix_reuse_and_falls_back_above_4096_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend, _, _ = _build_fake_mlx_backend(two_way=True, max_length=8192, permutations=2)
    cache_creations = 0
    prefill_calls = 0
    two_way_calls: list[int] = []
    one_way_calls: list[int] = []

    orig_make_cache = backend._make_cache
    orig_prefill = backend._prefill
    orig_two_way = backend._two_way_last_logits
    orig_one_way = backend._last_logits

    def tracked_make_cache(lm: Any) -> Any:
        nonlocal cache_creations
        cache_creations += 1
        return orig_make_cache(lm)

    def tracked_prefill(ids: list[int], cache: Any) -> None:
        nonlocal prefill_calls
        prefill_calls += 1
        orig_prefill(ids, cache)

    def tracked_two_way(ids: list[int]) -> Any:
        two_way_calls.append(len(ids))
        return orig_two_way(ids)

    def tracked_one_way(ids: list[int], cache: Any) -> Any:
        one_way_calls.append(len(ids))
        return orig_one_way(ids, cache)

    monkeypatch.setattr(backend, "_make_cache", tracked_make_cache)
    monkeypatch.setattr(backend, "_prefill", tracked_prefill)
    monkeypatch.setattr(backend, "_two_way_last_logits", tracked_two_way)
    monkeypatch.setattr(backend, "_last_logits", tracked_one_way)

    short_requests = [
        DecisionRequest(state="shared state record", question="First?", choices=["alpha", "beta"]),
        DecisionRequest(
            state="shared state record", question="Second?", choices=["gamma", "delta"]
        ),
    ]
    rows = backend.score_batch(short_requests)
    assert len(rows) == 2
    assert cache_creations == 0
    assert prefill_calls == 0
    assert len(two_way_calls) == 4  # 2 questions x 2 option-order permutations, zero KV reuse
    assert one_way_calls == []
    assert backend.metadata["two_way"] is True
    assert backend.metadata["shared_state_encoding"] is False
    assert backend.metadata["two_way_max_tokens"] == TWO_WAY_MAX_TOKENS

    # Above 4,096 tokens, two-way automatically falls back to one-way causal prefix caching.
    two_way_calls.clear()
    long_state = " ".join(f"tok{i % 32}" for i in range(TWO_WAY_MAX_TOKENS + 64))
    long_requests = [
        DecisionRequest(state=long_state, question="Q1?", choices=["alpha", "beta"]),
        DecisionRequest(state=long_state, question="Q2?", choices=["gamma", "delta"]),
    ]
    long_rows = backend.score_batch(long_requests)
    assert len(long_rows) == 2
    assert two_way_calls == []
    assert prefill_calls == 1  # shared causal prefix prefilled once
    assert cache_creations == 1
    assert len(one_way_calls) == 4


def test_pytorch_two_way_context_manager_toggles_only_full_attention_and_restores_on_error() -> (
    None
):
    class Qwen3_5GatedDeltaNetStub:
        def __init__(self) -> None:
            self.is_causal = True

    full_attn_0 = SimpleNamespace(is_causal=True)
    full_attn_3 = SimpleNamespace(is_causal=True)
    linear_by_block = SimpleNamespace(is_causal=True)
    linear_by_flag = SimpleNamespace(is_causal=True)
    linear_by_class = Qwen3_5GatedDeltaNetStub()
    visual_attn = SimpleNamespace(is_causal=False)

    text_cfg = SimpleNamespace(is_causal=True)
    top_cfg = SimpleNamespace(is_causal=True, text_config=text_cfg)

    mask_calls: list[Any] = []

    class _LangModel:
        config = text_cfg
        layers = [
            SimpleNamespace(block_type="full_attention", self_attn=full_attn_0),
            SimpleNamespace(block_type="linear_attention", linear_attn=linear_by_block),
            SimpleNamespace(is_linear=True, self_attn=linear_by_flag),
            SimpleNamespace(
                block_type="full_attention", self_attn=full_attn_3, mamba=linear_by_class
            ),
        ]

        def _update_causal_mask(self, attention_mask: Any, *_args: Any, **_kwargs: Any) -> Any:
            mask_calls.append(attention_mask)
            return "allocated_4d_causal_mask"

    lang_model = _LangModel()
    wrapper_model = SimpleNamespace(
        config=top_cfg,
        model=SimpleNamespace(
            config=top_cfg,
            language_model=lang_model,
            visual=SimpleNamespace(attn=visual_attn),
        ),
    )

    with pytest.raises(RuntimeError, match="boom"):
        with _two_way_full_attention(wrapper_model):
            assert full_attn_0.is_causal is False
            assert full_attn_3.is_causal is False
            assert top_cfg.is_causal is False
            assert text_cfg.is_causal is False
            # Linear/recurrent and vision modules stay untouched.
            assert linear_by_block.is_causal is True
            assert linear_by_flag.is_causal is True
            assert linear_by_class.is_causal is True
            assert visual_attn.is_causal is False
            # Unpadded batch-1 forward gets None instead of a 4D causal mask allocation.
            assert lang_model._update_causal_mask(None) is None
            assert lang_model._update_causal_mask("padded_2d") == "allocated_4d_causal_mask"
            raise RuntimeError("boom")

    # Every modified attribute and method is restored in finally:.
    assert full_attn_0.is_causal is True
    assert full_attn_3.is_causal is True
    assert top_cfg.is_causal is True
    assert text_cfg.is_causal is True
    assert linear_by_block.is_causal is True
    assert linear_by_flag.is_causal is True
    assert linear_by_class.is_causal is True
    assert "_update_causal_mask" not in lang_model.__dict__
    assert lang_model._update_causal_mask(None) == "allocated_4d_causal_mask"


class _FakeTorchTensor:
    def __init__(self, data: Any) -> None:
        self.data = data
        self.device = "cpu"

    def float(self) -> _FakeTorchTensor:
        return self

    def cpu(self) -> _FakeTorchTensor:
        return self

    def abs(self) -> _FakeTorchTensor:
        return _FakeTorchTensor([abs(v) for v in self.data])

    def max(self) -> _FakeTorchTensor:
        return _FakeTorchTensor(max(self.data))

    def item(self) -> float:
        return float(self.data)

    def tolist(self) -> Any:
        return list(self.data)

    def __sub__(self, other: _FakeTorchTensor) -> _FakeTorchTensor:
        return _FakeTorchTensor([a - b for a, b in zip(self.data, other.data)])

    def __getitem__(self, item: Any) -> _FakeTorchTensor:
        if item == (0, -1):
            return _FakeTorchTensor(self.data[0][-1])
        if isinstance(item, _FakeTorchTensor):
            return _FakeTorchTensor([self.data[i] for i in item.data])
        raise AssertionError(f"Unexpected index {item!r}")


class _FakeTorch:
    @staticmethod
    def tensor(data: Any, device: str | None = None) -> _FakeTorchTensor:
        return _FakeTorchTensor(data)

    @staticmethod
    @contextlib.contextmanager
    def inference_mode() -> Any:
        yield

    @staticmethod
    def log_softmax(vec: _FakeTorchTensor, dim: int = -1) -> _FakeTorchTensor:
        assert dim == -1
        peak = max(vec.data)
        lse = peak + math.log(math.fsum(math.exp(v - peak) for v in vec.data))
        return _FakeTorchTensor([v - lse for v in vec.data])


def test_pytorch_decoder_two_way_kv_invariant_probe_and_4096_fallback() -> None:
    tok = _WordTokenizer()
    vocab_size = len(tok.vocab) + 64

    class _FakePyTorchCausalLM:
        def __init__(self, *, ignore_two_way: bool = False) -> None:
            self.ignore_two_way = ignore_two_way
            self.config = SimpleNamespace(is_causal=True)
            self.self_attn = SimpleNamespace(is_causal=True)
            self.layers = [
                SimpleNamespace(block_type="full_attention", self_attn=self.self_attn),
                SimpleNamespace(
                    block_type="linear_attention",
                    linear_attn=SimpleNamespace(is_causal=True),
                ),
            ]
            self.calls: list[dict[str, Any]] = []

        def forward(
            self,
            *,
            input_ids: _FakeTorchTensor,
            past_key_values: Any = None,
            use_cache: bool = False,
            logits_to_keep: int = 0,
        ) -> Any:
            ids = input_ids.data[0]
            two_way_active = (not self.self_attn.is_causal) and (not self.ignore_two_way)
            self.calls.append(
                {
                    "len": len(ids),
                    "past_key_values": past_key_values,
                    "use_cache": use_cache,
                    "logits_to_keep": logits_to_keep,
                    "two_way_active": two_way_active,
                    "linear_is_causal": self.layers[1].linear_attn.is_causal,
                }
            )
            bias = sum((i + 1) * tok_id for i, tok_id in enumerate(ids)) * (
                0.03 if two_way_active else 0.01
            )
            logits = [((v % 9) - 4) * 0.2 + bias * ((v % 3) - 1) for v in range(vocab_size)]
            cache = SimpleNamespace(crop=lambda _n: None) if use_cache else None
            return SimpleNamespace(logits=_FakeTorchTensor([[logits]]), past_key_values=cache)

        __call__ = forward

    backend = DecoderBackend(
        **backend_options("decoder"),
        device="cpu",
        max_length=8192,
        permutations=2,
        two_way=True,
    )
    model = _FakePyTorchCausalLM()
    backend._tokenizer = tok
    backend._torch = _FakeTorch()
    backend._letter_ids = [tok.vocab[label] for label in backend.labels]
    backend._supports_logits_to_keep = True
    backend._model = model

    backend._verify_two_way_probe()
    assert backend.two_way_probe_ms is not None
    model.calls.clear()

    # <= 4,096 tokens: zero prefix caching, use_cache=False, logits_to_keep=1 on every read.
    reqs = [
        DecisionRequest(state="shared ticket context", question="First?", choices=["a", "b"]),
        DecisionRequest(state="shared ticket context", question="Second?", choices=["c", "d"]),
    ]
    scores = backend.score_batch(reqs)
    assert len(scores) == 2
    assert len(model.calls) == 4  # 2 questions x 2 rotations
    assert all(call["past_key_values"] is None for call in model.calls)
    assert all(call["use_cache"] is False for call in model.calls)
    assert all(call["logits_to_keep"] == 1 for call in model.calls)
    assert all(call["two_way_active"] is True for call in model.calls)
    assert all(call["linear_is_causal"] is True for call in model.calls)

    # > 4,096 tokens: automatic fallback to causal prefix caching.
    model.calls.clear()
    long_state = " ".join(f"word{i % 20}" for i in range(TWO_WAY_MAX_TOKENS + 50))
    long_reqs = [
        DecisionRequest(state=long_state, question="First?", choices=["a", "b"]),
        DecisionRequest(state=long_state, question="Second?", choices=["c", "d"]),
    ]
    backend.score_batch(long_reqs)
    # 1 prefix cache call + 4 cached suffix calls (2 questions x 2 rotations)
    assert len(model.calls) == 5
    assert model.calls[0]["past_key_values"] is None and model.calls[0]["use_cache"] is True
    assert all(call["past_key_values"] is not None for call in model.calls[1:])
    assert all(call["two_way_active"] is False for call in model.calls)

    # Broken causal-only model fails startup probe.
    backend._model = _FakePyTorchCausalLM(ignore_two_way=True)
    with pytest.raises(BackendError, match="Two-way attention startup probe failed"):
        backend._verify_two_way_probe()


def test_catalog_enables_v2_0_6_lightning_two_way_and_honors_explicit_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lightning = create_backend("lightning", device="mps")
    assert isinstance(lightning, DecisionMLXBackend)
    assert lightning.two_way is True
    assert lightning.prompt_format == "cygnet-trimmed-v2"
    assert backend_options("lightning")["two_way"] is True
    assert backend_options("lightning")["prompt_format"] == "cygnet-trimmed-v2"

    explicit_override = create_backend("lightning", device="mps", two_way=False)
    assert explicit_override.two_way is False

    patched_spec = {**MODEL_SPECS["lightning"], "two_way": False}
    monkeypatch.setitem(MODEL_SPECS, "lightning", patched_spec)
    assert create_backend("lightning", device="mps").two_way is False

    with pytest.raises(BackendError, match="two_way must be a boolean"):
        create_backend("decoder", two_way="yes")  # type: ignore[arg-type]

    with pytest.raises(BackendError, match="Two-way attention is not available on the vision"):
        create_backend("lightning_vision", two_way=True)

    # No public wire knobs on /v1/systemone.
    for forbidden_field in ("two_way", "attention_mode"):
        with pytest.raises(ValidationError):
            SystemOneRequest.model_validate(
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "choice",
                            "instructions": "pick",
                            "criteria": {"a": "A", "b": "B"},
                        }
                    },
                    forbidden_field: True,
                }
            )


def test_real_transformers_qwen3_two_way_vs_one_way() -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    try:
        from transformers import masking_utils
    except ImportError:
        masking_utils = None
    Qwen3Config = transformers.Qwen3Config
    Qwen3ForCausalLM = transformers.Qwen3ForCausalLM

    ids = torch.tensor([[2, 7, 11, 19, 23, 29, 31, 37]], dtype=torch.long)
    two_way_outputs_q3: dict[str, Any] = {}
    for impl in ("sdpa", "eager"):
        torch.manual_seed(17)
        cfg = Qwen3Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
        )
        cfg._attn_implementation = impl
        model = Qwen3ForCausalLM(cfg).eval()

        backend = DecoderBackend(**backend_options("decoder"), device="cpu", two_way=True)
        backend._torch = torch
        backend._model = model
        backend._letter_ids = [2, 7, 11, 19, 23, 29, 31, 37]
        backend._supports_logits_to_keep = True
        backend._verify_two_way_probe()
        assert backend.two_way_probe_ms is not None

        with torch.inference_mode():
            one_way = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            with _two_way_full_attention(model):
                # Verify zero [S, S] mask tensor allocation across transformers 4.52+ and 5.x.
                embeds = model.model.embed_tokens(ids)
                if masking_utils is not None and hasattr(masking_utils, "create_causal_mask"):
                    assert (
                        masking_utils.create_causal_mask(model.config, embeds, None, None) is None
                    )
                elif hasattr(model.model, "_update_causal_mask"):
                    cache_pos = torch.arange(ids.shape[1])
                    assert model.model._update_causal_mask(None, embeds, cache_pos, None) is None
                two_way = (
                    model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                )
            restored = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()

        assert float((two_way - one_way).abs().max().item()) > 1e-4
        assert float((restored - one_way).abs().max().item()) == 0.0
        assert all(layer.self_attn.is_causal for layer in model.model.layers)
        two_way_outputs_q3[impl] = two_way

    assert torch.allclose(two_way_outputs_q3["sdpa"], two_way_outputs_q3["eager"], atol=1e-5)


def test_real_transformers_qwen3_5_hybrid_two_way_vs_one_way() -> None:
    torch = pytest.importorskip("torch")
    masking_utils = pytest.importorskip("transformers.masking_utils")
    qwen3_5_cfg_mod = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")
    qwen3_5_mod = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    Qwen3_5TextConfig = qwen3_5_cfg_mod.Qwen3_5TextConfig
    Qwen3_5ForCausalLM = qwen3_5_mod.Qwen3_5ForCausalLM

    ids = torch.tensor([[2, 7, 11, 19, 23, 29, 31, 37]], dtype=torch.long)
    # Hybrid Qwen3_5 (6x GatedDeltaNet linear_attention + 2x Qwen3_5Attention full_attention)
    two_way_outputs_q35: dict[str, Any] = {}
    for impl in ("sdpa", "eager"):
        torch.manual_seed(29)
        cfg35 = Qwen3_5TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=8,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
        )
        cfg35._attn_implementation = impl
        model35 = Qwen3_5ForCausalLM(cfg35).eval()

        backend = DecoderBackend(**backend_options("decoder"), device="cpu", two_way=True)
        backend._torch = torch
        backend._model = model35
        backend._letter_ids = [2, 7, 11, 19, 23, 29, 31, 37]
        backend._supports_logits_to_keep = True
        backend._verify_two_way_probe()
        assert backend.two_way_probe_ms is not None

        with torch.inference_mode():
            one_way35 = (
                model35(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            )
            with _two_way_full_attention(model35):
                embeds35 = model35.model.embed_tokens(ids)
                assert (
                    masking_utils.create_causal_mask(model35.config, embeds35, None, None) is None
                )
                two_way35 = (
                    model35(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
                )
            restored35 = (
                model35(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            )

        assert torch.isfinite(two_way35).all()
        assert float((two_way35 - one_way35).abs().max().item()) > 1e-4
        assert float((restored35 - one_way35).abs().max().item()) == 0.0
        two_way_outputs_q35[impl] = two_way35

    assert torch.allclose(two_way_outputs_q35["sdpa"], two_way_outputs_q35["eager"], atol=1e-5)


def test_real_mlx_lm_qwen3_and_qwen3_5_two_way_and_probe_latency() -> None:
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Apple Metal GPU is unavailable")
    qwen3 = pytest.importorskip("mlx_lm.models.qwen3")
    qwen3_5 = pytest.importorskip("mlx_lm.models.qwen3_5")
    base_mod = pytest.importorskip("mlx_lm.models.base")
    cache_mod = pytest.importorskip("mlx_lm.models.cache")

    mx.random.seed(11)
    tok = _WordTokenizer()
    vocab_size = max(tok.vocab.values()) + 64

    # 1. Pure full-attention mlx_lm Qwen3
    q3_args = qwen3.ModelArgs(
        model_type="qwen3",
        hidden_size=32,
        num_hidden_layers=3,
        intermediate_size=64,
        num_attention_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=vocab_size,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rope_theta=10000.0,
        head_dim=16,
        tie_word_embeddings=True,
    )
    q3_model = qwen3.Model(q3_args)
    q3_model.eval()
    mx.eval(q3_model.parameters())

    b_q3 = create_backend("qwen35", two_way=True)
    assert isinstance(b_q3, MLXDecoderBackend)
    b_q3._mx = mx
    b_q3._lm = q3_model
    b_q3._make_cache = cache_mod.make_prompt_cache
    b_q3._create_ssm_mask = base_mod.create_ssm_mask
    b_q3._tokenizer = tok
    b_q3._letter_ids = [tok.vocab[label] for label in b_q3.labels]
    b_q3._model = q3_model

    # Warm Metal shader compilation once, then assert the probe itself runs well under 150 ms.
    b_q3._verify_two_way_probe()
    b_q3._verify_two_way_probe()
    assert b_q3.two_way_probe_ms is not None and b_q3.two_way_probe_ms < 150.0

    # 2. Hybrid mlx_lm Qwen3_5 (6x GatedDeltaNet + 2x full-attention layers)
    mx.random.seed(23)
    q35_args = qwen3_5.TextModelArgs(
        model_type="qwen3_5_text",
        hidden_size=32,
        num_hidden_layers=8,
        intermediate_size=64,
        num_attention_heads=2,
        rms_norm_eps=1e-6,
        vocab_size=vocab_size,
        num_key_value_heads=2,
        head_dim=16,
        tie_word_embeddings=False,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
    )
    q35_lm = qwen3_5.TextModel(q35_args)
    q35_lm.eval()
    mx.eval(q35_lm.parameters())
    assert [layer.is_linear for layer in q35_lm.model.pipeline_layers] == [
        True,
        True,
        True,
        False,
        True,
        True,
        True,
        False,
    ]

    b_q35 = create_backend("lightning", device="mps", two_way=True)
    assert isinstance(b_q35, DecisionMLXBackend)
    b_q35._mx = mx
    b_q35._lm = q35_lm
    b_q35._make_cache = lambda _lm: (_ for _ in ()).throw(
        AssertionError("two-way <=4096 tokens must never allocate a KV prefix cache")
    )
    b_q35._create_ssm_mask = base_mod.create_ssm_mask
    b_q35._tokenizer = tok
    b_q35._letter_ids = [tok.vocab[label] for label in b_q35.labels]
    b_q35._model = q35_lm

    # Warm Metal kernels once, then assert startup probe runs well under 150 ms.
    b_q35._verify_two_way_probe()
    b_q35._verify_two_way_probe()
    assert b_q35.two_way_probe_ms is not None and b_q35.two_way_probe_ms < 150.0

    probe = b_q35._probe_token_ids()
    ow = b_q35._one_way_nocache_last_logits(probe).astype(mx.float32)
    tw = b_q35._two_way_last_logits(probe).astype(mx.float32)
    delta = float(mx.max(mx.abs(tw - ow)).item())
    assert math.isfinite(delta) and delta > 1e-4

    # Verify GatedDeltaNet recurrence itself stays strictly causal on an all-linear prefix:
    # changing suffix tokens changes earlier hidden states ONLY after the first full-attention layer.
    seq_a = mx.array([[1, 2, 3, 4, 10, 11]])
    seq_b = mx.array([[1, 2, 3, 4, 25, 26]])
    h_a = q35_lm.model.embed_tokens(seq_a)
    h_b = q35_lm.model.embed_tokens(seq_b)
    ssm_mask = base_mod.create_ssm_mask(h_a, None)
    for layer_idx in range(3):  # first 3 layers are GatedDeltaNet (is_linear=True)
        layer = q35_lm.model.pipeline_layers[layer_idx]
        h_a = layer(h_a, mask=ssm_mask, cache=None)
        h_b = layer(h_b, mask=ssm_mask, cache=None)
    mx.eval(h_a, h_b)
    # Prefix positions 0..3 are bit-identical after 3 GatedDeltaNet layers despite suffix change:
    prefix_linear_diff = float(mx.max(mx.abs(h_a[:, :4, :] - h_b[:, :4, :])).item())
    assert prefix_linear_diff == 0.0
    # Layer 3 is full_attention (mask=None): prefix positions 0..3 now attend forward to suffix!
    fa_layer = q35_lm.model.pipeline_layers[3]
    h_a_fa = fa_layer(h_a, mask=None, cache=None)
    h_b_fa = fa_layer(h_b, mask=None, cache=None)
    mx.eval(h_a_fa, h_b_fa)
    prefix_two_way_diff = float(mx.max(mx.abs(h_a_fa[:, :4, :] - h_b_fa[:, :4, :])).item())
    assert prefix_two_way_diff > 1e-4

    # End-to-end two-way score_batch over multiple questions on one shared state:
    rows = b_q35.score_batch(
        [
            DecisionRequest(state="policy record", question="Route?", choices=["billing", "tech"]),
            DecisionRequest(state="policy record", question="Urgent?", choices=["yes", "no"]),
        ]
    )
    assert len(rows) == 2 and all(len(r) == 2 for r in rows)
    assert all(math.isfinite(v) for row in rows for v in row)


def test_can_pack_tree_guards_and_mlx_nan_fail_closed() -> None:
    backend, _, _ = _build_fake_mlx_backend(two_way=False)

    def _full_layer(
        *,
        use_sliding: bool = False,
        with_post_norm: bool = True,
        head_style: str = "n_heads",
        missing_proj: str | None = None,
        is_attention_layer: bool | None = None,
    ) -> Any:
        att_attrs: dict[str, Any] = {
            "q_proj": object(),
            "k_proj": object(),
            "v_proj": object(),
            "o_proj": object(),
            "rope": object(),
        }
        if missing_proj is not None:
            att_attrs.pop(missing_proj, None)
        if head_style == "n_heads":
            att_attrs["n_heads"] = 4
            att_attrs["n_kv_heads"] = 2
        elif head_style == "num_attention_heads":
            att_attrs["num_attention_heads"] = 4
            att_attrs["num_key_value_heads"] = 2
        layer_attrs: dict[str, Any] = {
            "input_layernorm": object(),
            "mlp": object(),
            "self_attn": SimpleNamespace(**att_attrs),
            "use_sliding": use_sliding,
        }
        if with_post_norm:
            layer_attrs["post_attention_layernorm"] = object()
        if is_attention_layer is not None:
            layer_attrs["is_attention_layer"] = is_attention_layer
        return SimpleNamespace(**layer_attrs)

    backend._lm = SimpleNamespace(model=SimpleNamespace(layers=[_full_layer(head_style="n_heads")]))
    assert backend._can_pack_tree(8, [[1, 2], [3, 4]]) is True

    backend._lm = SimpleNamespace(
        model=SimpleNamespace(layers=[_full_layer(head_style="num_attention_heads")])
    )
    assert backend._can_pack_tree(8, [[1, 2], [3, 4]]) is True

    for broken_layer in (
        _full_layer(with_post_norm=False),
        _full_layer(use_sliding=True),
        _full_layer(head_style="none"),
        _full_layer(missing_proj="k_proj"),
        _full_layer(missing_proj="v_proj"),
        _full_layer(missing_proj="o_proj"),
        _full_layer(is_attention_layer=False),
    ):
        backend._lm = SimpleNamespace(model=SimpleNamespace(layers=[broken_layer]))
        assert backend._can_pack_tree(8, [[1, 2], [3, 4]]) is False

    # MLX _run_group skips Pass-2 auto-reversal & reread on non-finite Pass-1 outputs and fails closed:
    nan_b, _, _ = _build_fake_mlx_backend(two_way=True, permutations=1)
    nan_b.permutations = "auto"
    nan_b.order_cutoff = 0.99
    nan_b.reread_below = 0.99
    calls = 0

    def nan_logits(_ids: list[int]) -> _ToyVector:
        nonlocal calls
        calls += 1
        return _ToyVector([float("nan")] * 400)

    nan_b._two_way_last_logits = nan_logits  # type: ignore[method-assign]
    with pytest.raises(BackendError, match="missing or non-finite candidate scores"):
        nan_b.score_batch([DecisionRequest(state="s", question="Q?", choices=["a", "b"])])
    assert calls == 1


def test_real_mlx_lm_pure_full_attention_packed_tree_logits_qwen3_and_llama() -> None:
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("Apple Metal GPU is unavailable")
    qwen3 = pytest.importorskip("mlx_lm.models.qwen3")
    llama = pytest.importorskip("mlx_lm.models.llama")
    cache_mod = pytest.importorskip("mlx_lm.models.cache")

    tok = _WordTokenizer()
    vocab_size = max(tok.vocab.values()) + 64

    mx.random.seed(31)
    q3_model = qwen3.Model(
        qwen3.ModelArgs(
            model_type="qwen3",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-6,
            vocab_size=vocab_size,
            max_position_embeddings=512,
            rope_theta=10000.0,
            head_dim=8,
            tie_word_embeddings=True,
        )
    )
    q3_model.eval()
    mx.eval(q3_model.parameters())

    llama_model = llama.Model(
        llama.ModelArgs(
            model_type="llama",
            hidden_size=32,
            num_hidden_layers=2,
            intermediate_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            rms_norm_eps=1e-6,
            vocab_size=vocab_size,
            max_position_embeddings=512,
            rope_theta=10000.0,
            head_dim=8,
            tie_word_embeddings=False,
        )
    )
    llama_model.eval()
    mx.eval(llama_model.parameters())

    prefix = [1, 3, 5, 7, 9]
    suffixes = [[2, 4, 6], [8, 10]]

    for pure_model in (q3_model, llama_model):
        b = create_backend("qwen35", two_way=False)
        assert isinstance(b, MLXDecoderBackend)
        b._mx = mx
        b._lm = pure_model
        b._make_cache = cache_mod.make_prompt_cache
        b._tokenizer = tok
        b._letter_ids = [tok.vocab[label] for label in b.labels]
        b._model = pure_model

        assert b._can_pack_tree(len(prefix), suffixes) is True
        packed = b._packed_tree_logits(prefix, suffixes).astype(mx.float32)
        mx.eval(packed)

        for branch_idx, suf in enumerate(suffixes):
            c = b._make_cache(pure_model)
            b._prefill(prefix, c)
            ref = b._last_logits(suf, c).astype(mx.float32)
            mx.eval(ref)
            diff = float(mx.max(mx.abs(packed[branch_idx] - ref)).item())
            assert diff < 1e-4, f"packed tree diverged from cached forward by {diff}"

        # End-to-end one-way score_batch exercises _packed_tree_logits across shared-state requests:
        rows = b.score_batch(
            [
                DecisionRequest(state="shared ticket state", question="Q1?", choices=["a", "b"]),
                DecisionRequest(state="shared ticket state", question="Q2?", choices=["c", "d"]),
            ]
        )
        assert len(rows) == 2 and all(math.isfinite(v) for row in rows for v in row)
