"""Option-order averaging, shared-KV suffix layouts, and margin-gated auto reversal."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
from test_decoder import fake_backend
from test_two_way_attention import (
    _build_fake_mlx_backend,
    _FakeTorch,
    _FakeTorchTensor,
    _ToyHybridLayer,
    _ToyInnerMLXModel,
    _ToyMX,
    _ToyVector,
    _WordTokenizer,
)

from opendecision import DecisionModel
from opendecision.backends.catalog import backend_options
from opendecision.backends.decision_mlx import DecisionMLXBackend
from opendecision.backends.decoder import (
    DEFAULT_ORDER_CUTOFF,
    DecoderBackend,
    balanced_option_orders,
    validate_order_options,
)
from opendecision.cli import _load_model, build_parser
from opendecision.errors import BackendError
from opendecision.registry import DECODERS, create_backend
from opendecision.schemas import DecisionRequest


def test_decoders_accept_order_averaging():
    assert {"decoder", "qwen35", "lightning"} <= DECODERS
    assert create_backend("lightning", device="mps", permutations=3).permutations == 3
    auto_backend = create_backend("lightning", device="mps", permutations="auto", order_cutoff=0.35)
    assert auto_backend.permutations == "auto"
    assert auto_backend.order_cutoff == pytest.approx(0.35)
    assert DEFAULT_ORDER_CUTOFF == pytest.approx(0.35)


def test_order_invariant_backends_reject_it_clearly():
    for name in ("base", "largha", "multilingual", "demo"):
        with pytest.raises(BackendError, match="already order-invariant"):
            create_backend(name, permutations=2)
        with pytest.raises(BackendError, match="already order-invariant"):
            create_backend(name, permutations="auto")
    with pytest.raises(BackendError, match="Order averaging"):
        create_backend("lightning_vision", permutations="auto")

    for bad_perms in (0, -1, 256, True, False, "invalid", 1.5):
        with pytest.raises(BackendError, match="permutations"):
            validate_order_options(bad_perms)  # type: ignore[arg-type]
    for bad_cutoff in (0.0, -0.1, 1.01, float("nan"), float("inf"), True, False, "0.35"):
        with pytest.raises(ValueError, match="order_cutoff"):
            validate_order_options("auto", bad_cutoff)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="order_cutoff"):
            DecisionModel("demo", order_cutoff=bad_cutoff)  # type: ignore[arg-type]


def test_averaging_disables_a_shipped_single_order_profile():
    assert DecisionModel("lightning", device="mps").calibration is not None
    assert DecisionModel("lightning", device="mps", permutations=2).calibration is None
    # Margin-gated "auto" keeps single-order scores on confident fast-path decisions & statements.
    assert DecisionModel("lightning", device="mps", permutations="auto").calibration is not None


def test_cli_flag_reaches_the_backend():
    from opendecision import cli

    args = build_parser().parse_args(
        ["consistency", "--model", "lightning", "--order-averaging", "2"]
    )
    assert args.order_averaging == 2
    assert cli._load_model(args).backend.permutations == 2

    auto_args = build_parser().parse_args(
        [
            "consistency",
            "--model",
            "lightning",
            "--order-averaging",
            "auto",
            "--order-cutoff",
            "0.35",
        ]
    )
    assert auto_args.order_averaging == "auto"
    assert auto_args.order_cutoff == pytest.approx(0.35)
    loaded_auto = _load_model(auto_args)
    assert loaded_auto.backend.permutations == "auto"
    assert loaded_auto.backend.order_cutoff == pytest.approx(0.35)

    serve_args = build_parser().parse_args(
        ["serve", "--model", "lightning", "--order-averaging", "auto", "--order-cutoff", "0.25"]
    )
    assert serve_args.order_averaging == "auto"
    assert serve_args.order_cutoff == pytest.approx(0.25)

    default_args = build_parser().parse_args(["consistency", "--model", "base"])
    assert default_args.order_averaging == 1
    assert default_args.order_cutoff is None


def test_averaging_never_repeats_a_rotation(monkeypatch):
    backend = create_backend("decoder", device="cpu", permutations=3)
    seen = []
    monkeypatch.setattr(backend, "load", lambda: None)

    def run_group(state_text, suffixes):
        seen.extend(suffixes)
        return [[0.0] * 26 for _ in suffixes]

    monkeypatch.setattr(backend, "_run_group", run_group)
    backend.score_batch([DecisionRequest(state="s", question="q", choices=["yes", "no"])])
    assert len(seen) == 2  # both orders once, not one of them twice
    assert len(set(seen)) == 2


@pytest.mark.parametrize("k", [2, 4, 8, 12])
def test_balanced_option_layouts_and_unpermuted_label_alignment(k: int):
    identity = tuple(range(k))
    reversal = tuple(range(k - 1, -1, -1))

    assert balanced_option_orders(k, 1) == [identity]

    for p in (2, 3, 4, k, k + 2):
        orders = balanced_option_orders(k, p)
        expected_len = min(p, math.factorial(k))
        assert len(orders) == expected_len
        assert len(set(orders)) == expected_len, "zero duplicate permutations"
        assert orders[0] == identity
        assert orders[1] == reversal
        assert all(sorted(order) == list(identity) for order in orders)

    # At P == K for even K in {2, 4, 8, 12}, the first K orders form an exact K x K Latin square:
    latin_orders = balanced_option_orders(k, k)
    for opt_idx in range(k):
        visited_positions = {order.index(opt_idx) for order in latin_orders}
        assert visited_positions == set(range(k))

    # End-to-end un-permuted label alignment + monotonic front/back position-bias cancellation:
    choices = [f"opt_{idx}" for idx in range(k)]
    intrinsic = {f"opt_{idx}": -3.0 + 0.25 * idx for idx in range(k)}
    backend = fake_backend(permutations=min(k, 4))

    def positional_letter_logprobs(cache: Any, prefix_length: int, suffix_ids: list[int], count=k):
        assert cache.length == prefix_length
        decoded = backend._tokenizer.decode(suffix_ids)
        lines = [
            line.split(". ", 1)[1].strip() for line in decoded.split(" \n ") if ". opt_" in line
        ]
        assert len(lines) == count
        center = (count - 1) / 2.0
        # Add monotonic front-to-back bias +0.4 * (center - pos), which cancels across antipodal pairs!
        return [intrinsic[name] + 0.4 * (center - pos) for pos, name in enumerate(lines)]

    backend._letter_logprobs = positional_letter_logprobs  # type: ignore[method-assign]
    engine = DecisionModel(backend=backend, calibration=False)
    res = engine.choose(
        state="shared record",
        question="Pick best?",
        choices=choices,
        include_raw_scores=True,
    )
    assert res.choice == choices[-1]
    assert res.metadata["orders_evaluated"] == min(k, 4)
    assert res.raw_scores is not None
    for name in choices:
        assert res.raw_scores[name] == pytest.approx(intrinsic[name], abs=1e-12)


def test_one_way_shared_kv_prefix_encoded_once_on_pytorch_and_mlx(monkeypatch):
    # 1) PyTorch DecoderBackend (one-way causal, permutations=3):
    pt_backend = fake_backend(two_way=False, permutations=3)
    choices = ["alpha", "beta", "best_gamma", "delta"]
    [pt_row] = pt_backend.score_batch(
        [DecisionRequest(state="long shared state context", question="Which?", choices=choices)]
    )
    assert len(pt_backend.prefixes) == 1, "state prefix encoded once across permutations=3"
    assert len(pt_backend.suffixes) == 3, "3 rotated option suffixes scored"
    assert len(set(pt_backend.suffixes)) == 3
    assert pt_row.index(max(pt_row)) == 2  # "best_gamma" un-permuted back to index 2

    # PyTorch DecoderBackend (one-way causal, permutations="auto", borderline margin < 0.35):
    pt_auto = fake_backend(two_way=False, permutations="auto", order_cutoff=0.35)
    pt_auto_suffixes: list[str] = []

    def borderline_pt_logprobs(cache: Any, prefix_length: int, suffix_ids: list[int], count=4):
        assert cache.length == prefix_length
        decoded = pt_auto._tokenizer.decode(suffix_ids)
        pt_auto_suffixes.append(decoded)
        # Uniform-ish scores -> top-2 margin < 0.35 -> triggers Pass 2 against the SAME cached prefix!
        return [-1.30, -1.40, -1.35, -1.50][:count]

    pt_auto._letter_logprobs = borderline_pt_logprobs  # type: ignore[method-assign]
    pt_auto_res = DecisionModel(backend=pt_auto, calibration=False).choose(
        state="long shared state context",
        question="Which?",
        choices=choices,
    )
    assert len(pt_auto.prefixes) == 1, "one-way auto Pass 2 reuses Pass-1 state prefix cache"
    assert len(pt_auto_suffixes) == 2
    assert pt_auto_res.metadata["orders_evaluated"] == 2
    assert pt_auto_res.metadata["passes_per_decision"] == 2

    # 2) MLXDecoderBackend (one-way causal, permutations=3) — prefill + suffix rotation path:
    mlx_backend, _, _ = _build_fake_mlx_backend(two_way=False, max_length=2048, permutations=3)
    tok = mlx_backend._tokenizer
    vocab_size = max(tok.vocab.values()) + 256
    prefill_calls: list[list[int]] = []
    suffix_calls: list[str] = []

    def spy_prefill(ids: list[int], _cache: Any) -> None:
        prefill_calls.append(list(ids))

    def spy_last_logits(ids: list[int], _cache: Any = None) -> _ToyVector:
        text = tok.decode(ids)
        suffix_calls.append(text)
        option_order = [
            line.split(". ", 1)[1].strip()
            for line in text.split(" \n ")
            if any(f". {c}" in line for c in choices)
        ]
        values = [-25.0] * vocab_size
        for pos, opt_name in enumerate(option_order):
            values[mlx_backend._letter_ids[pos]] = 0.0 if opt_name == "best_gamma" else -4.0
        return _ToyVector(values)

    monkeypatch.setattr(mlx_backend, "_prefill", spy_prefill)
    monkeypatch.setattr(mlx_backend, "_last_logits", spy_last_logits)
    mlx_res = DecisionModel(backend=mlx_backend, calibration=False).choose(
        state="customer narrative with shared state tokens",
        question="Pick one?",
        choices=choices,
    )
    assert len(prefill_calls) == 1, "MLX one-way state prefix prefilled once across permutations=3"
    assert len(suffix_calls) == 3, "3 rotated option suffixes scored against shared prefix"
    assert len(set(suffix_calls)) == 3
    assert mlx_res.choice == "best_gamma"
    assert mlx_res.metadata["orders_evaluated"] == 3
    assert mlx_res.metadata["passes_per_decision"] == 3

    # 3) MLXDecoderBackend (one-way causal, permutations=3) — packed-tree path (_packed_tree_logits):
    class _ToyMatrix2D:
        def __init__(self, rows_data: list[list[float]]) -> None:
            self.rows_data = [[float(x) for x in r] for r in rows_data]

        def astype(self, _dtype: Any) -> _ToyMatrix2D:
            return self

        def __sub__(self, col_lse: list[float]) -> list[_ToyVector]:
            return [
                _ToyVector([v - offset for v in row])
                for row, offset in zip(self.rows_data, col_lse)
            ]

    class _ToyTreeMX(_ToyMX):
        @staticmethod
        def logsumexp(val: Any, axis: int | None = None, keepdims: bool = False) -> Any:  # type: ignore[override]
            if isinstance(val, _ToyMatrix2D):
                out = []
                for row in val.rows_data:
                    pk = max(row)
                    out.append(pk + math.log(math.fsum(math.exp(v - pk) for v in row)))
                return out
            return _ToyMX.logsumexp(val)

    tree_backend = create_backend("lightning", device="mps", two_way=False, permutations=3)
    assert isinstance(tree_backend, DecisionMLXBackend)
    word_tok = _WordTokenizer()
    layers = [
        _ToyHybridLayer(is_linear=False, weight=0.45),
        _ToyHybridLayer(is_linear=True, weight=0.35),
    ]
    inner = _ToyInnerMLXModel(layers, vocab_size=max(word_tok.vocab.values()) + 64)
    lm = SimpleNamespace(model=inner, lm_head=inner.as_linear)
    tree_backend._tokenizer = word_tok
    tree_backend._letter_ids = [word_tok.vocab[label] for label in tree_backend.labels]
    tree_backend._mx = _ToyTreeMX()
    tree_backend._lm = lm
    tree_backend._make_cache = lambda _lm: [SimpleNamespace(state=()) for _ in layers]
    tree_backend._model = lm

    packed_calls: list[tuple[int, int]] = []

    def spy_packed_tree(prefix: list[int], suffixes_ids: list[list[int]]) -> Any:
        packed_calls.append((len(prefix), len(suffixes_ids)))
        v_size = max(word_tok.vocab.values()) + 64
        rows_out = []
        for suf in suffixes_ids:
            decoded = word_tok.decode(suf)
            full_decoded = word_tok.decode(prefix + suf)
            lines = [
                raw_ln.strip().split(". ", 1)[1].strip()
                for raw_ln in full_decoded.splitlines()
                if any(raw_ln.strip().startswith(f"{lbl}. ") for lbl in ("A", "B", "C", "D"))
            ]
            row = [-20.0] * v_size
            for pos, opt_name in enumerate(lines):
                row[tree_backend._letter_ids[pos]] = (
                    -0.1 if opt_name == "best_gamma" else -4.0 - 0.01 * len(decoded)
                )
            rows_out.append(row)
        return _ToyMatrix2D(rows_out)

    monkeypatch.setattr(tree_backend, "_can_pack_tree", lambda s, sufs: s > 0 and len(sufs) == 3)
    monkeypatch.setattr(tree_backend, "_packed_tree_logits", spy_packed_tree)
    tree_res = DecisionModel(backend=tree_backend, calibration=False).choose(
        state={"record": "shared causal state"},
        question="Pick?",
        choices=choices,
    )
    assert len(packed_calls) == 1
    assert packed_calls[0][0] > 0 and packed_calls[0][1] == 3
    assert tree_res.choice == "best_gamma"
    assert tree_res.metadata["orders_evaluated"] == 3

    # 4) MLXDecoderBackend (one-way causal, permutations="auto", low margin < 0.35) encodes prefix ONCE:
    mlx_auto, _, _ = _build_fake_mlx_backend(
        two_way=False,
        max_length=2048,
        permutations="auto",  # type: ignore[arg-type]
    )
    mlx_auto.order_cutoff = 0.35
    auto_prefills = 0
    auto_suffixes: list[str] = []

    def spy_auto_prefill(_ids: list[int], _cache: Any) -> None:
        nonlocal auto_prefills
        auto_prefills += 1

    def spy_auto_logits(ids: list[int], _cache: Any = None) -> _ToyVector:
        auto_suffixes.append(mlx_auto._tokenizer.decode(ids))
        vals = [-25.0] * vocab_size
        vals[mlx_auto._letter_ids[0]] = math.log(0.55)
        vals[mlx_auto._letter_ids[1]] = math.log(0.45)
        return _ToyVector(vals)

    monkeypatch.setattr(mlx_auto, "_prefill", spy_auto_prefill)
    monkeypatch.setattr(mlx_auto, "_last_logits", spy_auto_logits)
    auto_ow_res = DecisionModel(backend=mlx_auto, calibration=False).choose(
        state="shared one-way state for auto margin gating",
        question="Route?",
        choices=["billing", "tech"],
    )
    assert auto_prefills == 1, "MLX one-way auto Pass 2 reuses Pass-1 prefilled prefix cache"
    assert len(auto_suffixes) == 2
    assert auto_ow_res.metadata["orders_evaluated"] == 2
    assert auto_ow_res.metadata["passes_per_decision"] == 2


@pytest.mark.parametrize("perms", [2, "auto"])
def test_two_way_permutations_never_reuse_cached_state_kv(
    perms: int | str, monkeypatch: pytest.MonkeyPatch
):
    # 1) MLX two-way backend (both score_batch and multi-question ask()):
    mlx_tw, _, _ = _build_fake_mlx_backend(
        two_way=True,
        max_length=8192,
        permutations=perms,  # type: ignore[arg-type]
    )
    mlx_tw.order_cutoff = 0.35
    tok = mlx_tw._tokenizer
    vocab_size = max(tok.vocab.values()) + 128
    cache_calls = 0
    prefill_calls = 0
    two_way_prompts: list[list[int]] = []

    def forbid_cache(_lm: Any) -> Any:
        nonlocal cache_calls
        cache_calls += 1
        raise AssertionError("two-way mode must never allocate a KV prefix cache")

    def forbid_prefill(_ids: list[int], _cache: Any) -> None:
        nonlocal prefill_calls
        prefill_calls += 1
        raise AssertionError("two-way mode must never prefill a shared state KV prefix")

    def borderline_two_way(ids: list[int]) -> _ToyVector:
        two_way_prompts.append(list(ids))
        vals = [-25.0] * vocab_size
        vals[mlx_tw._letter_ids[0]] = math.log(0.56)
        vals[mlx_tw._letter_ids[1]] = math.log(0.44)
        return _ToyVector(vals)

    monkeypatch.setattr(mlx_tw, "_make_cache", forbid_cache)
    monkeypatch.setattr(mlx_tw, "_prefill", forbid_prefill)
    monkeypatch.setattr(mlx_tw, "_two_way_last_logits", borderline_two_way)

    mlx_engine = DecisionModel(backend=mlx_tw, calibration=False)
    res_batch = mlx_engine.choose_batch(
        [
            DecisionRequest(state="shared state", question="Q1?", choices=["a", "b"]),
            DecisionRequest(state="shared state", question="Q2?", choices=["c", "d"]),
        ]
    )
    assert cache_calls == 0 and prefill_calls == 0
    assert len(two_way_prompts) == 4  # 2 questions x 2 passes, zero KV reuse
    assert all(r.metadata["orders_evaluated"] == 2 for r in res_batch)

    two_way_prompts.clear()
    ask_res = mlx_engine.ask(
        state="shared state",
        questions={
            "q1": {"type": "choice", "question": "Q1?", "choices": ["a", "b"]},
            "q2": {"type": "choice", "question": "Q2?", "choices": ["c", "d"]},
        },
    )
    assert cache_calls == 0 and prefill_calls == 0
    assert len(two_way_prompts) == 4
    assert ask_res["q1"].metadata["orders_evaluated"] == 2
    assert ask_res["q2"].metadata["orders_evaluated"] == 2

    # 2) PyTorch DecoderBackend two-way mode:
    pt_tok = _WordTokenizer()
    pt_vocab = len(pt_tok.vocab) + 64

    class _FakeTwoWayModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(is_causal=True)
            self.self_attn = SimpleNamespace(is_causal=True)
            self.layers = [SimpleNamespace(block_type="full_attention", self_attn=self.self_attn)]
            self.calls: list[dict[str, Any]] = []

        def forward(
            self,
            *,
            input_ids: _FakeTorchTensor,
            past_key_values: Any = None,
            use_cache: bool = False,
            logits_to_keep: int = 0,
        ) -> Any:
            self.calls.append(
                {
                    "past_key_values": past_key_values,
                    "use_cache": use_cache,
                    "two_way": not self.self_attn.is_causal,
                }
            )
            logits = [-25.0] * pt_vocab
            logits[pt_tok.vocab["A"]] = math.log(0.55)
            logits[pt_tok.vocab["B"]] = math.log(0.45)
            return SimpleNamespace(logits=_FakeTorchTensor([[logits]]), past_key_values=None)

        __call__ = forward

    pt_tw = DecoderBackend(
        **backend_options("decoder"),
        device="cpu",
        max_length=8192,
        two_way=True,
        permutations=perms,  # type: ignore[arg-type]
        order_cutoff=0.35,
    )
    fake_pt_model = _FakeTwoWayModel()
    pt_tw._tokenizer = pt_tok
    pt_tw._torch = _FakeTorch()
    pt_tw._letter_ids = [pt_tok.vocab[label] for label in pt_tw.labels]
    pt_tw._supports_logits_to_keep = True
    pt_tw._model = fake_pt_model

    pt_res = DecisionModel(backend=pt_tw, calibration=False).choose(
        state="shared record",
        question="Approve?",
        choices=["yes", "no"],
    )
    assert len(fake_pt_model.calls) == 2
    assert all(
        c["past_key_values"] is None and not c["use_cache"] and c["two_way"]
        for c in fake_pt_model.calls
    )
    assert pt_res.metadata["orders_evaluated"] == 2
    assert pt_res.metadata["passes_per_decision"] == 2


def _make_position_biased_decision_mlx(
    *,
    permutations: int | str = "auto",
    order_cutoff: float = 0.35,
    intrinsic_logits: dict[str, float],
    first_slot_bias: float = 0.35,
) -> tuple[DecisionMLXBackend, list[str]]:
    """Build a two-way DecisionMLXBackend stand-in with tunable option strength + slot-0 bias."""
    backend = create_backend(
        "lightning",
        device="mps",
        two_way=True,
        permutations=permutations,
        order_cutoff=order_cutoff,
    )
    assert isinstance(backend, DecisionMLXBackend)
    tok = _WordTokenizer()
    vocab_size = max(tok.vocab.values()) + 256
    backend._tokenizer = tok
    backend._letter_ids = [tok.vocab[label] for label in backend.labels]
    backend._mx = _ToyMX()
    backend._lm = SimpleNamespace(model=SimpleNamespace(layers=[]))
    backend._make_cache = lambda _lm: [SimpleNamespace(state=())]
    backend._model = backend._lm
    calls: list[str] = []

    def two_way_logits(ids: list[int]) -> _ToyVector:
        decoded = tok.decode(ids)
        calls.append(decoded)
        shown = [
            raw_line.strip().split(". ", 1)[1].strip()
            for raw_line in decoded.splitlines()
            if any(raw_line.strip().startswith(f"{lbl}. ") for lbl in ("A", "B", "C", "D"))
        ]
        values = [-30.0] * vocab_size
        for pos, name in enumerate(shown):
            score = intrinsic_logits[name] + (first_slot_bias if pos == 0 else 0.0)
            values[backend._letter_ids[pos]] = score
        return _ToyVector(values)

    backend._two_way_last_logits = two_way_logits  # type: ignore[method-assign]
    return backend, calls


def test_auto_fast_path_low_margin_symmetry_and_systemone_usage():
    # 1) High-margin fast path (margin_1 >= 0.35): 1 pass, orders_evaluated=1, zero added tokens.
    fast_backend, fast_calls = _make_position_biased_decision_mlx(
        permutations="auto",
        order_cutoff=0.35,
        intrinsic_logits={"billing": 1.6, "technical": 0.0},
        first_slot_bias=0.2,
    )
    fast_engine = DecisionModel(backend=fast_backend, calibration=False)
    fast_res = fast_engine.choose(
        state={"ticket": "duplicate charge"},
        question="Which team?",
        choices=["billing", "technical"],
    )
    assert len(fast_calls) == 1
    assert fast_res.choice == "billing"
    assert fast_res.confidence >= 0.35
    assert fast_res.metadata["orders_evaluated"] == 1
    assert fast_res.metadata["passes_per_decision"] == 1
    assert "order_averaging_input_tokens" not in fast_res.metadata

    fast_s1 = fast_engine.systemone(
        {
            "state": {"ticket": "duplicate charge"},
            "model": "lightning",
            "questions": {
                "route": {
                    "type": "choice",
                    "instructions": "Which team?",
                    "criteria": {"billing": "billing", "technical": "technical"},
                }
            },
        }
    )
    assert fast_s1.usage.processed_input_tokens == fast_s1.usage.input_tokens
    assert fast_s1.usage.output_tokens == 0

    # 2) Boundary check: exact margin_1 == 0.35 (p = [0.675, 0.325]) takes the 1-pass fast path!
    boundary_logit = math.log(0.675 / 0.325)
    bnd_backend, bnd_calls = _make_position_biased_decision_mlx(
        permutations="auto",
        order_cutoff=0.35,
        intrinsic_logits={"billing": boundary_logit, "technical": 0.0},
        first_slot_bias=0.0,
    )
    bnd_res = DecisionModel(backend=bnd_backend, calibration=False).choose(
        state="s",
        question="Q?",
        choices=["billing", "technical"],
    )
    assert len(bnd_calls) == 1
    assert bnd_res.metadata["orders_evaluated"] == 1
    assert bnd_res.metadata["passes_per_decision"] == 1

    # 3) Low-margin borderline path (margin_1 < 0.35):
    # "technical" is intrinsically better (+0.18 vs 0.0), but slot-0 bias (+0.40) causes
    # single-order permutations=1 to FLIP between ["billing", "technical"] and ["technical", "billing"]!
    single_backend, _ = _make_position_biased_decision_mlx(
        permutations=1,
        intrinsic_logits={"billing": 0.0, "technical": 0.18},
        first_slot_bias=0.40,
    )
    single_engine = DecisionModel(backend=single_backend, calibration=False)
    assert (
        single_engine.choose(state="s", question="Q?", choices=["billing", "technical"]).choice
        == "billing"
    )
    assert (
        single_engine.choose(state="s", question="Q?", choices=["technical", "billing"]).choice
        == "technical"
    )

    # With permutations="auto" (order_cutoff=0.35), BOTH orders have margin_1 < 0.35, enter Pass 2,
    # cancel the slot-0 bias completely, pick "technical", and produce IDENTICAL un-permuted distributions!
    auto_backend, auto_calls = _make_position_biased_decision_mlx(
        permutations="auto",
        order_cutoff=0.35,
        intrinsic_logits={"billing": 0.0, "technical": 0.18},
        first_slot_bias=0.40,
    )
    auto_engine = DecisionModel(backend=auto_backend, calibration=False)
    res_ab = auto_engine.choose(state="s", question="Q?", choices=["billing", "technical"])
    assert len(auto_calls) == 2
    auto_calls.clear()
    res_ba = auto_engine.choose(state="s", question="Q?", choices=["technical", "billing"])
    assert len(auto_calls) == 2

    assert res_ab.choice == "technical"
    assert res_ba.choice == "technical"
    assert res_ab.metadata["orders_evaluated"] == 2
    assert res_ab.metadata["passes_per_decision"] == 2
    assert res_ba.metadata["orders_evaluated"] == 2
    assert res_ba.metadata["passes_per_decision"] == 2
    assert res_ab.probabilities["billing"] == pytest.approx(
        res_ba.probabilities["billing"], abs=1e-12
    )
    assert res_ab.probabilities["technical"] == pytest.approx(
        res_ba.probabilities["technical"], abs=1e-12
    )

    # /v1/systemone tracks Pass-2 tokens in usage.processed_input_tokens while ordinal score stays 1-pass:
    auto_calls.clear()
    auto_s1 = auto_engine.systemone(
        {
            "state": {"ticket": "borderline case"},
            "model": "lightning",
            "questions": {
                "route": {
                    "type": "choice",
                    "instructions": "Which team?",
                    "criteria": {"billing": "billing", "technical": "technical"},
                },
                "sev": {
                    "type": "score",
                    "instructions": "Severity?",
                    "criteria": ["billing", "technical"],
                },
            },
        }
    )
    assert len(auto_calls) == 3  # 2 passes for borderline choice + 1 pass for ordered score rubric
    assert auto_s1.answers["route"].choice == "technical"
    assert auto_s1.usage.processed_input_tokens > auto_s1.usage.input_tokens
    assert auto_s1.usage.output_tokens == 0


def _make_order_and_reread_backends(
    *,
    permutations: int | str,
    order_cutoff: float = 0.35,
    reread_below: float = 0.90,
    two_way: bool = True,
    pass1_intrinsic: dict[str, float],
    pass2_intrinsic: dict[str, float],
    slot0_bias: float = 0.35,
) -> tuple[DecisionMLXBackend, DecoderBackend]:
    """Build paired MLX and PyTorch decoder stand-ins with identical slot-0 bias & reread logits."""
    mlx_b = create_backend(
        "lightning",
        device="mps",
        two_way=two_way,
        permutations=permutations,
        order_cutoff=order_cutoff,
        reread_below=reread_below,
        reread_max_tokens=2000,
    )
    assert isinstance(mlx_b, DecisionMLXBackend)
    tok = _WordTokenizer()
    vocab_size = max(tok.vocab.values()) + 256
    mlx_b._tokenizer = tok
    mlx_b._letter_ids = [tok.vocab[label] for label in mlx_b.labels]
    mlx_b._mx = _ToyMX()
    mlx_b._lm = SimpleNamespace(model=SimpleNamespace(layers=[]))
    mlx_b._make_cache = lambda _lm: [SimpleNamespace(state=(), prefix_ids=[])]
    mlx_b._model = mlx_b._lm

    def _record_prefill(ids: list[int], cache: Any) -> None:
        cache[0].prefix_ids = list(ids)

    mlx_b._prefill = _record_prefill  # type: ignore[method-assign]

    def _shown_options(decoded: str) -> list[str]:
        block = decoded.rsplit("Read the same input again before answering:", 1)[-1]
        return [
            ln.strip().split(". ", 1)[1].strip()
            for ln in block.splitlines()
            if any(ln.strip().startswith(f"{lbl}. ") for lbl in ("A", "B", "C", "D"))
        ]

    def _mlx_logits(ids: list[int], cache: Any = None) -> _ToyVector:
        prefix = list(getattr(cache[0], "prefix_ids", [])) if cache else []
        decoded = tok.decode(prefix + list(ids))
        is_reread = "Read the same input again before answering:" in decoded
        table = pass2_intrinsic if is_reread else pass1_intrinsic
        shown = _shown_options(decoded)
        vals = [-30.0] * vocab_size
        for pos, opt_name in enumerate(shown):
            vals[mlx_b._letter_ids[pos]] = table.get(opt_name, -1.0) + (
                slot0_bias if pos == 0 else 0.0
            )
        return _ToyVector(vals)

    mlx_b._two_way_last_logits = lambda ids: _mlx_logits(ids)  # type: ignore[method-assign]
    mlx_b._last_logits = lambda ids, cache=None: _mlx_logits(ids, cache)  # type: ignore[method-assign]

    pt_b = fake_backend(
        two_way=two_way,
        prompt_format="cygnet-trimmed-v2",
        permutations=permutations,
        order_cutoff=order_cutoff,
        reread_below=reread_below,
        reread_max_tokens=2000,
    )

    def _pt_scores(decoded: str, count: int | None = None) -> list[float]:
        is_reread = "Read the same input again before answering:" in decoded
        table = pass2_intrinsic if is_reread else pass1_intrinsic
        block = decoded.rsplit("Read the same input again before answering:", 1)[-1]
        shown = [
            ln.strip().split(". ", 1)[1].strip()
            for ln in block.split(" \n ")
            if any(ln.strip().startswith(f"{lbl}. ") for lbl in ("A", "B", "C", "D"))
        ]
        scores = [
            table.get(opt_name, -1.0) + (slot0_bias if pos == 0 else 0.0)
            for pos, opt_name in enumerate(shown)
        ]
        return scores[:count] if count is not None else scores

    pt_b._two_way_letter_logprobs = lambda full_ids, count=None: _pt_scores(  # type: ignore[method-assign]
        pt_b._tokenizer.decode(full_ids), count
    )
    pt_b._letter_logprobs = lambda cache, prefix_len, suf_ids, count=None: (  # type: ignore[method-assign]
        _pt_scores(pt_b._tokenizer.decode(suf_ids), count)
    )
    return mlx_b, pt_b


@pytest.mark.parametrize("two_way", [True, False])
def test_orthogonal_auto_and_fixed_permutations_compose_symmetrically_with_reread(
    two_way: bool,
) -> None:
    # 1) permutations="auto" + reread_below=0.90 when Pass 1 triggers auto-reversal (orders=2)
    #    AND order-averaged probs_after_order remain uncertain (< 0.90):
    #    Must run doubled [identity, reversal], yield passes_per_decision=4 (never overwritten to 2!),
    #    orders_evaluated=2, and produce exact symmetric probabilities for [A, B] vs [B, A]!
    mlx_auto, pt_auto = _make_order_and_reread_backends(
        permutations="auto",
        order_cutoff=0.35,
        reread_below=0.90,
        two_way=two_way,
        pass1_intrinsic={"billing": 0.25, "technical": 0.0},
        pass2_intrinsic={"billing": 0.0, "technical": 2.20},
        slot0_bias=0.30,
    )
    for backend in (mlx_auto, pt_auto):
        engine = DecisionModel(backend=backend, calibration=False)
        res_ab = engine.choose(
            state={"ticket": "ambiguous duplicate charge"},
            question="Which team?",
            choices=["billing", "technical"],
        )
        res_ba = engine.choose(
            state={"ticket": "ambiguous duplicate charge"},
            question="Which team?",
            choices=["technical", "billing"],
        )
        assert res_ab.choice == "technical"
        assert res_ba.choice == "technical"
        assert res_ab.metadata["orders_evaluated"] == 2
        assert res_ab.metadata["passes_per_decision"] == 4
        assert res_ba.metadata["orders_evaluated"] == 2
        assert res_ba.metadata["passes_per_decision"] == 4
        assert res_ab.metadata["order_averaging_input_tokens"] > 0
        assert res_ab.metadata["reread_input_tokens"] > 0
        assert res_ab.probabilities["billing"] == pytest.approx(
            res_ba.probabilities["billing"], abs=1e-12
        )
        assert res_ab.probabilities["technical"] == pytest.approx(
            res_ba.probabilities["technical"], abs=1e-12
        )

    # 2) permutations="auto" when margin >= order_cutoff (orders=1) but max(p) < reread_below (0.90):
    #    Must run 1 doubled identity pass -> orders_evaluated=1, passes_per_decision=2!
    mlx_hi_margin, pt_hi_margin = _make_order_and_reread_backends(
        permutations="auto",
        order_cutoff=0.15,
        reread_below=0.90,
        two_way=two_way,
        pass1_intrinsic={"billing": math.log(0.65), "technical": math.log(0.35)},
        pass2_intrinsic={"billing": math.log(0.15), "technical": math.log(0.85)},
        slot0_bias=0.0,
    )
    for backend in (mlx_hi_margin, pt_hi_margin):
        res_hm = DecisionModel(backend=backend, calibration=False).choose(
            state="ctx", question="Which?", choices=["billing", "technical"]
        )
        assert res_hm.metadata["orders_evaluated"] == 1
        assert res_hm.metadata["passes_per_decision"] == 2
        assert res_hm.probabilities["billing"] == pytest.approx(0.40)
        assert res_hm.probabilities["technical"] == pytest.approx(0.60)

    # 3) Fixed permutations=3 + reread_below=0.90 across choose() (score_batch) and ask()/systemone() (score_mixed):
    #    Evaluates P=3 orders in Read 1, sees max(p_1) < 0.90, runs doubled prompt across all P=3 orders ->
    #    orders_evaluated=3, passes_per_decision=6, symmetric 0.5*(p_1 + p_2)!
    mlx_p3, pt_p3 = _make_order_and_reread_backends(
        permutations=3,
        reread_below=0.90,
        two_way=two_way,
        pass1_intrinsic={"alpha": 0.30, "beta": 0.15, "gamma": 0.0},
        pass2_intrinsic={"alpha": 0.0, "beta": 0.10, "gamma": 2.40},
        slot0_bias=0.25,
    )
    for backend in (mlx_p3, pt_p3):
        engine = DecisionModel(backend=backend, calibration=False)
        res_p3 = engine.choose(
            state={"ticket": "three-way triage"},
            question="Route?",
            choices=["alpha", "beta", "gamma"],
        )
        assert res_p3.choice == "gamma"
        assert res_p3.metadata["orders_evaluated"] == 3
        assert res_p3.metadata["passes_per_decision"] == 6
        assert res_p3.metadata["order_averaging_input_tokens"] > 0
        assert res_p3.metadata["reread_input_tokens"] > 0

        ask_out = engine.ask(
            state={"ticket": "three-way triage"},
            questions={
                "route": {
                    "type": "choice",
                    "question": "Route?",
                    "choices": ["alpha", "beta", "gamma"],
                },
                "paid": {"type": "boolean", "statement": "Invoice is paid."},
                "sev": {"type": "score", "question": "Severity?", "levels": ["alpha", "gamma"]},
            },
        )
        assert ask_out["route"].choice == "gamma"
        assert ask_out["route"].metadata["orders_evaluated"] == 3
        assert ask_out["route"].metadata["passes_per_decision"] == 6
        assert ask_out["route"].probabilities == pytest.approx(res_p3.probabilities)
        assert ask_out["sev"].decision.metadata["passes_per_decision"] == 1
