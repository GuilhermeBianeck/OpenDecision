"""Prefix-cached decoder logic with fakes; real weights are opt-in in test_backends."""

from __future__ import annotations

import pytest

from opendecision.backends.catalog import backend_options
from opendecision.backends.decoder import (
    DECISION_NO_UNKNOWN,
    DECISION_STATEMENT_OPTIONS_V1,
    DECISION_STATEMENT_OPTIONS_V2,
    LETTERS,
    SAIF_WIDE_LABELS,
    WIDE_LABELS,
    DecoderBackend,
)
from opendecision.errors import BackendError
from opendecision.registry import create_backend
from opendecision.schemas import ChoiceOption, DecisionRequest, StatementRequest


class FakeTokenizer:
    """Whitespace tokenizer; each distinct word is one id, letters are stable ids."""

    def __init__(self):
        self.vocabulary: dict[str, int] = {label: index for index, label in enumerate(WIDE_LABELS)}
        for label in SAIF_WIDE_LABELS:
            self.vocabulary.setdefault(label, len(self.vocabulary))

    def encode(self, text, add_special_tokens=False):
        ids = []
        for word in text.replace("\n", " \n ").split(" "):
            if word == "":
                continue
            ids.append(self.vocabulary.setdefault(word, len(self.vocabulary)))
        return ids

    def decode(self, ids, skip_special_tokens=False):
        reverse = {index: word for word, index in self.vocabulary.items()}
        return " ".join(reverse[i] for i in ids)


class FakeCache:
    def __init__(self, length):
        self.length = length
        self.crops = []

    def crop(self, length):
        self.crops.append(length)
        self.length = length


def fake_backend(**kwargs):
    backend = DecoderBackend(**backend_options("decoder"), device="cpu", **kwargs)
    backend._tokenizer = FakeTokenizer()
    backend._model = object()
    backend._letter_ids = [backend._tokenizer.vocabulary[label] for label in backend.labels]
    backend.prefixes = []
    backend.suffixes = []

    def prefix_cache(prefix_ids):
        backend.prefixes.append(list(prefix_ids))
        return FakeCache(len(prefix_ids))

    def letter_logprobs(cache, prefix_length, suffix_ids):
        assert cache.length == prefix_length
        backend.suffixes.append(backend._tokenizer.decode(suffix_ids))
        cache.length += len(suffix_ids)
        cache.crop(prefix_length)
        # The option whose text contains "best" wins; the position is irrelevant.
        text = backend.suffixes[-1]
        scores = [-5.0] * len(backend.labels)
        for line in text.split(" \n "):
            for index, label in enumerate(backend.labels):
                if line.startswith(f"{label}. ") and "best" in line:
                    scores[index] = -0.1
        return scores

    backend._prefix_cache = prefix_cache
    backend._letter_logprobs = letter_logprobs
    return backend


def test_shared_state_is_encoded_once_per_group_and_cache_is_rewound():
    backend = fake_backend()
    requests = [
        DecisionRequest(state="shared context", question="First?", choices=["a", "best"]),
        DecisionRequest(state="other context", question="Second?", choices=["best", "b", "c"]),
        DecisionRequest(state="shared context", question="Third?", choices=["x", "y", "best"]),
    ]
    rows = backend.score_batch(requests)
    assert len(backend.prefixes) == 2, "one prefix encoding per distinct state"
    assert len(backend.suffixes) == 3, "one question forward per request"
    assert [row.index(max(row)) for row in rows] == [1, 0, 2]
    assert all(len(row) == len(request.choices) for row, request in zip(rows, requests))
    assert "Context: \n shared context" in backend._tokenizer.decode(backend.prefixes[0])
    assert "A. a" in backend.suffixes[0] and "B. best" in backend.suffixes[0]
    assert backend.metadata["shared_state_encoding"] is True


def test_permutations_average_over_rotated_option_orders():
    backend = fake_backend(permutations=3)
    [row] = backend.score_batch(
        [DecisionRequest(state="s", question="Q?", choices=["a", "best", "c"])]
    )
    assert len(backend.suffixes) == 3
    assert len(set(backend.suffixes)) == 3
    assert row.index(max(row)) == 1
    assert row[1] == pytest.approx(-0.1) and row[0] == pytest.approx(-5.0)

    latin_backend = fake_backend(permutations=4)
    [latin_row] = latin_backend.score_batch(
        [DecisionRequest(state="s", question="Q?", choices=["a", "best", "c", "d"])]
    )
    positions = [
        suffix.split(" \n ").index(next(line for line in suffix.split(" \n ") if "best" in line))
        for suffix in latin_backend.suffixes
    ]
    assert len(set(positions)) == 4, "the winning option visited every position"
    assert latin_row.index(max(latin_row)) == 1


def test_statements_map_to_supported_not_addressed_contradicted():
    backend = fake_backend()
    rows = backend.score_statements(
        [
            StatementRequest(state="s", statement="best claim"),
            StatementRequest(state="s", statement="other"),
        ]
    )
    assert len(backend.prefixes) == 1
    assert all(len(row) == 3 for row in rows)
    assert "A. true" in backend.suffixes[0] and "B. unknown" in backend.suffixes[0]
    assert "C. false" in backend.suffixes[0]
    assert "best claim" in backend.suffixes[0]
    assert backend.supports_statements


def test_option_limit_and_configuration_errors():
    backend = fake_backend()
    choices_255 = [f"o{i}" for i in range(254)] + ["best_255"]
    [row_255] = backend.score_batch([DecisionRequest(state="s", question="q", choices=choices_255)])
    assert len(row_255) == 255 and row_255.index(max(row_255)) == 254
    assert "ell. best_255" in backend.suffixes[-1]

    with pytest.raises(BackendError, match="at most 255 options"):
        backend.score_batch(
            [DecisionRequest(state="s", question="q", choices=[f"o{i}" for i in range(256)])]
        )
    capped_26 = fake_backend(labels=LETTERS)
    with pytest.raises(BackendError, match="at most 26 options"):
        capped_26.score_batch(
            [DecisionRequest(state="s", question="q", choices=[f"o{i}" for i in range(27)])]
        )
    for kwargs in (
        {"permutations": 0},
        {"permutations": 256},
        {"max_length": 32},
        {"template": "bad"},
        {"model_path": "x"},
    ):
        with pytest.raises(BackendError):
            DecoderBackend(**backend_options("decoder"), **kwargs)
    assert backend.score_batch([]) == [] and backend.score_statements([]) == []


def test_state_prefix_is_truncated_but_question_and_options_survive():
    backend = fake_backend(max_length=128)
    long_state = " ".join(f"w{i}" for i in range(500))
    with pytest.warns(UserWarning, match="State truncated for 1"):
        backend.score_batch(
            [DecisionRequest(state=long_state, question="the question", choices=["a", "best"])]
        )
    prefix = backend._tokenizer.decode(backend.prefixes[0])
    assert "w0" in prefix and "w499" in prefix and "w250" not in prefix
    assert "the question" in backend.suffixes[0] and "B. best" in backend.suffixes[0]
    assert backend.metadata["truncated_states"] == 1
    prefix_only = fake_backend(max_length=128, truncation="prefix")
    with pytest.warns(UserWarning, match="State truncated for 1"):
        prefix_only.score_batch(
            [DecisionRequest(state=long_state, question="the question", choices=["a", "best"])]
        )
    prefix_only_text = prefix_only._tokenizer.decode(prefix_only.prefixes[0])
    assert "w0" in prefix_only_text and "w499" not in prefix_only_text
    with pytest.raises(BackendError, match="too long"):
        backend.score_batch(
            [DecisionRequest(state="s", question=" ".join(["q"] * 100), choices=["a", "b"])]
        )


def test_registry_exposes_lazy_decoder():
    backend = create_backend("decoder")
    assert backend.name == "decoder" and backend._model is None
    assert backend.max_length == 2048
    assert create_backend("qwen").model_id == backend.model_id


def test_decoder_supports_cygnet_trimmed_v2_and_legacy_v1_prompt_formats():
    with pytest.raises(BackendError, match="prompt_format"):
        DecoderBackend(**backend_options("decoder"), prompt_format="bad-v9")

    v2 = fake_backend(prompt_format="cygnet-trimmed-v2")
    assert v2.metadata["prompt_format"] == "cygnet-trimmed-v2"
    assert v2.metadata["statement_options"] == list(DECISION_STATEMENT_OPTIONS_V2)

    req = DecisionRequest(
        state={"ticket": "dup charge", "count": 2},
        question="Which team?",
        choices=["sales", ChoiceOption(label="billing", description="best refunds team")],
    )
    [scores_v2] = v2.score_batch([req])
    assert scores_v2.index(max(scores_v2)) == 1
    decoded_prefix_v2 = v2._tokenizer.decode(v2.prefixes[-1])
    assert '{"ticket":"dup' in decoded_prefix_v2
    assert "A. sales" in v2.suffixes[-1]
    assert "B. best refunds team" in v2.suffixes[-1]
    assert "billing: best refunds team" not in v2.suffixes[-1]
    assert "Answer with exactly one letter:" in v2.suffixes[-1]

    # Statement readout under cygnet-trimmed-v2 (both default and /v1/systemone noul criteria)
    s_default = StatementRequest(state="s", statement="Invoice is paid.")
    s_reversed = StatementRequest(state="s", statement="Permitted?")
    s_reversed._noul_options = (
        "Permitted?",
        ((False, "prohibited"), (True, "best permitted")),
    )
    stmt_rows_v2 = v2.score_statements([s_default, s_reversed])
    assert stmt_rows_v2[0][1] == DECISION_NO_UNKNOWN
    # On s_reversed, "true" sat at option B ("best permitted" -> -0.1) and "false" at A (-5.0)
    assert stmt_rows_v2[1] == [pytest.approx(-0.1), DECISION_NO_UNKNOWN, pytest.approx(-5.0)]

    # Legacy record-question-options-v1
    v1 = fake_backend(prompt_format="record-question-options-v1")
    assert v1.metadata["prompt_format"] == "record-question-options-v1"
    assert v1.metadata["statement_options"] == list(DECISION_STATEMENT_OPTIONS_V1)
    assert v1._candidates(req) == ["sales: sales", "billing: best refunds team"]
    assert "A) sales: sales" in v1._question_text("Which team?", v1._candidates(req))

    # Saif Decision Index v1 (colon code labels + false-first No/false vs Yes/true statements)
    from opendecision.backends.decoder import DECISION_STATEMENT_OPTIONS_SAIF_V1

    saif_dec = fake_backend(prompt_format="saif-di-v1")
    assert saif_dec.metadata["prompt_format"] == "saif-di-v1"
    assert saif_dec.metadata["statement_options"] == list(DECISION_STATEMENT_OPTIONS_SAIF_V1)
    assert saif_dec._candidates(req) == ["sales", "best refunds team"]
    q_saif = saif_dec._question_text("Which team?", saif_dec._candidates(req))
    assert "A: sales\nB: best refunds team\n\nReply with exactly one option key." in q_saif


def _save_tiny_qwen35_conditional_checkpoint(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    qwen3_5_cfg = pytest.importorskip("transformers.models.qwen3_5.configuration_qwen3_5")
    qwen3_5_mod = pytest.importorskip("transformers.models.qwen3_5.modeling_qwen3_5")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    vocab: dict[str, int] = {"<unk>": 0, "<pad>": 1}
    for tok_str in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", *WIDE_LABELS):
        vocab.setdefault(tok_str, len(vocab))
    for word in (
        "system",
        "user",
        "assistant",
        "You",
        "are",
        "a",
        "calibration",
        "engine",
        "given",
        "state",
        "question",
        "and",
        "lettered",
        "options",
        "reply",
        "with",
        "exactly",
        "one",
        "option",
        "letter",
        "no",
        "prose",
        "words",
        "punctuation",
        "explanation",
        "Answer",
        "billing",
        "technical",
        "sales",
        "refund",
        "ticket",
        "urgent",
        "statement",
        "holds",
        "does",
        "not",
        ".",
        ":",
        ",",
        "?",
        "(",
        ")",
    ):
        vocab.setdefault(word, len(vocab))
    while len(vocab) < 320:
        vocab[f"tok_{len(vocab)}"] = len(vocab)

    raw_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    raw_tok.pre_tokenizer = WhitespaceSplit()
    fast_tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw_tok,
        unk_token="<unk>",
        pad_token="<pad>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
    )
    fast_tok.save_pretrained(str(tmp_path))
    # Pin PreTrainedTokenizerFast class in tokenizer_config.json so AutoTokenizer loads WordLevel as-is
    import json as _json

    tcfg_path = tmp_path / "tokenizer_config.json"
    tcfg_data = _json.loads(tcfg_path.read_text(encoding="utf-8"))
    tcfg_data["tokenizer_class"] = "PreTrainedTokenizerFast"
    tcfg_path.write_text(_json.dumps(tcfg_data, indent=2), encoding="utf-8")

    torch.manual_seed(42)
    tcfg = qwen3_5_cfg.Qwen3_5TextConfig(
        vocab_size=len(vocab),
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
    vcfg = qwen3_5_cfg.Qwen3_5VisionConfig(
        depth=2,
        hidden_size=32,
        intermediate_size=64,
        num_heads=2,
        out_hidden_size=32,
    )
    cfg = qwen3_5_cfg.Qwen3_5Config(text_config=tcfg, vision_config=vcfg)
    model = qwen3_5_mod.Qwen3_5ForConditionalGeneration(cfg).eval()
    # Stamp a distinctive marker value on layer 0 so weight-loading fidelity is unmistakable
    # without saturating GatedDeltaNet A_log / gate exponentials.
    with torch.no_grad():
        model.model.language_model.layers[0].mlp.up_proj.weight[0, 0] = 0.424242
    model.save_pretrained(str(tmp_path))
    return torch, model


def test_pytorch_qwen35_conditional_generation_loader_drops_visual_and_loads_weights(tmp_path):
    torch, orig = _save_tiny_qwen35_conditional_checkpoint(tmp_path)

    backend = DecoderBackend(
        name="decoder",
        model_id=str(tmp_path),
        revision=None,  # type: ignore[arg-type]
        family="decoder",
        context_limit=2048,
        device="cpu",
        precision="float32",
        labels=LETTERS,
        two_way=True,
        prompt_format="cygnet-trimmed-v2",
    )
    backend.load()

    loaded = backend._model
    assert loaded is not None
    assert getattr(loaded, "visual", None) is None
    assert getattr(loaded.model, "visual", None) is None
    assert not any("visual" in name for name, _ in loaded.named_parameters())

    orig_lm_state = orig.model.language_model.state_dict()
    loaded_lm_state = loaded.model.language_model.state_dict()
    assert set(orig_lm_state) == set(loaded_lm_state)
    assert any(k.startswith("layers.0.") for k in loaded_lm_state)
    for key, expected in orig_lm_state.items():
        assert torch.allclose(loaded_lm_state[key], expected, atol=1e-6), f"mismatch on {key}"

    assert backend.two_way_probe_ms is not None and backend.two_way_probe_ms > 0
    scores = backend.score_choices(
        state={"ticket": "billing refund"},
        question="Route?",
        choices=["billing", "technical", "sales"],
    )
    assert len(scores) == 3 and all(isinstance(s, float) for s in scores)


def test_pytorch_qwen35_hybrid_cache_clones_without_calling_linear_crop(
    tmp_path, monkeypatch: pytest.MonkeyPatch
):
    torch, _ = _save_tiny_qwen35_conditional_checkpoint(tmp_path)
    cache_utils = pytest.importorskip("transformers.cache_utils")

    if hasattr(cache_utils, "LinearAttentionLayer"):
        monkeypatch.setattr(
            cache_utils.LinearAttentionLayer,
            "crop",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("LinearAttentionLayer.crop must never be called")
            ),
        )

    backend = DecoderBackend(
        name="decoder",
        model_id=str(tmp_path),
        revision=None,  # type: ignore[arg-type]
        family="decoder",
        context_limit=2048,
        device="cpu",
        precision="float32",
        labels=LETTERS,
        two_way=False,
        permutations=2,
        prompt_format="cygnet-trimmed-v2",
    )
    backend.load()

    # Shared state across 2 multi-option questions x 2 permutations = 4 suffix evaluations on 1 prefix cache!
    requests = [
        DecisionRequest(
            state="ticket billing refund urgent",
            question="Route?",
            choices=["billing", "technical", "sales"],
        ),
        DecisionRequest(
            state="ticket billing refund urgent",
            question="Urgent?",
            choices=["sales", "refund"],
        ),
    ]
    rows = backend.score_batch(requests)
    assert len(rows) == 2 and len(rows[0]) == 3 and len(rows[1]) == 2

    # Verify exact numerical equivalence between hybrid-cache-forked _letter_logprobs and full uncached forward:
    prefix_ids = backend._encode(backend._prefix_text("ticket billing refund urgent"))
    cache = backend._prefix_cache(prefix_ids)
    # Snapshot recurrent state before running two distinct suffixes to prove prefix cache is untouched:
    rec_before = [
        layer.recurrent_states[0].clone()
        for layer in getattr(cache, "layers", ())
        if getattr(layer, "recurrent_states", None)
    ]
    s1 = backend._encode(backend._question_text("Route?", ["billing", "technical", "sales"]))
    s2 = backend._encode(backend._question_text("Urgent?", ["sales", "refund"]))
    cached_1 = backend._letter_logprobs(cache, len(prefix_ids), s1, count=3)
    cached_2 = backend._letter_logprobs(cache, len(prefix_ids), s2, count=2)

    rec_after = [
        layer.recurrent_states[0]
        for layer in getattr(cache, "layers", ())
        if getattr(layer, "recurrent_states", None)
    ]
    assert len(rec_before) > 0
    for before, after in zip(rec_before, rec_after):
        assert torch.equal(before, after), "prefix recurrent state must never be mutated in-place"

    with torch.inference_mode():
        full_logits_2 = backend._model(
            input_ids=torch.tensor([prefix_ids + s2]), use_cache=False
        ).logits[0, -1]
        full_lp_2 = torch.log_softmax(full_logits_2.float(), dim=-1)
        groups_2, flat_2 = backend._option_token_groups(2)
        from opendecision.backends.decoder import aggregate_group_logprobs

        expected_2 = aggregate_group_logprobs(
            [float(v) for v in full_lp_2[torch.tensor(flat_2)].tolist()], groups_2
        )
    assert len(cached_1) == 3
    assert cached_2 == pytest.approx(expected_2, abs=1e-5)


def test_decoder_init_precision_docstring_and_transformers_version_compat(
    monkeypatch: pytest.MonkeyPatch,
):
    import contextlib
    from types import SimpleNamespace

    from opendecision.backends.decoder import (
        _resolve_cache_kwarg,
        _transformers_version_tuple,
    )

    assert "255" in (DecoderBackend.__doc__ or "")
    assert "WIDE_LABELS" in (DecoderBackend.__doc__ or "")
    assert "at most 26" not in (DecoderBackend.__doc__ or "")

    opts = backend_options("decoder")
    assert DecoderBackend(**opts, device="auto", precision=None).precision is None
    assert DecoderBackend(**opts, device="cpu", precision=None).precision == "float32"
    assert DecoderBackend(**opts, device="cuda", precision=None).precision == "bfloat16"
    assert DecoderBackend(**opts, device="mps", precision=None).precision == "bfloat16"

    assert _transformers_version_tuple("4.52.3") == (4, 52)
    assert _transformers_version_tuple("4.55.9.dev0") == (4, 55)
    assert _transformers_version_tuple("4.56.0") == (4, 56)
    assert _transformers_version_tuple("5.40.0rc1") == (5, 40)

    # Verify load() passes torch_dtype= on transformers < 4.56 and dtype= on >= 4.56,
    # and _prefix_cache / _letter_logprobs support forward(..., cache=...) + out.cache (5.40+):
    class _FalsyCache:
        def __init__(self) -> None:
            self.crops: list[int] = []

        def __len__(self) -> int:
            return 0  # falsy in boolean context!

        def crop(self, n: int) -> None:
            self.crops.append(n)

    class _CacheOnlyModel:
        def __init__(self) -> None:
            self.seen_kwargs: list[dict[str, object]] = []

        def to(self, _dev: str) -> _CacheOnlyModel:
            return self

        def eval(self) -> _CacheOnlyModel:
            return self

        def forward(
            self,
            *,
            input_ids: object,
            cache: object = None,
            use_cache: bool = False,
            logits_to_keep: int = 0,
        ) -> object:
            self.seen_kwargs.append(
                {"cache": cache, "use_cache": use_cache, "logits_to_keep": logits_to_keep}
            )
            out_cache = _FalsyCache() if cache is None else cache
            vec = [-4.0] * 320
            vec[1] = -0.2
            return SimpleNamespace(logits=_MiniTensor([[vec]]), cache=out_cache)

        __call__ = forward

    class _BothKwargsModel:
        def forward(
            self, *, input_ids: object, past_key_values: object = None, cache: object = None
        ) -> object:
            return None

    assert _resolve_cache_kwarg(_CacheOnlyModel()) == "cache"
    assert _resolve_cache_kwarg(_BothKwargsModel()) == "past_key_values"

    class _MiniTensor:
        def __init__(self, data: object) -> None:
            self.data = data
            self.device = "cpu"

        def float(self) -> _MiniTensor:
            return self

        def cpu(self) -> _MiniTensor:
            return self

        def tolist(self) -> object:
            return list(self.data)  # type: ignore[arg-type]

        def __getitem__(self, item: object) -> _MiniTensor:
            if item == (0, -1):
                return _MiniTensor(self.data[0][-1])  # type: ignore[index]
            if isinstance(item, _MiniTensor):
                return _MiniTensor([self.data[i] for i in item.data])  # type: ignore[index,union-attr]
            raise AssertionError(f"Unexpected index {item!r}")

    fake_torch = SimpleNamespace(
        float32="torch_fp32_sentinel",
        bfloat16="torch_bf16_sentinel",
        cuda=SimpleNamespace(is_available=lambda: False),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
        inference_mode=contextlib.nullcontext,
        tensor=lambda data, device=None: _MiniTensor(data),
        log_softmax=lambda vec, dim=-1: vec,
    )

    tok = FakeTokenizer()
    tok.unk_token_id = -1  # type: ignore[attr-defined]
    for marker in ("<|im_start|>", "<|im_end|>"):
        tok.vocabulary.setdefault(marker, len(tok.vocabulary))
    tok.convert_tokens_to_ids = lambda m: tok.vocabulary.get(m)  # type: ignore[attr-defined]

    seen_loader_kwargs: list[dict[str, object]] = []
    cache_only_model = _CacheOnlyModel()

    class _FakeAutoCausalLM:
        @staticmethod
        def from_pretrained(_model_id: str, **kw: object) -> _CacheOnlyModel:
            seen_loader_kwargs.append(dict(kw))
            return cache_only_model

    class _FakeAutoTokenizer:
        @staticmethod
        def from_pretrained(_model_id: str, **_kw: object) -> FakeTokenizer:
            return tok

    import sys

    for tf_ver, expected_key in (
        ("4.52.3", "torch_dtype"),
        ("4.55.2", "torch_dtype"),
        ("4.56.0", "dtype"),
        ("5.40.0", "dtype"),
    ):
        fake_tf = SimpleNamespace(
            __version__=tf_ver,
            AutoModelForCausalLM=_FakeAutoCausalLM,
            AutoTokenizer=_FakeAutoTokenizer,
        )
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        monkeypatch.setitem(sys.modules, "transformers", fake_tf)
        b = DecoderBackend(**opts, device="cpu", labels=LETTERS)
        b.load()
        assert expected_key in seen_loader_kwargs[-1]
        other_key = "dtype" if expected_key == "torch_dtype" else "torch_dtype"
        assert other_key not in seen_loader_kwargs[-1]
        assert seen_loader_kwargs[-1][expected_key] == "torch_fp32_sentinel"
        assert b._cache_kwarg == "cache"

    # Exercise _prefix_cache and _letter_logprobs against cache-only model with falsy out.cache:
    cache_only_model.seen_kwargs.clear()
    rows = b.score_batch([DecisionRequest(state="ctx", question="Pick?", choices=["a", "b"])])
    assert len(rows) == 1 and rows[0][1] > rows[0][0]
    assert cache_only_model.seen_kwargs[0]["cache"] is None
    assert isinstance(cache_only_model.seen_kwargs[1]["cache"], _FalsyCache)
    assert len(cache_only_model.seen_kwargs[1]["cache"].crops) == 1


def test_real_transformers_qwen3_load_end_to_end(tmp_path):
    """End-to-end DecoderBackend.load() on a tiny Qwen3ForCausalLM checkpoint (4.52.3+ and 5.x)."""
    import json as _json

    torch = pytest.importorskip("torch")
    pytest.importorskip("tokenizers")
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    vocab: dict[str, int] = {"<unk>": 0, "<pad>": 1}
    for tok_str in ("<|im_start|>", "<|im_end|>", "<think>", "</think>", *LETTERS):
        vocab.setdefault(tok_str, len(vocab))
    while len(vocab) < 128:
        vocab[f"w_{len(vocab)}"] = len(vocab)

    raw_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    raw_tok.pre_tokenizer = WhitespaceSplit()
    fast_tok = transformers.PreTrainedTokenizerFast(
        tokenizer_object=raw_tok,
        unk_token="<unk>",
        pad_token="<pad>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>", "<think>", "</think>"],
    )
    fast_tok.save_pretrained(str(tmp_path))
    tcfg_path = tmp_path / "tokenizer_config.json"
    tcfg_data = _json.loads(tcfg_path.read_text(encoding="utf-8"))
    tcfg_data["tokenizer_class"] = "PreTrainedTokenizerFast"
    tcfg_path.write_text(_json.dumps(tcfg_data, indent=2), encoding="utf-8")

    torch.manual_seed(13)
    cfg = transformers.Qwen3Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
    )
    transformers.Qwen3ForCausalLM(cfg).eval().save_pretrained(str(tmp_path))

    backend = DecoderBackend(
        name="decoder",
        model_id=str(tmp_path),
        revision=None,  # type: ignore[arg-type]
        family="decoder",
        context_limit=2048,
        device="cpu",
        labels=LETTERS,
        two_way=False,
    )
    assert backend.precision == "float32"
    backend.load()
    scores = backend.score_choices(state="w_40 w_41", question="w_42", choices=["w_43", "w_44"])
    assert len(scores) == 2 and all(isinstance(v, float) for v in scores)


def test_nan_and_inf_are_never_laundered_and_fail_closed():
    import math

    from opendecision.backends.decoder import (
        _average_reread_logprobs,
        _softmax_probs,
        aggregate_group_logprobs,
    )

    # 1. aggregate_group_logprobs: max([-inf, nan]) in Python returns -inf unless NaN is checked first!
    agg = aggregate_group_logprobs(
        [float("-inf"), float("nan"), -1.0, -2.0],
        [[0, 1], [2, 3]],
    )
    assert math.isnan(agg[0])
    assert agg[1] == pytest.approx(math.log(math.exp(-1.0) + math.exp(-2.0)))

    # 2. _softmax_probs: NaN or +inf must return all-NaN, while all -inf returns uniform 1/N:
    for bad in (
        [float("nan"), -1.0],
        [-1.0, float("nan")],
        [float("inf"), -1.0],
        [-1.0, float("inf")],
    ):
        probs = _softmax_probs(bad)
        assert len(probs) == 2 and all(math.isnan(p) for p in probs)
    assert _softmax_probs([float("-inf"), float("-inf")]) == [0.5, 0.5]
    assert all(
        math.isnan(v)
        for v in _average_reread_logprobs([float("-inf"), float("-inf")], [-0.2, -1.5])
    )

    # 3. _run_group skips auto_reversals and reread_below on non-finite Pass-1 outputs and fails closed:
    for bad_score in (float("nan"), float("inf"), float("-inf")):
        backend = fake_backend(
            permutations="auto",
            order_cutoff=0.99,
            reread_below=0.99,
            reread_max_tokens=2000,
        )
        calls = 0

        def broken_logprobs(cache, prefix_length, suffix_ids):
            nonlocal calls
            calls += 1
            return [bad_score, -1.0, -2.0]

        backend._letter_logprobs = broken_logprobs
        with pytest.raises(BackendError, match="missing or non-finite candidate scores"):
            backend.score_batch([DecisionRequest(state="s", question="q?", choices=["a", "b"])])
        assert calls == 1, "Pass 2 (auto-reversal / reread) must be skipped on non-finite Pass 1"

        calls = 0
        with pytest.raises(BackendError, match="missing or non-finite statement scores"):
            backend.score_statements([StatementRequest(state="s", statement="claim")])
        assert calls == 1

        calls = 0
        with pytest.raises(BackendError, match="missing or non-finite"):
            backend.score_mixed(
                [DecisionRequest(state="s", question="q?", choices=["a", "b"])],
                [StatementRequest(state="s", statement="claim")],
            )
        assert calls == 2  # 1 pass per item in group, zero Pass-2 calls


def test_untruncated_prompt_near_max_length_succeeds_without_premature_backend_error():
    from opendecision.errors import InputTooLongError

    # template="short" gives a 6-token prefix ("<|im_start|>user \n Context: \n ok \n \n" -> 7 tokens).
    # With max_length=128 and MIN_STATE_TOKENS=32, a 108-token suffix has longest=108 in [96, 128),
    # and total prompt = 7 + 108 = 115 <= 128 (fits without truncation!).
    q_words = " ".join(f"qw{i}" for i in range(85))
    for mode in ("head_tail", "prefix", "error"):
        b = fake_backend(max_length=128, template="short", truncation=mode)
        [row] = b.score_batch(
            [DecisionRequest(state="ok", question=q_words, choices=["a", "best"])]
        )
        suffix_len = len(b._encode(b.suffixes[-1]))
        assert 96 <= suffix_len < 128
        assert len(b.prefixes[-1]) + suffix_len <= 128
        assert row[1] > row[0]

    # When suffix alone >= max_length, head_tail/prefix raise BackendError and error raises InputTooLongError:
    huge_q = " ".join(f"qw{i}" for i in range(140))
    with pytest.raises(BackendError, match="too long"):
        fake_backend(max_length=128, template="short", truncation="head_tail").score_batch(
            [DecisionRequest(state="ok", question=huge_q, choices=["a", "best"])]
        )
    with pytest.raises(InputTooLongError):
        fake_backend(max_length=128, template="short", truncation="error").score_batch(
            [DecisionRequest(state="ok", question=huge_q, choices=["a", "best"])]
        )


def test_saif_wide_labels_default_and_synthetic_tokenizer_fallback():
    from opendecision.backends.decoder import _build_backend_label_readout

    assert len(SAIF_WIDE_LABELS) == 255
    assert len(set(SAIF_WIDE_LABELS)) == 255
    assert SAIF_WIDE_LABELS[:26] == tuple(LETTERS)
    assert all(len(lbl) == 2 and lbl.isalpha() and lbl.isupper() for lbl in SAIF_WIDE_LABELS[26:])

    saif_b = fake_backend(prompt_format="saif-di-v1")
    assert saif_b.labels == SAIF_WIDE_LABELS
    assert saif_b.max_options == 255
    choices_255 = [f"c{i}" for i in range(254)] + ["best_last"]
    q_255 = saif_b._question_text("Pick?", choices_255)
    assert (
        "A: c0" in q_255 and "Z: c25" in q_255 and "AA: c26" in q_255 and "JT: best_last" in q_255
    )

    # Synthetic character-only tokenizer lacking 2-letter tokens falls back gracefully ONLY when allow_saif_fallback=True:
    class _CharOnlyTok:
        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [ord(ch) for ch in text]

    fallback_readout = _build_backend_label_readout(
        _CharOnlyTok(), SAIF_WIDE_LABELS, "", allow_saif_fallback=True
    )
    assert fallback_readout.labels == tuple(LETTERS)
    with pytest.raises(BackendError, match="not a single token"):
        _build_backend_label_readout(
            _CharOnlyTok(), SAIF_WIDE_LABELS, "", allow_saif_fallback=False
        )
