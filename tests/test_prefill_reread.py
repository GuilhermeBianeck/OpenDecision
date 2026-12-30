"""Unit tests for conditional prefill re-read (prefill-time scaling) on uncertain decisions."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
from test_decoder import FakeTokenizer, fake_backend
from test_two_way_attention import (
    _build_fake_mlx_backend,
    _FakeTorch,
    _FakeTorchTensor,
    _ToyMX,
    _ToyVector,
    _WordTokenizer,
)

from opendecision import DecisionModel
from opendecision.backends.catalog import MODEL_SPECS, OPTIONAL_BACKEND_KEYS, backend_options
from opendecision.backends.decision_mlx import SYSTEM_V2, DecisionMLXBackend
from opendecision.backends.decoder import (
    DEFAULT_REREAD_MAX_TOKENS,
    HEADER_READ_AGAIN,
    DecoderBackend,
    validate_reread_options,
)
from opendecision.backends.mlx_decoder import MLXDecoderBackend
from opendecision.cli import _load_model, build_parser
from opendecision.errors import BackendError
from opendecision.registry import create_backend


def _make_tunable_decision_mlx(
    *,
    prompt_format: str = "cygnet-trimmed-v2",
    two_way: bool = True,
    max_length: int = 8192,
    reread_below: float | None = 0.90,
    reread_max_tokens: int = 2000,
    pass1_probs: tuple[float, ...] = (0.60, 0.40),
    pass2_probs: tuple[float, ...] = (0.10, 0.90),
) -> tuple[DecisionMLXBackend, list[tuple[str, str]]]:
    """Build a DecisionMLXBackend stand-in with distinct controllable pass-1 and pass-2 distributions."""
    backend = create_backend(
        "lightning",
        device="mps",
        prompt_format=prompt_format,
        two_way=two_way,
        max_length=max_length,
        reread_below=reread_below,
        reread_max_tokens=reread_max_tokens,
    )
    assert isinstance(backend, DecisionMLXBackend)
    tok = _WordTokenizer()
    vocab_size = max(tok.vocab.values()) + 512
    backend._tokenizer = tok
    backend._letter_ids = [tok.vocab[label] for label in backend.labels]
    backend._mx = _ToyMX()
    backend._lm = SimpleNamespace(model=SimpleNamespace(layers=[]))
    backend._make_cache = lambda _lm: [SimpleNamespace(state=())]
    backend._model = backend._lm

    header_token = "answering:"
    calls: list[tuple[str, str]] = []

    def _logits_for(ids: list[int], mode: str) -> _ToyVector:
        decoded = tok.decode(ids)
        calls.append((mode, decoded))
        is_second = "Read the same input again before answering:" in decoded or (
            header_token in decoded and decoded.count("Read") >= 1
        )
        target_probs = pass2_probs if is_second else pass1_probs
        values = [-30.0] * vocab_size
        for opt_idx, prob in enumerate(target_probs):
            values[backend._letter_ids[opt_idx]] = math.log(prob)
        return _ToyVector(values)

    backend._two_way_last_logits = lambda ids: _logits_for(list(ids), "two_way")  # type: ignore[method-assign]
    backend._last_logits = lambda ids, _cache=None: _logits_for(list(ids), "one_way")  # type: ignore[method-assign]
    backend._prefill = lambda _ids, _cache: None  # type: ignore[method-assign]
    return backend, calls


def test_reread_option_validation_cli_and_catalog_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert HEADER_READ_AGAIN == "\n\nRead the same input again before answering:\n"
    assert DEFAULT_REREAD_MAX_TOKENS == 2000
    assert "reread_below" in OPTIONAL_BACKEND_KEYS
    assert "reread_max_tokens" in OPTIONAL_BACKEND_KEYS

    assert validate_reread_options(None) == (None, 2000)
    assert validate_reread_options(0.0) == (None, 2000)
    assert validate_reread_options(0, 1500) == (None, 1500)
    assert validate_reread_options(0.9, 2000) == (0.9, 2000)
    assert validate_reread_options(1.0, 0) == (1.0, 0)

    for bad_below in (-0.01, -1.0, 1.001, float("nan"), float("inf"), True, False, "0.9"):
        with pytest.raises(ValueError, match="reread_below"):
            validate_reread_options(bad_below)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="reread_below"):
            DecisionModel("demo", reread_below=bad_below)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="reread_below"):
            create_backend("decoder", reread_below=bad_below)  # type: ignore[arg-type]

    for bad_max in (-1, True, False, 1.5, "2000"):
        with pytest.raises(ValueError, match="reread_max_tokens"):
            validate_reread_options(0.9, bad_max)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="reread_max_tokens"):
            DecisionModel("demo", reread_max_tokens=bad_max)  # type: ignore[arg-type]

    # Non-decoder and vision backends reject active reread_below > 0 cleanly,
    # while accepting disabled None / 0.0.
    for non_decoder in ("base", "largha", "demo", "lightning_vision"):
        with pytest.raises(BackendError, match="Conditional prefill re-read"):
            create_backend(non_decoder, reread_below=0.9)
    assert DecisionModel("demo", reread_below=None).backend.name == "demo"
    assert DecisionModel("demo", reread_below=0.0).backend.name == "demo"

    # Catalog spec propagation + explicit None/0.0 override:
    patched = {**MODEL_SPECS["lightning"], "reread_below": 0.90, "reread_max_tokens": 1800}
    monkeypatch.setitem(MODEL_SPECS, "lightning", patched)
    auto_b = create_backend("lightning", device="mps")
    assert auto_b.reread_below == pytest.approx(0.90)
    assert auto_b.reread_max_tokens == 1800
    disabled_none = DecisionModel("lightning", device="mps", reread_below=None, calibration=False)
    assert disabled_none.backend.reread_below is None
    disabled_zero = DecisionModel("lightning", device="mps", reread_below=0.0, calibration=False)
    assert disabled_zero.backend.reread_below is None

    # CLI flags reach DecisionModel and serve parser:
    parser = build_parser()
    decide_args = parser.parse_args(
        [
            "decide",
            "--model",
            "lightning",
            "--calibration",
            "none",
            "--reread-below",
            "0.85",
            "--reread-max-tokens",
            "1024",
            "--state",
            "s",
            "--question",
            "q?",
            "--choices",
            "a",
            "b",
        ]
    )
    loaded = _load_model(decide_args)
    assert loaded.backend.reread_below == pytest.approx(0.85)
    assert loaded.backend.reread_max_tokens == 1024

    serve_args = parser.parse_args(
        ["serve", "--model", "lightning", "--reread-below", "0.9", "--reread-max-tokens", "2000"]
    )
    assert serve_args.reread_below == pytest.approx(0.9)
    assert serve_args.reread_max_tokens == 2000


def test_decision_mlx_all_three_gating_branches_prompt_doubling_and_prob_averaging() -> None:
    # Branch 1: max(p_1) >= reread_below (0.92 >= 0.90) -> 1 pass, zero overhead.
    confident_backend, confident_calls = _make_tunable_decision_mlx(
        reread_below=0.90,
        reread_max_tokens=2000,
        pass1_probs=(0.92, 0.08),
        pass2_probs=(0.05, 0.95),
    )
    confident_model = DecisionModel(backend=confident_backend, calibration=False)
    res_b1 = confident_model.choose(
        state={"ticket": "duplicate charge"},
        question="Which queue?",
        choices=["billing", "technical"],
    )
    assert len(confident_calls) == 1
    assert confident_calls[0][0] == "two_way"
    assert res_b1.choice == "billing"
    assert res_b1.probabilities["billing"] == pytest.approx(0.92)
    assert res_b1.metadata["passes_per_decision"] == 1
    assert "reread_input_tokens" not in res_b1.metadata

    # Branch 2: max(p_1) < reread_below (0.60 < 0.90) & tokens <= 2000 -> 2 passes,
    # verbatim doubled user turn, and arithmetic probability averaging p_avg = 0.5 * (p_1 + p_2).
    unsure_backend, unsure_calls = _make_tunable_decision_mlx(
        reread_below=0.90,
        reread_max_tokens=2000,
        pass1_probs=(0.60, 0.40),
        pass2_probs=(0.10, 0.90),
    )
    # Verify exact prompt construction before tokenization (matches h2o_lightning_shim.py verbatim):
    q_text = unsure_backend._question_text("Which queue?", ["billing", "technical"])
    single_prompt = unsure_backend._render_prompt('{"ticket":"duplicate charge"}', q_text)
    doubled_prompt = unsure_backend._render_prompt(
        '{"ticket":"duplicate charge"}', q_text, reread=True
    )
    expected_user = f'{{"ticket":"duplicate charge"}}\n\n{q_text}'.strip()
    assert single_prompt == (
        f"<|im_start|>system\n{SYSTEM_V2}<|im_end|>\n"
        f"<|im_start|>user\n{expected_user}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    assert doubled_prompt == (
        f"<|im_start|>system\n{SYSTEM_V2}<|im_end|>\n"
        f"<|im_start|>user\n{expected_user}{HEADER_READ_AGAIN}{expected_user}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    user_body = doubled_prompt.split("<|im_start|>user\n", 1)[1].split("<|im_end|>", 1)[0]
    first_copy, second_copy = user_body.split(HEADER_READ_AGAIN)
    assert first_copy == second_copy == expected_user

    unsure_model = DecisionModel(backend=unsure_backend, calibration=False)
    res_b2 = unsure_model.choose(
        state={"ticket": "duplicate charge"},
        question="Which queue?",
        choices=["billing", "technical"],
    )
    assert len(unsure_calls) == 2
    assert [mode for mode, _ in unsure_calls] == ["two_way", "two_way"]
    # Arithmetic probability mean: 0.5*(0.60+0.10)=0.35, 0.5*(0.40+0.90)=0.65 -> flips to technical!
    # (Logprob/geometric mean would instead yield [0.3333, 0.6667].)
    assert res_b2.choice == "technical"
    assert res_b2.probabilities["billing"] == pytest.approx(0.35)
    assert res_b2.probabilities["technical"] == pytest.approx(0.65)
    assert res_b2.metadata["passes_per_decision"] == 2
    assert res_b2.metadata["reread_input_tokens"] > len(unsure_backend._encode(single_prompt))

    # Ordinal score rubrics do NOT trigger text re-read (matching h2o_lightning_shim.py REREAD_TYPES):
    unsure_calls.clear()
    score_res = unsure_model.score(
        state={"ticket": "duplicate charge"},
        question="Urgency?",
        levels=["low", "high"],
    )
    assert len(unsure_calls) == 1
    assert score_res.decision.metadata["passes_per_decision"] == 1
    assert "reread_input_tokens" not in score_res.decision.metadata

    # Boolean / statement decisions DO trigger text re-read and average P(yes):
    unsure_calls.clear()
    bool_res = unsure_model.boolean(
        state={"ticket": "duplicate charge"},
        question="The customer was billed twice.",
    )
    assert len(unsure_calls) == 2
    assert bool_res.probability == pytest.approx(0.35)
    assert bool_res.value is False
    assert bool_res.decision.metadata["passes_per_decision"] == 2

    # Branch 3a: max(p_1) < reread_below & prompt_tokens > reread_max_tokens (> 2000) -> 1 pass!
    over_cap_backend, over_cap_calls = _make_tunable_decision_mlx(
        reread_below=0.90,
        reread_max_tokens=2000,
        pass1_probs=(0.55, 0.45),
        pass2_probs=(0.05, 0.95),
    )
    long_state_2100 = " ".join(f"tok{i % 64}" for i in range(2050))
    res_b3_cap = DecisionModel(backend=over_cap_backend, calibration=False).choose(
        state=long_state_2100,
        question="Which queue?",
        choices=["billing", "technical"],
    )
    assert len(over_cap_calls) == 1
    assert res_b3_cap.choice == "billing"
    assert res_b3_cap.probabilities["billing"] == pytest.approx(0.55)
    assert res_b3_cap.metadata["passes_per_decision"] == 1
    assert "reread_input_tokens" not in res_b3_cap.metadata

    # Branch 3b: prompt_tokens <= reread_max_tokens (2400 <= 3000), but doubled prompt > TWO_WAY_MAX_TOKENS
    # when two_way=True -> skips pass 2 rather than silently dropping from two-way to one-way!
    tw_guard_backend, tw_guard_calls = _make_tunable_decision_mlx(
        two_way=True,
        max_length=8192,
        reread_below=0.90,
        reread_max_tokens=3000,
        pass1_probs=(0.55, 0.45),
        pass2_probs=(0.05, 0.95),
    )
    state_2300 = " ".join(f"tok{i % 64}" for i in range(2300))
    res_b3_tw = DecisionModel(backend=tw_guard_backend, calibration=False).choose(
        state=state_2300,
        question="Which queue?",
        choices=["billing", "technical"],
    )
    assert len(tw_guard_calls) == 1
    assert tw_guard_calls[0][0] == "two_way"
    assert res_b3_tw.metadata["passes_per_decision"] == 1


def test_general_mlx_decoder_backend_reread_and_one_way_budget() -> None:
    backend, _, _ = _build_fake_mlx_backend(two_way=False, max_length=256)
    assert isinstance(backend, MLXDecoderBackend)
    backend.reread_below = 0.90
    backend.reread_max_tokens = 2000

    tok = backend._tokenizer
    vocab_size = max(tok.vocab.values()) + 256
    seen_prompts: list[str] = []

    def fake_last_logits(ids: list[int], _cache: Any = None) -> _ToyVector:
        text = tok.decode(ids)
        seen_prompts.append(text)
        values = [-25.0] * vocab_size
        if "Read the same input again before answering:" in text:
            values[backend._letter_ids[0]] = math.log(0.20)
            values[backend._letter_ids[1]] = math.log(0.80)
        else:
            values[backend._letter_ids[0]] = math.log(0.70)
            values[backend._letter_ids[1]] = math.log(0.30)
        return _ToyVector(values)

    backend._last_logits = fake_last_logits  # type: ignore[method-assign]
    model = DecisionModel(backend=backend, calibration=False)

    # Short prompt fits max_length=256 when doubled -> 2 passes, averaged (0.45, 0.55):
    res = model.choose(state="short context", question="Pick?", choices=["first", "second"])
    assert len(seen_prompts) == 2
    assert res.choice == "second"
    assert res.probabilities["first"] == pytest.approx(0.45)
    assert res.probabilities["second"] == pytest.approx(0.55)
    assert res.metadata["passes_per_decision"] == 2

    # Prompt of ~150 tokens fits Pass 1 (<=256 and <=2000) but doubled exceeds max_length=256 -> 1 pass!
    seen_prompts.clear()
    medium_state = " ".join(f"w{i}" for i in range(145))
    res_skip = model.choose(state=medium_state, question="Pick?", choices=["first", "second"])
    assert len(seen_prompts) == 1
    assert res_skip.choice == "first"
    assert res_skip.probabilities["first"] == pytest.approx(0.70)
    assert res_skip.metadata["passes_per_decision"] == 1


def test_pytorch_decoder_backend_all_three_branches_one_way_and_two_way() -> None:
    # 1) One-way causal stand-in:
    ow = fake_backend(
        two_way=False,
        prompt_format="cygnet-trimmed-v2",
        reread_below=0.90,
        reread_max_tokens=120,
    )
    ow_calls: list[str] = []

    def ow_letter_logprobs(cache: Any, prefix_length: int, suffix_ids: list[int], count: int = 2):
        assert cache.length == prefix_length
        decoded = ow._tokenizer.decode(suffix_ids)
        ow_calls.append(decoded)
        if "confident" in decoded:
            return [math.log(0.95), math.log(0.05)][:count]
        if "Read the same input again before answering:" in decoded:
            return [math.log(0.10), math.log(0.90)][:count]
        return [math.log(0.60), math.log(0.40)][:count]

    ow._letter_logprobs = ow_letter_logprobs  # type: ignore[method-assign]
    ow_model = DecisionModel(backend=ow, calibration=False)

    # Branch 1 (p_1 = 0.95 >= 0.90) -> 1 pass
    r1 = ow_model.choose(state="ctx", question="confident question?", choices=["a", "b"])
    assert len(ow_calls) == 1
    assert r1.metadata["passes_per_decision"] == 1
    assert r1.probabilities["a"] == pytest.approx(0.95)

    # Branch 2 (p_1 = 0.60 < 0.90, <= 120 tokens) -> 2 passes, doubled prompt, p_avg = [0.35, 0.65]
    ow_calls.clear()
    r2 = ow_model.choose(state="ctx", question="uncertain question?", choices=["a", "b"])
    assert len(ow_calls) == 2
    assert "Read the same input again before answering:" in ow_calls[1]
    assert r2.metadata["passes_per_decision"] == 2
    assert r2.choice == "b"
    assert r2.probabilities["a"] == pytest.approx(0.35)
    assert r2.probabilities["b"] == pytest.approx(0.65)

    # Branch 3 (p_1 = 0.60 < 0.90, > 120 tokens) -> 1 pass
    ow_calls.clear()
    long_state = " ".join(f"tok{i}" for i in range(130))
    r3 = ow_model.choose(state=long_state, question="uncertain question?", choices=["a", "b"])
    assert len(ow_calls) == 1
    assert r3.metadata["passes_per_decision"] == 1
    assert r3.choice == "a"

    # 2) Two-way PyTorch DecoderBackend stand-in verifying exact doubled ChatML prompt & TWO_WAY_MAX_TOKENS guard:
    tok = _WordTokenizer()
    vocab_size = len(tok.vocab) + 128

    class _FakeTwoWayModel:
        def __init__(self) -> None:
            self.config = SimpleNamespace(is_causal=True)
            self.self_attn = SimpleNamespace(is_causal=True)
            self.layers = [SimpleNamespace(block_type="full_attention", self_attn=self.self_attn)]
            self.seen_ids: list[tuple[bool, list[int]]] = []

        def forward(
            self,
            *,
            input_ids: _FakeTorchTensor,
            past_key_values: Any = None,
            use_cache: bool = False,
            logits_to_keep: int = 0,
        ) -> Any:
            ids = list(input_ids.data[0])
            two_way_active = not self.self_attn.is_causal
            self.seen_ids.append((two_way_active, ids))
            text = tok.decode(ids)
            logits = [-25.0] * vocab_size
            a_id, b_id = tok.vocab["A"], tok.vocab["B"]
            if "Read the same input again before answering:" in text:
                logits[a_id] = math.log(0.20)
                logits[b_id] = math.log(0.80)
            else:
                logits[a_id] = math.log(0.70)
                logits[b_id] = math.log(0.30)
            return SimpleNamespace(logits=_FakeTorchTensor([[logits]]), past_key_values=None)

        __call__ = forward

    tw_backend = DecoderBackend(
        **backend_options("decoder"),
        device="cpu",
        max_length=8192,
        two_way=True,
        prompt_format="cygnet-trimmed-v2",
        reread_below=0.90,
        reread_max_tokens=3000,
    )
    tw_fake = _FakeTwoWayModel()
    tw_backend._tokenizer = tok
    tw_backend._torch = _FakeTorch()
    tw_backend._letter_ids = [tok.vocab[label] for label in tw_backend.labels]
    tw_backend._supports_logits_to_keep = True
    tw_backend._model = tw_fake
    tw_model = DecisionModel(backend=tw_backend, calibration=False)

    tw_res = tw_model.choose(
        state={"case": "ambiguous refund"},
        question="Approve?",
        choices=["yes", "no"],
    )
    assert len(tw_fake.seen_ids) == 2
    assert all(is_tw for is_tw, _ in tw_fake.seen_ids)
    assert tw_res.metadata["passes_per_decision"] == 2
    assert tw_res.probabilities["yes"] == pytest.approx(0.45)
    assert tw_res.probabilities["no"] == pytest.approx(0.55)

    # Doubling past TWO_WAY_MAX_TOKENS (e.g. 2300 tokens -> ~4600 > 4096) skips Pass 2 cleanly:
    tw_fake.seen_ids.clear()
    state_2300 = " ".join(f"w{i % 32}" for i in range(2300))
    tw_skip = tw_model.choose(state=state_2300, question="Approve?", choices=["yes", "no"])
    assert len(tw_fake.seen_ids) == 1
    assert tw_fake.seen_ids[0][0] is True
    assert tw_skip.metadata["passes_per_decision"] == 1


def test_systemone_usage_processed_input_tokens_accounting() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from opendecision.server import create_app

    # 1) Pass 1 suffices (p_1 = 0.96 >= 0.90): processed_input_tokens == input_tokens, output_tokens == 0
    b_fast, fast_calls = _make_tunable_decision_mlx(
        reread_below=0.90,
        reread_max_tokens=2000,
        pass1_probs=(0.96, 0.04),
        pass2_probs=(0.10, 0.90),
    )
    m_fast = DecisionModel(backend=b_fast, calibration=False)
    payload = {
        "state": {"invoice": "duplicate charge on March 4"},
        "model": "lightning",
        "questions": {
            "route": {
                "type": "choice",
                "instructions": "Which team handles this?",
                "criteria": {"billing": "Charges and refunds", "tech": "Product bugs"},
            },
            "valid": {
                "type": "noul",
                "instructions": "The customer mentions a duplicate charge.",
            },
            "severity": {
                "type": "score",
                "instructions": "Severity?",
                "criteria": ["low", "high"],
            },
        },
    }
    with TestClient(create_app("demo", decision_model=m_fast)) as client:
        resp_fast = client.post("/v1/systemone", json=payload)
    assert resp_fast.status_code == 200, resp_fast.text
    body_fast = resp_fast.json()
    assert body_fast["usage"]["output_tokens"] == 0
    assert body_fast["usage"]["processed_input_tokens"] == body_fast["usage"]["input_tokens"]
    # 3 questions answered in 1 pass each (no second-pass re-reads)
    assert not any("Read the same input again before answering:" in text for _, text in fast_calls)

    # 2) Pass 2 runs on uncertain choice + noul (while score stays 1-pass):
    # processed_input_tokens > input_tokens by exact second-pass prompt tokens, output_tokens == 0!
    b_reread, reread_calls = _make_tunable_decision_mlx(
        reread_below=0.90,
        reread_max_tokens=2000,
        pass1_probs=(0.60, 0.40),
        pass2_probs=(0.10, 0.90),
    )
    m_reread = DecisionModel(backend=b_reread, calibration=False)
    with TestClient(create_app("demo", decision_model=m_reread)) as client:
        resp_reread = client.post("/v1/systemone", json=payload)
    assert resp_reread.status_code == 200, resp_reread.text
    body_reread = resp_reread.json()
    assert body_reread["usage"]["output_tokens"] == 0
    assert body_reread["usage"]["input_tokens"] == body_fast["usage"]["input_tokens"]
    assert body_reread["usage"]["processed_input_tokens"] > body_reread["usage"]["input_tokens"]

    # Exactly 2 questions ("route" choice and "valid" noul) triggered Pass 2; "severity" score did not!
    second_pass_calls = [
        text for _, text in reread_calls if "Read the same input again before answering:" in text
    ]
    assert len(second_pass_calls) == 2
    assert body_reread["answers"]["route"]["choice"] == "tech"
    assert body_reread["answers"]["route"]["probabilities"]["tech"] == pytest.approx(0.65)
    assert body_reread["answers"]["valid"]["noul"] == pytest.approx(0.35)

    # Verify native ask() reports exact passes_per_decision per question:
    native_answers = m_reread.ask(
        state={"invoice": "duplicate charge on March 4"},
        questions={
            "route": {"type": "choice", "question": "Which team?", "choices": ["billing", "tech"]},
            "valid": {"type": "boolean", "statement": "Duplicate charge."},
            "severity": {"type": "score", "question": "Severity?", "levels": ["low", "high"]},
        },
    )
    assert native_answers["route"].metadata["passes_per_decision"] == 2
    assert native_answers["valid"].decision.metadata["passes_per_decision"] == 2
    assert native_answers["severity"].decision.metadata["passes_per_decision"] == 1


def test_real_pytorch_qwen3_reread_two_way_and_one_way() -> None:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    Qwen3Config = transformers.Qwen3Config
    Qwen3ForCausalLM = transformers.Qwen3ForCausalLM

    tok = FakeTokenizer()
    for special in ("<|im_start|>", "<|im_end|>", "<think>", "</think>"):
        tok.vocabulary.setdefault(special, len(tok.vocabulary))
    vocab_size = max(512, len(tok.vocabulary) + 128)
    torch.manual_seed(7)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
    )
    pt_model = Qwen3ForCausalLM(cfg).eval()

    for two_way in (False, True):
        backend = DecoderBackend(
            **backend_options("decoder"),
            device="cpu",
            max_length=512,
            two_way=two_way,
            prompt_format="cygnet-trimmed-v2",
            reread_below=1.0,
            reread_max_tokens=2000,
        )
        backend._torch = torch
        backend._tokenizer = tok
        backend._model = pt_model
        backend._letter_ids = [tok.vocabulary[label] for label in backend.labels]
        backend._supports_logits_to_keep = True

        engine = DecisionModel(backend=backend, calibration=False)
        res = engine.choose(
            state={"ticket": "refund duplicate charge"},
            question="Route?",
            choices=["billing", "tech"],
        )
        assert res.metadata["passes_per_decision"] == 2
        assert res.metadata["reread_input_tokens"] > 0
        s1 = engine.systemone(
            {
                "state": {"ticket": "refund duplicate charge"},
                "model": "decoder",
                "questions": {
                    "q": {
                        "type": "choice",
                        "instructions": "Route?",
                        "criteria": {"billing": "charges", "tech": "bugs"},
                    }
                },
            }
        )
        assert s1.usage.output_tokens == 0
        assert s1.usage.processed_input_tokens > s1.usage.input_tokens


def test_pass1_pass2_attention_mode_parity_and_one_way_cached_reread_token_accounting() -> None:
    from opendecision.schemas import StatementRequest

    # 1) DecisionMLXBackend with two_way=True on multi-statement / mixed shared-prefix batch:
    # Pass 1 runs in one_way shared-prefix mode (_share_prefix=True), so Pass 2 MUST ALSO run
    # in one_way mode reusing the cached prefix, and record len(doubled_ids) - shared extra tokens!
    mlx_b, mlx_calls = _make_tunable_decision_mlx(
        two_way=True,
        reread_below=0.90,
        reread_max_tokens=2000,
        pass1_probs=(0.60, 0.40),
        pass2_probs=(0.15, 0.85),
    )
    mlx_engine = DecisionModel(backend=mlx_b, calibration=False)
    stmt_results = mlx_engine.statement_batch(
        [
            StatementRequest(
                state={"invoice": "shared multi-statement record"}, statement="First claim."
            ),
            StatementRequest(
                state={"invoice": "shared multi-statement record"}, statement="Second claim."
            ),
        ]
    )
    assert len(mlx_calls) == 4  # 2 Pass-1 one_way + 2 Pass-2 one_way
    assert all(mode == "one_way" for mode, _ in mlx_calls), (
        "1-way Pass 1 must never mix with 2-way Pass 2"
    )
    q0 = mlx_b._question_text("First claim.", ["the statement holds", "it does not"])
    q1 = mlx_b._question_text("Second claim.", ["the statement holds", "it does not"])
    state_str = '{"invoice":"shared multi-statement record"}'
    p0 = mlx_b._prompt_ids(state_str, q0)
    p1 = mlx_b._prompt_ids(state_str, q1)
    from opendecision.backends.mlx_decoder import common_prefix_length

    shared = common_prefix_length([p0, p1])
    assert shared > 0
    d0 = mlx_b._prompt_ids(state_str, q0, reread=True)
    assert stmt_results[0].decision.metadata["reread_input_tokens"] == len(d0) - shared

    # 2) PyTorch DecoderBackend one-way cached reread_input_tokens == len(doubled_suffix_ids)
    # AND two_way=True multi-statement shared-prefix Pass 2 stays one-way:
    pt_b = fake_backend(
        two_way=True,
        prompt_format="cygnet-trimmed-v2",
        reread_below=0.90,
        reread_max_tokens=2000,
    )
    pt_two_way_calls = 0

    def forbid_two_way(_full_ids: list[int], _count: int | None = None) -> list[float]:
        nonlocal pt_two_way_calls
        pt_two_way_calls += 1
        raise AssertionError("shared-prefix one-way Pass 1 must never invoke two-way Pass 2")

    def ow_uncertain(
        cache: Any, prefix_length: int, suffix_ids: list[int], count: int = 2
    ) -> list[float]:
        assert cache.length == prefix_length
        decoded = pt_b._tokenizer.decode(suffix_ids)
        if "Read the same input again before answering:" in decoded:
            return [math.log(0.10), math.log(0.90)][:count]
        return [math.log(0.60), math.log(0.40)][:count]

    pt_b._two_way_letter_logprobs = forbid_two_way  # type: ignore[method-assign]
    pt_b._letter_logprobs = ow_uncertain  # type: ignore[method-assign]
    pt_engine = DecisionModel(backend=pt_b, calibration=False)

    pt_stmts = pt_engine.statement_batch(
        [
            StatementRequest(state="shared long prefix tokens a b c d e", statement="Claim one."),
            StatementRequest(state="shared long prefix tokens a b c d e", statement="Claim two."),
        ]
    )
    assert pt_two_way_calls == 0
    assert len(pt_b.prefixes) == 1  # prefix encoded ONCE across both Pass 1 and Pass 2!
    pref_txt = pt_b._prefix_text("shared long prefix tokens a b c d e")
    suf_txt = pt_b._question_text("Claim one.", ["the statement holds", "it does not"])
    doubled_txt = pt_b._doubled_prompt_text(pref_txt, suf_txt)
    assert doubled_txt.startswith(pref_txt)
    expected_suffix_tokens = len(pt_b._encode(doubled_txt[len(pref_txt) :]))
    assert pt_stmts[0].decision.metadata["reread_input_tokens"] == expected_suffix_tokens
    assert pt_stmts[0].decision.metadata["passes_per_decision"] == 2
