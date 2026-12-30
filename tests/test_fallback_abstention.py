"""Tests for explicit ChoiceOption(is_fallback=True), idk_cutoff renormalization, and symmetric abstention."""

from __future__ import annotations

import math

import httpx
import pytest
from pydantic import ValidationError
from test_core import FixedBackend

from opendecision import (
    CalibrationProfile,
    ChoiceOption,
    ChoiceQuestion,
    DecisionModel,
    DecisionRequest,
    DecisionResult,
)
from opendecision.benchmark import BenchmarkCase, run_benchmark
from opendecision.cli import main as cli_main
from opendecision.confidence import softmax
from opendecision.external import RemoteDecisionModel
from opendecision.schemas import WideDecisionRequest, evaluate_fallback


def _make_profile() -> CalibrationProfile:
    return CalibrationProfile(
        temperature=1.0,
        temperatures={"2": 0.5, "3": 2.0, "4": 0.8},
        statement_temperature=0.7,
        score_temperature=0.9,
        backend="fixture",
        model="fixture-v1",
        revision="abc123",
        template="default",
        max_length=512,
        precision="float32",
        sample_count=100,
        choice_count_min=2,
        choice_count_max=4,
        nll_before=0.5,
        nll_after=0.4,
        empirical_cutoffs={
            "2": {
                "certified": False,
                "sample_count": 50,
                "abstain_threshold": 0.75,
                "margin_threshold": 0.50,
                "selective_error": 0.04,
                "coverage": 0.96,
            },
            "4": {
                "certified": False,
                "sample_count": 50,
                "abstain_threshold": 0.0,
                "margin_threshold": 0.0,
                "selective_error": 0.02,
                "coverage": 1.0,
            },
        },
        created_at="2026-12-30T00:00:00+00:00",
    )


def test_at_most_one_is_fallback_option_per_request():
    fb_a = ChoiceOption(label="idk_1", is_fallback=True)
    fb_b = ChoiceOption(label="idk_2", is_fallback=True)

    for schema_cls in (DecisionRequest, WideDecisionRequest):
        with pytest.raises(ValidationError, match="at most one choice may set is_fallback=True"):
            schema_cls(state="s", question="q", choices=["real", fb_a, fb_b])

    with pytest.raises(ValidationError, match="at most one choice may set is_fallback=True"):
        ChoiceQuestion(question="q", choices=["real", fb_a, fb_b])

    valid = DecisionRequest(state="s", question="q", choices=["real_a", "real_b", fb_a])
    assert valid.labels == ["real_a", "real_b", "idk_1"]


def test_explicit_is_fallback_renormalizes_non_fallback_and_triggers_below_idk_cutoff():
    # Raw scores [1.1, 1.0, -0.5] -> softmax ~ [0.4781, 0.4326, 0.0893]
    # Non-fallback real mass = 0.9107; renormalized real ~ [0.5250, 0.4750]
    scores = [1.1, 1.0, -0.5]
    probs = softmax(scores)
    real_sum = probs[0] + probs[1]
    expected_top_real = probs[0] / real_sum

    model = DecisionModel(backend=FixedBackend(scores))
    choices = [
        "tea",
        "coffee",
        ChoiceOption(label="fallback_opt", description="custom fallback", is_fallback=True),
    ]

    # Triggered when idk_cutoff > top_non_fallback_probability, even though p(fallback_opt) is lowest!
    triggered = model.choose(state="ambiguous", question="Drink?", choices=choices, idk_cutoff=0.80)
    assert triggered.choice == "fallback_opt"
    assert triggered.abstained is False
    assert triggered.probabilities["fallback_opt"] < triggered.probabilities["tea"]
    assert math.fsum(triggered.probabilities.values()) == pytest.approx(1.0)
    assert triggered.metadata["fallback_choice"] == "fallback_opt"
    assert triggered.metadata["fallback_source"] == "explicit"
    assert triggered.metadata["fallback_triggered"] is True
    assert triggered.metadata["idk_cutoff"] == pytest.approx(0.80)
    non_fb = triggered.metadata["non_fallback_probabilities"]
    assert set(non_fb) == {"tea", "coffee"}
    assert math.fsum(non_fb.values()) == pytest.approx(1.0)
    assert non_fb["tea"] == pytest.approx(expected_top_real)
    assert triggered.metadata["top_non_fallback_probability"] == pytest.approx(expected_top_real)

    # Boundary equality passes without triggering fallback (< abstains, == commits to real argmax).
    boundary = model.choose(
        state="ambiguous",
        question="Drink?",
        choices=choices,
        idk_cutoff=expected_top_real,
    )
    assert boundary.choice == "tea"
    assert boundary.metadata["fallback_triggered"] is False


@pytest.mark.parametrize(
    "fallback_entry,expected_label",
    [
        ("I don't know", "I don't know"),
        ("IDK!", "IDK!"),
        ("not sure", "not sure"),
        ("no idea", "no idea"),
        ("insufficient_information", "insufficient_information"),
        ("not enough information", "not enough information"),
        ("unsure", "unsure"),
        ("abstain", "abstain"),
        (ChoiceOption(label="x", description="I don't know"), "x"),
    ],
)
def test_canonical_fallback_label_detection_is_opt_in_with_idk_cutoff(
    fallback_entry, expected_label
):
    model = DecisionModel(backend=FixedBackend([1.05, 1.0, -1.0]))
    choices = ["option_a", "option_b", fallback_entry]

    # Without idk_cutoff and without is_fallback=True, canonical detection does not fire.
    plain = model.choose(state="s", question="q", choices=choices)
    assert plain.choice == "option_a"
    assert "fallback_choice" not in plain.metadata

    # With idk_cutoff set, canonical fallback label/description is detected and selected.
    with_cutoff = model.choose(state="s", question="q", choices=choices, idk_cutoff=0.80)
    assert with_cutoff.choice == expected_label
    assert with_cutoff.metadata["fallback_choice"] == expected_label
    assert with_cutoff.metadata["fallback_source"] == "canonical_label"
    assert with_cutoff.metadata["fallback_triggered"] is True
    assert math.fsum(with_cutoff.metadata["non_fallback_probabilities"].values()) == pytest.approx(
        1.0
    )


@pytest.mark.parametrize(
    "domain_label",
    ["unknown", "Cannot determine.", "cannot be determined", "undetermined", "cannot tell"],
)
def test_domain_labels_are_not_canonical_fallbacks_without_explicit_is_fallback(domain_label):
    model = DecisionModel(backend=FixedBackend([1.05, 1.0, -1.0]))
    res = model.choose(
        state="s",
        question="Classification?",
        choices=["entailed", "contradicted", domain_label],
        idk_cutoff=0.90,
    )
    assert res.choice == "entailed"
    assert res.metadata["fallback_choice"] is None
    assert res.metadata["fallback_triggered"] is False

    # Explicit is_fallback=True still works for any label including "unknown".
    explicit = model.choose(
        state="s",
        question="Classification?",
        choices=["entailed", "contradicted", ChoiceOption(label=domain_label, is_fallback=True)],
        idk_cutoff=0.90,
    )
    assert explicit.choice == domain_label
    assert explicit.metadata["fallback_triggered"] is True
    assert explicit.metadata["fallback_source"] == "explicit"


def test_explicit_is_fallback_overrides_canonical_and_multiple_canonical_labels_do_not_guess():
    model = DecisionModel(backend=FixedBackend([1.05, 1.0, -0.5]))

    # Multiple canonical labels without explicit is_fallback=True: do not guess between them.
    ambiguous_canonicals = model.choose(
        state="s",
        question="q",
        choices=["option_a", "idk", "unsure"],
        idk_cutoff=0.90,
    )
    assert ambiguous_canonicals.choice == "option_a"
    assert ambiguous_canonicals.metadata["fallback_choice"] is None
    assert ambiguous_canonicals.metadata["fallback_triggered"] is False

    # Explicit is_fallback=True disambiguates cleanly.
    explicit_wins = model.choose(
        state="s",
        question="q",
        choices=[
            "option_a",
            "unsure",
            ChoiceOption(label="explicit_idk", is_fallback=True),
        ],
        idk_cutoff=0.90,
    )
    assert explicit_wins.choice == "explicit_idk"
    assert explicit_wins.metadata["fallback_choice"] == "explicit_idk"
    assert explicit_wins.metadata["fallback_source"] == "explicit"


def test_evaluate_fallback_k2_single_real_underflow_and_high_p_idk_monotonicity():
    # 1. K=2 (1 real option + 1 fallback option): top_non_fallback_probability is real_mass, never 1.0.
    k2_choices = ["approve", ChoiceOption(label="idk", is_fallback=True)]
    k2_scores = [0.6, 0.0]  # softmax ~ [0.6457, 0.3543]
    p_real = softmax(k2_scores)[0]
    k2_model = DecisionModel(backend=FixedBackend(k2_scores))

    k2_trig = k2_model.choose(state="s", question="q", choices=k2_choices, idk_cutoff=0.80)
    assert k2_trig.choice == "idk"
    assert k2_trig.metadata["fallback_triggered"] is True
    assert k2_trig.metadata["non_fallback_probabilities"] == {"approve": pytest.approx(p_real)}
    assert k2_trig.metadata["top_non_fallback_probability"] == pytest.approx(p_real)

    k2_commit = k2_model.choose(state="s", question="q", choices=k2_choices, idk_cutoff=0.60)
    assert k2_commit.choice == "approve"
    assert k2_commit.metadata["fallback_triggered"] is False

    # 2. Zero real mass and subnormal underflow [7e-218, 3e-222, 1.0(idk)] must trigger fallback.
    for underflow_probs in ([0.0, 0.0, 1.0], [7e-218, 3e-222, 1.0]):
        fb_meta = evaluate_fallback(
            ["a", "b", ChoiceOption(label="idk", is_fallback=True)],
            ["a", "b", "idk"],
            underflow_probs,
            0.80,
        )
        assert fb_meta["fallback_triggered"] is True
        assert fb_meta["top_non_fallback_probability"] == 0.0
        assert math.fsum(fb_meta["non_fallback_probabilities"].values()) == pytest.approx(1.0)

    # 3. High-p(idk) [0.49, 0.03, 0.48] leak: conditional rn[0]=0.942 >= 0.80, but real_mass=0.52 < 0.80.
    leak_meta = evaluate_fallback(
        ["a", "b", ChoiceOption(label="idk", is_fallback=True)],
        ["a", "b", "idk"],
        [0.49, 0.03, 0.48],
        0.80,
    )
    assert leak_meta["fallback_triggered"] is True

    # Monotonicity in p(idk) at fixed real-option relative odds (94:6) and abstain_threshold interaction.
    leak_scores = [math.log(0.49), math.log(0.03), math.log(0.48)]
    leak_model = DecisionModel(backend=FixedBackend(leak_scores))
    for abstain_tau in (None, 0.50, 0.60, 0.90):
        res = leak_model.choose(
            state="s",
            question="q",
            choices=["a", "b", ChoiceOption(label="idk", is_fallback=True)],
            idk_cutoff=0.80,
            abstain_threshold=abstain_tau,
        )
        assert res.choice == "idk"
        assert res.abstained is False
        assert res.metadata["fallback_triggered"] is True


def test_consistent_result_allows_only_triggered_declared_fallback_to_be_non_argmax():
    probs = {"a": 0.50, "b": 0.40, "idk": 0.10}
    base_kwargs = {
        "probabilities": probs,
        "normalized_probabilities": probs,
        "calibrated_probabilities": None,
        "confidence": 0.10,
        "top_probability": 0.50,
        "abstained": False,
        "latency_ms": 1.0,
        "backend": "fixture",
        "model": "fixture-v1",
    }

    # Valid triggered fallback selection passes even though probs["idk"] == 0.10 < 0.50.
    valid = DecisionResult(
        choice="idk",
        metadata={"fallback_choice": "idk", "fallback_triggered": True},
        **base_kwargs,
    )
    assert valid.choice == "idk"

    # Non-argmax choice WITHOUT fallback_triggered=True still raises ValidationError.
    with pytest.raises(ValidationError, match="selected choice must maximize probability"):
        DecisionResult(
            choice="idk",
            metadata={"fallback_choice": "idk", "fallback_triggered": False},
            **base_kwargs,
        )

    # Non-argmax choice that is NOT the declared fallback_choice still raises ValidationError.
    with pytest.raises(ValidationError, match="selected choice must maximize probability"):
        DecisionResult(
            choice="b",
            metadata={"fallback_choice": "idk", "fallback_triggered": True},
            **base_kwargs,
        )

    # Normal non-argmax choice with empty metadata still raises ValidationError.
    with pytest.raises(ValidationError, match="selected choice must maximize probability"):
        DecisionResult(choice="b", metadata={}, **base_kwargs)


def test_no_virtual_decision_sink_k2_uses_t2_and_k255_runs_in_single_pass(monkeypatch):
    # 1. K=2 request never injects a virtual 3rd sink option and uses T_2 (0.5), never T_3 (2.0).
    profile = _make_profile()
    backend = FixedBackend([2.0, 1.0])
    model = DecisionModel(backend=backend, calibration=profile)
    res_k2 = model.choose(state="s", question="q", choices=["yes_opt", "no_opt"], idk_cutoff=0.80)
    assert len(backend.requests[0].choices) == 2
    assert len(res_k2.probabilities) == 2
    assert res_k2.metadata["calibration_temperature"] == pytest.approx(0.5)
    assert res_k2.probabilities["yes_opt"] == pytest.approx(softmax([2.0, 1.0], 0.5)[0])

    # 2. K=255 with an explicit ChoiceOption(is_fallback=True) as the 255th option runs in 1 pass
    # on the 255-label decoder backend without overflowing max_options=255.
    from opendecision.registry import create_backend

    dec_backend = create_backend("lightning")
    monkeypatch.setattr(dec_backend, "load", lambda: None)
    dec_backend._tokenizer = object()
    calls = []

    def single_pass_group(state_text, suffixes):
        calls.append((state_text, suffixes))
        rows = []
        for _ in suffixes:
            # Uniform-ish real options [0..253] at -1.0, fallback [254] at -2.0
            scores = [-1.0] * 254 + [-2.0]
            rows.append(scores)
        return rows

    monkeypatch.setattr(dec_backend, "_run_group", single_pass_group)
    dec_model = DecisionModel(backend=dec_backend, calibration=False)
    choices_255 = [f"opt_{i:03d}" for i in range(254)] + [
        ChoiceOption(label="idk_255", description="I don't know", is_fallback=True)
    ]
    assert len(choices_255) == 255
    res_255 = dec_model.choose(
        state="underspecified record",
        question="Which route?",
        choices=choices_255,
        idk_cutoff=0.50,
    )
    assert len(calls) == 1 and len(calls[0][1]) == 1
    assert len(res_255.probabilities) == 255
    assert res_255.choice == "idk_255"
    assert res_255.metadata["fallback_triggered"] is True
    assert res_255.metadata["elimination_rounds"] == 1
    assert math.fsum(res_255.metadata["non_fallback_probabilities"].values()) == pytest.approx(1.0)


def test_ask_systemone_and_remote_support_is_fallback_and_idk_cutoff(monkeypatch):
    backend = FixedBackend([1.1, 1.0, -0.5])
    model = DecisionModel(backend=backend)

    # DecisionModel.ask with ChoiceQuestion(idk_cutoff=...)
    answers = model.ask(
        state="uncertain ticket",
        questions={
            "route": {
                "type": "choice",
                "question": "Which team?",
                "choices": [
                    "billing",
                    "technical",
                    {
                        "label": "triage_idk",
                        "description": "Insufficient info",
                        "is_fallback": True,
                    },
                ],
                "idk_cutoff": 0.80,
            }
        },
    )
    assert answers["route"].choice == "triage_idk"
    assert answers["route"].metadata["fallback_triggered"] is True

    # DecisionModel.systemone with explicit fallback or canonical description
    s1 = model.systemone(
        {
            "state": "uncertain ticket",
            "model": "fixture",
            "idk_cutoff": 0.80,
            "questions": {
                "q1": {
                    "type": "choice",
                    "instructions": "Which planet?",
                    "criteria": {"j": "Jupiter", "m": "Mars", "x": "I don't know"},
                },
                "q2": {
                    "type": "choice",
                    "instructions": "Which team?",
                    "criteria": {"b": "Billing", "t": "Tech", "u": "Escalate"},
                    "fallback": "u",
                },
            },
        }
    )
    assert s1.answers["q1"].choice == "x"
    assert s1.answers["q2"].choice == "u"

    # RemoteDecisionModel honors idk_cutoff and ChoiceOption(is_fallback=True)
    monkeypatch.setenv("GEMINI_API_KEY", "test-placeholder")
    response = {
        "candidates": [{"content": {"parts": [{"text": '{"probabilities": [0.46, 0.44, 0.10]}'}]}}],
        "modelVersion": "gemini-fixture",
    }
    remote = RemoteDecisionModel(
        "gemini",
        transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=response)),
    )
    try:
        rem_res = remote.choose(
            state="s",
            question="q",
            choices=["a", "b", ChoiceOption(label="idk", is_fallback=True)],
            idk_cutoff=0.80,
        )
        assert rem_res.choice == "idk"
        assert rem_res.metadata["fallback_triggered"] is True
        assert math.fsum(rem_res.metadata["non_fallback_probabilities"].values()) == pytest.approx(
            1.0
        )
    finally:
        remote.close()


def test_benchmark_case_to_request_is_strictly_symmetric_with_zero_label_leakage():
    base_fields = {
        "group_id": "g1",
        "split": "test",
        "state": "Two equally current records conflict.",
        "question": "Which city?",
        "choices": ["Lisbon", "Porto"],
    }
    amb_case = BenchmarkCase(
        id="amb-1",
        family="ambiguous",
        expected_abstain=True,
        target=None,
        **base_fields,
    )
    obj_case = BenchmarkCase(
        id="obj-1",
        family="objective",
        expected_abstain=False,
        target="Lisbon",
        **base_fields,
    )

    # Default to_request() leaks zero labels: both have abstain_threshold=None.
    assert amb_case.to_request() == obj_case.to_request()
    assert amb_case.to_request().abstain_threshold is None

    # Symmetric threshold parameters produce identical requests regardless of expected_abstain.
    req_amb = amb_case.to_request(
        abstain_threshold=0.60,
        margin_threshold=0.20,
        idk_cutoff=0.80,
        fallback_option="I don't know",
    )
    req_obj = obj_case.to_request(
        abstain_threshold=0.60,
        margin_threshold=0.20,
        idk_cutoff=0.80,
        fallback_option="I don't know",
    )
    assert req_amb == req_obj

    # Symmetric benchmark execution with fallback_option + idk_cutoff honestly reflects
    # both ambiguous fallback_rate and objective coverage loss.
    class ConditionalBackend(FixedBackend):
        def score_batch(self, requests):
            out = []
            for req in requests:
                if "conflict" in req.state_text:
                    out.append([1.05, 1.00, -0.5][: len(req.choices)])
                else:
                    out.append([4.0, 0.0, -2.0][: len(req.choices)])
            return out

    clear_obj = BenchmarkCase(
        id="obj-clear",
        family="objective",
        group_id="g2",
        split="test",
        state="Confirmed destination is Lisbon.",
        question="Which city?",
        choices=["Lisbon", "Porto"],
        expected_abstain=False,
        target="Lisbon",
    )
    report = run_benchmark(
        DecisionModel(backend=ConditionalBackend()),
        [amb_case, obj_case, clear_obj],
        fallback_option="I don't know",
        idk_cutoff=0.80,
    )
    assert report["ambiguity"]["symmetric"] is True
    assert report["ambiguity"]["abstention_rate"] == pytest.approx(1.0)
    assert report["ambiguity"]["fallback_rate"] == pytest.approx(1.0)
    assert report["ambiguity"]["null_abstention_rate"] == pytest.approx(0.0)
    # obj_case fell back to "I don't know", clear_obj committed to "Lisbon" -> coverage = 0.5
    assert report["objective"]["coverage"] == pytest.approx(0.5)
    assert report["objective"]["selective_accuracy"] == pytest.approx(1.0)


def test_symmetric_empirical_cutoffs_and_cli_flags(tmp_path, capsys):
    profile = _make_profile()

    class ScoredBackend(FixedBackend):
        def score_batch(self, requests):
            out = []
            for req in requests:
                if "ambiguous" in req.state_text:
                    out.append([0.1, 0.0][: len(req.choices)])
                else:
                    out.append([3.0, 0.0, -1.0, -2.0][: len(req.choices)])
            return out

    model = DecisionModel(backend=ScoredBackend(), calibration=profile)
    cases = [
        BenchmarkCase(
            id="amb-k2",
            family="ambiguous",
            group_id="ga",
            split="test",
            state="ambiguous state",
            question="Which?",
            choices=["a", "b"],
            expected_abstain=True,
        ),
        BenchmarkCase(
            id="obj-k2-weak",
            family="objective",
            group_id="go1",
            split="test",
            state="ambiguous objective state",
            question="Which?",
            choices=["a", "b"],
            target="a",
        ),
        BenchmarkCase(
            id="obj-k2-strong",
            family="objective",
            group_id="go2",
            split="test",
            state="clear objective state",
            question="Which?",
            choices=["a", "b"],
            target="a",
        ),
    ]
    emp_report = run_benchmark(model, cases, use_empirical_cutoffs=True)
    assert emp_report["ambiguity"]["use_empirical_cutoffs"] is True
    assert emp_report["ambiguity"]["abstention_rate"] == pytest.approx(1.0)
    # Symmetric: weak K=2 objective case also abstains under K=2 empirical cutoff (0.75).
    assert emp_report["objective"]["coverage"] == pytest.approx(0.5)
    assert emp_report["objective"]["selective_accuracy"] == pytest.approx(1.0)

    # CLI decide --idk-cutoff with canonical fallback choice
    exit_code = cli_main(
        [
            "decide",
            "--model",
            "demo",
            "--state",
            "unrelated context",
            "--question",
            "Which option?",
            "--choices",
            "alpha",
            "beta",
            "idk",
            "--idk-cutoff",
            "0.80",
        ]
    )
    assert exit_code == 0
    payload = capsys.readouterr().out
    assert '"choice": "idk"' in payload
    assert '"fallback_triggered": true' in payload
