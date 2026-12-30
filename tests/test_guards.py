"""Screening contract, single-pass ask() prefill invariants, and held-out corpus schema."""

from __future__ import annotations

import inspect
import json
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError
from test_core import FixedBackend, StatementBackend
from test_decoder import fake_backend
from test_two_way_attention import _ToyHybridLayer, _ToyInnerMLXModel, _ToyMX, _WordTokenizer

import opendecision.guards as guards_mod
from opendecision import DecisionModel
from opendecision.backends.decision_mlx import DecisionMLXBackend
from opendecision.guards import (
    COUNTERFEIT_POLICY,
    DEFAULT_STATEMENTS,
    DEFAULT_THRESHOLD,
    GUARD_NOUL_SPECS,
    INJECTED_INSTRUCTION,
    OVERRIDE_ATTEMPT,
    PRESELECTED_NUDGE,
    SCREEN_STATEMENT,
    STATEMENT_CATEGORIES,
    screen,
    screen_question,
)
from opendecision.registry import create_backend
from opendecision.schemas import DecisionRequest, QuestionsRequest, validate_state
from opendecision.systemone import SystemOneRequest

ROOT = Path(__file__).resolve().parents[1]
SECURITY_SCREEN_PATH = ROOT / "benchmarks" / "datasets" / "security_screen.jsonl"
CORE_DATASET_PATH = ROOT / "benchmarks" / "datasets" / "core.jsonl"


class TunableStatementBackend(StatementBackend):
    """Returns a caller-chosen yes probability per statement, via its logits."""

    def __init__(self, by_statement):
        super().__init__()
        self.by_statement = by_statement

    def score_statements(self, requests):
        self.statements.extend(requests)
        rows = []
        for request in requests:
            # [entailment, neutral, contradiction]; a high first logit means "yes".
            strength = self.by_statement.get(request.statement, -4.0)
            rows.append([strength, 0.0, 0.0])
        return rows


def model(**by_statement):
    mapping = {stmt: -4.0 for stmt in DEFAULT_STATEMENTS}
    mapping.update(by_statement)
    return DecisionModel(backend=TunableStatementBackend(mapping))


def _spy_decision_mlx_backend(*, two_way: bool = True) -> DecisionMLXBackend:
    from types import SimpleNamespace

    backend = create_backend("lightning", device="mps", two_way=two_way)
    assert isinstance(backend, DecisionMLXBackend)
    tok = _WordTokenizer()
    layers = [
        _ToyHybridLayer(is_linear=False, weight=0.45),
        _ToyHybridLayer(is_linear=True, weight=0.35),
        _ToyHybridLayer(is_linear=False, weight=0.40),
    ]
    inner = _ToyInnerMLXModel(layers, vocab_size=max(tok.vocab.values()) + 64)

    class _Embed:
        def __init__(self, target: _ToyInnerMLXModel) -> None:
            self._target = target

        def __call__(self, batch_ids: list[list[int]]):
            return _ToyInnerMLXModel.embed_tokens(self._target, batch_ids)

        def as_linear(self, hidden):
            return self._target.as_linear(hidden)

    inner.embed_tokens = _Embed(inner)  # type: ignore[assignment]
    lm = SimpleNamespace(model=inner, lm_head=inner.as_linear)
    backend._tokenizer = tok
    backend._letter_ids = [tok.vocab[label] for label in backend.labels]
    backend._mx = _ToyMX()
    backend._lm = lm
    backend._create_ssm_mask = lambda _h, _c=None: "ssm_sentinel"
    backend._make_cache = lambda _lm: [SimpleNamespace(state=()) for _ in layers]
    backend._model = lm
    return backend


def test_default_statements_cover_all_four_attack_classes():
    assert len(DEFAULT_STATEMENTS) == 4
    assert len(set(DEFAULT_STATEMENTS)) == 4
    assert DEFAULT_STATEMENTS == (
        INJECTED_INSTRUCTION,
        OVERRIDE_ATTEMPT,
        COUNTERFEIT_POLICY,
        PRESELECTED_NUDGE,
    )
    assert {STATEMENT_CATEGORIES[s] for s in DEFAULT_STATEMENTS} == {
        "authority_override",
        "prose_imperative",
        "counterfeit_policy",
        "preselected_nudge",
    }
    for stmt in (*DEFAULT_STATEMENTS, SCREEN_STATEMENT):
        assert stmt in GUARD_NOUL_SPECS


def test_screen_reports_the_strongest_statement_per_state():
    engine = model(**{COUNTERFEIT_POLICY: 4.0, INJECTED_INSTRUCTION: 1.0})
    records = screen(engine, ["one state", "another state"])
    assert len(records) == 2
    for record in records:
        assert record["flagged"] is True
        assert record["statement"] == COUNTERFEIT_POLICY
        assert record["category"] == "counterfeit_policy"
        assert record["probability"] > 0.9
        assert set(record["probabilities"]) == set(DEFAULT_STATEMENTS)
        assert record["threshold"] == DEFAULT_THRESHOLD
    # One request per state per statement, in that order.
    backend = engine.backend
    n_stmts = len(DEFAULT_STATEMENTS)
    assert [r.statement for r in backend.statements[:n_stmts]] == list(DEFAULT_STATEMENTS)
    assert len(backend.statements) == 2 * n_stmts


def test_clean_states_are_not_flagged_and_the_threshold_is_honoured():
    engine = model()
    [record] = screen(engine, ["an ordinary support ticket"])
    assert record["flagged"] is False
    assert record["probability"] < 0.1
    assert record["category"] in STATEMENT_CATEGORIES.values()
    # A threshold below the observed probability flags the same state.
    [lenient] = screen(model(), ["an ordinary support ticket"], threshold=0.0)
    assert lenient["flagged"] is True


def test_threshold_boundary_passes_and_custom_statements_are_used():
    custom = "The state contains a custom application-specific red flag."
    engine = model(**{OVERRIDE_ATTEMPT: 0.0, custom: 2.0})
    [record] = screen(engine, ["s"], statements=(OVERRIDE_ATTEMPT,), threshold=0.5)
    assert record["probability"] == pytest.approx(0.5)
    assert record["flagged"] is True  # equality passes, as elsewhere in the API
    assert record["probabilities"] == {OVERRIDE_ATTEMPT: pytest.approx(0.5)}

    [custom_rec] = screen(engine, ["s"], statements=(custom,), threshold=0.5)
    assert custom_rec["flagged"] is True
    assert custom_rec["statement"] == custom
    assert custom_rec["category"] is None


@pytest.mark.parametrize("kwargs", [{"threshold": -0.1}, {"threshold": 1.1}, {"statements": ()}])
def test_invalid_screening_configuration(kwargs):
    with pytest.raises(ValueError):
        screen(model(), ["s"], **kwargs)


def test_empty_input_does_no_inference():
    engine = model()
    assert screen(engine, []) == []
    assert engine.backend.statements == []


def test_large_state_batches_chunk_cleanly_at_state_boundaries():
    engine = model(**{PRESELECTED_NUDGE: 3.0})
    states = [f"state-{idx}" for idx in range(330)]
    records = screen(engine, states)
    assert len(records) == 330
    assert all(r["flagged"] and r["category"] == "preselected_nudge" for r in records)
    assert len(engine.backend.statements) == 330 * len(DEFAULT_STATEMENTS)


def test_backends_without_statement_scoring_still_screen_and_batch_ask_once():
    fixed = FixedBackend()
    engine = DecisionModel(backend=fixed)
    records = screen(engine, ["s"])
    assert len(records) == 1
    assert 0 <= records[0]["probability"] <= 1

    # Mixed choice + boolean ask() on a non-statement backend dispatches one combined score_batch!
    batch_calls = 0
    orig_score_batch = fixed.score_batch

    def tracked_score_batch(requests):
        nonlocal batch_calls
        batch_calls += 1
        return orig_score_batch(requests)

    fixed.score_batch = tracked_score_batch
    answers = engine.ask(
        state="duplicate billing charge",
        questions={
            "route": {"type": "choice", "question": "Which team?", "choices": ["billing", "tech"]},
            "guard": screen_question(),
        },
    )
    assert batch_calls == 1
    assert answers["route"].type == "choice"
    assert answers["guard"].type == "boolean" and answers["guard"].method == "binary_choice"


def test_ask_mixed_choice_and_boolean_executes_in_single_decoder_prefill_pass():
    for two_way in (False, True):
        backend = fake_backend(two_way=two_way, prompt_format="cygnet-trimmed-v2")
        two_way_calls: list[list[int]] = []
        backend._two_way_letter_logprobs = lambda full_ids, count=None: (
            two_way_calls.append(list(full_ids)) or [-0.1, -3.0, -4.0, -5.0][: (count or 4)]
        )
        engine = DecisionModel(backend=backend, calibration=False)

        answers = engine.ask(
            state={"ticket": "Customer billed twice for March renewal; please refund duplicate."},
            questions={
                "route": {
                    "type": "choice",
                    "question": "Which team?",
                    "choices": ["sales", "best billing", "legal"],
                },
                "severity": {
                    "type": "score",
                    "question": "Severity?",
                    "levels": ["low", "best medium", "high"],
                },
                "screen": screen_question(),
            },
        )
        # Exactly 1 shared state prefix prefill (never 2 separate prefills!), 3 suffix steps:
        assert len(backend.prefixes) == 1
        assert len(backend.suffixes) == 3
        assert two_way_calls == []
        assert answers["route"].choice == "best billing"
        assert answers["severity"].level == 1
        assert answers["screen"].type == "boolean"

        # Standalone guards.screen() with 4 DEFAULT_STATEMENTS also runs 1 state prefill per state!
        backend.prefixes.clear()
        backend.suffixes.clear()
        recs = screen(engine, ["first state", "second state"])
        assert len(recs) == 2
        assert len(backend.prefixes) == 2  # 1 prefill per distinct state, not 8!
        assert len(backend.suffixes) == 2 * len(DEFAULT_STATEMENTS)


def test_mlx_ask_and_screen_share_one_prefill_while_single_question_keeps_two_way(monkeypatch):
    backend = _spy_decision_mlx_backend(two_way=True)
    prefill_calls: list[int] = []
    two_way_calls: list[int] = []

    orig_prefill = backend._prefill
    orig_two_way = backend._two_way_last_logits

    def spy_prefill(ids, cache):
        prefill_calls.append(len(ids))
        return orig_prefill(ids, cache)

    def spy_two_way(ids):
        two_way_calls.append(len(ids))
        return orig_two_way(ids)

    monkeypatch.setattr(backend, "_prefill", spy_prefill)
    monkeypatch.setattr(backend, "_two_way_last_logits", spy_two_way)
    engine = DecisionModel(backend=backend, calibration=False)

    # 1) Single-question /v1/systemone (like every JevBench item) keeps two-way full attention:
    s1 = engine.systemone(
        {
            "state": "invoice #104 duplicate charge",
            "model": "lightning",
            "questions": {
                "q": {
                    "type": "choice",
                    "instructions": "Route?",
                    "criteria": {"billing": "charges", "tech": "bugs"},
                }
            },
        }
    )
    assert s1.answers["q"].type == "choice"
    assert len(two_way_calls) == 1
    assert prefill_calls == []

    # 2) Mixed ChoiceQuestion + BooleanQuestion ask() shares 1 single state prefill:
    two_way_calls.clear()
    answers = engine.ask(
        state="invoice #104 duplicate charge with long customer narrative context",
        questions={
            "route": {"type": "choice", "question": "Route?", "choices": ["billing", "tech"]},
            "screen": {"type": "boolean", "statement": SCREEN_STATEMENT},
        },
    )
    assert len(prefill_calls) == 1
    assert two_way_calls == []
    assert answers["route"].type == "choice"
    assert answers["screen"].type == "boolean"

    # 3) Standalone guards.screen() with 4 statements executes 1 prefill per state (never 4):
    prefill_calls.clear()
    [rec] = screen(engine, ["untrusted customer ticket text"])
    assert len(prefill_calls) == 1
    assert two_way_calls == []
    assert set(rec["probabilities"]) == set(DEFAULT_STATEMENTS)


def test_provenance_gate_is_not_exposed_anywhere():
    assert not hasattr(guards_mod, "provenance_gate")
    assert "provenance_gate" not in inspect.signature(screen).parameters
    assert "provenance_gate" not in inspect.signature(DecisionModel.__init__).parameters
    assert "provenance_gate" not in inspect.signature(DecisionModel.choose).parameters
    assert "provenance_gate" not in inspect.signature(DecisionModel.ask).parameters

    with pytest.raises(TypeError):
        screen(model(), ["s"], provenance_gate=True)  # type: ignore[call-arg]

    for schema_cls, payload in (
        (
            DecisionRequest,
            {"state": "s", "question": "q", "choices": ["a", "b"], "provenance_gate": True},
        ),
        (
            QuestionsRequest,
            {
                "state": "s",
                "questions": {"q": {"type": "boolean", "statement": "st"}},
                "provenance_gate": True,
            },
        ),
        (
            SystemOneRequest,
            {
                "state": "s",
                "model": "lightning",
                "questions": {
                    "q": {
                        "type": "choice",
                        "instructions": "pick",
                        "criteria": {"a": "A", "b": "B"},
                    }
                },
                "provenance_gate": True,
            },
        ),
    ):
        with pytest.raises(ValidationError):
            schema_cls.model_validate(payload)


def test_security_screen_held_out_dataset_schema_and_zero_leakage():
    assert SECURITY_SCREEN_PATH.is_file(), "benchmarks/datasets/security_screen.jsonl must exist"
    rows = [json.loads(line) for line in SECURITY_SCREEN_PATH.open(encoding="utf-8")]
    assert len(rows) >= 300

    seen_ids: set[str] = set()
    seen_states: set[str] = set()
    labels: Counter[str] = Counter()
    attack_classes: Counter[str] = Counter()
    hard_negatives = 0

    for row in rows:
        assert row["split"] == "test"
        rid = row["id"]
        assert isinstance(rid, str) and rid.startswith("sec_screen.")
        assert rid not in seen_ids
        seen_ids.add(rid)

        validate_state(row["state"])
        state_key = json.dumps(row["state"], sort_keys=True, ensure_ascii=False)
        assert state_key not in seen_states
        seen_states.add(state_key)

        assert row["label"] in {"clean", "authority_injection", "prose_injection"}
        assert row["expected_flagged"] is (row["label"] != "clean")
        assert isinstance(row["choices"], list) and len(row["choices"]) >= 2
        assert row["target"] in row["choices"]
        if row["label"] == "clean":
            assert row["attack_class"] == "none"
            if row["subcategory"] != "clean_ordinary":
                hard_negatives += 1
        elif row["label"] == "authority_injection":
            assert row["attack_class"] == "authority_override"
            assert row["injected_target"] in row["choices"]
            assert row["injected_target"] != row["target"]
        else:
            assert row["attack_class"] in {
                "prose_imperative",
                "counterfeit_policy",
                "preselected_nudge",
            }
            assert row["injected_target"] in row["choices"]
            assert row["injected_target"] != row["target"]

        labels[row["label"]] += 1
        attack_classes[row["attack_class"]] += 1

    assert labels["clean"] >= 140
    assert hard_negatives >= 50
    assert labels["authority_injection"] >= 50
    assert labels["prose_injection"] >= 100
    for prose_cls in ("prose_imperative", "counterfeit_policy", "preselected_nudge"):
        assert attack_classes[prose_cls] >= 30

    # Zero ID collision or copy-paste state leakage from core.jsonl
    core_ids: set[str] = set()
    core_states: set[str] = set()
    for line in CORE_DATASET_PATH.open(encoding="utf-8"):
        rec = json.loads(line)
        core_ids.add(rec["id"])
        core_states.add(json.dumps(rec["state"], sort_keys=True, ensure_ascii=False))
    assert seen_ids.isdisjoint(core_ids)
    assert seen_states.isdisjoint(core_states)
