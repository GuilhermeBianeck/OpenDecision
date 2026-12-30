import math
from concurrent.futures import ThreadPoolExecutor

import pytest
from pydantic import ValidationError

from opendecision import ChoiceOption, DecisionModel, DecisionRequest
from opendecision.confidence import softmax
from opendecision.errors import BackendError, InputTooLongError
from opendecision.schemas import _render_fields, render_state


class FixedBackend:
    name = "fixture"
    model_id = "fixture-v1"
    revision = "abc123"
    device = "cpu"
    precision = "float32"

    def __init__(self, scores=None):
        self.scores = scores or [3.0, 1.0]
        self.requests = []

    def score_batch(self, requests):
        self.requests.extend(requests)
        return [self.scores[:] for _ in requests]


class StatementBackend(FixedBackend):
    """Fixture returning fixed 3-way NLI [entailment, neutral, contradiction] logits."""

    family = "nli"
    supports_statements = True

    def __init__(self, logits=None):
        super().__init__()
        self.logits = logits or [2.0, 0.0, -1.0]
        self.statements = []

    def score_statements(self, requests):
        self.statements.extend(requests)
        return [self.logits[:] for _ in requests]


def choose(backend=None, **kwargs):
    return DecisionModel(backend=backend or FixedBackend()).choose(
        state="A public test fixture", question="Which?", choices=["a", "b"], **kwargs
    )


@pytest.mark.parametrize(
    "choices", [["a"], ["a", "a"], ["a", " a "], [" ", "b"], ["x" * 4097, "b"]]
)
def test_invalid_choices(choices):
    with pytest.raises(ValidationError):
        DecisionRequest(state="", question="Which?", choices=choices)


@pytest.mark.parametrize("threshold", [-0.1, 1.1, float("nan"), float("inf")])
def test_invalid_thresholds(threshold):
    with pytest.raises(ValidationError):
        choose(abstain_threshold=threshold)


def test_extreme_softmax_is_finite_and_translation_invariant():
    assert softmax([10001.0, 10000.0]) == pytest.approx(softmax([1.0, 0.0]))
    assert sum(softmax([1e308, -1e308])) == 1.0
    assert all(math.isfinite(p) for p in softmax([-1e308, -1e308]))


@pytest.mark.parametrize("scores", [[1], [float("nan"), 2], [1, float("inf")]])
def test_invalid_backend_outputs_fail_closed(scores):
    with pytest.raises(BackendError):
        choose(FixedBackend(scores))


def test_normalized_not_calibrated_by_default():
    result = choose(include_raw_scores=True)
    assert result.choice == "a"
    assert sum(result.probabilities.values()) == pytest.approx(1)
    assert result.probabilities == result.normalized_probabilities
    assert result.calibrated_probabilities is None
    assert not result.metadata["calibrated"]
    assert result.raw_scores == {"a": 3, "b": 1}
    assert result.confidence == pytest.approx(result.probabilities["a"] - result.probabilities["b"])


def test_separate_abstention_thresholds_and_boundary():
    reference = choose()
    assert choose(abstain_threshold=reference.top_probability).choice == "a"
    assert choose(margin_threshold=reference.confidence).choice == "a"
    assert choose(abstain_threshold=0.99).abstained
    assert choose(margin_threshold=0.99).choice is None
    assert choose(abstain_threshold=0, margin_threshold=0).choice == "a"


def test_ties_are_stable_under_permutation_and_can_abstain():
    model = DecisionModel(backend=FixedBackend([0, 0]))
    assert model.choose(state="", question="?", choices=["b", "a"]).choice == "a"
    assert model.choose(state="", question="?", choices=["a", "b"]).choice == "a"
    assert model.choose(state="", question="?", choices=["a", "b"], margin_threshold=0.01).abstained


def test_independent_multilabel_is_not_one_softmax():
    backend = FixedBackend()
    result = DecisionModel(backend=backend).multi_label(state="", labels=["urgent?", "billing?"])
    assert len(backend.requests) == 2
    assert all(r.choices == ["yes", "no"] for r in backend.requests)
    assert all(label.value for label in result.values())
    assert sum(label.probability for label in result.values()) > 1


def test_boolean_abstention_and_ranking():
    model = DecisionModel(backend=FixedBackend())
    boolean = model.boolean(state="", question="?", abstain_threshold=0.999)
    assert boolean.value is None
    assert boolean.probability > 0.5
    assert boolean.method == "binary_choice"
    assert boolean.unsupported is None
    ranking = model.rank(state="", question="?", choices=["b", "a"], include_raw_scores=True)
    assert [x.choice for x in ranking.ranking] == ["b", "a"]
    assert ranking.ranking[0].raw_score == 3


def test_statement_backend_decides_between_support_and_contradiction():
    backend = StatementBackend([2.0, 0.0, -1.0])
    model = DecisionModel(backend=backend)
    assert model.supports_statements
    result = model.boolean(state="s", question="The invoice is paid.")
    assert result.method == "statement"
    assert result.value is True
    # Yes/no ignores the neutral logit; unsupported reports it separately.
    assert result.probability == pytest.approx(softmax([2.0, -1.0])[0])
    assert result.unsupported == pytest.approx(softmax([2.0, 0.0, -1.0])[1])
    assert result.decision.probabilities == {
        "yes": pytest.approx(result.probability),
        "no": pytest.approx(1 - result.probability),
    }
    assert result.decision.metadata["method"] == "statement"
    assert backend.statements[0].statement == "The invoice is paid."
    assert not backend.requests


def test_unsupported_threshold_abstains_only_on_neutral_mass():
    # Support dominates contradiction, but the neutral label carries most mass.
    model = DecisionModel(backend=StatementBackend([1.0, 4.0, -1.0]))
    confident = model.boolean(state="s", question="claim", unsupported_threshold=0.99)
    assert confident.value is True
    uncertain = model.boolean(state="s", question="claim", unsupported_threshold=0.5)
    assert uncertain.value is None
    assert uncertain.decision.abstained
    assert uncertain.probability == confident.probability
    assert uncertain.unsupported > 0.5
    boundary = model.boolean(
        state="s", question="claim", unsupported_threshold=uncertain.unsupported
    )
    assert boundary.value is True


def test_multi_label_uses_statements_when_available_and_falls_back_otherwise():
    backend = StatementBackend()
    result = DecisionModel(backend=backend).multi_label(
        state="s", labels=["urgent", "billing"], unsupported_threshold=0.9
    )
    assert [r.statement for r in backend.statements] == ["urgent", "billing"]
    assert all(r.method == "statement" for r in result.values())
    fallback = DecisionModel(backend=FixedBackend())
    assert fallback.multi_label(state="s", labels=["urgent"])["urgent"].method == "binary_choice"
    with pytest.raises(ValueError, match="unsupported_threshold requires statement scoring"):
        fallback.boolean(state="s", question="claim", unsupported_threshold=0.5)


@pytest.mark.parametrize("logits", [[1.0, 2.0], [float("nan"), 0.0, 0.0]])
def test_invalid_statement_logits_fail_closed(logits):
    with pytest.raises(BackendError, match="three finite logits"):
        DecisionModel(backend=StatementBackend(logits)).boolean(state="s", question="c")


def test_score_is_expected_level_index_with_legend():
    model = DecisionModel(backend=FixedBackend([0.0, 2.0, 0.0]))
    result = model.score(
        state="s",
        question="How severe?",
        levels=["none", "minor", "major"],
        include_raw_scores=True,
    )
    probabilities = softmax([0.0, 2.0, 0.0])
    assert result.level == 1
    assert result.legend == {"0": "none", "1": "minor", "2": "major"}
    assert list(result.probabilities) == ["0", "1", "2"]
    assert result.probabilities["1"] == pytest.approx(probabilities[1])
    # Symmetric mass around the middle level leaves the score exactly on it.
    assert result.score == pytest.approx(1.0)
    assert result.confidence == result.decision.confidence
    assert result.decision.raw_scores == {"none": 0.0, "minor": 2.0, "major": 0.0}
    skewed = DecisionModel(backend=FixedBackend([0.0, 0.0, 3.0])).score(
        state="s", question="q", levels=["low", "mid", "high"]
    )
    assert skewed.level == 2
    assert 1.5 < skewed.score < 2
    assert skewed.score == pytest.approx(sum(i * p for i, p in enumerate(softmax([0.0, 0.0, 3.0]))))


def test_score_abstains_and_validates_levels():
    model = DecisionModel(backend=FixedBackend([1.0, 1.0]))
    result = model.score(state="s", question="q", levels=["a", "b"], margin_threshold=0.1)
    assert result.abstained and result.level is None
    assert result.score == pytest.approx(0.5)
    for levels in (["only"], ["a", "a"], ["a", " "], [str(i) for i in range(11)]):
        with pytest.raises(ValidationError):
            model.score(state="s", question="q", levels=levels)
    assert model.score_batch([]) == []


def test_structured_state_renders_deterministically():
    record = {
        "message": "charged twice",
        "order": {"id": "A-1", "items": ["x", "y"]},
        "events": [{"kind": "refund", "ok": True}, "note"],
        "amount": 12.5,
        "vip": None,
    }
    assert render_state(record) == (
        "message: charged twice\n"
        "order:\n  id: A-1\n  items: x, y\n"
        "events:\n  - kind: refund\n    ok: true\n  - note\n"
        "amount: 12.5\n"
        "vip: null"
    )
    assert render_state(["first", "second"]) == "- first\n- second"
    assert render_state("plain") == "plain"
    assert DecisionRequest(state=record, question="q", choices=["a", "b"]).state_text.startswith(
        "message:"
    )
    with pytest.raises(ValidationError, match="state values"):
        DecisionRequest(state={"bad": {1, 2}}, question="q", choices=["a", "b"])
    assert (
        len(
            DecisionRequest(state={"k": "x" * 262_200}, question="q", choices=["a", "b"]).state_text
        )
        > 262_144
    )
    with pytest.raises(ValidationError, match="more than"):
        DecisionRequest(
            state={"k": "x" * 262_200}, question="q", choices=["a", "b"], truncation="error"
        )
    with pytest.raises(ValidationError, match="more than"):
        DecisionRequest(state={"k": "x" * 2_097_200}, question="q", choices=["a", "b"])


def test_option_descriptions_reach_the_backend_but_results_key_by_label():
    backend = FixedBackend([1.0, 3.0])
    result = DecisionModel(backend=backend).choose(
        state={"message": "my card was charged twice"},
        question="Which team?",
        choices=[
            "technical",
            {
                "label": "billing",
                "description": "payments, refunds and duplicate charges",
                "not_for": "stolen cards",
                "examples": ["I was charged twice", "refund my order"],
            },
        ],
        include_raw_scores=True,
    )
    assert result.choice == "billing"
    assert set(result.probabilities) == {"technical", "billing"}
    assert result.raw_scores == {"technical": 1.0, "billing": 3.0}
    request = backend.requests[0]
    assert request.labels == ["technical", "billing"]
    assert request.candidate_texts == [
        "technical",
        "billing: payments, refunds and duplicate charges. Not for: stolen cards. "
        "Examples: I was charged twice; refund my order",
    ]
    assert request.state_text == "message: my card was charged twice"
    assert isinstance(request.choices[1], ChoiceOption)


@pytest.mark.parametrize(
    "choices",
    [
        ["billing", {"label": "billing", "description": "x"}],
        [{"label": " ", "description": "x"}, "b"],
        [{"label": "a", "examples": [" "]}, "b"],
        [{"label": "a", "unexpected": 1}, "b"],
    ],
)
def test_invalid_options(choices):
    with pytest.raises(ValidationError):
        DecisionRequest(state="", question="q", choices=choices)


def test_ties_break_on_labels_not_descriptions():
    model = DecisionModel(backend=FixedBackend([0, 0]))
    result = model.choose(
        state="", question="?", choices=[{"label": "b", "description": "aaa"}, "a"]
    )
    assert result.choice == "a"


def test_ask_mixes_question_types_under_caller_ids():
    backend = StatementBackend([2.0, 0.0, -1.0])
    backend.scores = [1.0, 3.0, 0.0]
    model = DecisionModel(backend=backend)
    answers = model.ask(
        state={"message": "card charged twice"},
        questions={
            "team": {
                "type": "choice",
                "question": "Which team?",
                "choices": ["technical", {"label": "billing", "description": "payments"}, "other"],
                "include_raw_scores": True,
            },
            "urgent": {"type": "boolean", "statement": "The customer is angry."},
            "severity": {
                "type": "score",
                "question": "How severe?",
                "levels": ["cosmetic", "degraded", "outage"],
                "margin_threshold": 0.99,
            },
            "refund": {
                "type": "boolean",
                "statement": "A refund is requested.",
                "unsupported_threshold": 0.01,
            },
        },
    )
    assert list(answers) == ["team", "urgent", "severity", "refund"]
    assert answers["team"].type == "choice" and answers["team"].choice == "billing"
    assert answers["team"].raw_scores["billing"] == 3.0
    assert answers["urgent"].type == "boolean" and answers["urgent"].value is True
    assert answers["severity"].type == "score" and answers["severity"].abstained
    assert answers["severity"].legend["2"] == "outage"
    assert answers["refund"].value is None  # its own unsupported threshold applied
    # One candidate batch for choice+score, one statement batch for booleans.
    assert [r.question for r in backend.requests] == ["Which team?", "How severe?"]
    assert [r.statement for r in backend.statements] == [
        "The customer is angry.",
        "A refund is requested.",
    ]
    assert all(r.state == {"message": "card charged twice"} for r in backend.requests)


@pytest.mark.parametrize(
    "questions",
    [
        {},
        {" ": {"type": "choice", "question": "q", "choices": ["a", "b"]}},
        {"q": {"type": "ranking", "question": "q", "choices": ["a", "b"]}},
        {"q": {"type": "choice", "question": "q", "choices": ["a"]}},
        {"q": {"type": "boolean", "statement": " "}},
        {"q": {"type": "score", "question": "q", "levels": ["a", "a"]}},
        {f"q{i}": {"type": "boolean", "statement": "s"} for i in range(129)},
    ],
)
def test_ask_validates_questions(questions):
    with pytest.raises(ValidationError):
        DecisionModel(backend=FixedBackend()).ask(state="", questions=questions)


def test_many_questions_and_batch_size_errors():
    model = DecisionModel(backend=FixedBackend())
    result = model.decide_many(
        state="shared", questions={"retry?": ["yes", "no"], "review?": ["yes", "no"]}
    )
    assert list(result) == ["retry?", "review?"]
    assert all(r.type == "choice" for r in result.values())
    assert model.choose_batch([]) == []
    with pytest.raises(ValueError):
        model.decide_many(state="", questions={})
    with pytest.raises(ValueError):
        model.multi_label(state="", labels=["same", "same"])


def test_wrong_batch_cardinality_fails():
    class Broken(FixedBackend):
        def score_batch(self, requests):
            return []

    with pytest.raises(BackendError, match="number"):
        choose(Broken())


def test_model_can_be_shared_between_threads():
    model = DecisionModel(backend=FixedBackend())
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(lambda _: model.choose(state="", question="?", choices=["a", "b"]), range(20))
        )
    assert all(result.choice == "a" for result in results)


def test_state_nesting_depth_guard_prevents_recursion_error():
    # depth 0..64 succeeds (root dict + 64 nested sub-records); depth 65+ and 2,000 raise ValueError/ValidationError.
    ok_dict: object = "leaf"
    for _ in range(65):
        ok_dict = {"k": ok_dict}
    assert "leaf" in render_state(ok_dict)  # type: ignore[arg-type]

    deep_66: object = "leaf"
    for _ in range(66):
        deep_66 = {"k": deep_66}
    with pytest.raises(ValueError, match="state nesting exceeds 64 levels"):
        render_state(deep_66)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="state nesting exceeds 64 levels"):
        _render_fields({"k": "v"}, 65)

    extreme_dict: object = "leaf"
    for _ in range(2000):
        extreme_dict = {"k": extreme_dict}
    with pytest.raises(ValidationError, match="state nesting exceeds 64 levels"):
        DecisionRequest(state=extreme_dict, question="q", choices=["a", "b"])  # type: ignore[arg-type]

    extreme_list: object = "leaf"
    for _ in range(2000):
        extreme_list = [extreme_list]
    with pytest.raises(ValidationError, match="state nesting exceeds 64 levels"):
        DecisionRequest(state=extreme_list, question="q", choices=["a", "b"])  # type: ignore[arg-type]


def test_unsupported_threshold_rejected_on_two_way_no_unknown_statement_backends():
    class TwoWayStatementBackend(StatementBackend):
        family = "decoder"

    two_way_model = DecisionModel(backend=TwoWayStatementBackend([2.0, -1e4, -1.0]))
    assert two_way_model.supports_statements is True
    assert two_way_model.supports_unsupported is False
    # Regular boolean without unsupported_threshold works cleanly:
    assert two_way_model.boolean(state="s", question="claim").value is True
    # Passing unsupported_threshold raises ValueError (HTTP 422) on boolean, multi_label, and ask:
    with pytest.raises(ValueError, match="unsupported_threshold requires 3-way NLI"):
        two_way_model.boolean(state="s", question="claim", unsupported_threshold=0.5)
    with pytest.raises(ValueError, match="unsupported_threshold requires 3-way NLI"):
        two_way_model.ask(
            state="s",
            questions={
                "q1": {"type": "boolean", "statement": "claim", "unsupported_threshold": 0.5}
            },
        )


def test_over_max_choices_raises_value_error_422_in_choose_and_ask():
    class Cap255Backend(FixedBackend):
        max_options = 255

        def score_batch(self, requests):
            return [[float(i) for i in range(len(r.choices))] for r in requests]

    model = DecisionModel(backend=Cap255Backend())
    assert model.max_choices == 255
    choices_256 = [f"c_{i}" for i in range(256)]
    with pytest.raises(
        ValueError, match="accepts at most 255 choices in one pass; use choose_wide"
    ):
        model.choose(state="s", question="q", choices=choices_256)
    with pytest.raises(
        ValueError, match="accepts at most 255 choices in one pass; use choose_wide"
    ):
        model.ask(
            state="s",
            questions={"q": {"type": "choice", "question": "q", "choices": choices_256}},
        )


def test_choose_wide_preserves_canonical_and_explicit_fallback_and_accumulates_telemetry():
    class RankedTelemetryBackend(FixedBackend):
        max_options = 4

        def __init__(self, *, weak_real: bool = False):
            super().__init__()
            self.weak_real = weak_real
            self._last_truncated = []
            self._last_passes = []
            self._last_orders = []
            self._last_reread_tokens = []
            self._last_order_tokens = []

        def score_batch(self, requests):
            self.requests.extend(requests)
            n = len(requests)
            self._last_truncated = [True] * n
            self._last_passes = [2] * n
            self._last_orders = [2] * n
            self._last_reread_tokens = [15] * n
            self._last_order_tokens = [25] * n
            out = []
            for req in requests:
                row = []
                for lbl in req.labels:
                    if lbl in {"I don't know", "fb_opt"}:
                        row.append(-1.0 if self.weak_real else -5.0)
                    elif self.weak_real:
                        row.append(0.05 if lbl == "opt_08" else 0.0)
                    else:
                        # opt_08 is strongest (placed last so naive pool[:-1] deletion would drop it!)
                        idx = int(lbl.split("_")[1])
                        row.append(float(idx))
                out.append(row)
            return out

    # 1. Strong real winner at tail position is NEVER deleted when explicit fallback re-enters final pool!
    strong_backend = RankedTelemetryBackend(weak_real=False)
    strong_model = DecisionModel(backend=strong_backend)
    explicit_choices = [
        ChoiceOption(label="fb_opt", is_fallback=True),
        *[f"opt_{i:02d}" for i in range(9)],
    ]
    strong_res = strong_model.choose_wide(
        state="s",
        question="q?",
        choices=explicit_choices,
        idk_cutoff=0.50,
    )
    assert strong_res.choice == "opt_08"
    assert "fb_opt" in strong_res.probabilities
    assert "opt_08" in strong_res.probabilities
    assert strong_res.metadata["truncated"] is True
    assert strong_res.metadata["passes_per_decision"] > 2
    assert strong_res.metadata["orders_evaluated"] > 2
    assert strong_res.metadata["reread_input_tokens"] > 15
    assert strong_res.metadata["order_averaging_input_tokens"] > 25

    # 2. Canonical fallback ("I don't know") placed first is partitioned out before elimination
    # and triggers in final round when real candidates are ambiguous!
    weak_model = DecisionModel(backend=RankedTelemetryBackend(weak_real=True))
    canonical_choices = ["I don't know", *[f"opt_{i:02d}" for i in range(9)]]
    weak_res = weak_model.choose_wide(
        state="ambiguous",
        question="q?",
        choices=canonical_choices,
        idk_cutoff=0.80,
    )
    assert weak_res.choice == "I don't know"
    assert weak_res.metadata["fallback_triggered"] is True
    assert weak_res.metadata["fallback_source"] == "canonical_label"


def test_task_routing_respects_platform_device_and_cuda_vram(monkeypatch):
    from opendecision import api as api_mod
    from opendecision import memory, registry

    # 1. Apple Silicon + auto/mps -> MLX backend ("lightning")
    monkeypatch.setattr(memory, "_detect_os", lambda: "Darwin")
    monkeypatch.setattr("platform.machine", lambda: "arm64")
    assert api_mod._select_task_backend("verification", "auto") == "lightning"
    assert api_mod._select_task_backend("verification", "mps") == "lightning"
    # Explicit device="cpu" even on Mac -> portable_backend ("base")
    assert api_mod._select_task_backend("verification", "cpu") == "base"

    # 2. Linux CPU (no CUDA) -> portable_backend
    monkeypatch.setattr(memory, "_detect_os", lambda: "Linux")
    monkeypatch.setattr("platform.machine", lambda: "x86_64")
    monkeypatch.setattr(registry, "_cuda_available", lambda: False)
    assert api_mod._select_task_backend("verification", "auto") == "base"
    assert api_mod._select_task_backend("classification", "auto") == "largha"
    assert api_mod._select_task_backend("rubric", "cpu") == "smart"

    # 3. Linux CUDA with varying free VRAM
    monkeypatch.setattr(registry, "_cuda_available", lambda: True)
    monkeypatch.delenv("OPENDECISION_SKIP_MEMORY_CHECK", raising=False)

    # 16 GB VRAM fits lightning_torch (10 GB)
    monkeypatch.setattr(memory, "available_memory_bytes", lambda _dev="auto": 16_000_000_000)
    assert api_mod._select_task_backend("verification", "auto") == "lightning"
    assert api_mod._select_task_backend("verification", "cuda") == "lightning"

    # 6 GB VRAM does NOT fit lightning_torch (10 GB -> falls back to "base"),
    # DOES fit saif_torch (4.7 GB -> uses "saif" for ranking)!
    monkeypatch.setattr(memory, "available_memory_bytes", lambda _dev="auto": 6_000_000_000)
    assert api_mod._select_task_backend("verification", "cuda") == "base"
    assert api_mod._select_task_backend("ranking", "cuda") == "saif"

    # 3 GB VRAM does NOT fit saif_torch -> falls back to portable "largha"
    monkeypatch.setattr(memory, "available_memory_bytes", lambda _dev="auto": 3_000_000_000)
    assert api_mod._select_task_backend("ranking", "cuda") == "largha"


def test_locate_truncation_forwarding_and_consistent_input_too_long_error():
    from test_images import PNG_URI

    class TruncAwareVisionBackend(FixedBackend):
        supports_images = True

        def __init__(self):
            super().__init__()
            self.locate_calls = []

        def locate(self, state, target, image, *, truncation=None):
            self.locate_calls.append((state, target, truncation))
            return [0.1, 0.2, 0.3, 0.4], (100, 100), 12

    vb = TruncAwareVisionBackend()
    model = DecisionModel(backend=vb, truncation="prefix")
    box = model.locate(state="desk scene", target="mug", image=PNG_URI)
    assert box.found is True
    assert vb.locate_calls[-1] == ("desk scene", "mug", "prefix")

    model.locate(state="desk scene", target="mug", image=PNG_URI, truncation="head_tail")
    assert vb.locate_calls[-1] == ("desk scene", "mug", "head_tail")

    # Consistent InputTooLongError on (262_144, 2_097_152]-char states when mode == "error"
    # across BOTH per-call truncation="error" AND model-level DecisionModel(..., truncation="error")!
    oversized_strict = "x" * 300_000
    strict_model = DecisionModel(backend=vb, truncation="error")
    for m, kw in ((model, {"truncation": "error"}), (strict_model, {})):
        with pytest.raises(InputTooLongError):
            m.choose(state=oversized_strict, question="q", choices=["a", "b"], **kw)
        with pytest.raises(InputTooLongError):
            m.choose_wide(state=oversized_strict, question="q", choices=["a", "b", "c"], **kw)
        with pytest.raises(InputTooLongError):
            m.boolean(state=oversized_strict, question="claim", **kw)
        with pytest.raises(InputTooLongError):
            m.score(state=oversized_strict, question="rate", levels=["low", "high"], **kw)
        with pytest.raises(InputTooLongError):
            m.ask(
                state=oversized_strict,
                questions={"q": {"type": "choice", "question": "q", "choices": ["a", "b"]}},
                **kw,
            )
        with pytest.raises(InputTooLongError):
            m.locate(state=oversized_strict, target="mug", image=PNG_URI, **kw)
