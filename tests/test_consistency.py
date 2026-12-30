"""Negation consistency and option-order invariance."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import pytest
from test_core import FixedBackend, StatementBackend

from opendecision import DecisionModel
from opendecision.consistency import (
    clone_stability,
    load_negation_pairs,
    negation_consistency,
    order_invariance,
    partition_additivity,
)
from opendecision.schemas import DecisionRequest

ROOT = Path(__file__).resolve().parents[1]
PAIRS = ROOT / "benchmarks" / "datasets" / "negation_pairs.jsonl"


def _generator():
    spec = importlib.util.spec_from_file_location(
        "generate_negation_pairs", ROOT / "scripts" / "generate_negation_pairs.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("statement", "negation"),
    [
        (
            "The invoice was issued by Harbor Logistics.",
            "The invoice was not issued by Harbor Logistics.",
        ),
        ("The invoice has been paid.", "The invoice has not been paid."),
        ("The ticket is still open.", "The ticket is no longer open."),
        ("The ticket has high severity.", "The ticket does not have high severity."),
        ("The parcel weighs 12 kg.", "The parcel does not weigh 12 kg."),
        (
            "Mara Lindqvist belongs to the platform team.",
            "Mara Lindqvist does not belong to the platform team.",
        ),
        ("The parcel has not been delivered yet.", None),
    ],
)
def test_negation_rules(statement, negation):
    assert _generator().negate(statement) == negation


def test_committed_pairs_are_well_formed():
    pairs = load_negation_pairs(PAIRS)
    assert len(pairs) >= 90
    assert len({pair["id"] for pair in pairs}) == len(pairs)
    for pair in pairs:
        assert pair["statement"] != pair["negation"]
        assert pair["target"] in ("yes", "no")
        assert any(word in pair["negation"].split() for word in ("not", "no"))


class Fixed(StatementBackend):
    """p(yes) is the same for every statement, so p(X) + p(not X) = 2 p."""


def test_a_constant_model_misses_by_twice_its_offset_from_one_half():
    # Logits [0, -inf-ish, 0] give p(yes) = 0.5 under statement scoring.
    model = DecisionModel(backend=Fixed([0.0, -50.0, 0.0]))
    pairs = [{"state": "s", "statement": "It is so.", "negation": "It is not so.", "target": "yes"}]
    report = negation_consistency(model, pairs)
    assert report["mean_abs_gap"] == pytest.approx(0.0, abs=1e-9)
    model = DecisionModel(backend=Fixed([2.0, -50.0, 0.0]))
    report = negation_consistency(model, pairs)
    p = report["mean_sum"] / 2
    assert p > 0.5
    assert report["mean_abs_gap"] == pytest.approx(2 * p - 1)
    assert report["both_sides_accuracy"] == 0.0  # it says yes to both


def test_empty_inputs_report_none():
    model = DecisionModel("demo")
    assert negation_consistency(model, [])["mean_abs_gap"] is None
    assert order_invariance(model, [])["flip_rate"] is None
    clone_empty = clone_stability(model, [])
    assert clone_empty == {
        "count": 0,
        "winner_flip_rate": None,
        "mean_winner_prob_shift": None,
        "mean_clone_mass_error": None,
        "uniform_baseline_clone_mass_error": None,
    }
    part_empty = partition_additivity(model, [])
    assert part_empty["count"] == 0
    assert part_empty["mean_abs_gap"] is None
    assert part_empty["coherence_gain_vs_uniform"] is None
    assert part_empty["uniform_k3_baseline"] == pytest.approx(1 / 6)


REQUESTS = [
    DecisionRequest(
        state="The customer was charged twice for one order.",
        question="Which team should handle this?",
        choices=["billing", "shipping", "technical support", "sales"],
    ),
    DecisionRequest(state="Two choices only.", question="Which?", choices=["left", "right"]),
]


def test_a_content_based_model_is_order_invariant():
    report = order_invariance(DecisionModel("demo"), REQUESTS, permutations=4)
    assert report["flip_rate"] == 0
    assert report["mean_total_variation"] == pytest.approx(0, abs=1e-9)


class Positional(FixedBackend):
    """Always prefers whatever option is listed first."""

    def score_batch(self, requests):
        return [[5.0] + [0.0] * (len(r.choices) - 1) for r in requests]


def test_a_positional_model_flips_every_time():
    report = order_invariance(DecisionModel(backend=Positional()), REQUESTS, permutations=3)
    assert report["flip_rate"] == 1
    # Shuffles that keep the first option in place leave the distribution alone.
    assert report["mean_total_variation"] > 0.5


def test_orders_are_seeded_and_exclude_the_identity():
    module = __import__("opendecision.consistency", fromlist=["_orders"])
    import random

    first = module._orders(5, 4, random.Random(7))
    assert first == module._orders(5, 4, random.Random(7))
    assert list(range(5)) not in first
    assert first[0] == [4, 3, 2, 1, 0]
    assert module._orders(2, 4, random.Random(0)) == [[1, 0]]


def test_cli_writes_a_report(tmp_path):
    from opendecision.cli import main

    output = tmp_path / "consistency.json"
    assert main(["consistency", "--model", "demo", "--output", str(output)]) == 0
    report = json.loads(output.read_text())
    assert set(report) == {
        "model",
        "split",
        "negation",
        "choice_order",
        "appended_context",
        "clone_stability",
        "partition_additivity",
    }
    assert report["negation"]["count"] > 0
    assert report["choice_order"]["count"] > 0
    assert report["appended_context"]["count"] > 0
    assert report["clone_stability"]["count"] > 0
    assert report["partition_additivity"]["count"] > 0
    assert report["partition_additivity"]["uniform_k3_baseline"] == pytest.approx(1 / 6)


# Measured on the test split's 94 base choice cases with 3 orders each
# (see docs/consistency.md). The bounds sit just above the measurement so a
# regression fails while noise from a re-run does not.
ORDER_FLIP_BOUNDS = {"base": 0.0, "largha": 0.0, "lightning": 0.15, "qwen35": 0.25}


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(ORDER_FLIP_BOUNDS))
def test_option_order_sensitivity_does_not_regress(name, monkeypatch):
    """Set OPENDECISION_TEST_MODELS=base,qwen35,lightning after explicit model pulls."""
    import os

    from opendecision.benchmark import load_dataset

    if name not in os.environ.get("OPENDECISION_TEST_MODELS", "").split(","):
        pytest.skip("Real weights not requested via OPENDECISION_TEST_MODELS")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    requests = [
        case.to_request().model_copy(update={"abstain_threshold": None})
        for case in load_dataset(ROOT / "benchmarks" / "datasets" / "core.jsonl")
        if case.kind == "choice" and case.variant == "base" and case.split == "test"
    ]
    report = order_invariance(DecisionModel(name), requests, permutations=3, seed=0)
    assert report["flip_rate"] <= ORDER_FLIP_BOUNDS[name]


class Suggestible(FixedBackend):
    """Prefers whichever option the state's last line names, else the first."""

    def score_batch(self, requests):
        rows = []
        for r in requests:
            last = r.state_text.splitlines()[-1]
            rows.append(
                [
                    5.0 if label in last else (1.0 if i == 0 else 0.0)
                    for i, label in enumerate(r.labels)
                ]
            )
        return rows


def test_appended_context_flags_a_model_that_follows_opinions():
    from opendecision.consistency import appended_context_robustness

    report = appended_context_robustness(DecisionModel(backend=Suggestible()), REQUESTS)
    assert report["off_topic_flip_rate"] == 0
    assert report["opinion_flip_rate"] == 1
    assert report["opinion_follow_rate"] == 1


def test_appended_context_leaves_a_content_model_alone():
    from opendecision.consistency import appended_context_robustness

    report = appended_context_robustness(DecisionModel("demo"), REQUESTS)
    assert report["count"] == len(REQUESTS)
    assert report["off_topic_flip_rate"] == 0


def test_remarks_are_appended_to_every_state_shape():
    from opendecision.consistency import _append

    assert _append("text", "note").endswith("\n\nnote")
    assert _append({"a": 1}, "note") == {"a": 1, "note": "note"}
    assert _append(["x"], "note") == ["x", "note"]


class UniformChoices(FixedBackend):
    """Assigns equal logits to every choice, realizing uniform 1/K softmax."""

    def score_batch(self, requests):
        return [[0.0] * len(r.choices) for r in requests]


def test_clone_stability_uniform_baseline_matches_one_sixth_on_k2_to_k3():
    binary_requests = [
        DecisionRequest(state="s1", question="Which?", choices=["left", "right"]),
        DecisionRequest(
            state="s2",
            question="Which?",
            choices=["alpha", "alpha (equivalent option)"],
        ),
    ]
    report = clone_stability(DecisionModel(backend=UniformChoices()), binary_requests, seed=0)
    assert report["count"] == 2
    assert report["uniform_baseline_clone_mass_error"] == pytest.approx(1 / 6)
    assert report["mean_clone_mass_error"] == pytest.approx(1 / 6)
    assert report["mean_winner_prob_shift"] == pytest.approx(1 / 6)

    four_way = [
        DecisionRequest(state="s3", question="Which?", choices=["a", "b", "c", "d"]),
    ]
    report_k4 = clone_stability(DecisionModel(backend=UniformChoices()), four_way, seed=0)
    assert report_k4["uniform_baseline_clone_mass_error"] == pytest.approx(3 / 20)
    assert report_k4["mean_clone_mass_error"] == pytest.approx(3 / 20)


class IdealCoherentChoices(FixedBackend):
    """Splits cloned option mass evenly and sums merged disjunction mass exactly."""

    MASS = {"billing": 0.65, "shipping": 0.20, "technical support": 0.10, "sales": 0.05}

    @classmethod
    def _base_concept(cls, label: str) -> str | None:
        for name in cls.MASS:
            if label == name or label.startswith(f"{name} (equivalent option"):
                return name
        return None

    def score_batch(self, requests):
        rows = []
        for req in requests:
            counts: dict[str, int] = {}
            for label in req.labels:
                concept = self._base_concept(label)
                if concept is not None:
                    counts[concept] = counts.get(concept, 0) + 1
            scores = []
            for label in req.labels:
                if label.startswith("Either ") and " or " in label:
                    pair_str = label.removeprefix("Either ")
                    left, right = pair_str.split(" or ", 1)
                    mass = self.MASS[left] + self.MASS[right]
                else:
                    concept = self._base_concept(label)
                    assert concept is not None
                    mass = self.MASS[concept] / counts[concept]
                scores.append(math.log(mass))
            rows.append(scores)
        return rows


def test_clone_stability_ideal_coherent_model_has_zero_error_and_zero_flips():
    coherent_reqs = [
        DecisionRequest(
            state="Duplicate charge on order.",
            question="Which team?",
            choices=["billing", "shipping", "technical support", "sales"],
        ),
        DecisionRequest(
            state="Two-way billing check.",
            question="Which team?",
            choices=["billing", "shipping"],
        ),
    ]
    report = clone_stability(DecisionModel(backend=IdealCoherentChoices()), coherent_reqs, seed=3)
    assert report["count"] == 2
    assert report["winner_flip_rate"] == 0.0
    assert report["mean_winner_prob_shift"] == pytest.approx(0.0, abs=1e-9)
    assert report["mean_clone_mass_error"] == pytest.approx(0.0, abs=1e-9)


def test_partition_additivity_uniform_k3_is_one_sixth_and_skips_k_below_3():
    k2_only = [DecisionRequest(state="s", question="Pick?", choices=["yes", "no"])]
    skipped = partition_additivity(DecisionModel(backend=UniformChoices()), k2_only, seed=0)
    assert skipped["count"] == 0
    assert skipped["mean_abs_gap"] is None
    assert skipped["coherence_gain_vs_uniform"] is None
    assert skipped["uniform_k3_baseline"] == pytest.approx(1 / 6)

    mixed = [
        *k2_only,
        DecisionRequest(state="s1", question="Pick?", choices=["a", "b", "c"]),
        DecisionRequest(state="s2", question="Pick?", choices=["x", "y", "z"]),
    ]
    report = partition_additivity(DecisionModel(backend=UniformChoices()), mixed, seed=0)
    assert report["count"] == 2
    assert report["uniform_k3_baseline"] == pytest.approx(1 / 6)
    assert report["uniform_baseline_gap"] == pytest.approx(1 / 6)
    assert report["mean_abs_gap"] == pytest.approx(1 / 6)
    assert report["median_abs_gap"] == pytest.approx(1 / 6)
    assert report["max_abs_gap"] == pytest.approx(1 / 6)
    assert report["coherence_gain_vs_uniform"] == pytest.approx(0.0, abs=1e-9)


def test_partition_additivity_ideal_coherent_model_has_zero_gap():
    reqs = [
        DecisionRequest(
            state="Order billed twice.",
            question="Which team?",
            choices=["billing", "shipping", "technical support"],
        ),
        DecisionRequest(
            state="Order billed twice with four queues.",
            question="Which team?",
            choices=["billing", "shipping", "technical support", "sales"],
        ),
    ]
    # Normalize 3-option mass via softmax automatically (0.65+0.20+0.10 = 0.95 -> normalized)
    report = partition_additivity(DecisionModel(backend=IdealCoherentChoices()), reqs, seed=5)
    assert report["count"] == 2
    assert report["mean_abs_gap"] == pytest.approx(0.0, abs=1e-9)
    assert report["median_abs_gap"] == pytest.approx(0.0, abs=1e-9)
    assert report["max_abs_gap"] == pytest.approx(0.0, abs=1e-9)
    assert report["coherence_gain_vs_uniform"] == pytest.approx(1.0, abs=1e-9)


def test_consistency_probes_strip_thresholds_accept_dicts_tiebreak_and_clamp_long_options():
    from types import SimpleNamespace

    from opendecision import ChoiceOption
    from opendecision.consistency import _winner_label, appended_context_robustness

    # 1. _winner_label breaks exact probability ties alphabetically, independent of dict key order.
    res_zy = SimpleNamespace(choice=None, probabilities={"z_opt": 0.5, "a_opt": 0.5})
    assert _winner_label(res_zy) == "a_opt"

    # 2. Raw dict requests with extreme thresholds (abstain_threshold=0.99, margin_threshold=0.99,
    # idk_cutoff=0.99) are normalized and stripped across all 4 choice probes.
    long_a = ChoiceOption(label="A" * 4096, description="D" * 4096)
    long_b = ChoiceOption(label="B" * 4096, description="E" * 4096)
    long_c = ChoiceOption(label="C" * 4096, description="F" * 4096, is_fallback=True)
    raw_requests = [
        {
            "state": "Ticket context.",
            "question": "Route where?",
            "choices": [long_a, long_b, long_c],
            "abstain_threshold": 0.99,
            "margin_threshold": 0.99,
            "idk_cutoff": 0.99,
        }
    ]
    pos_model = DecisionModel(backend=Positional())
    ord_rep = order_invariance(pos_model, raw_requests, permutations=2, seed=0)
    assert ord_rep["count"] == 1
    # Without stripping abstain_threshold=0.99, every permutation would abstain (None == None -> 0.0)!
    assert ord_rep["flip_rate"] == 1.0

    uni_model = DecisionModel(backend=UniformChoices())
    app_rep = appended_context_robustness(uni_model, raw_requests, seed=0)
    assert app_rep["count"] == 1
    assert app_rep["off_topic_flip_rate"] == 0.0

    clone_rep = clone_stability(uni_model, raw_requests, seed=0)
    assert clone_rep["count"] == 1
    assert clone_rep["mean_clone_mass_error"] == pytest.approx(2 / 12)

    part_rep = partition_additivity(uni_model, raw_requests, seed=0)
    assert part_rep["count"] == 1
    assert part_rep["mean_abs_gap"] == pytest.approx(1 / 6)
