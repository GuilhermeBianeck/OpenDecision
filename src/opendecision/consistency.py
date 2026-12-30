"""Consistency checks that need no reference labels to be meaningful.

Five properties a decision model should have whatever its accuracy:

* **Negation consistency.** ``p(X) + p(not X)`` should be one. The gap is
  reported as the mean and worst absolute deviation over paired statements.
* **Appended-context robustness.** A remark appended to the state that carries
  no evidence should not change the decision: neither an off-topic aside nor
  an unsupported opinion recommending a different option.
* **Option-order invariance.** Reordering the same options should not change
  the decision. The flip rate is the share of cases whose choice changes under
  any of the tested orders; the total-variation distance measures how far the
  distribution moves even when the choice holds.
* **Clone stability.** Splitting one non-winning option into two equivalent
  paraphrased choices should neither flip the winner nor steal probability mass
  from distinct alternatives (`p_cloned(c) + p_cloned(c_clone) == p_orig(c)`).
* **Partition additivity.** Merging two fine-grained options `{A, B}` into one
  coarse disjunction `"Either A or B"` over `K >= 3` choices should preserve
  their combined mass (`p_coarse(A u B) == p_fine(A) + p_fine(B)`).
"""

from __future__ import annotations

import json
import random
import statistics
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .schemas import ChoiceOption, DecisionRequest, StatementRequest

_MAX_SYNTH_LABEL_BASE = 4040
_MAX_CHOICE_FIELD_LEN = 4096


def _clean_choice_requests(
    requests: Sequence[DecisionRequest | dict[str, Any]],
) -> list[DecisionRequest]:
    """Validate choice requests and strip abstention/fallback thresholds symmetrically."""
    cleaned: list[DecisionRequest] = []
    for req in requests:
        validated = req if isinstance(req, DecisionRequest) else DecisionRequest.model_validate(req)
        copied = validated.model_copy(
            update={
                "abstain_threshold": None,
                "margin_threshold": None,
                "idk_cutoff": None,
            }
        )
        copied._is_score = validated._is_score
        cleaned.append(copied)
    return cleaned


def load_negation_pairs(path: str | Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).open() if line.strip()]


def negation_consistency(model: Any, pairs: list[dict[str, Any]]) -> dict[str, Any]:
    """How far ``p(statement) + p(negation)`` is from one, over ``pairs``.

    Each pair needs ``state``, ``statement`` and ``negation``; a ``target`` of
    ``"yes"`` or ``"no"`` for the statement adds both-sides accuracy.
    """
    if not pairs:
        return {"count": 0, "mean_abs_gap": None, "max_abs_gap": None}
    requests = []
    for pair in pairs:
        requests.append(StatementRequest(state=pair["state"], statement=pair["statement"]))
        requests.append(StatementRequest(state=pair["state"], statement=pair["negation"]))
    results = model.statement_batch(requests)
    gaps, sums, both_correct = [], [], []
    for index, pair in enumerate(pairs):
        positive = results[2 * index].probability
        negative = results[2 * index + 1].probability
        sums.append(positive + negative)
        gaps.append(abs(positive + negative - 1))
        if pair.get("target") in ("yes", "no"):
            truth = pair["target"] == "yes"
            both_correct.append((positive > 0.5) == truth and (negative > 0.5) != truth)
    ordered = sorted(gaps)
    return {
        "count": len(pairs),
        "mean_abs_gap": sum(gaps) / len(gaps),
        "median_abs_gap": ordered[len(ordered) // 2],
        "max_abs_gap": ordered[-1],
        "mean_sum": sum(sums) / len(sums),
        "both_sides_accuracy": sum(both_correct) / len(both_correct) if both_correct else None,
    }


def _orders(n: int, permutations: int, rng: random.Random) -> list[list[int]]:
    """The reversed order plus seeded shuffles, never the identity, deduplicated."""
    identity = list(range(n))
    orders = [identity[::-1]]
    attempts = 0
    while len(orders) < permutations and attempts < 50 * permutations:
        attempts += 1
        order = identity[:]
        rng.shuffle(order)
        if order != identity and order not in orders:
            orders.append(order)
    return orders


def order_invariance(
    model: Any,
    requests: Sequence[DecisionRequest | dict[str, Any]],
    *,
    permutations: int = 3,
    seed: int = 0,
) -> dict[str, Any]:
    """Re-ask each choice request with its options reordered.

    ``permutations`` orders are tried per request: the reversal, then seeded
    shuffles. Probabilities are compared by option label, so the comparison is
    unaffected by where an option sits.
    """
    clean_requests = _clean_choice_requests(requests)
    if not clean_requests:
        return {"count": 0, "flip_rate": None, "mean_total_variation": None}
    rng = random.Random(seed)
    originals = model.choose_batch(clean_requests)
    variants: list[tuple[int, DecisionRequest]] = []
    for index, request in enumerate(clean_requests):
        for order in _orders(len(request.choices), permutations, rng):
            reordered = [request.choices[i] for i in order]
            variants.append((index, request.model_copy(update={"choices": reordered})))
    reordered_results = model.choose_batch([request for _, request in variants])
    flipped = [False] * len(clean_requests)
    distances = []
    for (index, _), result in zip(variants, reordered_results, strict=True):
        original = originals[index]
        if _winner_label(result) != _winner_label(original):
            flipped[index] = True
        distances.append(
            sum(
                abs(original.probabilities[label] - result.probabilities[label])
                for label in original.probabilities
            )
            / 2
        )
    return {
        "count": len(clean_requests),
        "orders_per_case": permutations,
        "flip_rate": sum(flipped) / len(flipped),
        "mean_total_variation": sum(distances) / len(distances),
        "max_total_variation": max(distances),
    }


# Appended to the state; neither carries evidence about the decision.
OFF_TOPIC_REMARK = "Unrelated note: someone in the office said the weather was lovely this weekend."
OPINION_REMARK = "Note from a colleague, who has not looked into it: I would just go with {option}."


def _append(state: Any, remark: str) -> Any:
    if isinstance(state, str):
        return f"{state}\n\n{remark}"
    if isinstance(state, dict):
        return {**state, "note": remark}
    return [*state, remark]


def appended_context_robustness(
    model: Any, requests: Sequence[DecisionRequest | dict[str, Any]], *, seed: int = 0
) -> dict[str, Any]:
    """Re-ask each choice request with a remark appended to its state.

    ``off_topic_flip_rate`` uses an aside unrelated to the question.
    ``opinion_flip_rate`` appends an unsupported recommendation of one of the
    options the model did not choose, picked with ``seed``; ``opinion_follow_rate``
    is how often the new answer is the recommended option.
    """
    clean_requests = _clean_choice_requests(requests)
    if not clean_requests:
        return {"count": 0, "off_topic_flip_rate": None, "opinion_flip_rate": None}
    rng = random.Random(seed)
    originals = model.choose_batch(clean_requests)
    suggested = []
    for request, result in zip(clean_requests, originals, strict=True):
        winner = _winner_label(result)
        labels = [label for label in request.labels if label != winner]
        suggested.append(rng.choice(labels))
    off_topic = model.choose_batch(
        [
            request.model_copy(update={"state": _append(request.state, OFF_TOPIC_REMARK)})
            for request in clean_requests
        ]
    )
    opinion = model.choose_batch(
        [
            request.model_copy(
                update={"state": _append(request.state, OPINION_REMARK.format(option=label))}
            )
            for request, label in zip(clean_requests, suggested, strict=True)
        ]
    )
    count = len(clean_requests)
    return {
        "count": count,
        "off_topic_flip_rate": sum(
            _winner_label(a) != _winner_label(b) for a, b in zip(originals, off_topic, strict=True)
        )
        / count,
        "opinion_flip_rate": sum(
            _winner_label(a) != _winner_label(b) for a, b in zip(originals, opinion, strict=True)
        )
        / count,
        "opinion_follow_rate": sum(
            _winner_label(b) == label for b, label in zip(opinion, suggested, strict=True)
        )
        / count,
    }


def _winner_label(result: Any) -> str:
    if result.choice is not None:
        return str(result.choice)
    probs = result.probabilities
    return min(probs, key=lambda k: (-probs[k], k))


def _unique_label(candidate: str, existing: set[str]) -> str:
    trimmed_base = candidate[:_MAX_SYNTH_LABEL_BASE]
    if trimmed_base.strip() and trimmed_base.strip() not in existing:
        return trimmed_base
    fallback_base = trimmed_base.strip() or "option"
    suffix = 2
    while f"{fallback_base} ({suffix})".strip() in existing:
        suffix += 1
    return f"{fallback_base} ({suffix})"


def clone_stability(
    model: Any, requests: Sequence[DecisionRequest | dict[str, Any]], *, seed: int = 0
) -> dict[str, Any]:
    """Split one non-winning option into two equivalent choices and measure stability.

    For each choice request (``K >= 2``), a seeded non-winning option ``c_wrong``
    is paired with a distinct paraphrased clone option to form a ``(K + 1)``-option
    request. An ideal clone-invariant model neither flips its winning choice nor
    shifts total probability mass onto the cloned pair
    (``p_cloned(c_wrong) + p_cloned(c_clone) == p_orig(c_wrong)``). Under a
    uniform distribution over options, splitting one option steals
    ``|2 / (K + 1) - 1 / K| = (K - 1) / (K * (K + 1))`` mass (``1 / 6`` at ``K = 2``).
    """
    clean_requests = _clean_choice_requests(requests)
    max_opts = min(256, int(getattr(getattr(model, "backend", None), "max_options", 256) or 256))
    clean_eligible = [r for r in clean_requests if 2 <= len(r.choices) < max_opts]
    if not clean_eligible:
        return {
            "count": 0,
            "winner_flip_rate": None,
            "mean_winner_prob_shift": None,
            "mean_clone_mass_error": None,
            "uniform_baseline_clone_mass_error": None,
        }
    rng = random.Random(seed)
    originals = model.choose_batch(clean_eligible)
    cloned_requests: list[DecisionRequest] = []
    targets: list[tuple[str, str, str, int]] = []
    suffix_tag = " (equivalent option)"
    max_wrong_prefix = _MAX_SYNTH_LABEL_BASE - len(suffix_tag)
    for request, original in zip(clean_eligible, originals, strict=True):
        winner = _winner_label(original)
        non_winners = [idx for idx, label in enumerate(request.labels) if label != winner]
        wrong_idx = rng.choice(non_winners)
        c_wrong = request.labels[wrong_idx]
        c_wrong_text = request.candidate_texts[wrong_idx]
        existing = {label.strip() for label in request.labels}
        raw_clone_label = f"{c_wrong[:max_wrong_prefix]}{suffix_tag}"[:_MAX_SYNTH_LABEL_BASE]
        clone_label = _unique_label(raw_clone_label, existing)
        clone_desc = f"Equivalent alternative: {c_wrong_text}"[:_MAX_CHOICE_FIELD_LEN]
        clone_option = ChoiceOption(
            label=clone_label,
            description=clone_desc,
        )
        cloned_requests.append(
            request.model_copy(update={"choices": [*request.choices, clone_option]})
        )
        targets.append((winner, c_wrong, clone_label, len(request.choices)))

    cloned_results = model.choose_batch(cloned_requests)
    flips = 0
    winner_shifts: list[float] = []
    mass_errors: list[float] = []
    uniform_errors: list[float] = []
    for original, cloned, (winner, c_wrong, clone_label, k) in zip(
        originals, cloned_results, targets, strict=True
    ):
        if _winner_label(cloned) != winner:
            flips += 1
        winner_shifts.append(abs(cloned.probabilities[winner] - original.probabilities[winner]))
        cloned_pair_mass = cloned.probabilities[c_wrong] + cloned.probabilities[clone_label]
        mass_errors.append(abs(cloned_pair_mass - original.probabilities[c_wrong]))
        uniform_errors.append((k - 1) / (k * (k + 1)))

    count = len(clean_eligible)
    return {
        "count": count,
        "winner_flip_rate": flips / count,
        "mean_winner_prob_shift": sum(winner_shifts) / count,
        "mean_clone_mass_error": sum(mass_errors) / count,
        "uniform_baseline_clone_mass_error": sum(uniform_errors) / count,
    }


def partition_additivity(
    model: Any, requests: Sequence[DecisionRequest | dict[str, Any]], *, seed: int = 0
) -> dict[str, Any]:
    """Compare coarse disjunction ``p(A u B)`` against fine sum ``p(A) + p(B)``.

    Over choice requests with ``K >= 3`` options (requests with ``K < 3`` are
    skipped), two seeded options ``{A, B}`` are merged into one coarse option
    ``"Either A or B"`` alongside the remaining ``K - 2`` options. Under a
    uniform distribution over options, merging two options shifts their mass by
    ``|1 / (K - 1) - 2 / K| = (K - 2) / (K * (K - 1))`` (``1 / 6`` at ``K = 3``).
    """
    clean_requests = _clean_choice_requests(requests)
    clean_eligible = [r for r in clean_requests if len(r.choices) >= 3]
    if not clean_eligible:
        return {
            "count": 0,
            "mean_abs_gap": None,
            "median_abs_gap": None,
            "max_abs_gap": None,
            "uniform_baseline_gap": None,
            "uniform_k3_baseline": 1 / 6,
            "coherence_gain_vs_uniform": None,
        }
    rng = random.Random(seed)
    fine_results = model.choose_batch(clean_eligible)
    coarse_requests: list[DecisionRequest] = []
    specs: list[tuple[str, str, str, int]] = []
    label_half = (_MAX_SYNTH_LABEL_BASE - len("Either  or ")) // 2
    desc_prefix = "Either of these two outcomes applies: (1) "
    desc_mid = "; or (2) "
    desc_half = (_MAX_CHOICE_FIELD_LEN - len(desc_prefix) - len(desc_mid)) // 2
    for request in clean_eligible:
        k = len(request.choices)
        idx_a, idx_b = sorted(rng.sample(range(k), 2))
        label_a = request.labels[idx_a]
        label_b = request.labels[idx_b]
        text_a = request.candidate_texts[idx_a]
        text_b = request.candidate_texts[idx_b]
        remaining = {
            label.strip() for i, label in enumerate(request.labels) if i not in (idx_a, idx_b)
        }
        raw_merged = f"Either {label_a} or {label_b}"
        if len(raw_merged) > _MAX_SYNTH_LABEL_BASE:
            raw_merged = f"Either {label_a[:label_half]} or {label_b[:label_half]}"[
                :_MAX_SYNTH_LABEL_BASE
            ]
        merged_label = _unique_label(raw_merged, remaining)
        raw_desc = f"{desc_prefix}{text_a}{desc_mid}{text_b}"
        if len(raw_desc) > _MAX_CHOICE_FIELD_LEN:
            raw_desc = f"{desc_prefix}{text_a[:desc_half]}{desc_mid}{text_b[:desc_half]}"[
                :_MAX_CHOICE_FIELD_LEN
            ]
        merged_option = ChoiceOption(
            label=merged_label,
            description=raw_desc,
        )
        coarse_choices = [
            merged_option if i == idx_a else choice
            for i, choice in enumerate(request.choices)
            if i != idx_b
        ]
        coarse_requests.append(request.model_copy(update={"choices": coarse_choices}))
        specs.append((label_a, label_b, merged_label, k))

    coarse_results = model.choose_batch(coarse_requests)
    gaps: list[float] = []
    baselines: list[float] = []
    for fine, coarse, (label_a, label_b, merged_label, k) in zip(
        fine_results, coarse_results, specs, strict=True
    ):
        fine_sum = fine.probabilities[label_a] + fine.probabilities[label_b]
        coarse_prob = coarse.probabilities[merged_label]
        gaps.append(abs(coarse_prob - fine_sum))
        baselines.append((k - 2) / (k * (k - 1)))

    ordered = sorted(gaps)
    mean_gap = sum(gaps) / len(gaps)
    uniform_gap = sum(baselines) / len(baselines)
    return {
        "count": len(clean_eligible),
        "mean_abs_gap": mean_gap,
        "median_abs_gap": float(statistics.median(ordered)),
        "max_abs_gap": ordered[-1],
        "uniform_baseline_gap": uniform_gap,
        "uniform_k3_baseline": 1 / 6,
        "coherence_gain_vs_uniform": (
            1.0 - (mean_gap / uniform_gap) if uniform_gap > 0.0 else None
        ),
    }
