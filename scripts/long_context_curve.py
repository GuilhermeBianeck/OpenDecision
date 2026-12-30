"""Measure accuracy and latency as the state grows from 2k to 64k tokens.

Each probe is a labelled test-split choice case whose state is hidden inside
filler: numbered archive notes about office logistics that say nothing about
any decision. The case's own state sits at a seeded position (start, middle or
end), so the model must find it as well as answer it. The same cases are used
at every length, so the curve isolates the effect of length and truncation.

    python scripts/long_context_curve.py --model lightning \\
        --output benchmarks/reports/long-context/lightning.json

Run one model at a time: the 16k–64k probes need several gigabytes.
"""

from __future__ import annotations

import argparse
import bisect
import functools
import json
import random
import statistics
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from opendecision import DecisionModel
from opendecision.backends.catalog import MODEL_SPECS
from opendecision.benchmark import load_dataset
from opendecision.registry import _resolve_name, default_model

ROOT = Path(__file__).resolve().parents[1]
LENGTHS = (2_048, 8_192, 16_384, 32_768, 65_536)
SUBJECTS = (
    "the quarterly offsite",
    "the printer on the third floor",
    "the parking rota",
    "the kitchen rota",
    "the new badge readers",
    "the coffee supplier",
    "the window cleaning",
    "the plant watering",
    "the meeting room bookings",
    "the lift maintenance",
    "the recycling bins",
    "the summer party",
)
VERBS = (
    "was discussed briefly",
    "was postponed to next month",
    "was confirmed without changes",
    "needs a volunteer",
    "was moved to the shared calendar",
    "had no updates",
)

_FILLER_TABLES: dict[int, tuple[Any, list[str], list[int]]] = {}


@functools.lru_cache(maxsize=8192)
def filler(index: int) -> str:
    rng = random.Random(index)
    return (
        f"Archive note {index}: {rng.choice(SUBJECTS)} {rng.choice(VERBS)}; "
        f"{rng.choice(SUBJECTS)} {rng.choice(VERBS)}."
    )


def _filler_notes_for_budget(budget: int, count_tokens: Callable[[str], int]) -> list[str]:
    """Return the exact prefix of ``filler(0..k-1)`` reaching ``budget`` tokens."""
    if budget <= 0:
        return []
    key = id(count_tokens)
    cached = _FILLER_TABLES.get(key)
    if cached is None or cached[0] != count_tokens:
        if len(_FILLER_TABLES) >= 8:
            _FILLER_TABLES.clear()
        notes: list[str] = []
        cumulative: list[int] = [0]
        _FILLER_TABLES[key] = (count_tokens, notes, cumulative)
    else:
        _, notes, cumulative = cached

    while cumulative[-1] < budget:
        note = filler(len(notes))
        notes.append(note)
        cumulative.append(cumulative[-1] + count_tokens(note) + 1)

    take = bisect.bisect_left(cumulative, budget)
    return notes[:take]


def embed(state: str, tokens: int, count_tokens: Callable[[str], int], position: str) -> str:
    """Surround ``state`` with filler until the whole text is about ``tokens`` long."""
    budget = tokens - count_tokens(state) - 256  # room for question and options
    notes = _filler_notes_for_budget(budget, count_tokens)
    cut = {"start": 0, "middle": len(notes) // 2, "end": len(notes)}[position]
    return "\n".join([*notes[:cut], state, *notes[cut:]])


def resolve_max_length(
    model_name: str,
    lengths: Sequence[int],
    max_length: int | None = None,
    device: str = "auto",
) -> int | None:
    """Clamp ``max(lengths)`` to the backend's audited ``context_limit`` when omitted."""
    if max_length is not None:
        return max_length
    if not lengths:
        return None
    resolved = default_model(device) if model_name == "auto" else _resolve_name(model_name, device)
    spec = MODEL_SPECS.get(resolved)
    if spec is None or "context_limit" not in spec:
        return None
    return min(max(lengths), int(spec["context_limit"]))


def save(report: dict[str, Any], output: Path) -> None:
    try:  # MLX backends: peak GPU memory so far
        import mlx.core as mx

        report["peak_memory_bytes"] = mx.get_peak_memory()
    except ImportError:
        pass
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [row["latency_ms"] for row in rows]
    return {
        "accuracy": sum(row["correct"] for row in rows) / len(rows),
        "by_position": {
            position: statistics.mean(r["correct"] for r in rows if r["position"] == position)
            for position in ("start", "middle", "end")
            if any(r["position"] == position for r in rows)
        },
        "mean_state_tokens": statistics.mean(row["state_tokens"] for row in rows),
        "truncated_count": sum(bool(r.get("truncated")) for r in rows),
        "latency_ms": {"p50": statistics.median(latencies), "max": max(latencies)},
        "rows": rows,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--cases", type=int, default=36)
    parser.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Model max_length (default: min(max(lengths), model context_limit))",
    )
    parser.add_argument(
        "--truncation",
        default="head_tail",
        choices=("head_tail", "prefix", "error"),
        help="Truncation policy when state exceeds max_length (default: head_tail)",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--resume", action="store_true", help="Keep the probes already in --output and continue"
    )
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    lengths = [int(value) for value in args.lengths.split(",")]
    cases = [
        case
        for case in load_dataset(ROOT / "benchmarks" / "datasets" / "core.jsonl")
        if case.split == "test"
        and case.kind == "choice"
        and case.variant == "base"
        and case.family in {"objective", "agent_control"}
        and case.target is not None
    ]
    rng = random.Random(args.seed)
    cases = rng.sample(cases, min(args.cases, len(cases)))
    positions = [("start", "middle", "end")[i % 3] for i in range(len(cases))]

    effective_max_length = resolve_max_length(args.model, lengths, args.max_length)
    model = DecisionModel(
        args.model,
        max_length=effective_max_length,
        truncation=args.truncation,
    )
    report: dict[str, Any] = {
        "model": args.model,
        "model_id": model.backend.model_id,
        "revision": model.backend.revision,
        "max_length": model.max_length,
        "truncation": model.truncation,
        "cases": len(cases),
        "seed": args.seed,
        "lengths": {},
    }
    if args.resume and args.output.exists():
        loaded = json.loads(args.output.read_text())
        report["lengths"] = loaded.get("lengths", {})
    count = getattr(model.backend, "count_tokens", None) or (lambda text: len(text.split()))
    for length in lengths:
        rows = list(report["lengths"].get(str(length), {}).get("rows", []))
        done = {row["id"] for row in rows}
        for case, position in zip(cases, positions):
            if case.id in done:
                continue
            state = embed(case.state, length, count, position)
            started = time.perf_counter()
            result = model.choose(state=state, question=case.question, choices=case.choices)
            rows.append(
                {
                    "id": case.id,
                    "position": position,
                    "state_tokens": count(state),
                    "truncated": bool(result.metadata.get("truncated", False)),
                    "correct": result.choice == case.target,
                    "top_probability": result.top_probability,
                    "latency_ms": (time.perf_counter() - started) * 1000,
                }
            )
            report["lengths"][str(length)] = summarize(rows)
            # Saved after every probe, so a run stopped for memory keeps what finished.
            save(report, args.output)
        summary = report["lengths"][str(length)]
        print(
            f"{args.model} {length} ({model.truncation}, max_length={model.max_length}): "
            f"accuracy {summary['accuracy']:.3f} over {len(rows)}, "
            f"by_position={summary['by_position']}, "
            f"p50 {summary['latency_ms']['p50']:.0f} ms",
            flush=True,
        )


if __name__ == "__main__":
    main()
