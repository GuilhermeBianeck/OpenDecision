"""Command-line interface for explicit downloads and otherwise offline inference."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from opendecision import __version__


def _json_default(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _print(value: Any) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=_json_default))


def _parse_order_averaging(raw: str) -> int | str:
    normalized = raw.strip().lower()
    if normalized == "auto":
        return "auto"
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"invalid --order-averaging value {raw!r}: expected a positive integer or 'auto'"
        ) from exc
    if value < 1:
        raise argparse.ArgumentTypeError(
            f"invalid --order-averaging value {raw!r}: must be >= 1 or 'auto'"
        )
    return value


def _model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model",
        default=None,
        help="Model tier or registered model (default: auto; lightning on Apple silicon)",
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Select the backend measured best for this question shape; see 'opendecision tasks'",
    )
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument(
        "--calibration",
        help="Matching calibration profile JSON, or 'none' to skip a backend's shipped profile",
    )
    parser.add_argument("--batch-size", type=int, default=32, help="Candidate microbatch size")
    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Maximum tokenized input length (default: model context, capped at 2048)",
    )
    parser.add_argument("--template", default="default", choices=("default", "short"))
    parser.add_argument(
        "--truncation",
        default="head_tail",
        choices=("head_tail", "prefix", "error"),
        help="Long-state policy when input exceeds max_length (default: head_tail)",
    )
    parser.add_argument(
        "--order-averaging",
        type=_parse_order_averaging,
        default=1,
        metavar="K|auto",
        help=(
            "Decoder backends: average scores over K balanced option orders, or 'auto' for "
            "margin-gated 2-pass reversal when Pass-1 confidence < --order-cutoff (default 1)"
        ),
    )
    parser.add_argument(
        "--order-cutoff",
        type=float,
        default=None,
        metavar="M",
        help=(
            "Top-two probability margin cutoff M in (0, 1] below which --order-averaging auto "
            "evaluates a reversed-option second pass (default: 0.35)"
        ),
    )
    parser.add_argument(
        "--reread-below",
        type=float,
        default=None,
        metavar="P",
        help=(
            "Decoder backends: re-read prompt twice and average probabilities when "
            "first-pass top probability is below P (0 disables)"
        ),
    )
    parser.add_argument(
        "--reread-max-tokens",
        type=int,
        default=None,
        metavar="N",
        help="Maximum first-pass prompt tokens eligible for conditional re-read (default: 2000)",
    )
    parser.add_argument(
        "--image-reread-below",
        type=float,
        default=None,
        metavar="P",
        help=(
            "Vision backends: re-read images at 3.28 MP and average probabilities when "
            "first-pass top probability is below P (default: 0.80 on lightning_vision; 0 disables)"
        ),
    )
    parser.add_argument(
        "--precision",
        default=None,
        choices=("float32", "float16", "bfloat16"),
        help="Default: bfloat16 on a GPU, float32 on CPU",
    )


def _request_options(
    parser: argparse.ArgumentParser, *, candidates: str | None = "choices"
) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--state", help="Context text (use --state-file for large or private input)"
    )
    source.add_argument(
        "--state-file", type=Path, help="UTF-8 context file; '-' reads standard input"
    )
    source.add_argument(
        "--state-json",
        type=Path,
        help="JSON file holding a record (object) or list of texts to use as the state",
    )
    parser.add_argument("--question", required=True)
    choices = candidates is not None
    if candidates == "choices":
        options = parser.add_mutually_exclusive_group(required=True)
        options.add_argument("--choices", nargs="+", help="Candidate labels")
        options.add_argument(
            "--choices-json",
            type=Path,
            help="JSON file: a list of labels or of {label, description, not_for, examples}",
        )
    elif candidates == "levels":
        parser.add_argument(
            "--levels", nargs="+", required=True, help="Rubric levels from lowest to highest"
        )
    if choices:
        parser.add_argument("--raw-scores", action="store_true")
    parser.add_argument("--abstain-threshold", type=float, help="Minimum top probability")
    parser.add_argument("--margin-threshold", type=float, help="Minimum top-two probability margin")
    if candidates == "choices":
        parser.add_argument(
            "--idk-cutoff",
            type=float,
            help="Select fallback choice when top non-fallback probability is below this",
        )
    if not choices:
        parser.add_argument(
            "--unsupported-threshold",
            type=float,
            help="Abstain when p(state settles neither way) exceeds this; NLI backends only",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="opendecision",
        description="Local decision scoring. Downloads only happen with the explicit pull command.",
    )
    parser.add_argument("--version", action="version", version=f"OpenDecision {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("models", help="List pinned model identities and licenses")
    pull = commands.add_parser("pull", help="Download and smoke-test a model (requires network)")
    pull.add_argument("name", nargs="?", default="base")
    pull.add_argument("--device", default="auto", choices=("cpu", "mps", "cuda", "auto"))
    commands.add_parser("doctor", help="Inspect local hardware and optional runtimes")
    commands.add_parser(
        "tasks", help="Show which backend was measured best for each question shape"
    )
    for name in ("decide", "rank", "boolean", "score"):
        command = commands.add_parser(name, help=f"Run local {name} inference")
        _model_options(command)
        _request_options(
            command,
            candidates=None if name == "boolean" else "levels" if name == "score" else "choices",
        )
    ask = commands.add_parser("ask", help="Answer several typed questions about one state")
    _model_options(ask)
    source = ask.add_mutually_exclusive_group(required=True)
    source.add_argument("--state", help="Context text")
    source.add_argument("--state-file", type=Path, help="UTF-8 context file; '-' reads stdin")
    source.add_argument("--state-json", type=Path, help="JSON record or list of texts")
    ask.add_argument(
        "--questions-json",
        type=Path,
        required=True,
        help='JSON object of id -> {"type": "choice"|"boolean"|"score", ...}',
    )
    serve = commands.add_parser("serve", help="Start the local HTTP server")
    _model_options(serve)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", default=8042, type=int)
    serve.add_argument("--max-concurrency", default=4, type=int)
    benchmark = commands.add_parser(
        "benchmark", help="Evaluate a labeled dataset and save a report"
    )
    _model_options(benchmark)
    benchmark.add_argument("--models", help="Comma-separated local:base,local:smart,gemini[:model]")
    benchmark.add_argument("--dataset", type=Path, default=Path("benchmarks/datasets/core.jsonl"))
    benchmark.add_argument("--output", type=Path, default=Path("benchmarks/reports/latest"))
    benchmark.add_argument("--split", default="test", choices=("calibration", "validation", "test"))
    benchmark.add_argument("--limit", type=int)
    benchmark.add_argument("--robustness", action="store_true")
    benchmark.add_argument("--request-batch-size", type=int, default=1)
    benchmark.add_argument(
        "--abstain-threshold",
        type=float,
        help="Symmetric top-probability abstention threshold applied across all cases",
    )
    benchmark.add_argument(
        "--margin-threshold",
        type=float,
        help="Symmetric top-two margin threshold applied across all cases",
    )
    benchmark.add_argument(
        "--idk-cutoff",
        type=float,
        help="Symmetric fallback cutoff over renormalized non-fallback choice probabilities",
    )
    benchmark.add_argument(
        "--fallback-choice",
        help="Symmetric explicit ChoiceOption(is_fallback=True) label appended to choice cases",
    )
    benchmark.add_argument(
        "--empirical-cutoffs",
        action="store_true",
        help="Apply the loaded calibration profile's per-K empirical validation cutoffs symmetrically",
    )
    consistency = commands.add_parser(
        "consistency",
        help=(
            "Measure negation consistency, option-order invariance, appended-context "
            "robustness, clone stability and partition additivity"
        ),
    )
    _model_options(consistency)
    consistency.add_argument(
        "--pairs", type=Path, default=Path("benchmarks/datasets/negation_pairs.jsonl")
    )
    consistency.add_argument("--dataset", type=Path, default=Path("benchmarks/datasets/core.jsonl"))
    consistency.add_argument(
        "--split", default="test", choices=("calibration", "validation", "test", "all")
    )
    consistency.add_argument("--permutations", type=int, default=3)
    consistency.add_argument("--seed", type=int, default=0)
    consistency.add_argument("--output", type=Path, help="Write the report as JSON here")
    calibrate = commands.add_parser(
        "calibrate", help="Fit temperature using only the calibration split"
    )
    _model_options(calibrate)
    calibrate.add_argument("--dataset", type=Path, required=True)
    calibrate.add_argument("--output", type=Path, required=True)
    calibrate.add_argument(
        "--pooled",
        action="store_true",
        help="Fit one temperature for every candidate count instead of one per count",
    )
    calibrate.add_argument(
        "--min-rows-per-count",
        type=int,
        default=25,
        help="Candidate counts with fewer calibration rows fall back to the pooled temperature",
    )
    calibrate.add_argument(
        "--no-validation",
        action="store_true",
        help="Skip scoring the validation split; the report then shows no held-out effect",
    )
    calibrate.add_argument(
        "--include-train",
        action="store_true",
        help=(
            "Include the non-test train split alongside calibration when fitting "
            "pretrained zero-shot checkpoints"
        ),
    )
    calibrate.add_argument(
        "--target-risk",
        type=float,
        default=None,
        metavar="ALPHA",
        help=(
            "Opt-in finite-sample conditional selective error target P(error | answered) <= ALPHA "
            "via downward fixed-sequence Learn-Then-Test (requires --iid and held-out validation)"
        ),
    )
    calibrate.add_argument(
        "--delta",
        type=float,
        default=0.05,
        help="Family-wise error level for --target-risk LTT certification (default: 0.05)",
    )
    calibrate.add_argument(
        "--iid",
        action="store_true",
        help="Assert held-out validation rows are independent and identically distributed for LTT",
    )
    calibrate.add_argument(
        "--ltt-metric",
        default="abstain_threshold",
        choices=("abstain_threshold", "margin_threshold"),
        help="Confidence statistic certified by --target-risk LTT (default: abstain_threshold)",
    )
    return parser


def _profile(value: str | None) -> Any:
    """None uses a backend's shipped profile, 'none' disables it, a path loads one."""
    from opendecision.calibration import CalibrationProfile

    if value is None:
        return None
    if value == "none":
        return False
    return CalibrationProfile.load(value)


def _load_model(args: argparse.Namespace, *, name: str | None = None):
    from opendecision import DecisionModel

    profile = _profile(args.calibration)
    chosen = name or args.model
    if chosen is not None and getattr(args, "task", None):
        raise ValueError("Pass either --model or --task, not both")
    extra: dict[str, Any] = (
        {"permutations": args.order_averaging} if args.order_averaging != 1 else {}
    )
    if getattr(args, "order_cutoff", None) is not None:
        extra["order_cutoff"] = args.order_cutoff
    if getattr(args, "reread_below", None) is not None:
        extra["reread_below"] = args.reread_below
    if getattr(args, "reread_max_tokens", None) is not None:
        extra["reread_max_tokens"] = args.reread_max_tokens
    if getattr(args, "image_reread_below", None) is not None:
        extra["image_reread_below"] = args.image_reread_below
    return DecisionModel(
        chosen,
        task=None if chosen is not None else getattr(args, "task", None),
        device=args.device,
        calibration=profile,
        batch_size=args.batch_size,
        **extra,
        max_length=args.max_length,
        template=args.template,
        truncation=getattr(args, "truncation", "head_tail"),
        precision=args.precision,
    )


def _state(args: argparse.Namespace) -> Any:
    if args.state is not None:
        return args.state
    if getattr(args, "state_json", None) is not None:
        loaded = json.loads(args.state_json.read_text(encoding="utf-8"))
        if not isinstance(loaded, (dict, list)):
            raise ValueError("--state-json must contain a JSON object or a list of texts")
        return loaded
    if str(args.state_file) == "-":
        return sys.stdin.read()
    return args.state_file.read_text(encoding="utf-8")


def _choices(args: argparse.Namespace) -> list[Any]:
    if args.choices is not None:
        return args.choices
    loaded = json.loads(args.choices_json.read_text(encoding="utf-8"))
    if not isinstance(loaded, list):
        raise ValueError("--choices-json must contain a JSON list")
    return loaded


def doctor() -> dict[str, Any]:
    """Inspect local runtime availability without downloading any model."""
    from opendecision import memory
    from opendecision.registry import default_model

    report: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "ram_gib": None,
        "memory": None,
        "torch": None,
        "mps_available": False,
        "cuda_available": False,
        "onnxruntime_available": importlib.util.find_spec("onnxruntime") is not None,
        "recommended_device": "cpu",
        "recommended_precision": "float32",
        "recommended_backend": "largha",
        "recommendation": "Install opendecision[inference] for real model inference.",
    }
    try:
        import psutil

        report["ram_gib"] = round(psutil.virtual_memory().total / 1024**3, 2)
    except ImportError:
        try:
            report["ram_gib"] = round(
                os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 1024**3, 2
            )
        except (ValueError, OSError, AttributeError):
            if platform.system() == "Darwin":
                try:
                    report["ram_gib"] = round(
                        int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True))
                        / 1024**3,
                        2,
                    )
                except (OSError, ValueError, subprocess.CalledProcessError):
                    pass
    if importlib.util.find_spec("torch") is not None:
        try:
            import torch

            report["torch"] = torch.__version__
            report["mps_available"] = bool(torch.backends.mps.is_available())
            report["cuda_available"] = bool(torch.cuda.is_available())
            if report["cuda_available"]:
                report["recommended_device"] = "cuda"
            elif report["mps_available"]:
                report["recommended_device"] = "mps"
            from opendecision.backends.transformers import default_precision

            report["recommended_precision"] = default_precision(report["recommended_device"])
        except (ImportError, OSError, RuntimeError) as error:
            report["torch_error"] = str(error)

    mem_snap = memory.memory_snapshot(report["recommended_device"])
    report["memory"] = mem_snap
    if report["ram_gib"] is None and mem_snap.get("total_bytes") is not None:
        report["ram_gib"] = round(int(mem_snap["total_bytes"]) / 1024**3, 2)

    rec_backend = default_model(report["recommended_device"])
    report["recommended_backend"] = rec_backend
    if rec_backend in {"lightning", "saif", "qwen35", "qwen35_4b", "lightning_vision"}:
        report["recommended_precision"] = "q4"
    if report["torch"] is not None or importlib.util.find_spec("mlx") is not None:
        report["recommendation"] = (
            f"Start with {rec_backend}; device='auto' selects CUDA, then MPS, then CPU."
        )
    return report


def _benchmark(args: argparse.Namespace) -> dict[str, Any]:
    from opendecision.benchmark import load_dataset, run_benchmark, write_report

    cases = load_dataset(args.dataset)
    names = [part.strip() for part in (args.models or f"local:{args.model or 'base'}").split(",")]
    if not names or any(not name for name in names):
        raise ValueError("--models must contain nonempty model names")
    reports: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for name in names:
        if name.startswith("local:"):
            engine = _load_model(args, name=name.removeprefix("local:"))
        elif name == "gemini" or name.startswith("gemini:"):
            from opendecision.external import ExternalUnavailable, create_external_model

            try:
                engine = create_external_model(name)
            except ExternalUnavailable as error:
                skipped.append({"model": name, "reason": str(error)})
                continue
        else:
            raise ValueError(f"Unknown provider {name!r}; use local:<model> or gemini[:model]")
        report = run_benchmark(
            engine,
            cases,
            batch_size=args.request_batch_size,
            split=args.split,
            limit=args.limit,
            robustness=args.robustness,
            abstain_threshold=args.abstain_threshold,
            margin_threshold=args.margin_threshold,
            idk_cutoff=args.idk_cutoff,
            fallback_option=args.fallback_choice,
            use_empirical_cutoffs=args.empirical_cutoffs,
        )
        output = args.output
        if len(names) > 1:
            safe_name = re.sub(r"[^a-zA-Z0-9_-]", "-", name)
            output = output.with_name(f"{output.stem}-{safe_name}")
        reports.append({"model": name, "files": write_report(report, output)})
    return {"reports": reports, "skipped": skipped}


def _consistency(args: argparse.Namespace) -> dict[str, Any]:
    from opendecision.benchmark import load_dataset
    from opendecision.consistency import (
        appended_context_robustness,
        clone_stability,
        load_negation_pairs,
        negation_consistency,
        order_invariance,
        partition_additivity,
    )

    engine = _load_model(args)
    keep = (lambda split: True) if args.split == "all" else (lambda split: split == args.split)
    pairs = [pair for pair in load_negation_pairs(args.pairs) if keep(pair["split"])]
    choices = [
        case.to_request().model_copy(
            update={
                "abstain_threshold": None,
                "margin_threshold": None,
                "idk_cutoff": None,
            }
        )
        for case in load_dataset(args.dataset)
        if case.kind == "choice" and case.variant == "base" and keep(case.split)
    ]
    report = {
        "model": engine.backend.model_id,
        "split": args.split,
        "negation": negation_consistency(engine, pairs),
        "choice_order": order_invariance(
            engine, choices, permutations=args.permutations, seed=args.seed
        ),
        "appended_context": appended_context_robustness(engine, choices, seed=args.seed),
        "clone_stability": clone_stability(engine, choices, seed=args.seed),
        "partition_additivity": partition_additivity(engine, choices, seed=args.seed),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def _calibration_primitives(
    engine: Any, cases: list[Any]
) -> dict[str, tuple[list[list[float]], list[int], list[str], list[str]]]:
    """Score labeled choice, statement, and ordinal score cases separately by primitive."""
    from opendecision.schemas import DecisionRequest, StatementRequest

    choice_cases = [c for c in cases if c.kind == "choice"]
    boolean_cases = [c for c in cases if c.kind == "boolean"]
    score_cases = [c for c in cases if c.kind == "score"]

    choice_rows: list[list[float]] = []
    choice_targets: list[int] = []
    for offset in range(0, len(choice_cases), 32):
        chunk = choice_cases[offset : offset + 32]
        raw_rows = engine.backend.score_batch(
            [
                DecisionRequest(
                    state=case.state,
                    question=case.question,
                    choices=case.choices,
                )
                for case in chunk
            ]
        )
        for case, row in zip(chunk, raw_rows):
            choice_rows.append([float(v) for v in row])
            choice_targets.append(case.choices.index(case.target))

    stmt_rows: list[list[float]] = []
    stmt_targets: list[int] = []
    for offset in range(0, len(boolean_cases), 32):
        chunk = boolean_cases[offset : offset + 32]
        if engine.supports_statements:
            raw_rows = engine.backend.score_statements(
                [StatementRequest(state=case.state, statement=case.statement) for case in chunk]
            )
            for case, row in zip(chunk, raw_rows):
                entailment, _, contradiction = row
                stmt_rows.append([float(entailment), float(contradiction)])
                stmt_targets.append(0 if case.target == "yes" else 1)
        else:
            raw_rows = engine.backend.score_batch(
                [
                    DecisionRequest(
                        state=case.state,
                        question=case.statement,
                        choices=["yes", "no"],
                    )
                    for case in chunk
                ]
            )
            for case, row in zip(chunk, raw_rows):
                stmt_rows.append([float(row[0]), float(row[1])])
                stmt_targets.append(0 if case.target == "yes" else 1)

    ord_rows: list[list[float]] = []
    ord_targets: list[int] = []
    for offset in range(0, len(score_cases), 32):
        chunk = score_cases[offset : offset + 32]
        reqs: list[DecisionRequest] = []
        for case in chunk:
            req = DecisionRequest(
                state=case.state,
                question=case.question,
                choices=case.levels,
            )
            req._is_score = True
            reqs.append(req)
        raw_rows = engine.backend.score_batch(reqs)
        for case, row in zip(chunk, raw_rows):
            ord_rows.append([float(v) for v in row])
            ord_targets.append(int(case.target_level))

    return {
        "choice": (
            choice_rows,
            choice_targets,
            [c.group_id for c in choice_cases],
            [c.base_id or c.id for c in choice_cases],
        ),
        "statement": (
            stmt_rows,
            stmt_targets,
            [c.group_id for c in boolean_cases],
            [c.base_id or c.id for c in boolean_cases],
        ),
        "score": (
            ord_rows,
            ord_targets,
            [c.group_id for c in score_cases],
            [c.base_id or c.id for c in score_cases],
        ),
    }


def _measure_slice(scores: list[list[float]], targets: list[int], transform: Any) -> dict[str, Any]:
    from opendecision.metrics import classification_metrics

    records = []
    for row, target in zip(scores, targets):
        probs = transform(row)
        records.append(
            {
                "target": str(target),
                "probabilities": {str(i): p for i, p in enumerate(probs)},
                "choice": str(max(range(len(probs)), key=lambda i: probs[i])),
                "confidence": 0.0,
                "abstained": False,
            }
        )
    metrics = classification_metrics(records)
    return {
        key: metrics[key]
        for key in ("count", "accuracy", "ece", "negative_log_likelihood", "brier_score")
    }


def _held_out_effect(
    profile: Any,
    primitives: dict[str, tuple[list[list[float]], list[int], list[str], list[str]]],
) -> dict[str, Any]:
    """Calibration metrics on held-out validation rows across decoupled primitives."""
    from opendecision.confidence import softmax
    from opendecision.metrics import classification_metrics

    transforms = {
        "choice": profile.transform,
        "statement": profile.transform_statement,
        "score": profile.transform_score,
    }
    by_primitive: dict[str, Any] = {}
    before_records: list[dict[str, Any]] = []
    after_records: list[dict[str, Any]] = []
    for name in ("choice", "statement", "score"):
        rows, targets, _, _ = primitives[name]
        if not rows:
            continue
        by_primitive[name] = {
            "before": _measure_slice(rows, targets, softmax),
            "after": _measure_slice(rows, targets, transforms[name]),
        }
        for row, target in zip(rows, targets):
            raw_probs = softmax(row)
            cal_probs = transforms[name](row)
            before_records.append(
                {
                    "target": str(target),
                    "probabilities": {str(i): p for i, p in enumerate(raw_probs)},
                    "choice": str(max(range(len(raw_probs)), key=lambda i: raw_probs[i])),
                    "confidence": 0.0,
                    "abstained": False,
                }
            )
            after_records.append(
                {
                    "target": str(target),
                    "probabilities": {str(i): p for i, p in enumerate(cal_probs)},
                    "choice": str(max(range(len(cal_probs)), key=lambda i: cal_probs[i])),
                    "confidence": 0.0,
                    "abstained": False,
                }
            )

    def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
        metrics = classification_metrics(records)
        return {
            key: metrics[key]
            for key in ("count", "accuracy", "ece", "negative_log_likelihood", "brier_score")
        }

    return {
        "before": summarize(before_records),
        "after": summarize(after_records),
        "by_primitive": by_primitive,
        "note": "Temperature scaling never changes candidate ordering, so accuracy is identical.",
    }


def _calibrate(args: argparse.Namespace) -> dict[str, Any]:
    from opendecision.benchmark import load_dataset
    from opendecision.calibration import (
        CORE_DATASET_SHA256,
        CalibrationError,
        CalibrationProfile,
        compute_empirical_cutoffs,
        fit_ltt_cutoff,
        fit_temperature,
        ltt_min_accepted_samples,
    )

    if args.calibration not in (None, "none"):
        raise ValueError(
            "Fit a new profile without --calibration; existing calibration cannot be chained"
        )
    args.calibration = "none"  # fit raw scores, never on top of a shipped profile

    target_risk = getattr(args, "target_risk", None)
    delta = getattr(args, "delta", 0.05)
    iid = bool(getattr(args, "iid", False))
    ltt_metric = getattr(args, "ltt_metric", "abstain_threshold")

    if iid and target_risk is None:
        raise CalibrationError("--iid requires --target-risk <alpha>")
    if target_risk is not None:
        if not iid:
            raise CalibrationError(
                "--target-risk finite-sample LTT certification requires --iid on independent data"
            )
        n_min = ltt_min_accepted_samples(target_risk, delta)
        if args.no_validation:
            raise CalibrationError(
                "--target-risk LTT certification requires held-out validation data "
                "(cannot combine with --no-validation)"
            )
    else:
        n_min = None

    fit_splits = (
        {"calibration", "train"} if getattr(args, "include_train", False) else {"calibration"}
    )

    def labeled(splits: set[str]) -> list[Any]:
        return [
            case
            for case in dataset
            if case.split in splits
            and (
                (
                    case.kind in {"choice", "boolean"}
                    and case.family in {"objective", "agent_control", "robustness", "verification"}
                    and case.target is not None
                )
                or (
                    case.kind == "score"
                    and case.family == "ordinal"
                    and case.target_level is not None
                )
            )
        ]

    dataset_sha256 = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    if target_risk is not None and dataset_sha256 == CORE_DATASET_SHA256:
        raise CalibrationError(
            "Refusing --iid LTT certification on built-in correlated core.jsonl dataset "
            "(11-13x perturbation copies and small seed counts violate i.i.d. assumptions)"
        )

    dataset = load_dataset(args.dataset)
    cases = labeled(fit_splits)
    if not cases:
        raise ValueError("Dataset has no labeled objective examples in the calibration split")
    validation = [] if args.no_validation else labeled({"validation"})

    if target_risk is not None:
        assert n_min is not None
        if not validation:
            raise CalibrationError(
                "Dataset has no labeled validation examples required for --target-risk LTT"
            )
        if any(
            case.variant != "base" or (case.base_id is not None and case.base_id != case.id)
            for case in validation
        ):
            raise CalibrationError(
                "Refusing --iid LTT certification: validation split contains perturbation "
                "variants or base_id copies"
            )
        ltt_cases = [c for c in validation if c.kind == "choice"] or [
            c for c in validation if c.kind == "boolean"
        ]
        if not ltt_cases:
            raise CalibrationError(
                "Validation split has no labeled choice or boolean examples for --target-risk LTT"
            )
        ltt_seed_ids = [c.base_id or c.id for c in ltt_cases]
        if len(set(ltt_seed_ids)) < len(ltt_seed_ids):
            raise CalibrationError(
                "Refusing --iid LTT certification: duplicate base_id seed clusters detected"
            )
        ltt_group_ids = [c.group_id for c in ltt_cases]
        if len(set(ltt_group_ids)) < len(ltt_group_ids):
            raise CalibrationError(
                "Refusing --iid LTT certification: duplicate group_id clusters detected in "
                "validation split (assign one unique group_id per independent unit)"
            )
        if len(ltt_cases) < n_min:
            raise CalibrationError(
                f"Validation split has N={len(ltt_cases)} i.i.d. examples, below the minimum "
                f"n_min={n_min} zero-error examples required to certify target_risk={target_risk:g} "
                f"at confidence={1.0 - delta:g} (delta={delta:g})"
            )

    engine = _load_model(args)
    cal_data = _calibration_primitives(engine, cases)
    val_data = _calibration_primitives(engine, validation) if validation else None

    c_rows, c_targets, c_groups, c_seeds = cal_data["choice"]
    st_rows, st_targets, st_groups, st_seeds = cal_data["statement"]
    sc_rows, sc_targets, sc_groups, sc_seeds = cal_data["score"]

    # Reserve held-out validation strictly for LTT hypothesis testing when --target-risk is set
    # so temperature selection never peeks at validation labels prior to fixed-sequence testing.
    guard_val = None if target_risk is not None else val_data

    backend = engine.backend
    profile = fit_temperature(
        c_rows,
        c_targets,
        backend=backend.name,
        model=backend.model_id,
        revision=backend.revision,
        template=args.template,
        max_length=engine.max_length,
        precision=backend.precision,  # resolved during the scoring above
        permutations=getattr(backend, "permutations", 1),
        task_family="objective_agent_control",
        dataset_sha256=dataset_sha256,
        per_choice_count=not args.pooled,
        min_rows_per_count=args.min_rows_per_count,
        cluster_ids=c_groups if c_rows else None,
        seed_ids=c_seeds if c_rows else None,
        validation_rows=(
            guard_val["choice"][0] if (guard_val and guard_val["choice"][0]) else None
        ),
        validation_labels=(
            guard_val["choice"][1] if (guard_val and guard_val["choice"][0]) else None
        ),
        validation_cluster_ids=(
            guard_val["choice"][2] if (guard_val and guard_val["choice"][0]) else None
        ),
        validation_seed_ids=(
            guard_val["choice"][3] if (guard_val and guard_val["choice"][0]) else None
        ),
        statement_rows=st_rows or None,
        statement_labels=st_targets if st_rows else None,
        statement_cluster_ids=st_groups if st_rows else None,
        statement_seed_ids=st_seeds if st_rows else None,
        validation_statement_rows=(
            guard_val["statement"][0] if (guard_val and guard_val["statement"][0]) else None
        ),
        validation_statement_labels=(
            guard_val["statement"][1] if (guard_val and guard_val["statement"][0]) else None
        ),
        validation_statement_cluster_ids=(
            guard_val["statement"][2] if (guard_val and guard_val["statement"][0]) else None
        ),
        validation_statement_seed_ids=(
            guard_val["statement"][3] if (guard_val and guard_val["statement"][0]) else None
        ),
        ordinal_rows=sc_rows or None,
        ordinal_labels=sc_targets if sc_rows else None,
        ordinal_cluster_ids=sc_groups if sc_rows else None,
        ordinal_seed_ids=sc_seeds if sc_rows else None,
        validation_ordinal_rows=(
            guard_val["score"][0] if (guard_val and guard_val["score"][0]) else None
        ),
        validation_ordinal_labels=(
            guard_val["score"][1] if (guard_val and guard_val["score"][0]) else None
        ),
        validation_ordinal_cluster_ids=(
            guard_val["score"][2] if (guard_val and guard_val["score"][0]) else None
        ),
        validation_ordinal_seed_ids=(
            guard_val["score"][3] if (guard_val and guard_val["score"][0]) else None
        ),
    )

    if target_risk is not None and val_data is not None:
        assert n_min is not None
        if val_data["choice"][0]:
            v_rows, v_targets, v_groups, v_seeds = val_data["choice"]
            emp_cutoffs = compute_empirical_cutoffs(
                v_rows,
                v_targets,
                profile=profile,
                cluster_ids=v_groups,
                seed_ids=v_seeds,
            )
            counts_by_k = {
                count: [i for i, r in enumerate(v_rows) if len(r) == count]
                for count in sorted({len(r) for r in v_rows})
            }
            eligible_counts: list[int] = []
            if not args.pooled:
                candidate_counts = [
                    count for count, idxs in counts_by_k.items() if len(idxs) >= n_min
                ]
                while candidate_counts:
                    cand_delta = delta / (1 + len(candidate_counts))
                    cand_n_min = ltt_min_accepted_samples(target_risk, cand_delta)
                    refined = [
                        count for count in candidate_counts if len(counts_by_k[count]) >= cand_n_min
                    ]
                    if len(refined) == len(candidate_counts):
                        break
                    candidate_counts = refined
                eligible_counts = candidate_counts
            family_delta = delta / (1 + len(eligible_counts))
            cert = fit_ltt_cutoff(
                v_rows,
                v_targets,
                target_risk=target_risk,
                delta=family_delta,
                iid=True,
                profile=profile,
                metric=ltt_metric,
                primitive="choice",
                cluster_ids=v_groups,
                seed_ids=v_seeds,
                dataset_sha256=dataset_sha256,
            )
            if eligible_counts:
                by_k: dict[str, dict[str, Any]] = {}
                for count in eligible_counts:
                    idxs = counts_by_k[count]
                    try:
                        by_k[str(count)] = fit_ltt_cutoff(
                            [v_rows[i] for i in idxs],
                            [v_targets[i] for i in idxs],
                            target_risk=target_risk,
                            delta=family_delta,
                            iid=True,
                            profile=profile,
                            metric=ltt_metric,
                            primitive="choice",
                            cluster_ids=[v_groups[i] for i in idxs],
                            seed_ids=[v_seeds[i] for i in idxs],
                            dataset_sha256=dataset_sha256,
                        )
                    except CalibrationError:
                        continue
                if by_k:
                    cert["by_choice_count"] = by_k
        else:
            v_rows, v_targets, v_groups, v_seeds = val_data["statement"]
            emp_cutoffs = profile.empirical_cutoffs
            cert = fit_ltt_cutoff(
                v_rows,
                v_targets,
                target_risk=target_risk,
                delta=delta,
                iid=True,
                temperature=profile.effective_statement_temperature,
                metric=ltt_metric,
                primitive="statement",
                cluster_ids=v_groups,
                seed_ids=v_seeds,
                dataset_sha256=dataset_sha256,
            )
        profile = CalibrationProfile.model_validate(
            {
                **profile.model_dump(),
                "empirical_cutoffs": emp_cutoffs,
                "ltt_certificate": cert,
            }
        )

    profile.save(args.output)
    all_rows = [*c_rows, *st_rows, *sc_rows]
    report: dict[str, Any] = {
        "output": str(args.output),
        "examples": len(cases),
        "examples_by_primitive": {
            "choice": len(c_rows),
            "statement": len(st_rows),
            "score": len(sc_rows),
        },
        "split": "calibration",
        "fitted_splits": sorted(fit_splits),
        "candidate_counts": dict(sorted(Counter(len(row) for row in all_rows).items())),
        "profile": profile.model_dump(mode="json"),
        "validation": _held_out_effect(profile, val_data) if val_data else None,
    }
    return report


def run(args: argparse.Namespace) -> Any:
    if args.command == "models":
        from opendecision.registry import list_models

        return list_models()
    if args.command == "pull":
        from opendecision.registry import pull_model

        return pull_model(args.name, device=args.device)
    if args.command == "doctor":
        return doctor()
    if args.command == "tasks":
        from opendecision.routing import profiles

        return [
            {
                "task": p.task,
                "backend": p.backend,
                "portable": p.portable_backend,
                "summary": p.summary,
                "evidence": p.evidence,
                "runners_up": list(p.runners_up),
            }
            for p in profiles()
        ]
    if args.command in {"decide", "rank", "boolean", "score"}:
        engine = _load_model(args)
        request: dict[str, Any] = {
            "state": _state(args),
            "question": args.question,
            "abstain_threshold": args.abstain_threshold,
            "margin_threshold": args.margin_threshold,
        }
        if args.command == "boolean":
            request["unsupported_threshold"] = args.unsupported_threshold
        elif args.command == "score":
            request.update(levels=args.levels, include_raw_scores=args.raw_scores)
        else:
            request.update(
                choices=_choices(args),
                idk_cutoff=args.idk_cutoff,
                include_raw_scores=args.raw_scores,
            )
        return getattr(engine, "choose" if args.command == "decide" else args.command)(**request)
    if args.command == "ask":
        questions = json.loads(args.questions_json.read_text(encoding="utf-8"))
        if not isinstance(questions, dict):
            raise ValueError("--questions-json must contain a JSON object keyed by question id")
        return _load_model(args).ask(state=_state(args), questions=questions)
    if args.command == "benchmark":
        return _benchmark(args)
    if args.command == "consistency":
        return _consistency(args)
    if args.command == "calibrate":
        return _calibrate(args)
    if args.command == "serve":
        import uvicorn

        from opendecision.server import create_app

        if not 1 <= args.port <= 65535:
            raise ValueError("--port must be between 1 and 65535")
        if args.host not in {"127.0.0.1", "localhost", "::1"}:
            print(
                "WARNING: binding outside localhost exposes an unauthenticated inference API. "
                "Use a trusted network or add authentication and TLS at a reverse proxy.",
                file=sys.stderr,
            )
        profile = _profile(args.calibration)
        serve_extra: dict[str, Any] = {}
        if getattr(args, "order_cutoff", None) is not None:
            serve_extra["order_cutoff"] = args.order_cutoff
        if getattr(args, "reread_below", None) is not None:
            serve_extra["reread_below"] = args.reread_below
        if getattr(args, "reread_max_tokens", None) is not None:
            serve_extra["reread_max_tokens"] = args.reread_max_tokens
        if getattr(args, "image_reread_below", None) is not None:
            serve_extra["image_reread_below"] = args.image_reread_below
        app = create_app(
            args.model,
            args.device,
            profile,
            max_concurrency=args.max_concurrency,
            batch_size=args.batch_size,
            max_length=args.max_length,
            template=args.template,
            truncation=args.truncation,
            precision=args.precision,
            order_averaging=args.order_averaging,
            **serve_extra,
        )
        uvicorn.run(app, host=args.host, port=args.port, access_log=False)
        return None
    raise ValueError(f"Unsupported command: {args.command}")


def main(argv: list[str] | None = None) -> int:
    """Execute a CLI command and return a process exit code."""
    from opendecision.errors import OpenDecisionError

    args = build_parser().parse_args(argv)
    try:
        result = run(args)
        if result is not None:
            _print(result)
        return 0
    except KeyboardInterrupt:
        return 130
    except (ValueError, OSError, RuntimeError, ImportError, OpenDecisionError) as error:
        print(f"opendecision: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
