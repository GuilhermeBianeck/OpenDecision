"""Evaluate a model on LocalLLaMA/typed-decisions (test: 400 cases, 2,000 decisions).

Runs each case's 5-question ``POST /v1/systemone`` payload against either an
in-process :class:`opendecision.DecisionModel` or a local HTTP server, applies
the dataset's official scoring rules (``bench/score_with_jobs.py``: top-1
accuracy against gold argmax, ``KL(gold || pred)`` with ``1e-9`` floor,
multi-class Brier score against soft gold probabilities, and 10-bin top-label
ECE), and writes both JSON and Markdown reports.

Usage (without adding ``pyarrow`` to core project dependencies)::

    uv run --no-project --python 3.12 \\
        --with-editable '.[mlx,inference,server]' \\
        --with pyarrow --with huggingface_hub \\
        python scripts/typed_decisions_benchmark.py \\
        --model lightning \\
        --output benchmarks/reports/public/typed-decisions-lightning.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATASET_REPO = "LocalLLaMA/typed-decisions"
DATASET_REVISION = "1f659f4ed048febea6b5db8c6f34418d8e38e527"
PARQUET_FILENAME = "all/test-00000-of-00001.parquet"
SCORER_FILENAME = "bench/score_with_jobs.py"
WORKFLOWS = (
    "agent_trace_observability",
    "customer_service",
    "invoice_processing",
    "security_incidents",
)

# Checkpoints explicitly trained or fitted on LocalLLaMA/typed-decisions train.
TRAIN_FITTED_MODELS = frozenset(
    {
        "largha",
        "Phocinae/Phocinae-Largha-150M-v1",
    }
)


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _peak_rss_bytes() -> int:
    rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if platform.system() == "Darwin":
        return rss
    return rss * 1024


def _metal_peak_bytes() -> int | None:
    if "mlx.core" not in sys.modules:
        return None
    try:
        import mlx.core as mx

        if mx.metal.is_available():
            peak = int(mx.get_peak_memory())
            return peak if peak > 0 else None
    except Exception:
        return None
    return None


def score_one(
    pred: dict[str, Any], gold: dict[str, Any]
) -> tuple[bool, float, float, float, dict[str, float], str, str]:
    """Exact ``bench/score_with_jobs.py`` decision scorer across choice, score, and noul."""
    opts = list(gold["probabilities"].keys())
    g = [float(gold["probabilities"][o]) for o in opts]
    if gold["type"] == "noul":
        if "probabilities" in pred and isinstance(pred["probabilities"], dict):
            raw_probs = {
                {"yes": "true", "no": "false"}.get(k, k): float(v)
                for k, v in pred["probabilities"].items()
            }
        elif "noul" in pred and pred["noul"] is not None:
            p_true = float(pred["noul"])
            raw_probs = {"true": p_true, "false": 1.0 - p_true}
        else:
            raw_probs = {}
    else:
        raw_probs = {str(k): float(v) for k, v in (pred.get("probabilities") or {}).items()}
    p = [float(raw_probs.get(o, 0.0)) for o in opts]
    s = sum(p)
    p = [v / s for v in p] if s > 0 else [1.0 / len(opts)] * len(opts)
    am_p = p.index(max(p))
    am_g = g.index(max(g))
    kl = sum(gi * math.log(gi / max(pi, 1e-9)) for gi, pi in zip(g, p) if gi > 0)
    brier = sum((pi - gi) ** 2 for pi, gi in zip(p, g))
    return am_p == am_g, kl, brier, max(p), dict(zip(opts, p)), opts[am_p], opts[am_g]


def compute_ece(accs: list[bool], confs: list[float], n_bins: int = 10) -> float:
    """Top-label 10-bin ECE matching ``bench/score_with_jobs.py`` identically."""
    n = len(accs)
    if n == 0:
        return 0.0
    bin_hits = [0] * n_bins
    bin_total = [0] * n_bins
    bin_conf = [0.0] * n_bins
    for ok, conf in zip(accs, confs, strict=True):
        b = min(int(conf * n_bins), n_bins - 1)
        bin_total[b] += 1
        bin_hits[b] += int(ok)
        bin_conf[b] += conf
    ece = 0.0
    for b in range(n_bins):
        if bin_total[b]:
            ece += bin_total[b] / n * abs(bin_hits[b] / bin_total[b] - bin_conf[b] / bin_total[b])
    return ece


def summarize_decisions(
    records: list[dict[str, Any]],
    case_latencies_ms: list[float] | None = None,
) -> dict[str, Any]:
    n = len(records)
    accs = [bool(r["correct"]) for r in records]
    kls = [float(r["kl"]) for r in records]
    briers = [float(r["brier"]) for r in records]
    confs = [float(r["confidence"]) for r in records]
    out: dict[str, Any] = {
        "n_decisions": n,
        "correct": sum(accs),
        "accuracy": sum(accs) / n if n else 0.0,
        "kl_from_gold": sum(kls) / n if n else 0.0,
        "brier": sum(briers) / n if n else 0.0,
        "ece": compute_ece(accs, confs) if n else 0.0,
    }
    if case_latencies_ms is not None:
        out["n_cases"] = len(case_latencies_ms)
        out["case_latency_ms"] = {
            "p50": _percentile(case_latencies_ms, 0.50),
            "p95": _percentile(case_latencies_ms, 0.95),
            "mean": sum(case_latencies_ms) / len(case_latencies_ms) if case_latencies_ms else None,
        }
    return out


def render_markdown(report: dict[str, Any]) -> str:
    overall = report["overall"]
    mode_tag = (
        "specialist (`in_domain_train_fitted: true`, fine-tuned upstream on `typed-decisions` `train`)"
        if report["in_domain_train_fitted"]
        else "general zero-shot (`in_domain_train_fitted: false`, never trained on `typed-decisions`)"
    )
    lines = [
        f"# Typed Decisions benchmark report — `{report['label']}`",
        "",
        f"- **Model:** `{report['model']}` (backend `{report['backend']}`, revision `{report['model_revision']}`)",
        f"- **Evaluation regime:** {mode_tag}",
        f"- **Dataset:** `{report['dataset']['repo']}` @ `{report['dataset']['revision']}` (`{report['dataset']['split']}`, {overall['n_cases']} cases / {overall['n_decisions']} decisions)",
        f"- **Parquet SHA-256:** `{report['dataset']['parquet_sha256']}`",
        f"- **Interface:** `{report['runtime']['interface']}` (`device={report['runtime']['device']}`, `precision={report['runtime']['precision']}`, `max_length={report['runtime']['max_length']}`, `calibration={report['runtime']['calibration']}`)",
        f"- **Execution path:** `{report['runtime']['execution_path']}`",
        f"- **Peak memory:** `{report['memory']['peak_memory_gb']:.2f} GB` (`{report['memory']['peak_memory_bytes']:,}` bytes; budget `<= 4.50 GB`)",
        "",
        "## Overall (`test`, 400 cases / 2,000 decisions)",
        "",
        "| Cases | Decisions | Correct | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE (10-bin) ↓ | Warm case p50 | Warm case p95 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| {overall['n_cases']} | {overall['n_decisions']} | {overall['correct']} | "
            f"**{overall['accuracy']:.4f}** | **{overall['kl_from_gold']:.4f}** | "
            f"**{overall['brier']:.4f}** | **{overall['ece']:.4f}** | "
            f"{report['latency_ms']['warm_case_p50']:.1f} ms | "
            f"{report['latency_ms']['warm_case_p95']:.1f} ms |"
        ),
        "",
        "## Per-workflow breakdown",
        "",
        "| Workflow | Cases | Decisions | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE ↓ | Case p50 | Case p95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for wf in WORKFLOWS:
        if wf not in report["by_workflow"]:
            continue
        w = report["by_workflow"][wf]
        lat = w["case_latency_ms"]
        lines.append(
            f"| `{wf}` | {w['n_cases']} | {w['n_decisions']} | {w['accuracy']:.4f} | "
            f"{w['kl_from_gold']:.4f} | {w['brier']:.4f} | {w['ece']:.4f} | "
            f"{lat['p50']:.1f} ms | {lat['p95']:.1f} ms |"
        )
    lines.extend(
        [
            "",
            "## Per-question-type breakdown",
            "",
            "| Question type | Decisions | Correct | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE ↓ |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for qtype in ("choice", "noul", "score"):
        if qtype not in report["by_question_type"]:
            continue
        q = report["by_question_type"][qtype]
        lines.append(
            f"| `{qtype}` | {q['n_decisions']} | {q['correct']} | {q['accuracy']:.4f} | "
            f"{q['kl_from_gold']:.4f} | {q['brier']:.4f} | {q['ece']:.4f} |"
        )
    if report["in_domain_train_fitted"]:
        lines.extend(
            [
                "",
                "> **Comparability & upstream disclosure note:** `Phocinae/Phocinae-Largha-150M-v1` "
                "was fine-tuned upstream on `LocalLLaMA/typed-decisions` `train` (and its upstream "
                "2026-10-15 model card further discloses that a 500-decision correction pool in its "
                "v1.1 training mix touched part of `test`, yielding `0.9055` uncurated original-order / "
                f"`{overall['accuracy']:.4f}` canonical-order raw `test` accuracy vs `0.791` on the "
                "benchmark maintainers' cleaned re-score). Per leaderboard rules, `train`-fitted "
                "specialist scores are reported in a separate table and are never compared against "
                "zero-shot general models (`lightning`, `saif`).",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def _load_parquet_rows(
    parquet_path: Path | None,
) -> tuple[list[dict[str, Any]], Path, str, str | None]:
    import pyarrow.parquet as pq

    scorer_sha256: str | None = None
    if parquet_path is None:
        from huggingface_hub import hf_hub_download

        resolved_parquet = Path(
            hf_hub_download(
                DATASET_REPO,
                PARQUET_FILENAME,
                repo_type="dataset",
                revision=DATASET_REVISION,
            )
        )
        scorer_file = Path(
            hf_hub_download(
                DATASET_REPO,
                SCORER_FILENAME,
                repo_type="dataset",
                revision=DATASET_REVISION,
            )
        )
        scorer_sha256 = hashlib.sha256(scorer_file.read_bytes()).hexdigest()
    else:
        resolved_parquet = parquet_path

    parquet_sha256 = hashlib.sha256(resolved_parquet.read_bytes()).hexdigest()
    table = pq.read_table(resolved_parquet)
    cols = table.column_names
    rows = [{col: table[col][row_idx].as_py() for col in cols} for row_idx in range(table.num_rows)]
    return rows, resolved_parquet, parquet_sha256, scorer_sha256


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--model", required=True, help="OpenDecision model alias (e.g. lightning, saif, largha)"
    )
    parser.add_argument("--label", default=None, help="Report label (defaults to --model)")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "mps", "cuda"))
    parser.add_argument(
        "--calibration",
        default="none",
        help="Calibration mode: 'none' (default, raw checkpoint scores), 'auto' (bundled core.jsonl profile), or path",
    )
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument(
        "--parquet", type=Path, default=None, help="Optional local path to test parquet"
    )
    parser.add_argument(
        "--server-url", default=None, help="Optional live http://127.0.0.1:PORT server URL"
    )
    parser.add_argument(
        "--in-domain-train-fitted",
        action="store_true",
        help="Flag model as fitted on typed-decisions train",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Optional case limit for smoke testing"
    )
    parser.add_argument("--notes", default="")
    parser.add_argument(
        "--output", required=True, type=Path, help="Output JSON report path (.md written alongside)"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    rows, _, parquet_sha256, scorer_sha256 = _load_parquet_rows(args.parquet)
    if args.limit is not None:
        rows = rows[: args.limit]

    cal_arg: Any
    if args.calibration == "none":
        cal_arg = False
    elif args.calibration == "auto":
        cal_arg = None
    else:
        cal_arg = args.calibration

    execution_counts: dict[str, int] = {
        "packed_tree_logits": 0,
        "two_way_last_logits": 0,
        "batched_suffix_logits": 0,
        "single_pass_encoder": 0,
        "http_systemone": 0,
    }

    client = None
    engine = None
    if args.server_url:
        from opendecision.client import Client

        client = Client(args.server_url)
        backend_name = args.model
        model_id = args.model
        model_revision = None
        resolved_device = args.device
        resolved_precision = None
        resolved_max_length = args.max_length
        interface = "http:/v1/systemone"
    else:
        from opendecision import DecisionModel

        if "mlx.core" in sys.modules:
            try:
                import mlx.core as mx

                if mx.metal.is_available():
                    mx.reset_peak_memory()
            except Exception:
                pass
        engine = DecisionModel(
            args.model,
            device=args.device,
            calibration=cal_arg,
            max_length=args.max_length,
        )
        backend = engine.backend
        backend.ensure_loaded()
        backend_name = backend.name
        model_id = backend.model_id
        model_revision = backend.revision
        resolved_device = backend.device
        resolved_precision = backend.precision
        resolved_max_length = engine.max_length
        interface = "in-process:DecisionModel.systemone"

        # Instrument MLXDecoderBackend fast paths without altering outputs.
        if hasattr(backend, "_packed_tree_logits"):
            orig_packed = backend._packed_tree_logits

            def _wrapped_packed(*p_args: Any, **p_kwargs: Any) -> Any:
                execution_counts["packed_tree_logits"] += 1
                return orig_packed(*p_args, **p_kwargs)

            backend._packed_tree_logits = _wrapped_packed  # type: ignore[method-assign]
        if hasattr(backend, "_two_way_last_logits"):
            orig_two_way = backend._two_way_last_logits

            def _wrapped_two_way(*p_args: Any, **p_kwargs: Any) -> Any:
                execution_counts["two_way_last_logits"] += 1
                return orig_two_way(*p_args, **p_kwargs)

            backend._two_way_last_logits = _wrapped_two_way  # type: ignore[method-assign]
        if hasattr(backend, "_batched_suffix_logits"):
            orig_batched = backend._batched_suffix_logits

            def _wrapped_batched(*p_args: Any, **p_kwargs: Any) -> Any:
                execution_counts["batched_suffix_logits"] += 1
                return orig_batched(*p_args, **p_kwargs)

            backend._batched_suffix_logits = _wrapped_batched  # type: ignore[method-assign]

    is_train_fitted = bool(
        args.in_domain_train_fitted
        or args.model in TRAIN_FITTED_MODELS
        or backend_name in TRAIN_FITTED_MODELS
        or (model_id in TRAIN_FITTED_MODELS)
    )

    decision_records: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    all_case_latencies_ms: list[float] = []
    workflow_latencies_ms: dict[str, list[float]] = {wf: [] for wf in WORKFLOWS}
    total_input_tokens = 0

    for idx, raw in enumerate(rows):
        payload = {
            "model": args.model,
            "state": json.loads(raw["state"]),
            "questions": json.loads(raw["questions"]),
        }
        t0 = time.perf_counter()
        if client is not None:
            resp = client.systemone(payload)
            execution_counts["http_systemone"] += 1
            if idx == 0:
                model_id = resp.model
        else:
            assert engine is not None
            resp = engine.systemone(payload)
            if backend_name == "largha":
                execution_counts["single_pass_encoder"] += len(payload["questions"])
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        all_case_latencies_ms.append(elapsed_ms)
        wf = str(raw["workflow"])
        workflow_latencies_ms.setdefault(wf, []).append(elapsed_ms)
        total_input_tokens += int(resp.usage.input_tokens)

        answers_dump = {qid: ans.model_dump(mode="json") for qid, ans in resp.answers.items()}
        gold = json.loads(raw["gold"])
        for qid, gq in gold.items():
            ok, kl, brier, conf, probs, pred_label, gold_label = score_one(
                answers_dump.get(qid, {}), gq
            )
            rec = {
                "id": raw["id"],
                "workflow": wf,
                "question": qid,
                "type": gq["type"],
                "predicted": pred_label,
                "gold_label": gold_label,
                "correct": ok,
                "kl": kl,
                "brier": brier,
                "confidence": conf,
            }
            decision_records.append(rec)
            predictions.append(
                {
                    "id": raw["id"],
                    "workflow": wf,
                    "question": qid,
                    "type": gq["type"],
                    "predicted": pred_label,
                    "gold_label": gold_label,
                    "correct": ok,
                    "probabilities": {k: round(v, 6) for k, v in probs.items()},
                }
            )
        if (idx + 1) % 50 == 0 or (idx + 1) == len(rows):
            acc_so_far = sum(r["correct"] for r in decision_records) / len(decision_records)
            kl_so_far = sum(r["kl"] for r in decision_records) / len(decision_records)
            print(
                f"[{args.label or args.model}] {idx + 1}/{len(rows)} cases "
                f"(acc={acc_so_far:.4f}, kl={kl_so_far:.4f}, last_ms={elapsed_ms:.1f})",
                flush=True,
            )

    metal_bytes = _metal_peak_bytes()
    rss_bytes = _peak_rss_bytes()
    peak_bytes = max(metal_bytes or 0, rss_bytes)

    warm_latencies = (
        all_case_latencies_ms[1:] if len(all_case_latencies_ms) > 1 else all_case_latencies_ms
    )
    active_paths = {k: v for k, v in execution_counts.items() if v > 0}
    if active_paths.get("packed_tree_logits"):
        exec_summary = f"_packed_tree_logits ({active_paths['packed_tree_logits']} shared-prefix 5-question tree passes)"
    elif active_paths.get("two_way_last_logits"):
        exec_summary = (
            f"_two_way_last_logits ({active_paths['two_way_last_logits']} two-way passes)"
        )
    elif active_paths.get("single_pass_encoder"):
        exec_summary = (
            f"largha single-pass marker encoder ({active_paths['single_pass_encoder']} questions)"
        )
    elif active_paths.get("http_systemone"):
        exec_summary = f"http POST /v1/systemone ({active_paths['http_systemone']} cases)"
    else:
        exec_summary = json.dumps(active_paths)

    overall = summarize_decisions(decision_records, all_case_latencies_ms)
    by_workflow = {
        wf: summarize_decisions(
            [r for r in decision_records if r["workflow"] == wf],
            workflow_latencies_ms.get(wf, []),
        )
        for wf in WORKFLOWS
        if any(r["workflow"] == wf for r in decision_records)
    }
    by_question_type = {
        qtype: summarize_decisions([r for r in decision_records if r["type"] == qtype])
        for qtype in ("choice", "noul", "score")
        if any(r["type"] == qtype for r in decision_records)
    }

    report: dict[str, Any] = {
        "benchmark": "LocalLLaMA/typed-decisions",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "label": args.label or args.model,
        "model": model_id,
        "backend": backend_name,
        "model_revision": model_revision,
        "in_domain_train_fitted": is_train_fitted,
        "evaluation_regime": "specialist_train_fitted" if is_train_fitted else "general_zero_shot",
        "upstream_disclosure": (
            "Phocinae/Phocinae-Largha-150M-v1 was fine-tuned on LocalLLaMA/typed-decisions train; "
            "its 2026-10-15 model card discloses a 500-decision correction pool in v1.1 touching "
            "part of test (0.9055 uncurated original-order / 0.791 cleaned maintainer re-score)."
            if is_train_fitted
            else None
        ),
        "notes": args.notes,
        "dataset": {
            "repo": DATASET_REPO,
            "revision": DATASET_REVISION,
            "split": "test",
            "parquet_file": PARQUET_FILENAME,
            "parquet_sha256": parquet_sha256,
            "scorer_file": SCORER_FILENAME,
            "scorer_sha256": scorer_sha256,
            "cases": len(rows),
            "decisions": len(decision_records),
        },
        "runtime": {
            "interface": interface,
            "device": resolved_device,
            "precision": resolved_precision,
            "max_length": resolved_max_length,
            "calibration": args.calibration,
            "cold_load_ms": getattr(engine, "load_time_ms", None) if engine is not None else None,
            "execution_path": exec_summary,
            "execution_counts": active_paths,
            "total_input_tokens": total_input_tokens,
        },
        "memory": {
            "metal_peak_memory_bytes": metal_bytes,
            "process_peak_rss_bytes": rss_bytes,
            "peak_memory_bytes": peak_bytes,
            "peak_memory_gb": peak_bytes / 1e9,
            "peak_memory_gib": peak_bytes / (1024**3),
            "within_4_50_gb_budget": (peak_bytes / 1e9) <= 4.50,
        },
        "latency_ms": {
            "first_case_ms": all_case_latencies_ms[0] if all_case_latencies_ms else None,
            "warm_case_p50": _percentile(warm_latencies, 0.50),
            "warm_case_p95": _percentile(warm_latencies, 0.95),
            "all_case_p50": _percentile(all_case_latencies_ms, 0.50),
            "all_case_p95": _percentile(all_case_latencies_ms, 0.95),
            "warm_per_decision_p50": (
                (_percentile(warm_latencies, 0.50) or 0.0) / 5.0 if warm_latencies else None
            ),
        },
        "overall": overall,
        "by_workflow": by_workflow,
        "by_question_type": by_question_type,
        "predictions": predictions,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path = args.output.with_suffix(".md")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(
        f"Saved {args.output} and {md_path}: "
        f"acc={overall['accuracy']:.4f}, kl={overall['kl_from_gold']:.4f}, "
        f"brier={overall['brier']:.4f}, ece={overall['ece']:.4f}, "
        f"warm_p50={report['latency_ms']['warm_case_p50']:.1f}ms, "
        f"peak={report['memory']['peak_memory_gb']:.2f}GB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
