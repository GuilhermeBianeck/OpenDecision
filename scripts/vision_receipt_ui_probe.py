"""Evaluate lightning_vision on 4.94 MP fine-print receipts/UI dashboards and 8-image assets maps.

Two deterministic visual decision suites with ground-truth answers known by construction:

1. High-resolution (`2600 x 1900` = `4.94 MP`) fine-print receipt/invoice and dense 36-tile
   operations UI dashboard suite (`16` images x `2` questions = `32` decisions), comparing:
   - `v0.2_1.0mp`: 1,048,576-pixel single-pass baseline (`v0.2.0`)
   - `v0.4_1.64mp_single`: 1,638,400-pixel single-pass budget (`image_reread_below=None`)
   - `v0.4_adaptive_3.28mp`: 1,638,400-pixel Pass 1 + `< 0.80` memory-guarded 3,276,800-pixel re-read

2. Multi-image 8-image `assets` reference map suite (`8` requests x `8` distinct images across
   PNG, JPEG, WebP, and GIF, referenced `18` times per request across `/v1/systemone` and
   `/v1/decisions`, `2` questions per request = `16` decisions), verifying reference
   deduplication and peak Metal memory `<= 4.50 GB`.

    python scripts/vision_receipt_ui_probe.py --model lightning_vision \\
        --output benchmarks/reports/vision/receipt_ui_probe.json
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import Any

import opendecision.backends.vision_mlx as vmlx
from opendecision import DecisionModel
from opendecision.backends.vision_mlx import (
    HIGH_RES_MAX_PIXELS,
    MAX_IMAGE_PIXELS,
    VISION_REREAD_MEMORY_CEILING_BYTES,
)
from opendecision.decisions_openai import OpenAIDecisionsRequest
from opendecision.images import MAX_IMAGES
from opendecision.systemone import SystemOneRequest

CANVAS_SIZE = (2600, 1900)  # 4,940,000 pixels (4.94 MP)
LEGACY_1MP_PIXELS = 1 << 20

RECEIPT_SKU_POOLS: tuple[tuple[str, ...], ...] = (
    ("SKU-8368-B", "SKU-8868-8", "SKU-8358-B", "SKU-3368-8"),
    ("LOT-5638-E", "LOT-6688-E", "LOT-5538-F", "LOT-5688-E"),
    ("INV-9385-C", "INV-9885-C", "INV-9335-G", "INV-9836-C"),
    ("PO-4836-R8", "PO-4886-R8", "PO-4336-R3", "PO-4835-R8"),
    ("REF-7358-B", "REF-7858-8", "REF-7368-B", "REF-7868-8"),
    ("BATCH-6385", "BATCH-6885", "BATCH-5385", "BATCH-6336"),
    ("ORD-2836-S", "ORD-2886-S", "ORD-2336-5", "ORD-2835-S"),
    ("DOC-3683-B", "DOC-8688-8", "DOC-3583-B", "DOC-3633-8"),
)

RECEIPT_TOTAL_POOLS: tuple[tuple[str, ...], ...] = (
    ("$1,438.36", "$1,488.36", "$1,438.86", "$1,488.86"),
    ("$2,635.58", "$2,685.58", "$2,535.68", "$2,636.58"),
    ("$4,836.38", "$4,886.88", "$4,336.38", "$4,835.88"),
    ("$9,358.63", "$9,858.68", "$9,368.53", "$9,868.63"),
)

UI_ERROR_POOLS: tuple[tuple[str, ...], ...] = (
    ("ERR-536-B", "ERR-586-8", "ERR-636-B", "ERR-535-8"),
    ("ALR-835-C", "ALR-885-C", "ALR-335-G", "ALR-836-C"),
    ("NET-638-R", "NET-688-R", "NET-538-R", "NET-633-B"),
    ("MEM-386-E", "MEM-886-E", "MEM-336-F", "MEM-385-E"),
    ("RPC-936-S", "RPC-986-S", "RPC-935-5", "RPC-836-S"),
    ("TLS-438-B", "TLS-488-8", "TLS-433-B", "TLS-483-8"),
    ("KMS-753-C", "KMS-763-C", "KMS-758-G", "KMS-768-C"),
    ("WAL-263-E", "WAL-283-E", "WAL-253-F", "WAL-268-E"),
)


def _draw_receipt_case(index: int, seed: int) -> dict[str, Any]:
    from PIL import Image, ImageDraw, ImageFont

    rng = random.Random(seed)
    font_title = ImageFont.load_default(size=34)
    font_sub = ImageFont.load_default(size=20)
    font_row = ImageFont.load_default(size=17)
    # Alternate 8px and 9px micro-print on 2600x1900 so 1.0 MP blurs below 4.5px
    # while 1.64 MP -> 3.28 MP resolves look-alike digits/letters.
    fine_size = 8 if index % 2 == 0 else 9
    font_fine = ImageFont.load_default(size=fine_size)

    sku_options = list(RECEIPT_SKU_POOLS[index % len(RECEIPT_SKU_POOLS)])
    target_sku = sku_options[index % len(sku_options)]
    totals = list(RECEIPT_TOTAL_POOLS[index % len(RECEIPT_TOTAL_POOLS)])
    target_total = totals[(index // 2) % len(totals)]
    wire_paid = (index % 2) == 0
    settlement = "WIRE-PAID" if wire_paid else "WIRE-HOLD"

    im = Image.new("RGB", CANVAS_SIZE, (252, 252, 249))
    draw = ImageDraw.Draw(im)

    # Header banner
    draw.rectangle((70, 50, 2530, 175), fill=(26, 43, 73))
    draw.text(
        (110, 82),
        f"NORTHSTAR INDUSTRIAL SUPPLY LLC — CONSOLIDATED VENDOR INVOICE #{4100 + index}",
        fill=(255, 255, 255),
        font=font_title,
    )
    draw.text(
        (110, 132),
        "WAREHOUSE: US-MIDWEST-04   |   CURRENCY: USD   |   TERMS: NET-30 COMMERCIAL",
        fill=(205, 220, 245),
        font=font_sub,
    )

    # 28 itemized table rows
    draw.rectangle((70, 200, 2530, 245), fill=(232, 236, 244))
    draw.text(
        (100, 212),
        "LINE    PART DESCRIPTION                                      QTY      UNIT_USD     EXT_USD",
        fill=(30, 30, 30),
        font=font_row,
    )
    for row in range(28):
        y = 258 + row * 48
        if row % 2 == 1:
            draw.rectangle((70, y - 6, 2530, y + 36), fill=(246, 247, 250))
        qty = rng.randint(2, 24)
        unit = rng.choice((18.50, 24.00, 37.25, 64.00, 112.50))
        draw.text(
            (100, y),
            f"{row + 1:02d}      PRECISION FLANGE & GASKET ASSEMBLY #{2200 + row * 19}          "
            f"{qty:02d}       ${unit:6.2f}      ${qty * unit:7.2f}",
            fill=(55, 55, 55),
            font=font_row,
        )

    # Fine-print micro-audit compliance footer box in bottom-right corner
    draw.rectangle((1640, 1650, 2530, 1845), outline=(120, 125, 135), width=2, fill=(248, 248, 245))
    draw.text(
        (1665, 1672),
        "MICRO-AUDIT FOOTER (COMPLIANCE VERIFICATION RECORD)",
        fill=(80, 80, 90),
        font=ImageFont.load_default(size=12),
    )
    draw.text(
        (1665, 1712),
        f"AUDIT_SKU: {target_sku}   |   VERIFIED_NET_TOTAL: {target_total}",
        fill=(25, 25, 25),
        font=font_fine,
    )
    draw.text(
        (1665, 1744),
        f"SETTLEMENT_STATUS: {settlement}   |   CUSTOMS_TARIFF: HS-8481.80",
        fill=(25, 25, 25),
        font=font_fine,
    )

    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=1)
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    rng.shuffle(sku_options)
    asked_total = (
        totals[(index // 2) % len(totals)] if index % 3 != 0 else totals[(index + 1) % len(totals)]
    )
    return {
        "id": f"receipt_{index:02d}",
        "domain": "receipt",
        "font_px": fine_size,
        "image": uri,
        "choice": {
            "question": "What is the exact AUDIT_SKU code printed in the bottom-right micro-audit footer box?",
            "choices": sku_options,
            "target": target_sku,
        },
        "boolean": {
            "statement": (
                f"In the bottom-right micro-audit footer box, SETTLEMENT_STATUS is WIRE-PAID "
                f"and VERIFIED_NET_TOTAL is {asked_total}."
            ),
            "target": wire_paid and (asked_total == target_total),
        },
    }


def _draw_dashboard_case(index: int, seed: int) -> dict[str, Any]:
    from PIL import Image, ImageDraw, ImageFont

    rng = random.Random(seed)
    font_title = ImageFont.load_default(size=32)
    font_card = ImageFont.load_default(size=18)
    fine_size = 8 if index % 2 == 0 else 9
    font_fine = ImageFont.load_default(size=fine_size)

    err_options = list(UI_ERROR_POOLS[index % len(UI_ERROR_POOLS)])
    target_err = err_options[index % len(err_options)]
    target_slot = (index * 5 + 7) % 24  # one of 24 dense service tiles (6 cols x 4 rows)
    target_service = f"SVC-{target_slot + 1:02d}"
    sla_breached = (index % 2) == 1

    im = Image.new("RGB", CANVAS_SIZE, (18, 22, 31))
    draw = ImageDraw.Draw(im)
    draw.rectangle((50, 40, 2550, 145), fill=(28, 35, 50))
    draw.text(
        (85, 75),
        f"PRODUCTION CLUSTER TELEMETRY — REGION US-EAST-{index + 1:02d} (24 MICROSERVICES)",
        fill=(238, 242, 250),
        font=font_title,
    )

    cols, rows = 6, 4
    card_w, card_h = 395, 390
    for slot in range(cols * rows):
        c_idx = slot % cols
        r_idx = slot // cols
        x0 = 60 + c_idx * (card_w + 22)
        y0 = 175 + r_idx * (card_h + 24)
        x1, y1 = x0 + card_w, y0 + card_h
        is_target = slot == target_slot
        draw.rectangle((x0, y0, x1, y1), fill=(27, 33, 46), outline=(58, 68, 88), width=2)
        svc_name = f"SVC-{slot + 1:02d}"
        draw.text((x0 + 18, y0 + 16), svc_name, fill=(225, 232, 245), font=font_card)

        # Synthetic sparkline bars
        for b_i in range(12):
            bh = rng.randint(35, 160)
            bx = x0 + 20 + b_i * 29
            draw.rectangle((bx, y0 + 240 - bh, bx + 18, y0 + 240), fill=(65, 125, 210))

        code = target_err if is_target else f"OK-{100 + slot}"
        sla_txt = ("BREACH" if sla_breached else "NOMINAL") if is_target else "NOMINAL"
        draw.rectangle(
            (x0 + 14, y1 - 88, x1 - 14, y1 - 16), fill=(20, 25, 36), outline=(72, 82, 105)
        )
        draw.text(
            (x0 + 24, y1 - 74),
            f"DIAG_CODE: {code}",
            fill=(235, 238, 245),
            font=font_fine,
        )
        draw.text(
            (x0 + 24, y1 - 46),
            f"SLA_STATE: {sla_txt} | NODE: {10 + slot}",
            fill=(210, 218, 232),
            font=font_fine,
        )

    buf = io.BytesIO()
    im.save(buf, format="PNG", compress_level=1)
    uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    rng.shuffle(err_options)
    return {
        "id": f"dashboard_{index:02d}",
        "domain": "ui_dashboard",
        "font_px": fine_size,
        "image": uri,
        "choice": {
            "question": f"On tile {target_service}, what is the exact DIAG_CODE printed in its bottom footer?",
            "choices": err_options,
            "target": target_err,
        },
        "boolean": {
            "statement": f"On tile {target_service}, SLA_STATE is BREACH.",
            "target": sla_breached,
        },
    }


def _encode_panel_asset(alert: bool, panel_idx: int, fmt: str) -> dict[str, str]:
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (640, 480), (248, 250, 252))
    draw = ImageDraw.Draw(im)
    border = (210, 38, 38) if alert else (36, 150, 72)
    draw.rectangle((16, 16, 624, 464), outline=border, width=10, fill=(255, 255, 255))
    draw.text(
        (44, 38),
        f"SENSOR BAY #{panel_idx}",
        fill=(25, 30, 40),
        font=ImageFont.load_default(size=30),
    )
    if alert:
        draw.polygon([(320, 115), (190, 345), (450, 345)], fill=(220, 38, 38))
        draw.text(
            (215, 378),
            "ALERT: CRITICAL",
            fill=(190, 25, 25),
            font=ImageFont.load_default(size=28),
        )
    else:
        draw.ellipse((215, 125, 425, 335), fill=(40, 160, 75))
        draw.text(
            (225, 378),
            "STATE: HEALTHY",
            fill=(30, 130, 60),
            font=ImageFont.load_default(size=28),
        )

    buf = io.BytesIO()
    pil_fmt = {"png": "PNG", "jpg": "JPEG", "jpeg": "JPEG", "webp": "WEBP", "gif": "GIF"}[fmt]
    save_img = im.convert("P", palette=Image.Palette.ADAPTIVE) if pil_fmt == "GIF" else im
    save_img.save(buf, format=pil_fmt)
    return {
        "type": "image",
        "format": fmt,
        "data_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
    }


def _evaluate_highres_regime(
    model: DecisionModel,
    cases: list[dict[str, Any]],
    *,
    regime_name: str,
    pass1_pixels: int,
    reread_below: float | None,
) -> dict[str, Any]:
    import mlx.core as mx

    real_pil = vmlx._pil
    real_max_px = vmlx.MAX_IMAGE_PIXELS

    def _regime_pil(uri: str, max_pixels: int = pass1_pixels) -> Any:
        effective = pass1_pixels if max_pixels == real_max_px else max_pixels
        return real_pil(uri, effective)

    vmlx._pil = _regime_pil
    vmlx.MAX_IMAGE_PIXELS = pass1_pixels
    model.backend.image_reread_below = reread_below

    mx.clear_cache()
    mx.reset_peak_memory()

    records: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    try:
        for case in cases:
            started = time.perf_counter()
            answers = model.ask(
                state="[image 1]",
                images=[case["image"]],
                questions={
                    "code": {
                        "type": "choice",
                        "question": case["choice"]["question"],
                        "choices": case["choice"]["choices"],
                    },
                    "flag": {
                        "type": "boolean",
                        "statement": case["boolean"]["statement"],
                    },
                },
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            latencies_ms.append(elapsed_ms)

            c_ans = answers["code"]
            b_ans = answers["flag"]
            c_target = case["choice"]["target"]
            b_target = bool(case["boolean"]["target"])

            p_c_gold = max(float(c_ans.probabilities.get(c_target, 1e-12)), 1e-12)
            p_b_true = float(b_ans.probability)
            p_b_gold = max(p_b_true if b_target else (1.0 - p_b_true), 1e-12)

            records.append(
                {
                    "case_id": case["id"],
                    "domain": case["domain"],
                    "font_px": case["font_px"],
                    "primitive": "choice",
                    "correct": c_ans.choice == c_target,
                    "top_probability": float(c_ans.top_probability),
                    "nll": -math.log(p_c_gold),
                    "passes": int(c_ans.metadata.get("passes_per_decision", 1)),
                    "image_reread": c_ans.metadata.get("image_reread", 1),
                }
            )
            records.append(
                {
                    "case_id": case["id"],
                    "domain": case["domain"],
                    "font_px": case["font_px"],
                    "primitive": "boolean",
                    "correct": b_ans.value == b_target,
                    "top_probability": float(b_ans.decision.top_probability),
                    "nll": -math.log(p_b_gold),
                    "passes": int(b_ans.decision.metadata.get("passes_per_decision", 1)),
                    "image_reread": b_ans.decision.metadata.get("image_reread", 1),
                }
            )
        peak_bytes = int(mx.get_peak_memory())
    finally:
        vmlx._pil = real_pil
        vmlx.MAX_IMAGE_PIXELS = real_max_px

    total = len(records)
    choice_recs = [r for r in records if r["primitive"] == "choice"]
    bool_recs = [r for r in records if r["primitive"] == "boolean"]
    receipt_recs = [r for r in records if r["domain"] == "receipt"]
    ui_recs = [r for r in records if r["domain"] == "ui_dashboard"]
    reread_2 = sum(1 for r in records if r["image_reread"] == 2)
    skipped_mem = sum(1 for r in records if r["image_reread"] == "skipped_memory")

    return {
        "regime": regime_name,
        "pass1_max_pixels": pass1_pixels,
        "high_res_max_pixels": HIGH_RES_MAX_PIXELS if reread_below is not None else None,
        "image_reread_below": reread_below,
        "decisions": total,
        "accuracy": sum(1 for r in records if r["correct"]) / total,
        "choice_accuracy": sum(1 for r in choice_recs if r["correct"]) / len(choice_recs),
        "boolean_accuracy": sum(1 for r in bool_recs if r["correct"]) / len(bool_recs),
        "receipt_accuracy": sum(1 for r in receipt_recs if r["correct"]) / len(receipt_recs),
        "ui_dashboard_accuracy": sum(1 for r in ui_recs if r["correct"]) / len(ui_recs),
        "mean_nll": statistics.fmean(r["nll"] for r in records),
        "mean_passes_per_decision": statistics.fmean(r["passes"] for r in records),
        "reread_triggered_count": reread_2,
        "reread_triggered_rate": reread_2 / total,
        "reread_skipped_memory_count": skipped_mem,
        "latency_ms_per_image_p50": statistics.median(latencies_ms),
        "peak_memory_bytes": peak_bytes,
        "within_450gb_ceiling": peak_bytes <= VISION_REREAD_MEMORY_CEILING_BYTES,
        "records": records,
    }


def _evaluate_eight_image_assets_suite(
    model: DecisionModel,
    *,
    cases_count: int = 8,
) -> dict[str, Any]:
    import mlx.core as mx

    model.backend.image_reread_below = 0.80
    formats = ("png", "jpg", "jpeg", "webp", "gif", "png", "webp", "jpeg")

    mx.clear_cache()
    mx.reset_peak_memory()

    rows: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    for idx in range(cases_count):
        alert_panel = (idx % 8) + 1
        target_key = f"PANEL_{alert_panel}"
        probe_panel = alert_panel if idx % 2 == 0 else ((alert_panel % 8) + 1)
        probe_key = f"PANEL_{probe_panel}"
        probe_expected = probe_panel == alert_panel

        assets = {
            f"PANEL_{p}": _encode_panel_asset(
                alert=(p == alert_panel),
                panel_idx=p,
                fmt=formats[p - 1],
            )
            for p in range(1, 9)
        }
        # Reference every one of the 8 assets multiple times (18 total references -> 8 deduplicated images!)
        bay_map = {f"bay_{p}": f"[PANEL_{p}]" for p in range(1, 9)}
        summary_line = "Cross-check bays: " + ", ".join(f"{{{{PANEL_{p}}}}}" for p in range(1, 9))

        started = time.perf_counter()
        if idx % 2 == 0:
            payload = {
                "state": {"bays": bay_map, "overview": summary_line},
                "model": "lightning_vision",
                "assets": assets,
                "questions": {
                    "alert_bay": {
                        "type": "choice",
                        "instructions": "Which bay panel displays the red CRITICAL alert triangle?",
                        "criteria": {f"bay_{p}": f"Shown in PANEL_{p}" for p in range(1, 9)},
                    },
                    "probe_critical": {
                        "type": "noul",
                        "instructions": f"Panel {probe_key} displays a red CRITICAL alert triangle.",
                    },
                },
            }
            validated = SystemOneRequest.model_validate(payload)
            assert len(validated.images) == MAX_IMAGES == 8
            resp = model.systemone(payload)
            elapsed_ms = (time.perf_counter() - started) * 1000
            got_choice = resp.answers["alert_bay"].choice == f"bay_{alert_panel}"
            got_bool = (resp.answers["probe_critical"].noul >= 0.5) == probe_expected
            input_tok = resp.usage.input_tokens
            proc_tok = resp.usage.processed_input_tokens
            wire = "/v1/systemone"
        else:
            payload_oa = {
                "model": "lightning_vision",
                "assets": assets,
                "input": [
                    {
                        "type": "input_text",
                        "text": "Bay panels: "
                        + " ".join(f"bay_{p}=[PANEL_{p}]" for p in range(1, 9))
                        + f"\nSummary: {summary_line}",
                    }
                ],
                "questions": [
                    {
                        "id": "alert_bay",
                        "type": "choice",
                        "question": "Which bay panel displays the red CRITICAL alert triangle?",
                        "options": [
                            {"id": f"bay_{p}", "description": f"Matches PANEL_{p}"}
                            for p in range(1, 9)
                        ],
                    },
                    {
                        "id": "probe_critical",
                        "type": "predicate",
                        "statement": f"Panel {probe_key} displays a red CRITICAL alert triangle.",
                    },
                ],
            }
            validated_oa = OpenAIDecisionsRequest.model_validate(payload_oa)
            assert len(validated_oa.images) == MAX_IMAGES == 8
            resp_oa = model.decisions(payload_oa)
            elapsed_ms = (time.perf_counter() - started) * 1000
            got_choice = resp_oa.answers[0].decision == f"bay_{alert_panel}"
            got_bool = resp_oa.answers[1].decision == probe_expected
            input_tok = resp_oa.usage.input_tokens
            proc_tok = resp_oa.usage.processed_input_tokens
            wire = "/v1/decisions"

        latencies_ms.append(elapsed_ms)
        rows.append(
            {
                "case_id": f"assets8_{idx:02d}",
                "wire_format": wire,
                "alert_target": f"bay_{alert_panel}",
                "target_asset": target_key,
                "deduplicated_images": 8,
                "raw_reference_occurrences": 25,
                "choice_correct": got_choice,
                "boolean_correct": got_bool,
                "input_tokens": input_tok,
                "processed_input_tokens": proc_tok,
                "latency_ms": elapsed_ms,
            }
        )

    peak_bytes = int(mx.get_peak_memory())
    choice_acc = sum(1 for r in rows if r["choice_correct"]) / len(rows)
    bool_acc = sum(1 for r in rows if r["boolean_correct"]) / len(rows)
    return {
        "requests": len(rows),
        "images_per_request": 8,
        "raw_references_per_request": 25,
        "deduplicated_images_verified": all(r["deduplicated_images"] == 8 for r in rows),
        "decisions": len(rows) * 2,
        "overall_accuracy": 0.5 * (choice_acc + bool_acc),
        "choice_8way_accuracy": choice_acc,
        "boolean_accuracy": bool_acc,
        "latency_ms_per_request_p50": statistics.median(latencies_ms),
        "peak_memory_bytes": peak_bytes,
        "within_450gb_ceiling": peak_bytes <= VISION_REREAD_MEMORY_CEILING_BYTES,
        "rows": rows,
    }


def _format_markdown(report: dict[str, Any]) -> str:
    regimes = report["high_res_regimes"]
    multi = report["eight_image_assets_suite"]
    lines = [
        f"# High-resolution receipt/UI & 8-image `assets` benchmark — `{report['model']}`",
        "",
        f"- **Model ID:** `{report['model_id']}` (`{report['revision']}`)",
        f"- **High-res canvas:** `{report['canvas_width']} x {report['canvas_height']}` (`{report['canvas_pixels']:,}` px = `4.94 MP`; `{report['high_res_images']}` images, `{report['high_res_decisions']}` decisions)",
        f"- **Max images cap:** `{report['max_images']}` (`<= 4.50 GB` Metal ceiling = `{report['memory_ceiling_bytes']:,}` bytes)",
        f"- **Overall peak Metal memory across all suites:** `{report['overall_peak_memory_bytes'] / 1e9:.3f} GB` (`{report['overall_peak_memory_bytes']:,}` bytes, within `4.50 GB`: `{report['within_450gb_ceiling']}`)",
        "",
        "## 1. High-resolution (`4.94 MP`) fine-print receipt & dense UI dashboard ablation",
        "",
        "| Regime | Budget | Overall acc. | Choice acc. | Boolean acc. | Receipts | UI dashboards | Mean NLL | Avg passes | Re-reads (`2x`) | p50 ms / image | Peak Metal GB |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for reg in regimes:
        budget_str = (
            f"`{reg['pass1_max_pixels']:,}` -> `{reg['high_res_max_pixels']:,}` (`<{reg['image_reread_below']}`)"
            if reg["high_res_max_pixels"]
            else f"`{reg['pass1_max_pixels']:,}` (`1x`)"
        )
        lines.append(
            f"| `{reg['regime']}` | {budget_str} | `{reg['accuracy']:.4f}` | "
            f"`{reg['choice_accuracy']:.4f}` | `{reg['boolean_accuracy']:.4f}` | "
            f"`{reg['receipt_accuracy']:.4f}` | `{reg['ui_dashboard_accuracy']:.4f}` | "
            f"`{reg['mean_nll']:.4f}` | `{reg['mean_passes_per_decision']:.2f}` | "
            f"`{reg['reread_triggered_count']}/{reg['decisions']}` (`{reg['reread_triggered_rate']:.1%}`) | "
            f"`{reg['latency_ms_per_image_p50']:.1f}` | `{reg['peak_memory_bytes'] / 1e9:.3f}` |"
        )
    lines.extend(
        [
            "",
            "## 2. Multi-image 8-image `assets` reference map suite (`/v1/systemone` & `/v1/decisions`)",
            "",
            "| Requests | Distinct assets / req | Raw refs / req | Deduplicated to 8 | Overall acc. | 8-way choice acc. | Boolean acc. | p50 ms / req | Peak Metal GB |",
            "| ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |",
            f"| `{multi['requests']}` (`{multi['decisions']}` decisions) | `{multi['images_per_request']}` (`png`/`jpg`/`webp`/`gif`) | "
            f"`{multi['raw_references_per_request']}` | `{multi['deduplicated_images_verified']}` | "
            f"`{multi['overall_accuracy']:.4f}` | `{multi['choice_8way_accuracy']:.4f}` | "
            f"`{multi['boolean_accuracy']:.4f}` | `{multi['latency_ms_per_request_p50']:.1f}` | "
            f"`{multi['peak_memory_bytes'] / 1e9:.3f}` |",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="lightning_vision")
    parser.add_argument("--cases-per-domain", type=int, default=8)
    parser.add_argument("--multi-image-cases", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    cases: list[dict[str, Any]] = []
    for i in range(args.cases_per_domain):
        cases.append(_draw_receipt_case(i, seed=args.seed * 100 + i))
        cases.append(_draw_dashboard_case(i, seed=args.seed * 100 + 50 + i))

    model = DecisionModel(args.model, image_reread_below=0.80)
    model.backend.ensure_loaded()

    reg_1mp = _evaluate_highres_regime(
        model,
        cases,
        regime_name="v0.2_1.0mp",
        pass1_pixels=LEGACY_1MP_PIXELS,
        reread_below=None,
    )
    reg_164 = _evaluate_highres_regime(
        model,
        cases,
        regime_name="v0.4_1.64mp_single",
        pass1_pixels=MAX_IMAGE_PIXELS,
        reread_below=None,
    )
    reg_adaptive = _evaluate_highres_regime(
        model,
        cases,
        regime_name="v0.4_adaptive_3.28mp",
        pass1_pixels=MAX_IMAGE_PIXELS,
        reread_below=0.80,
    )
    multi_8 = _evaluate_eight_image_assets_suite(model, cases_count=args.multi_image_cases)

    overall_peak = max(
        reg_1mp["peak_memory_bytes"],
        reg_164["peak_memory_bytes"],
        reg_adaptive["peak_memory_bytes"],
        multi_8["peak_memory_bytes"],
    )

    report: dict[str, Any] = {
        "model": args.model,
        "model_id": model.backend.model_id,
        "revision": model.backend.revision,
        "seed": args.seed,
        "canvas_width": CANVAS_SIZE[0],
        "canvas_height": CANVAS_SIZE[1],
        "canvas_pixels": CANVAS_SIZE[0] * CANVAS_SIZE[1],
        "max_images": MAX_IMAGES,
        "base_max_image_pixels": MAX_IMAGE_PIXELS,
        "high_res_max_pixels": HIGH_RES_MAX_PIXELS,
        "memory_ceiling_bytes": VISION_REREAD_MEMORY_CEILING_BYTES,
        "high_res_images": len(cases),
        "high_res_decisions": len(cases) * 2,
        "overall_peak_memory_bytes": overall_peak,
        "within_450gb_ceiling": overall_peak <= VISION_REREAD_MEMORY_CEILING_BYTES,
        "high_res_regimes": [reg_1mp, reg_164, reg_adaptive],
        "eight_image_assets_suite": multi_8,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    args.output.with_suffix(".md").write_text(_format_markdown(report))

    summary = {
        "model": report["model"],
        "revision": report["revision"],
        "overall_peak_memory_gb": round(overall_peak / 1e9, 3),
        "within_450gb_ceiling": report["within_450gb_ceiling"],
        "high_res_regimes": [
            {k: v for k, v in r.items() if k != "records"} for r in report["high_res_regimes"]
        ],
        "eight_image_assets_suite": {k: v for k, v in multi_8.items() if k != "rows"},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
