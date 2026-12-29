# Roadmap

OpenDecision shipped **`0.2.0`** on 24 October 2026 (`M1`–`M5` closed). Active
planning for **`0.3.0`** lives in [ecosystem-requirements.md](ecosystem-requirements.md)
under [Master Epic #76](https://github.com/GuilhermeBianeck/OpenDecision/issues/76).

## Shipped in `0.2.0` (`M1`–`M5`, closed)

- **M1 — Standard API:** `POST /v1/systemone` (`choice`, `score`, `noul`),
  structured JSON criteria, `gzip`/`zstd` bodies up to `32 MiB`, `usage` counts,
  Python `Client` / `DecisionModel.systemone()`, and TypeScript `systemone()`.
- **M2 — Comparable evaluation:** JevBench `231` public items, negation
  consistency, and option-order invariance via `opendecision consistency`.
- **M3 — Decision-trained default:** `lightning` (`H2O-Lightning-4B` MLX 4-bit,
  `204/231` public, `0.940` test accuracy, `0.0085` calibrated ECE) promoted to
  Apple-silicon `auto`, with `MODEL-3` free-memory guards and `qwen35` fallback.
- **M4 — Long context & robustness:** chunked MLX prefill (`16k` `lightning`,
  `32k` `qwen35`), `scripts/long_context_curve.py`, appended-opinion flip probe,
  and `--order-averaging K`.
- **M5 — Experimental images:** `lightning_vision` (up to 4 offline images) and
  the `box` question (mean IoU `0.89` on 24 synthetic targets).

See [CHANGELOG.md](../CHANGELOG.md) and [PROGRESS.md](../PROGRESS.md) for the
full `0.2.0` release record and verified reports.

## Active `v0.3.0` (`M6` → `M9`)

Executed sequentially under [Master Epic #76](https://github.com/GuilhermeBianeck/OpenDecision/issues/76);
full specs and acceptance bars are in [ecosystem-requirements.md](ecosystem-requirements.md):

1. **M6 — Foundation & `H2O-Lightning-4B v2.0.6`:** `#67` (`SEC-1`), `#55`
   (`ARCH-2`), `#54` (`ARCH-1`), `#50` (`MODEL-4`).
2. **M7 — Additional backbones & routing:** `#51` (`MODEL-5`), `#52` (`MODEL-6`),
   `#53` (`MODEL-7`).
3. **M8 — Calibration, abstention, safety & context:** `#58` (`CAL-1`+`CAL-4`),
   `#59` (`CAL-2`), `#60` (`CAL-3`), `#68` (`SEC-2`), `#69` (`CTX-2`).
4. **M9 — Evaluation & release:** `#70` (`EVAL-4`, plus `vision_mlx.py:134`
   `logits_to_keep=1` fix) and `#77` (`REL-1` PyPI/npm `0.3.0` release).

## Deferred (`M10`, `v0.4+`)

- `#56` (`ARCH-3` conditional 2× prefill re-read), `#57` (`ARCH-4` balanced
  shared-KV layouts), `#62` (`API-6` OpenAI `/v1/decisions`), `#63` (`VIS-3`
  8-image `3.28 MP` expansion), and Tier-2 `>16 GB` models (e.g., `Strands 26B-A4B`).
- Independent deployment corpora, CoreML/dynamic server batching, and optional
  training/distillation scripts under [training/README.md](../training/README.md).
