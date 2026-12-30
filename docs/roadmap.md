# Roadmap

OpenDecision shipped **`0.3.0`** on 30 December 2026 (`M6`–`M9` closed) and
completed `M10` (`#56`, `#57`, `#62`, `#63`) on `main`, following **`0.2.0`** on
24 October 2026 (`M1`–`M5` closed). Full `M6`–`M10` specifications and `v0.4+`
directions live in [ecosystem-requirements.md](ecosystem-requirements.md) under
[Master Epic #76](https://github.com/GuilhermeBianeck/OpenDecision/issues/76).

## Shipped in `0.3.0` (`M6`–`M9`, closed)

- **M6 — Foundation & `H2O-Lightning-4B v2.0.6` (`#67`, `#55`, `#54`, `#50`):**
  literal `\u003c` / `\u003e` tokenizer control-token escaping (`0` injectable
  special-token IDs), single-pass 255-option `WIDE_LABELS` readout with
  surface-variant `logsumexp` (`choose_wide` up to `2,048`), internal
  `<= 4,096`-token two-way full-attention prefill, and `lightning` /
  `lightning_torch` upgraded to `H2O-Lightning-4B v2.0.6` (`208/231` JevBench
  public, `0.9465` test accuracy, `0.0158` ECE, `80.5–80.8 ms` p50,
  `4.21–4.40 GB` peak).
- **M7 — Additional backbones & routing (`#51`, `#52`, `#53`):** pure-text 2B
  `saif` / `saif_torch` low-memory fallback (`189/231` public, `0.9041` test
  accuracy, `35.8–36.5 ms` p50, `2.31 GB` peak, `7.39%` opinion flip),
  single-pass `largha` CPU default (`25.1 ms` PyTorch / `22.6 ms` ONNX, `0.0%`
  order flips), generalized SHA-256 ONNX runtime, CUDA + Windows free-memory
  probes, CI OSI license gate (`tests/test_catalog_licenses.py`), and refreshed
  9-task `opendecision.routing`.
- **M8 — Calibration, abstention, safety & context (`#58`, `#59`, `#60`, `#68`, `#69`):**
  decoupled `T_choice[K]`, `T_statement`, and pooled `T_score` with 200-replicate
  cluster-bootstrap validation-ECE guards (`base` verification ECE
  `0.3642 → 0.0385`), empirical per-`K` cutoffs (`certified=False`) and opt-in
  `--iid` downward LTT, explicit `ChoiceOption(is_fallback=True)` + `idk_cutoff`
  (`100%` ambiguous fallback on `lightning`), single-pass 4-class `ask()` /
  `guards.screen()` defense (`100%` recall, `0.67%–2.00%` FPR, `+23.65%` p50 on
  `n=330`), and `2 MiB` states with `head_tail` / `prefix` / `error` (`422`)
  truncation (`0.833` tail accuracy at `32k` & `64k`).
- **M9 — Evaluation & release (`#70`, `#77`):** `clone_stability` and
  `partition_additivity` coherence probes, committed `LocalLLaMA/typed-decisions`
  (`2,000` decisions) and JevBench `231` suites ([submissions.md](submissions.md)),
  `vision_mlx.py` `logits_to_keep=1` + post-image-expansion `max_length` fix, and
  `v0.3.0` release distributions + OIDC Trusted Publishing workflow
  (`.github/workflows/release.yml`).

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
full `0.3.0` and `0.2.0` release records and verified reports.

## Shipped on `main` post-`0.3.0` (`M10`, closed)

- **`#56` (`ARCH-3`):** opt-in conditional prefill re-read (`--reread-below`,
  `reread_max_tokens=2000`, `passes_per_decision`, `processed_input_tokens`).
- **`#57` (`ARCH-4`):** balanced antipodal Latin-square option layouts,
  shared-KV one-way prefix rotation, and `--order-averaging auto` (`0.28%`
  order flips at `86.1 ms` warm `p50`, `0.9551` test accuracy on `lightning`).
- **`#62` (`API-6`):** OpenAI `POST /v1/decisions` and `.decisions()` across
  Python and TypeScript SDKs (`/api/alpha/decisions` omitted).
- **`#63` (`VIS-3`):** named image `assets` map with deduplication, `8`-image
  `1.64 MP` base budget, and memory-guarded `< 0.80` `3.28 MP` adaptive re-read
  (`<= 4.08 GB` peak Metal).

## Future directions (`v0.4+`)

- Tier-2 `>16 GB` models (e.g., `Strands 26B-A4B`), independent deployment
  corpora, CoreML/dynamic server batching, and optional distillation scripts
  under [training/README.md](../training/README.md).
