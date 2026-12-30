# Ecosystem requirements: OpenDecision `v0.3.0`

Status: `v0.3.0` shipped 30 Dec 2026 (`M6`–`M9` closed) and `M10` (`#56`, `#57`,
`#62`, `#63`) closed on `main`, after `0.2.0` (`M1`–`M5` closed, 24 Oct 2026).
Executed under [Master Epic #76][epic76] (`M6` → `M10`; Tier-2 `>16 GB` models
deferred to `v0.4+`). Each item records its ID, audit fixes, and acceptance bar.

[epic76]: https://github.com/GuilhermeBianeck/OpenDecision/issues/76

## What changed in the field (late 2026)

1. **Post-Jev landscape.** After Jev (`1.13`–`1.16`), 4B dense and 4B-active MoE
   open-weight models lead latency- and cost-adjusted decision rankings
   (`H2O-Lightning-4B v2.0.6`, `Torchcast 4B v1.3`, `Strands Decider v2 26B-A4B`,
   `Saif-2B-r3`). Two-way prefill, 255-option single-token pools, explicit
   fallbacks, and control-token escaping are baseline; `POST /v1/systemone` is
   the shared wire API.
2. **Benchmarks.** JevBench (`v1.8`, `231` public items + sealed tiers) and
   `LocalLLaMA/typed-decisions` run directly on `/v1/systemone`. Jev Decision
   Index `0.4.1` (`140k+` text, `12k+` vision) requires gated `cais/hle` auth
   and `~20+` hours/model on a 16 GB Mac, so it is excluded from release gates.
3. **`v0.2.0` `lightning` baseline.** `netprojects/h2o-lightning-4b-mlx-q4`
   (`v1.1`, `Apache-2.0`) scores `204/231` (`88.3%`, chance-corrected `82.9%`)
   on JevBench public, `0.940` test accuracy (`0.945` at `K=2`), `0.0085`
   calibrated ECE (`0.1070` uncal), `0.007` negation gap, and `2.6%`
   opinion-flip at `107.4 ms` warm `p50` and `4.46 GB` peak.

## Where OpenDecision stands

| Area | `v0.2.0` baseline | Leading open alt. | `v0.3.0` target |
| --- | --- | --- | --- |
| Mac default | `lightning` v1.1 (`204/231`, `0.940`, `0.0085` ECE) | `H2O-Lightning-4B v2.0.6` (`207/231`) | `>= 206/231`, `>= 0.945`, `<= 4.50 GB` |
| 2B fallback | `qwen35` (`139/231`, `0.799`, `69.6%` op-flip) | `Saif-2B-r3` (`Apache-2.0`) | `>= 175/231`, `<= 2.6 GB`, `<= 15%` flip |
| Off-Mac `auto` | `base` 150M (`0.675`, `78.4%` op-flip) | `Largha-150M`, CUDA `Lightning v2` | CPU `<= 35 ms`, `<= 1.5 GB`; CUDA `>= 205` |
| Option cap | `26` (1 pass); `>26` uses `choose_wide` | `255` in 1 pass | `2..255` in 1 pass (`PREFILL=""`) |
| Attention/KV | 1-way cached (`mlx_decoder.py:155-169`) | 2-way full-attention prefill | Internal `<= 4,096`-tok 2-way loop |
| Calibration | `choice`-only `T`; `base` verif `0.0407→0.3642` | Per-type `T` + abstention | Decoupled `T_statement`, pooled `T_score` |
| Abstain / ctx | `6.25%` ambig; `262 KiB`; `0.25–0.50` tail | `is_fallback`, `head_tail`, `422` | `is_fallback`, `head_tail`, `2 MiB` cap |
| Safety / ship | `54.2%` prose-inj; no PyPI package | Escaping; single-pass screen | `r"\u003c"`, `<= 25%` screen, `0.3.0` |

## Hard guardrails

- **Memory ceiling:** Default 16 GB Apple Silicon paths (`auto`, `lightning`,
  `lightning_vision`) stay `<= 4.50 GB` peak alongside a desktop session.
- **Licensing & pins:** Active catalog entries require `Apache-2.0` or `MIT`
  and 40-char SHA pins; legacy `LFM-1.0` aliases (`lfm25`, `lfm25_26b`) are
  deprecated and excluded from `auto` and `task=`.
- **Offline safe loading:** Runtime enforces `local_files_only=True`,
  safetensors only, `trust_remote_code=False`, and no remote URL fetches.

## Shipped `v0.3.0` roadmap (`M6` → `M9`, 14 issues)

### M6 — Foundation & `H2O-Lightning-4B v2.0.6`

- **#67 (`SEC-1`) Control-token escaping.** Emit 6-char literal `r"\u003c"` /
  `r"\u003e"` (never Python `"\u003c"`, a no-op) only inside regex-matched
  `added_tokens_decoder` / special tokens — never globally mangling `<` in
  code or math. Cover `state`, `question`, `choices`, `levels`,
  `locate(target=...)`, and `apply_chat_template`. *Accept:* 0 injectable
  special-token IDs; benign `<` operators unchanged byte-for-byte.
- **#55 (`ARCH-2`) Single-pass 255-option label pool.** Use H2O `v2.0.6` labels:
  `0..75` single chars plus `180` trained 2–3 char BPE subwords for `76..255`,
  with `PREFILL=""`, `label_prefix=""` (no `" "` prefix splitting Greek tokens
  in `decision_mlx.py`), and `logsumexp` over the active slice. *Accept:* load
  asserts `len(ids) == 1` per label; `/v1/systemone` serves `2..255` (fixes `503`).
- **#54 (`ARCH-1`) Internal two-way attention loop.** Add an internal
  `<= 4,096`-token layer loop with `mask=None` on full-attention blocks,
  `ssm_mask` preserved on DeltaNet (MLX), and a PyTorch `is_causal=False` ctx
  mgr; expose no public wire knobs. Two-way blocks KV prefix sharing, so
  auto-switch to cached 1-way when sharing dominates. *Accept:* matches H2O
  `bf16` reference; no `[S, S]` mask allocation; peak `<= 4.50 GB`.
- **#50 (`MODEL-4`) Upgrade `lightning` to `H2O-Lightning-4B v2.0.6`.** Convert
  and pin an MLX Q4 build (none exists on HF yet). Load PyTorch via
  `Qwen3_5ForConditionalGeneration` in `decoder.py`, set `model.visual = None`,
  and clone hybrid cache instead of calling `LinearAttentionLayer.crop()`.
  *Accept:* `>= 206/231` public, `>= 0.945` test acc, `<= 0.015` ECE,
  `<= 4.50 GB` peak; MLX and PyTorch smoke tests pass.

### M7 — Additional backbones & routing

- **#51 (`MODEL-5`) Decision-trained 2B fallback.** Replace `qwen35`
  (`139/231`, `69.6%` opinion-flip) with pure-text `GyrTech/saif-2b-r3`
  (`Apache-2.0`, SHA-pinned). *Accept:* `>= 175/231` public, `>= 0.85` test acc,
  opinion-flip `<= 15%`, `<= 2.6 GB` peak.
- **#52 (`MODEL-6`) Portable off-Mac `auto` defaults.** Pin 1-pass
  `Phocinae-Largha-150M-v1` (`ModernBertForMaskedLM`; `Vela 3.1` and
  `WaterSheep` fail `trust_remote_code=False`), generalize ONNX beyond `tiny`,
  and add CUDA VRAM + Windows RAM detection in `memory.py`. *Accept:* CPU
  `p50 <= 35 ms`, `<= 1.5 GB` RSS, opinion-flip `<= 20%`; ONNX parity and
  memory unit tests pass.
- **#53 (`MODEL-7`) License CI gate & routing refresh.** Enforce `Apache-2.0` /
  `MIT` + SHA pins in `tests/test_catalog_licenses.py`, then refresh
  `opendecision.routing` after `#50`–`#52` measurements land. *Accept:* CI
  rejects non-OSI/unpinned entries; Tier-2 `>16 GB` models stay in `v0.4+`.

### M8 — Calibration, abstention, safety & context

- **#58 (`CAL-1` + merged `CAL-4`) Cluster-bootstrap scalar `T` & decoupled
  primitives.** Fit scalar `T` with group-clustered bootstrap and ECE guard.
  Decouple `T_statement` from `T_choice[2]` and use one pooled `T_score`
  (`core.jsonl` score is `K=4` cal/val vs `K=3` test), fixing `base`
  verification ECE (`0.0407 → 0.3642`, 9× worse). Drop `noul_floor=0.801` and
  10,240-dim `ResidualCalibrator` (underdetermined on `14` groups / `741` rows;
  `lightning` v1.1 already gets `0.0085` test ECE). *Accept:* `base` verif ECE
  stops regressing; ECE-regressing profiles are rejected.
- **#59 (`CAL-2`) Per-`K` validation cutoffs & `--iid`-only LTT.** Publish
  empirical per-`K` validation thresholds without bundled `core.jsonl` risk
  guarantees: `alpha=0.05` at 95% confidence needs `n >= 59` i.i.d. zero-error
  units, vs `32/16/9` correlated seeds (`K=2/4/12`, 13× copies). Keep LTT
  opt-in under `--iid`. *Accept:* no bundled `target_risk`; default splits
  refuse `--iid` guarantees.
- **#60 (`CAL-3`) Explicit fallback option & `idk_cutoff`.** Add
  `ChoiceOption(is_fallback=True)` + `idk_cutoff` without virtual
  `decision_sink` (no `K=255` overflow or `K=2 → K=3` shift). Relax
  `DecisionResult.consistent_result` in `schemas.py` for non-argmax fallback
  selection. *Accept:* fallback validates cleanly and raises ambiguous abstention.
- **#68 (`SEC-2`) Single-pass screening.** Combine `choose_batch` +
  `statement_batch` in one prefill (fixing `api.py:657-659`, now two prefills /
  `+100%` latency) and drop `provenance_gate=True`. Measure on `n >= 300`.
  *Accept:* `<= 25%` overhead, `<= 2%` FPR, recall logged on `n >= 300`.
- **#69 (`CTX-2`) `head_tail`, `prefix` & strict `error` truncation.** Add
  `head_tail`, `prefix`, and `error` (`422`), raising `MAX_STATE_CHARACTERS`
  (`schemas.py:15`, `262_144`) to `2 MiB` when `truncation != "error"`. Keep
  BM25 optional within a `<= 3,072`-token budget (avoids `6–13 s` `8k–16k`
  prefill); fix `long_context_curve.py` `min(max(lengths), context_limit)`. *Accept:*
  `error` returns `422`; `head_tail` lifts tail acc within `<= 4.50 GB`.

### M9 — Evaluation & release

- **#70 (`EVAL-4`) Coherence probes & public suites.** Add clone-splitting and
  partition-additivity (`p(A ∪ B)` vs `p(A) + p(B)`) to `opendecision
  consistency`; commit JevBench `231` and `LocalLLaMA/typed-decisions` runs (no
  gated 20+ hr `cais/hle` Decision Index `0.4.1` blocker). Also ship the
  `vision_mlx.py:134` `logits_to_keep=1` + post-expansion token-length fix
  (stops `12.71 GB` logits alloc; 8-image expansion stays in `#63`).
  *Accept:* hash-pinned reports committed; `vision_mlx.py` memory test passes.
- **#77 (`REL-1`) Release `0.3.0` artifacts & OIDC workflows.** Build wheel,
  sdist, and `@opendecision/client` tarball in `.github/workflows/release.yml`
  with OIDC Trusted Publishing (`id-token: write`) for PyPI and npm (gated on
  repo variables while the unrelated PyPI `opendecision` project name is
  resolved). *Accept:* clean venv installs `opendecision==0.3.0`.

## M10 — Post-`0.3.0` wave (shipped on `main`, closed)

- **#56 (`ARCH-3`)** Opt-in conditional prefill re-read (`--reread-below`, `2000` tok).
- **#57 (`ARCH-4`)** Balanced Latin-square shared-KV layouts & `--order-averaging auto`
  (`0.28%` flips at `86.1 ms` `p50`, `0.9551` test acc on `lightning`).
- **#62 (`API-6`)** OpenAI `POST /v1/decisions` & `.decisions()` (`/api/alpha/decisions` dropped).
- **#63 (`VIS-3`)** Named `assets` map, `8`-image `1.64 MP` budget & `< 0.80` `3.28 MP`
  memory-guarded re-read (`<= 4.08 GB` Metal; Tier-2 `>16 GB` models stay out of 16 GB default).

## Cut and merged trail

- **Cut:** `#64` (`VIS-4` generative `box` v2), `#65` (`EXT-1` generative span
  `locate`, collides with `DecisionModel.locate()`), `#66` (`OBS-1` pre-PyPI
  OpenInference / `NoulXP` manifest).
- **Merged / closed:** `#61` (`CAL-4`) merged into `#58`; Phase Epics
  `#71`–`#75` closed in favor of direct [Master Epic #76][epic76] sub-issues.

## Order of work

Execute sequentially under [Master Epic #76][epic76]:

1. **M6** (`#67` → `#55`, `#54` → `#50`): escaping, 255 labels, 2-way, `v2.0.6`.
2. **M7** (`#51`, `#52`, `#53`): `saif-2b-r3`, `Largha-150M`, license CI, routing.
3. **M8** (`#58`, `#59`, `#60`, `#68`, `#69`): calibration, fallback, screen, ctx.
4. **M9** (`#70`, `#77`): coherence/public suites, `vision_mlx` fix, `0.3.0` ship.
