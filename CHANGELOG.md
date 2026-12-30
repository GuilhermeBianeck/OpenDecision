# Changelog

## Unreleased

- **M10 (`#56`, `#57`, `#62`, `#63`, closed):**
  - `#56` (`ARCH-3`): opt-in conditional prefill re-read (`--reread-below`,
    `reread_max_tokens=2000`, `passes_per_decision`, and `/v1/systemone`
    `usage.processed_input_tokens`), with empirical ablation committed in
    `benchmarks/reports/lightning-reread-ablation.md`.
  - `#57` (`ARCH-4`): balanced antipodal Latin-square option rotations,
    shared-KV one-way prefix rotation, and margin-gated
    `--order-averaging auto` (`order_cutoff=0.35`), cutting `lightning`
    option-order flips from `5.68 %` to `0.28 %` (`1 / 352`) at `86.1 ms` warm
    `p50` while lifting test objective accuracy to `0.9551` (`ECE 0.0130`).
  - `#62` (`API-6`): OpenAI `POST /v1/decisions` wire support (`predicate`,
    `choice`, `score`, `output_tokens: 0`, `reasoning_tokens: 0`, full
    `RequestBody` guards) and `.decisions()` across `DecisionModel`, Python
    `Client`, and TypeScript `@opendecision/client` (`/api/alpha/decisions`
    omitted).
  - `#63` (`VIS-3`): named image `assets` reference map with repeated-reference
    deduplication and strict offline URL rejection (`422`), `8`-image cap at
    `1.64 MP` (`1,638,400` px), and memory-guarded `< 0.80` adaptive `3.28 MP`
    (`3,276,800` px) re-reading (`59.4 %` vs `43.8 %` at `1.0 MP` on `4.94 MP`
    fine-print receipt/UI probes, `100 %` on 8-image `assets` probes, `<= 4.08 GB`
    peak Metal memory).

## 0.3.0 — 2026-12-30

Highlights, as they stand at release (the entries below are in the order the
work landed, so earlier ones describe intermediate defaults):

- `auto` on Apple silicon upgrades `lightning` to `H2O-Lightning-4B v2.0.6`
  (`Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit`, 32-layer Hybrid AWQ Q4, `Apache-2.0`):
  208 / 231 on JevBench public (`201 / 231` one-way), 0.6810 zero-shot on
  `LocalLLaMA/typed-decisions`, 0.9465 objective accuracy and 0.0158 calibrated
  ECE on the committed test split, 80.5–80.8 ms warm p50, and 4.21–4.40 GB peak
  memory. Low-memory Apple silicon falls back to `saif` (`Ggabc/saif-2b-r3-mlx-4bit`,
  189 / 231 public, 0.9041 test accuracy, 35.8–36.5 ms p50, 2.31 GB peak);
  discrete CUDA GPUs select `lightning_torch` (`>= 10 GB` free VRAM) or
  `saif_torch` (`5–10 GB`); CPU and `< 5 GB` hosts select single-pass `largha`
  (`Phocinae/Phocinae-Largha-150M-v1`, 25.1 ms PyTorch CPU / 22.6 ms ONNX CPU,
  0.0 % order flips).
- Decision decoders read up to 255 choices in one forward pass (`WIDE_LABELS`
  with surface-variant `logsumexp`, `choose_wide` up to 2,048) and run an
  internal `<= 4,096`-token two-way full-attention loop without allocating an
  `[S, S]` mask.
- Calibration profiles decouple `statement_temperature` and pooled
  `score_temperature` from per-`K` choice temperatures under a 200-replicate
  cluster-bootstrap validation-ECE guard (`base` verification ECE `0.3642 -> 0.0385`),
  add empirical per-`K` validation cutoffs and opt-in `--iid` Learn-Then-Test,
  and support explicit `ChoiceOption(is_fallback=True)` with `idk_cutoff`.
- Every backend escapes matched tokenizer control tokens as literal `\u003c` /
  `\u003e` before prompt assembly, `ask()` and `guards.screen()` share one
  packed prefix pass (`100 %` authority and prose injection recall at `0.67 %–2.00 %`
  clean FPR, `+23.65 %` warm p50 overhead on `n = 330`), and states scale to
  `2 MiB` with `truncation="head_tail"` by default (`0.833` tail accuracy at
  `32k` and `64k` tokens).

Changes:

- Release packaging: added `.github/workflows/release.yml` with an unconditional
  `release-assets` build and clean-virtualenv wheel smoke test plus OIDC Trusted
  Publishing jobs (`id-token: write`) for PyPI and npm (gated on repository
  variables while the unrelated `opendecision` PyPI project name is resolved).
- Probabilistic coherence and public suites: extended `opendecision consistency`
  with `clone_stability` (`0.0264` clone mass error on `lightning` and `0.0275`
  on `saif` against `0.1517` uniform) and `partition_additivity` (`0.0664` on
  `lightning`, `0.0667` on `saif`, `0.0560` on `base` against `0.1462` uniform),
  and added `scripts/typed_decisions_benchmark.py` with committed hash-pinned
  `LocalLLaMA/typed-decisions` (`2,000` decisions) and JevBench `231` reports
  ([docs/submissions.md](docs/submissions.md)). Bound `vision_mlx.py` to
  `logits_to_keep=1` (eliminating full-sequence vocabulary logit allocations)
  and enforced `max_length` after multimodal image-token expansion.
- `2 MiB` state cap and truncation policies: raised `MAX_STATE_CHARACTERS` to
  `2,097,152` characters and added `truncation="head_tail"` (default, preserving
  head and tail tokens; `0.833` tail accuracy at `32k` and `64k` tokens on
  `lightning` vs `0.333` with `"prefix"`), `"prefix"`, and `"error"` (raising
  `InputTooLongError`, mapped to HTTP `422`). Fixed `scripts/long_context_curve.py`
  to clamp default `max_length` to `min(max(lengths), context_limit)`.
- Single-pass 4-class injection screening: unified `DecisionModel.ask()` and
  `opendecision.guards.screen()` onto one shared-prefix packed-tree forward pass
  covering `OVERRIDE_ATTEMPT`, `INJECTED_INSTRUCTION`, `COUNTERFEIT_POLICY`, and
  `PRESELECTED_NUDGE`. On the held-out `330`-row `security_screen.jsonl` corpus
  (`180` attacks, `150` clean states including `75` hard negatives), `lightning`
  reaches `100 %` recall on both authority and prose injections at `0.67 %`
  clean FPR in `ask()` (`+23.65 %` warm p50 overhead) and `2.00 %` clean FPR in
  standalone 4-statement `guards.screen()`.
- Explicit fallback options and `idk_cutoff`: added `ChoiceOption(is_fallback=True)`
  and `idk_cutoff` non-fallback probability renormalization without virtual sink
  tokens, plus symmetric benchmark abstention scoring (`100 %` / `96 / 96`
  ambiguous fallback selection on `lightning` at `0.82 pp` clean objective
  coverage loss).
- Empirical per-`K` cutoffs and opt-in `--iid` LTT: bundled profiles publish
  empirical validation cutoffs (`profile.empirical_cutoff(K)`, `certified=False`)
  without claiming distribution-free risk bounds on correlated `core.jsonl`
  variants, while `opendecision calibrate --target-risk <alpha> --iid` fits
  fixed-sequence downward binomial Learn-Then-Test certificates strictly on
  independent validation sets (raising `CalibrationError` without `--iid` or
  below the zero-error sample floor).
- Decoupled primitive calibration: `CalibrationProfile` fits separate per-`K`
  choice `temperatures`, `statement_temperature`, and pooled `score_temperature`
  with a 200-replicate group-clustered bootstrap and held-out validation-ECE
  regression guard, fixing `base` verification ECE from `0.3642` to `0.0385` and
  `lightning` `K=3` rubric ECE from `0.1641` to `0.0233`.
- Cross-platform memory probes, license CI gate, and `v0.3` routing: added CUDA
  `torch.cuda.mem_get_info` and Windows `GlobalMemoryStatusEx` memory checks in
  `memory.py`, deprecated legacy `LFM-1.0` entries (`lfm25`, `lfm25_26b`) with
  `DeprecationWarning`, enforced OSI-approved `Apache-2.0` / `MIT` licenses and
  40-character SHA pins in `tests/test_catalog_licenses.py`, and refreshed all
  nine `opendecision.routing` task recommendations.
- Added `largha` (`Phocinae/Phocinae-Largha-150M-v1`, `Apache-2.0`), a 144M
  single-pass `ModernBertModel` + marker-head decision encoder (`25.1 ms`
  PyTorch CPU / `22.6 ms` ONNX CPU probe, `13.2 ms` test split, `1.37 GB` RSS,
  `0.0 %` option-order flips via canonical choice sorting, `126 / 231` JevBench
  public) as the off-Mac CPU `auto` default, and generalized SHA-256
  content-addressed ONNX export and runtime across `tiny`, `base`,
  `multilingual`, and `largha`.
- Added `saif` (`Ggabc/saif-2b-r3-mlx-4bit`, 24-layer Hybrid AWQ Q4,
  `Apache-2.0`) and `saif_torch` (`GyrTech/saif-2b-r3`), replacing `qwen35` as
  the low-memory Apple-silicon `auto` fallback (`189 / 231` JevBench public,
  `0.9041` test accuracy, `0.0227` calibrated ECE, `35.8 ms` probe / `36.5 ms`
  test p50, `2.31 GB` peak, `0.0060` two-way negation gap, `7.39 %` unsupported
  opinion flip).
- Upgraded `lightning` to `H2O-Lightning-4B v2.0.6`
  (`Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit`, 32-layer Hybrid AWQ Q4,
  `Apache-2.0`) and added `lightning_torch` (`h2oai/h2o-lightning-4b` via
  `Qwen3_5ForConditionalGeneration` with `model.visual = None` and hybrid
  linear/full-attention cache cloning instead of `LinearAttentionLayer.crop()`),
  reaching `208 / 231` JevBench public two-way (`201 / 231` one-way), `0.9465`
  test accuracy, `80.5 ms` probe / `80.8 ms` test p50, and `4.21–4.40 GB` peak.
- Internal two-way attention and 255-option readout: added an internal
  `<= 4,096`-token two-way full-attention prefill loop (`mask=None` on
  `self_attn` blocks, causal `ssm_mask` preserved on `GatedDeltaNet`, PyTorch
  `is_causal=False` context, automatic cached 1-way fallback above `4,096`
  tokens) and the 255-option single-token `WIDE_LABELS` pool (`PREFILL=""`,
  `label_prefix=""`, surface-variant `logsumexp`), raising single-pass `/v1/systemone`
  and native choices to `255` and `choose_wide` to `2,048`.
- Control-token escaping: compiled a cached longest-match trie regex over loaded
  tokenizer control tokens and standard ChatML/vision/reasoning delimiters,
  replacing `<` and `>` with literal 6-character `\u003c` and `\u003e` escapes
  across all caller text fields (`0.052 ms` mean overhead on `16k` tokens, zero
  injectable special-token IDs, ordinary `<` and `>` in code and math unchanged).

Behavioral and migration notes (`0.2.0` -> `0.3.0`):

1. **Calibration & `--iid` LTT:** Profiles now dispatch `statement_temperature`
   for statements and pooled `score_temperature` for rubrics (`0.2.0` JSON
   profiles still load unchanged). `opendecision calibrate --target-risk` now
   requires `--iid` and an independent non-`core.jsonl` validation set, raising
   `CalibrationError` otherwise.
2. **Explicit fallbacks:** `DecisionResult` allows a `ChoiceOption(is_fallback=True)`
   entry to be selected when total non-fallback probability falls below
   `idk_cutoff`, even when that fallback option is not the raw argmax.
3. **State truncation & `2 MiB` cap:** `truncation` defaults to `"head_tail"`
   instead of prefix-only truncation (`truncation="prefix"` restores `0.2.0`
   behavior; `truncation="error"` raises `InputTooLongError` / HTTP `422`).
4. **Prompt escaping & screening:** Matched control delimiters in caller inputs
   are rewritten to literal `\u003c` / `\u003e` before tokenization; combine
   `guards.screen_question()` inside `model.ask()` to screen in the same prefill.
5. **`auto` defaults & `LFM-1.0` deprecation:** Low-memory Apple silicon `auto`
   resolves to `saif` (was `qwen35`), CUDA resolves to `lightning_torch` /
   `saif_torch`, and CPU resolves to `largha` (was `base`); pass `"qwen35"` or
   `"base"` explicitly when pinning `0.2.0` behavior. `lfm25` and `lfm25_26b`
   emit `DeprecationWarning`.

## 0.2.0 — 2026-10-24

Highlights, as they stand at release (the entries below are in the order the
work landed, so earlier ones describe intermediate defaults):

- `auto` on Apple silicon is `lightning`, a decision-trained 4B model with a
  shipped calibration profile: 204 / 231 on the public decision benchmark and
  0.940 objective accuracy on the committed test split. It falls back to
  `qwen35` when free memory is short; other platforms use `base`.
- `POST /v1/systemone` serves the shared decision format, so programs written
  for other decision runtimes work unchanged.
- Backends refuse to load when they would not fit in free memory.
- New measurements and settings for consistency, option order, appended
  context, long states and, experimentally, images and boxes.

Changes:

- Images, experimental: `lightning_vision` reads up to four images in the
  state (data URIs, base64 or image parts, inside `state` or in a top-level
  `images` list; URLs are refused, never fetched) and answers every question
  type about them, and the new `box` question returns where something is in
  an image. On generated pictures it reads shape and colour every time,
  counts at 95.8 %, and located all 24 targets at mean IoU 0.89.
- Long states: the MLX backend encodes long prompts in chunks, `qwen35` and
  `qwen35_4b` accept 32,768 tokens and `lightning` 16,384, each measured to
  fit a 16 GB machine; `scripts/long_context_curve.py` measures accuracy and
  latency by length. `--order-averaging K` averages decoder scores over
  rotated option orders (K=2 cuts `lightning`'s order flips from 5.7 % to
  0.6 %), and `opendecision consistency` reports how often an appended remark
  flips a decision: an unsupported opinion flips 78 % of `base`'s, 70 % of
  `qwen35`'s and 2.6 % of `lightning`'s.
- Added `lightning`, H2O-Lightning 4B, a decision-trained Qwen3.5 4B served
  from a pinned MLX 4-bit build with the exact prompt it was trained on. It
  scores 204 / 231 on the public benchmark (qwen35: 139) and 0.940 objective
  accuracy on the committed test split (0.799), with a negation gap of 0.007,
  and it is now `auto` on Apple silicon with a shipped calibration profile
  (test ECE 0.008) that loads by default. The routing table recommends it for
  classification, policy, rubric scoring and wide choices.
- Backends refuse to load, naming the models that fit, when free memory is
  below their measured requirement, and `auto` falls back to `qwen35` when
  `lightning` does not fit. The MLX backend bounds its reuse cache of freed
  GPU buffers, which previously grew by about 1.3 GB per long request.
- Ran the 231 public items of an MIT-licensed decision benchmark through its
  own harness against `/v1/systemone`: `qwen35` scores 139 / 231 (60.2 %),
  near ceiling on the easy tier and barely above chance on the hard one, with
  every prediction committed. Added `opendecision consistency`, which measures
  negation consistency (`p(X) + p(not X)`, mean gap 0.104 for `base` and 0.361
  for `qwen35`) and option-order invariance (`qwen35` flips 20 % of decisions
  when options are reordered; `base` never does), with a regression test.
- Serve the shared decision format, `POST /v1/systemone`, next to the native
  API: `choice`, `score` and `noul` questions about one state, with structured
  JSON instructions and criteria, the format's limits and status codes, gzip
  and zstd request bodies up to 32 MiB, and token usage on every response.
  Python gains `DecisionModel.systemone()` and a dependency-free HTTP client,
  `opendecision.client.Client`; the TypeScript client gains `systemone()`.
- Fitted calibration profiles for the MLX backends. `qwen35_4b` (ECE 0.195 to
  0.073) and `lfm25` (0.210 to 0.163) are committed; `qwen35` is deliberately
  left uncalibrated because its uncalibrated ECE of 0.061 is already the best
  measured and a fitted temperature regresses all three metrics.
- Measured the MLX candidates on the committed test split and made the evidence
  part of the repository. `qwen35` reaches 0.799 pooled objective accuracy and
  0.084 ECE against 0.675 and 0.102 for the previous best, and `qwen35_4b`
  reaches 0.853 with 0.769 exact-level rubric scoring. `auto` selects `qwen35`
  on Apple silicon and resolves identically for loading and pulling. The routing
  table records the new measurements and names a portable alternative wherever
  it recommends an MLX backend.
- Added `opendecision.routing`, a measured table of which backend suits which
  question shape, reachable as `DecisionModel(task=...)`, `opendecision tasks`
  and `--task`. Added `choose_wide`, which scores candidate sets larger than a
  backend scores in one request by elimination, and `DecisionModel.max_choices`.
- `device="auto"` now resolves precision as well: bfloat16 on a GPU, float32 on
  CPU. Measured quality-neutral on the test split and 2.1–3.0× faster. Adds
  `--precision` to the CLI, reports `recommended_precision` from `doctor`, and
  ships calibration profiles for both precisions.
- Added `opendecision.guards.screen` for detecting instructions planted in a
  state, and `docs/patterns.md` documenting the measured composition patterns:
  decomposing a conditional rule raises accuracy on negated facts from 0.533 to
  0.933, and screening flags 97.5 % of bracketed injections at 0.8 % false
  positives.
- Committed calibration profiles for `smart`, `multilingual` and `decoder`, and
  calibrated test reports for `base` and `decoder`. Benchmark reports gained
  `objective_by_choice_count`, because a per-count profile makes one margin
  threshold incomparable between candidate counts.
- Calibration profiles fit one temperature per candidate count by default, with
  the pooled temperature as the fallback for counts below `min_rows_per_count`;
  results report `metadata.calibration_temperature`. `opendecision calibrate`
  scores in batches and reports the held-out effect on the validation split.
- Committed a five-backend report matrix on the expanded corpus test split
  (`benchmarks/reports/*-mps-test.json`) and `scripts/compare_reports.py`, which
  renders reports side by side into `benchmarks/reports/README.md`.
- Benchmark corpus expanded from 232 to 538 seeds (2,320 to 6,578 rows): templated
  verification statements over authored records, negation pairs, embedded and
  authority-styled injections, twelve-option routing, six ordinal rubrics, and
  same-domain distractor variants.
- Benchmark cases carry a `kind` (`choice`, `boolean`, `score`); the runner
  evaluates each through its primitive, reports `verification`, `robustness` and
  `ordinal` families, per-family and per-variant objective metrics, and ordinal
  level-error metrics.
- New `decoder` backend (pinned Qwen3 0.6B, Apache-2.0): encodes each state once
  into the KV cache and scores options by the next-token log-probability of
  their letter, so many options and many questions per state cost little extra.
  Supports statements as a true/unknown/false question and optional rotation
  averaging (`permutations`).
- `device="auto"` now resolves to MPS on Apple Silicon (after CUDA, before CPU),
  based on a published 1.2–3.5× measurement. The default `max_length` is the
  model's context capped at 2,048 tokens instead of a fixed 512.
- `ask` answers independent typed questions (choice, boolean, score) about one
  state under caller-chosen ids, with per-question thresholds (Python, HTTP
  `/v1/ask`, CLI, TypeScript). Results carry a `type` discriminator. The HTTP
  multi-label limit now matches the Python limit of 128 labels.
- Choices may carry a description, a `not_for` boundary and examples
  (`ChoiceOption`); results stay keyed by label. State may be a record or a list
  of texts and is rendered deterministically before scoring. CLI accepts
  `--state-json` and `--choices-json`.
- `score` rates the state on an ordered rubric of 2–10 described levels and
  returns the most probable level, the distribution, a legend, and the
  probability-weighted level index (Python, HTTP `/v1/score`, CLI, TypeScript).
- Booleans and multi-label questions are scored as statements on NLI backends:
  yes/no is entailment against contradiction, `unsupported` reports the neutral
  share, and `unsupported_threshold` abstains on it. Other backends keep the
  two-way choice and report `method: "binary_choice"`.
- Calibration profiles record the range of candidate counts they were fitted on;
  results report `metadata.calibration_covers_choice_count`.

## 0.1.0a1 — 2026-09-18

Initial public alpha groundwork:

- local Python decision SDK with choice, boolean, ranking, multi-label, and batch APIs;
- raw, normalized, calibrated, and abstaining results with explicit confidence semantics;
- pinned NLI, reward, reranker, demo, and experimental ONNX backend contracts;
- FastAPI loopback server and dependency-free TypeScript client;
- grouped synthetic benchmark corpus, metrics, robustness probes, and JSON/Markdown reports;
- optional, explicitly invoked generative LLM baseline adapter;
- model-license notes, CI, Docker examples, and contributor/security documentation.

This release makes no universal accuracy, safety, or latency claim.
