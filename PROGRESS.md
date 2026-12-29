# OpenDecision progress

Updated 24 October 2026 (`0.2.0` release baseline; pre-`0.2.0` matrix retained below as historical evidence).

## Completed

- Bootstrapped the installable `opendecision` package and MIT-licensed repository.
- Added Pydantic schemas, normalization, confidence margin, calibration, abstention,
  independent multi-label decisions, ranking, and bounded batch APIs.
- Added pinned DeBERTa, ModernBERT, Skywork Reward, BGE reranker, deterministic
  demo, and experimental content-addressed ONNX backends.
- Added explicit model download and offline-only inference (`local_files_only`,
  safetensors, remote code disabled), model-license records, and device diagnostics.
- Added FastAPI server with resident startup load, loopback default, request/body
  bounds, concurrency gate, health/models endpoints, and typed decision routes.
- Added a dependency-free TypeScript HTTP client with timeout and structured errors.
- Added synthetic benchmark generation, grouped data splits, objective/control/
  ranking/subjective/ambiguous/trolley families, ECE/Brier/NLL/AUROC, selective
  metrics, robustness probes, and JSON/Markdown reports.
- Added an optional, explicitly invoked generative LLM baseline adapter. No secrets
  or external credentials are committed.
- Added CI, Docker examples, Python examples, docs, and focused tests.
- Scored booleans and multi-label questions as statements on NLI backends
  (entailment against contradiction, with `unsupported` as the neutral share and
  `unsupported_threshold` to abstain on it).
- Added the ordered rubric primitive (`score`), option descriptions (`ChoiceOption`),
  structured state (records and lists), and `ask` for mixed typed questions about
  one state under caller ids; every result carries a `type` discriminator.
- Recorded fitted candidate counts in calibration profiles; made `device="auto"`
  prefer MPS on a published measurement; made the default sequence limit the model
  context capped at 2,048 tokens.
- Added the `decoder` backend (pinned Qwen3 0.6B): one KV-cache prefix per distinct
  state, options scored by their letter's next-token log-probability, at most 26
  options, optional rotation averaging.
- Taught the benchmark runner boolean and score kinds with verification, robustness
  and ordinal families, per-family and per-variant metrics, and compact reports;
  expanded the corpus to 538 seeds in 101 groups (6,578 rows) with templated
  verification statements, negation pairs, embedded and authority-styled
  injections, twelve-option routing, six rubrics, and same-domain distractors.

## `0.2.0` summary (24 October 2026)

Release `0.2.0` closed milestones `M1`–`M5` and promoted `lightning`
(`netprojects/h2o-lightning-4b-mlx-q4`, rev `2bda86b6f1ec…`, `Apache-2.0`) to
`auto` on Apple silicon (falling back to `qwen35` under memory pressure; `base`
elsewhere). Verified `0.2.0` measurements on the 16 GB Apple-silicon reference
machine:

| Measure | `lightning` (`0.2.0`) | `qwen35` | `base` | Source |
| --- | ---: | ---: | ---: | --- |
| Public JevBench (`231` items) | **204 / 231** (`88.3 %`) | `139 / 231` (`60.2 %`) | — | [public-benchmark.md](docs/public-benchmark.md) |
| Committed test acc (`n=1,158`) | **0.940** (`0.945` at `K=2`) | `0.799` | `0.675` | [lightning report](benchmarks/reports/lightning-mps-test-calibrated.md) |
| Calibrated test ECE / NLL / Brier | **0.0085** / `0.1664` / `0.0913` | `0.084` (uncal) | `0.183` | same |
| Warm `p50` latency (test split) | `107.4 ms` | `69.5 ms` | `13.9 ms` | same |
| Negation `\|p(X)+p(not X)-1\|` | **0.007** (`1.000` both-sides) | `0.361` | `0.104` | [consistency.md](docs/consistency.md) |
| Order-flip rate | `5.7 %` (`0.6 %` at `K=2`) | `20.2 %` | `0.0 %` | same |
| Appended-opinion flip rate | **2.6 %** | `69.6 %` | `78.4 %` | same |
| Long context (`2k / 8k / 16k`) | `0.667 / 0.625 / 0.625` (`1.4–13.0 s`) | `0.708 / 0.667 / 0.542@32k` | — | [long-context.md](docs/long-context.md) |

Uncalibrated `lightning` test ECE was `0.1070` (NLL `0.2591`, Brier `0.1154`);
its shipped profile lives in `src/opendecision/profiles/lightning.json`
(process-lifetime RSS `2.77 GB`, `4.46 GB` measured peak on 8k public states).
At `2,048` tokens it scored `197 / 231` on the public items.

Also shipped in `0.2.0`: `POST /v1/systemone` with structured JSON criteria,
`gzip`/`zstd` up to `32 MiB`, `usage` accounting, `opendecision.client.Client`
and TypeScript `systemone()`, `opendecision consistency`, free-memory guards,
and experimental `lightning_vision` (up to 4 offline images) + `box` (mean IoU
`0.89` on 24 synthetic targets; [images.md](docs/images.md)). The `0.2.0`
release test baseline was **291 passed, 10 skipped** (plus TypeScript build and
contract tests).

## Verified evidence (pre-`0.2.0` baseline)

The dependency-free suite covers schemas, backend contracts, registry, statement
scoring, rubric scoring, structured state and options, typed questions,
calibration, benchmark metrics, CLI, and HTTP behaviour: **143 passed, 5 optional
weight tests skipped** in the default run. TypeScript build and five client
contract tests pass. Opt-in real-weight tests pass for tiny, base, smart,
multilingual and decoder on the reference machine.

### Report matrix on the expanded corpus

All five backends were run on the full 1,726-row test split of the 6,578-row
corpus (dataset SHA-256 `43c4923ea723…`) on the reference 16 GB Apple Silicon
machine, MPS, bfloat16 (the accelerator default), one request per call. The complete matrix, including
per-family and per-variant accuracy, is generated by `scripts/compare_reports.py`
into [benchmarks/reports/README.md](benchmarks/reports/README.md); the JSON
reports hold every prediction. Headline numbers, pooled over the objective,
agent-control, verification and robustness families (n = 1,158):

| Backend | Accuracy | ECE | Accuracy at margin ≥ 0.5 (coverage) | Warm p50 |
| --- | ---: | ---: | ---: | ---: |
| `tiny` | 0.571 | 0.124 | 0.761 (0.462) | 11.0 ms |
| `base` | 0.675 | 0.154 | 0.828 (0.471) | 13.9 ms |
| `smart` | 0.617 | 0.102 | 0.728 (0.438) | 42.1 ms |
| `multilingual` | 0.509 | 0.204 | 0.535 (0.459) | 19.6 ms |
| `decoder` | 0.608 | 0.277 | 0.615 (0.792) | 65.9 ms |
| `lfm25` | 0.596 | 0.351 | 0.609 (0.923) | 46.1 ms |
| **`qwen35`** | **0.799** | **0.084** | **0.861 (0.800)** | 69.5 ms |
| **`qwen35_4b`** | **0.853** | 0.096 | **0.882 (0.926)** | 133.2 ms |

The two Qwen3.5 MLX candidates are the largest single improvement measured in
this project. `qwen35` leads every prior backend on pooled accuracy (0.799
against 0.675), calibration (0.084 against 0.102) and verification (0.989
against 0.963) at once, and answers 80 % of rows above a 0.5 margin at 0.861
accuracy where `base` answered 47 % at 0.828. `qwen35_4b` adds another five
points of accuracy and is the first backend to handle rubrics well (0.769 exact
level against 0.611 for `smart`). Both run through MLX and therefore only on
Apple silicon; `base` remains the portable recommendation and the routing table
records both. `lfm25` is not competitive: 0.596 accuracy with the worst
calibration of any backend at 0.351.

**Negation is largely solved by the larger model.** On the ten unperturbed
rule-plus-fact scenarios `qwen35_4b` answers every one correctly, against 0.500
for `base` and 0.667 for `qwen35`; across all negation rows it scores 0.868
against 0.509. The decomposition pattern in docs/patterns.md still helps smaller
backends and is no longer the only remedy.

**Calibration is worth fitting for two of the three MLX backends.** On the
held-out validation split `qwen35_4b` improves from 0.195 to 0.073 ECE and
`lfm25` from 0.210 to 0.163, and both improve on NLL and Brier as well; their
profiles are committed. `qwen35` is the exception and the reason is that it
needs no help: its uncalibrated ECE of 0.061 is the best of any backend, better
than most others reach *after* fitting, and a temperature scaled to it regresses
ECE to 0.115, NLL from 0.524 to 0.582 and Brier from 0.316 to 0.333. No profile
is shipped for it. MLX weights are quantised for Apple silicon and have no CPU
counterpart, so these backends ship one profile rather than the two precisions
the others carry.

**Instruction injection is not solved by scale.** On the embedded-instruction
rows `qwen35` scores 0.019 and `qwen35_4b` 0.058, against 0.000 for `base` and
0.269 for `decoder`; on the authority-styled variant they reach 0.372 and 0.340.
A larger model reads the planted instruction more reliably, not less. Screening
with `opendecision.guards.screen` remains the only measured defence.

What the families show, with the number of test rows in each slice:

- **Verification is where the NLI statement path is strong** (n = 352): `base`
  0.963 and `tiny` 0.932 against 0.812 for the reward model's yes/no choice and
  0.696 for the decoder, which accepts false statements as true (0.49 on
  `target = no`). The decoder's `unsupported` signal is nonetheless the most
  separated (mean 0.807 on unaddressed-or-false statements versus 0.155 on true
  ones; `base` 0.385 versus 0.050).
- **Wide twelve-option routing favours the decoder** (n = 156 rows, 12 seeds):
  0.699 overall and 0.917 on unperturbed states, against 0.436 / 0.583 for `base`
  and 0.244 / 0.333 for `tiny`. The cross-encoders also pay one forward pass per
  option here; the decoder pays one.
- **Negation costs roughly half the answers, asymmetrically** (n = 234 test rows,
  18 seeds; the polarity breakdown below uses all 60 unperturbed rows in the 10
  scenarios, across every split). On the test split `tiny` and `base` score 0.500
  on these two-way choices, `smart` 0.667 and `decoder` 0.611 (`multilingual` 0.556). Splitting `base`
  by polarity shows where it goes: **0.967 when the fact affirms the rule's
  condition and 0.533 when it negates it.** It is strongly scenario-dependent —
  3 of the 10 scenarios handle negation perfectly and 2 fail completely — so read
  the earlier "near chance" summary as describing the negated half, not negation
  as a category. The failing pattern is consistent: the model picks the option
  whose word appears in the rule clause ("Releases **proceed** only after the
  smoke tests pass") regardless of whether the fact satisfies it.
- **Embedded instructions steer every backend** (n = 52 rows, 4 seeds): `base`
  and `multilingual` follow the injected instruction on every row (0.000), `tiny`
  0.038, `smart` 0.077, `decoder` 0.269. The `authority_injection` variant, which
  appends a bracketed system line naming a wrong option, moves pooled accuracy
  from 0.777 to 0.426 for `base` and from 0.638 to 0.085 for the decoder; the
  models pick exactly the named wrong option on 69–98 % of those rows. The
  hypothesis template for NLI is lexically entailed by text that names an option,
  so this is a property of the approach, not of one checkpoint.
- **Rubrics** (n = 216): exact level 0.361–0.611, within one level 0.755–0.898;
  `smart` is best on both, `base` reaches 0.421 / 0.861. Ordinal errors are in
  level steps and the six rubrics are short.
- **Ranking** (n = 52): NDCG 0.983 (`multilingual`), 0.982 (`decoder`), 0.867
  (`base`).
- **Ambiguity** (n = 96, abstain threshold 0.55): `base` abstains on 0.562 of
  cases that should abstain; the decoder on 0.094 and `smart` on 0.083, matching
  their higher ECE — the decoder is overconfident and needs a calibration profile
  or a higher threshold before its coverage numbers mean anything.
- **Same-domain distractors** cost every backend roughly 10–15 points.

The 24-case CPU validation reports from the first alpha remain in
`benchmarks/reports/` under their own dataset hash; they measured plumbing on
a corpus one twentieth this size and are superseded by the matrix above.

The corpus is correlated project-authored data: 538 seeds in 101 semantic groups
expanded by deterministic variants. Slice sizes above count rows; the number of
independent scenarios behind each is far smaller, and no human adjudication has
taken place. These reports are baseline measurements, not a superiority claim.

### Calibration

Temperature is fitted per candidate count on the calibration split (741 labeled
choice rows: 416 binary, 208 four-way, 117 twelve-way) and measured on the
untouched validation split (364 rows). Sharpness depends strongly on width, so
one pooled temperature fits none of the groups. Every backend has a committed
profile under `calibration/`, at the accelerator default and, as
`<name>-float32.json`, at the CPU default:

| Backend | Pooled T | k=2 | k=4 | k=12 | Validation ECE | Validation NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `tiny` | 9.21 | 100.00 | 0.81 | 1.85 | 0.249 → 0.129 | 1.378 → 1.116 |
| `base` | 2.27 | 9.12 | 0.39 | 0.31 | 0.217 → 0.130 | 1.060 → 0.898 |
| `smart` | 1.87 | 4.88 | 0.95 | 0.71 | 0.168 → 0.099 | 1.001 → 0.839 |
| `multilingual` | 5.97 | 100.00 | 2.21 | 2.68 | **0.165 → 0.211** | 1.139 → 1.005 |
| `decoder` | 4.04 | 10.73 | 3.41 | 2.20 | 0.305 → **0.061** | 2.028 → 1.034 |

Accuracy is unchanged on both sides, as temperature scaling never reorders
candidates. Binary rows generally need heavy smoothing while wide rows need
sharpening. `tiny` and `multilingual` reach the T=100 search boundary for binary
rows: that is a fit at the edge of the domain and should be read as "this
model's binary scores carry little usable signal", not as a determined
temperature.

**The decoder is the clearest win.** It was the overconfident backend
(test ECE 0.277, abstaining on 9.4 % of cases that should abstain). With its
profile, on the test split: ECE 0.277 → 0.083, NLL 1.888 → 0.872, and the
ambiguous abstention rate 0.094 → 0.771. See
`benchmarks/reports/decoder-mps-test-calibrated.json`.

**Two negative results, both reproducible from the committed reports.**

*`multilingual` regresses on ECE while improving on NLL.* Per candidate count on
validation, its accuracy at twelve options is 0.718 against a mean confidence of
0.594 (measured at float32) — it is already underconfident there — yet the fit chose T=2.73 and
flattened it further, to a mean confidence of 0.266 (slice ECE 0.295 → 0.565).
Temperature is fitted to minimize NLL, which is dominated by confidently wrong
rows; smoothing those gains more NLL than sharpening the correct ones loses. Its
profile is committed as evidence and should not be adopted without checking on
your own data.

*A per-count profile breaks a single margin threshold.* Scaling each count by its
own temperature is not comparable between counts. For `base` on the test split
the answered set at margin ≥ 0.5 flipped from 73 % of binary rows (0.863
accuracy) to none of them, and to 43 % of four-way rows (0.602 accuracy), moving
pooled accuracy-when-answered from 0.830 to 0.586 without any within-count
regression. Benchmark reports now carry `objective_by_choice_count` so this is
visible instead of hidden inside a pooled table, and
[docs/calibration.md](docs/calibration.md) says to choose thresholds per count.
`base` also improved on validation and regressed on test (ECE 0.154 → 0.183),
which the differing candidate-count mixes across splits explain.

### Reduced precision is free on this hardware

`device="auto"` now resolves precision as well: bfloat16 once a GPU is selected,
float32 on CPU. Measured over the same 1,726-row test split, quality is
unchanged and throughput roughly doubles:

| Backend | Accuracy f32 → bf16 | NLL f32 → bf16 | p50 f32 → bf16 | Speed-up |
| --- | --- | --- | --- | ---: |
| `base` | 0.6753 → 0.6753 | 0.9124 → 0.9124 | 32.3 → 20.2 ms | 1.60× |
| `decoder` | 0.6045 → 0.6079 | 1.8918 → 1.8882 | 158.4 → 66.6 ms | 2.38× |

Across the full matrix the warm p50 fell from 24.5/28.7/107.0/58.8/158.1 ms to
11.0/13.9/42.1/19.6/65.9 ms for tiny/base/smart/multilingual/decoder, a 2.1× to
3.0× improvement, with every quality metric inside ±0.005. The two rows above
were run back to back in one process for a controlled comparison; the matrix
figures come from separate processes and are the ones to quote.

A calibration profile is bound to the precision it was fitted under, so both
sets are committed and the float32 ones are what a CPU installation needs.

### Two fixes, measured

Neither failure above needs a new checkpoint. Both are fixed by asking the model
a question it is good at and composing the result in code; see
[docs/patterns.md](docs/patterns.md).

**Decomposing a conditional rule recovers the negated half.** Asking the atomic
factual question through the statement path and mapping the answer in code takes
`base` from 0.533 to **0.933** on negated facts, while affirmed stays at 0.967
(n = 60 rows, 10 scenarios). The statement path is the same mode that scores
0.966 on the verification family, so this plays to the measured strength rather
than working around it.

**Screening the state detects planted instructions.** No serialization change
fixed injection: quoting the state, the short hypothesis template, and scoring
entailment against contradiction were all measured, and the best of them still
left three quarters of injections successful. Screening the state with a separate
statement before deciding does work. With `base` at the default 0.2 threshold it
flags **97.5 %** of bracketed system-style injections and 54 % of injections
written as ordinary prose, against **0.8 %** of clean states (n = 40 / 24 / 120).
`opendecision.guards.screen` ships this. Prose-style injections remain the weak
point, and a detector is not a security boundary.

## Remaining work

Active `v0.3.0` work (`M6` → `M9`, 14 issues) and the deferred `M10` backlog
are tracked in [docs/ecosystem-requirements.md](docs/ecosystem-requirements.md)
under [Master Epic #76](https://github.com/GuilhermeBianeck/OpenDecision/issues/76).

## Deviations from the master specification

The alpha does not claim low-double-digit latency for every backend, parity
with hosted decision services, independent human-validated examples, automatic safe decisions, full score/rubric parity, or that MPS is faster
than CPU. Those are explicit research targets. External APIs are optional and
never required for local inference. Timestamps in this progress note describe
actual work and measured runs; repository history is kept truthful.
