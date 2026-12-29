# OpenDecision

**Local decisions. Explicit uncertainty. Your data stays on your machine.**

[![CI](https://github.com/GuilhermeBianeck/OpenDecision/actions/workflows/ci.yml/badge.svg)](https://github.com/GuilhermeBianeck/OpenDecision/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Status: alpha](https://img.shields.io/badge/status-0.2.0%20alpha-orange.svg)](CHANGELOG.md)

OpenDecision turns **state + question + finite choices** into a typed decision,
a distribution over the choices, and an explicit uncertainty margin. It scores
candidates with open-weight decision-trained and instruction models, classifiers,
reward models, and rerankers, without generating an answer token by token.
Inference runs locally, without an API key.

This repository is named **OpenDecision**; the Python package is **opendecision**.
The alpha establishes a measurable local runtime for decision workloads.
It does **not** establish that these models outperform hosted decision services
or frontier LLMs; every quality claim must come from a committed benchmark report.

## Measured results

The default Apple-silicon backend, `lightning`, on a 16 GB Apple M5:

| Measure | `lightning` | `qwen35` | Report |
| --- | ---: | ---: | --- |
| Public 231-item decision benchmark | **204 / 231 (88.3 %)** | 139 / 231 | [public benchmark](docs/public-benchmark.md) |
| Committed test split, objective accuracy | **0.940** | 0.799 | [`lightning-mps-test`](benchmarks/reports/lightning-mps-test-calibrated.md) |
| Calibration error (ECE), test split | **0.008** | 0.084 | [calibration](docs/calibration.md) |
| Warm median latency, test split | 107 ms | 69 ms | same |
| `p(X) + p(not X)` gap | **0.007** | 0.361 | [consistency](docs/consistency.md) |
| Decisions flipped by an unsupported appended opinion | **2.6 %** | 69.6 % | same |
| Decisions flipped by reordering options | 5.7 % (0.6 % averaged) | 20.2 % | same |
| Peak memory | 4.5 GB | 2.6 GB | [long states](docs/long-context.md) |

Off Apple silicon `auto` selects `base`, which has not been measured on the
public benchmark and follows an unsupported appended opinion 78 % of the time.

## Start locally

Python 3.10+ is supported; Python 3.12 is recommended for optional model runtimes.
The package has not been published to PyPI. Install from this checkout:

```bash
git clone https://github.com/GuilhermeBianeck/OpenDecision.git
cd OpenDecision
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[inference,server]'
opendecision pull lightning --device mps
```

The explicit `pull` command downloads the pinned checkpoint. All later inference
uses the local cache and refuses to download missing files automatically.

On Apple silicon, install the optional MLX runtime before pulling the quantized
candidates: `python -m pip install -e '.[mlx]'`, then use
`opendecision pull lightning --device mps` (3.1 GB) or the smaller
`opendecision pull qwen35 --device mps` (1.7 GB).

```python
from opendecision import DecisionModel

model = DecisionModel(device="mps")  # auto selects lightning on Apple silicon
result = model.choose(
    state="The customer says their card was charged twice.",
    question="Which team should handle this?",
    choices=["billing", "fraud", "technical", "other"],
    abstain_threshold=0.80,
    margin_threshold=0.20,
)
print(result.choice)  # None when a threshold is not met
print(result.probabilities)  # normalized scores; calibrated if a profile is loaded
print(result.confidence)  # top-one minus top-two probability
print(result.metadata["calibrated"])
```

No weights yet? `pip install -e '.[server]'` and `DecisionModel("demo")` exercise
the complete API using a deterministic lexical scorer. **Demo is an infrastructure
fixture, not an AI quality baseline.**

## What the alpha includes

| Capability | Interface |
|---|---|
| Finite choice, boolean, ranking | `choose`, `boolean`, `rank` |
| Ordered rubric score | `score` (expected level index over 2–10 described levels) |
| Independent labels | `multi_label` (one binary distribution per label) |
| Typed questions over one state | `ask` (mixed choice / boolean / score, keyed by your ids) |
| Batches | `choose_batch`, `statement_batch`, `score_batch`, `decide_many` |
| Open-weight model adapters | `tiny`, `base`, `smart`, `multilingual`, `decoder`, `lightning`, `qwen35`, `lfm25`, `qwen35_4b`, `lfm25_26b` |
| Measured backend routing | `DecisionModel(task=...)`, `opendecision tasks` |
| Candidate sets beyond one round | `choose_wide` |
| Local resident model server | FastAPI on `127.0.0.1:8042` |
| Temperature calibration and abstention | Separate profiles; probability and margin thresholds |
| Reproducible evaluation | JSON + Markdown reports; grouped synthetic splits |
| Optional generative LLM baseline | Explicit invocation with your own credentials |
| Python and TypeScript clients | In-process Python; HTTP TypeScript |

See [composition patterns](docs/patterns.md) for the measured way to use these
primitives together, and [progress and measured evidence](PROGRESS.md),
[the assessment](docs/project-assessment.md),
[the requirements map](docs/requirements.md) and
[the ecosystem PRD (`v0.3`)](docs/ecosystem-requirements.md) for implementation,
verification status and next-release parity targets.

## Choose a model

| Alias | Scorer | Intended experiment |
|---|---|---|
| `tiny` | DeBERTa v3 xsmall NLI | Small encoder baseline |
| `base` | ModernBERT base NLI | General semantic classification baseline; `auto` off Apple silicon |
| `smart` | Skywork Reward V2 Qwen3 0.6B | Candidate response / action preference |
| `multilingual` | BGE reranker v2 m3 | Multilingual relevance ranking |
| `decoder` | Qwen3 0.6B (causal LM, no generation) | Many options, rich descriptions, many questions per state |
| `lightning` | H2O-Lightning 4B, decision-trained, MLX 4-bit | `auto` on Apple silicon; strongest measured backend |
| `lightning_vision` | `lightning` with its vision tower, via mlx-vlm | Images in the state; experimental |
| `qwen35` | Qwen3.5 2B, MLX 4-bit | Smaller Apple-silicon fallback when `lightning` does not fit |
| `lfm25` | LFM2.5 1.2B Instruct, MLX 4-bit | Fast local decision candidate on Apple silicon |
| `qwen35_4b` | Qwen3.5 4B, MLX 4-bit | Quality-focused local candidate |
| `lfm25_26b` | LFM2.5 2.6B, MLX 4-bit | Larger quality candidate |

`decoder` is the only backend that **encodes the state once** per request
group: every further question or option costs only its own tokens, so `ask`
with a dozen questions over a long state is one prefix pass plus a dozen short
steps. The cross-encoders pay one full pass per candidate. In return the NLI
backends are stronger verifiers: on a ten-statement probe `base` scored the
true/false split 10/10 where `decoder` scored 7/10. Use NLI for booleans and
verification, the decoder for wide or repeated choices over one state; the
[benchmark reports](benchmarks/reports/) measure both.

Because the aliases name model families rather than tasks, the easiest mistake
is asking the wrong backend: a retrieval reranker and an entailment encoder
answer different questions well, and the gap between them has measured 0.15
against 0.85 on the same question. Pass `task=` to get the one measured best
for a question shape, and see [composition patterns](docs/patterns.md#choose-the-backend-by-the-question-not-by-the-last-thing-that-worked).

```python
model = DecisionModel(task="relevance")  # resolves to multilingual
```

These aliases name model families, not quality guarantees. On Apple silicon
`auto` selects `lightning`, which scores 204 of the 231 public benchmark items
(qwen35: 139) and 0.940 objective accuracy on the committed test split (0.799),
and ships a calibration profile that loads by default. When free memory cannot
hold its measured 4.5 GB peak, `auto` falls back to `qwen35`; elsewhere it
selects `base`. Every backend refuses to load, with the alternatives that fit,
when free memory is below its measured requirement. `device="auto"` selects CUDA, then MPS, then CPU, and picks
bfloat16 on a GPU or float32 on CPU — measured quality-neutral and 2.1–3.0×
faster on the reference machine. Override with `precision=`; on the
reference 16 GB Apple Silicon machine MPS measured 1.2–3.5× faster than CPU for
every model (see [device policy](docs/model-licenses.md#device-and-precision-policy)).
Pass `device="cpu"` to opt out. The default sequence limit is the model's
context capped at 2,048 tokens (`tiny` is limited to 512 by its checkpoint;
`lightning` defaults to 8,192, where it measured better on long states);
set `max_length` explicitly to change it. Published latency and memory targets
remain research goals. Downloads are about 0.28–3.03 GB of weights;
runtime memory is additional. Review [pinned models and licenses](docs/model-licenses.md).

## Probabilities and uncertainty

`normalized_probabilities` is a softmax over raw model scores. It always sums
to one, even when all candidates are poor. It is **not** a guarantee of empirical
correctness. `calibrated_probabilities` is `null` until a compatible temperature
profile is loaded. `probabilities` selects the calibrated distribution when available.

`confidence = p(top1) - p(top2)`; `top_probability = p(top1)`. A request abstains
if either its `abstain_threshold` (minimum top probability) or `margin_threshold`
is not met. Equality passes. Thresholds are task-specific and not safety guarantees.
Include an explicit “none of these” choice when appropriate. Ties use a stable
lexicographic tie-break; set a positive margin threshold to abstain on ties.

### Ask several questions about one state

`ask` evaluates independent typed questions about the same state and returns
answers under your own ids. Mix choice, boolean and score questions; each
carries its own thresholds. Compose the answers in code rather than asking one
compound question.

```python
answers = model.ask(
    state={"message": "My card was charged twice and I need this fixed today."},
    questions={
        "team": {
            "type": "choice",
            "question": "Which team should handle this?",
            "choices": ["billing", "fraud", "technical", "other"],
        },
        "urgent": {"type": "boolean", "statement": "The customer asks for same-day resolution."},
        "frustration": {
            "type": "score",
            "question": "How frustrated is the customer?",
            "levels": ["calm", "irritated", "angry"],
        },
    },
)
answers["team"].choice, answers["urgent"].value, answers["frustration"].score
```

Every answer carries a `type` field (`choice`, `boolean`, `score`, `ranking`).
Whether a backend encodes the state once or once per candidate is a backend
property; see [architecture](docs/architecture.md).

### Describe the options, structure the state

Bare labels are often ambiguous. Any choice may be a `ChoiceOption` with a
`description`, a `not_for` boundary, and `examples`; results stay keyed by
`label`. The state may be text, a **record** with named fields, or a **list of
texts**; records render as `key: value` lines in your field order, so field
names are part of what the model reads.

```python
result = model.choose(
    state={"message": "My card was charged twice for one order.", "channel": "email"},
    question="Which team should handle this?",
    choices=[
        {
            "label": "billing",
            "description": "invoices, payments, refunds and duplicate charges",
            "not_for": "stolen or cloned cards",
        },
        {"label": "fraud", "description": "unauthorized use of a card or account"},
        "technical",
        "other",
    ],
)
```

`score` rates the state on an **ordered rubric**: pass 2–10 level descriptions
from lowest to highest, and receive `level` (the most probable index), a
`legend`, the distribution over levels, and `score`, the probability-weighted
level index. A score of 1.3 on a three-level scale means the mass sits between
the second and third levels; it is a position on your rubric, not a calibrated
magnitude. Describe levels as concrete situations rather than degrees.

```python
result = model.score(
    state="The checkout page returns HTTP 500 for every customer.",
    question="How severe is this incident?",
    levels=["cosmetic issue", "degraded but usable", "feature unavailable", "outage for all users"],
)
print(result.level, result.score, result.legend[str(result.level)])
```

`boolean` and `multi_label` read their question as a **statement about the
state**. With an NLI backend (`tiny`, `base`) the statement is scored directly:
`probability` is entailment against contradiction, and `unsupported` is the
probability that the state settles neither way — pass `unsupported_threshold`
to abstain on it. Backends without statement scoring fall back to a two-way
`yes`/`no` choice and report `method: "binary_choice"`.

```bash
opendecision calibrate --model base --dataset benchmarks/datasets/core.jsonl \
  --output calibration/base.json
```

```python
model = DecisionModel("base", calibration="calibration/base.json")
```

Profiles for all five backends, fitted on the calibration split of the committed
corpus, are in [calibration/](calibration/) — `<name>.json` matches the GPU
default and `<name>-float32.json` the CPU default, because a profile is bound to
the precision it was fitted under. A temperature is fitted per
candidate count, because the same checkpoint can be overconfident on yes/no rows
and underconfident across twelve options: `base` fits 9.55 for two candidates
and 0.30 for twelve. On held-out validation this moved `base` from ECE 0.221 to
0.130 and the `decoder` from 0.305 to 0.061, with accuracy unchanged —
temperature scaling never reorders candidates.

Two results argue against adopting a profile blindly: `multilingual` improves
NLL but **worsens** ECE, and a per-count profile makes one global
`margin_threshold` incomparable across counts. Both are measured and explained
in [calibration](docs/calibration.md) and [PROGRESS.md](PROGRESS.md).

Fit on the calibration split, select thresholds on validation, then evaluate
the untouched test split. A profile checks checkpoint, template, precision,
and sequence limit; it does not establish reliability on a new task distribution.
See [calibration](docs/calibration.md) and [benchmark methodology](docs/benchmarks.md).
Results on a public 231-item decision benchmark, run through its own harness
against `/v1/systemone`, are in [public benchmark](docs/public-benchmark.md);
negation consistency, option-order invariance and appended-context robustness
are in [consistency](docs/consistency.md), and accuracy by state length in
[long states](docs/long-context.md). Images in the state and the experimental
`box` question are in [images](docs/images.md).

## Local HTTP and TypeScript

```bash
opendecision serve --model base
curl http://127.0.0.1:8042/health
curl http://127.0.0.1:8042/v1/decide \
  -H 'Content-Type: application/json' \
  -d '{"state":"I was charged twice","question":"Which team?","choices":["billing","technical"]}'
```

Interactive API documentation is at `http://127.0.0.1:8042/docs`.
The server also answers the shared decision format other runtimes and SDKs send,
`POST /v1/systemone`, with gzip or zstd bodies up to 32 MiB; see
[the shared decision format](docs/systemone.md). From Python,
`DecisionModel.systemone()` answers it in process and `opendecision.client.Client`
calls a running server.
See the [TypeScript client](packages/typescript/README.md) and runnable [examples](examples/).
The server has no authentication and defaults to loopback. Only expose it behind
an authenticated gateway you control. It never logs request bodies by default.

## Evaluate before relying on it

```bash
opendecision doctor
opendecision benchmark --model base --dataset benchmarks/datasets/core.jsonl \
  --output local-reports/base.json
python -m pip install -e '.[dev,server]'
pytest
```

On the 1,726-row test split, the five earlier baselines in the committed
[report matrix](benchmarks/reports/README.md) score `0.51–0.68` pooled
objective accuracy (`base` reaches `0.963` on statement verification; `decoder`
reaches `0.917` on clean twelve-option routing, with large negation drops and
embedded-instruction compliance; see [patterns](docs/patterns.md)). The
`Qwen3.5` MLX candidates reach `0.799` (`qwen35`) and `0.853` (`qwen35_4b`;
`lfm25` `0.596`), and `lightning` reaches **`0.940`** (`0.008` calibrated ECE,
`204 / 231` public items; [lightning report](benchmarks/reports/lightning-mps-test-calibrated.md)).
Read [PROGRESS.md](PROGRESS.md) for the slices behind every number.

Synthetic benchmark cases are transparent regression fixtures, not independent
human judgments. Moral cases have no universal accuracy label. External provider
comparisons require an explicit command and credentials; local use does not.
No comparison against a remote service has been measured unless a report records it.

The main limitations are task transfer, calibration shift, finite context,
linear work per candidate, and potentially high confidence on wrong answers.
Candidate order, negation, wording, prompt injection, and irrelevant context
must be evaluated. This library does not enforce application permissions or
make destructive actions safe. See [security](SECURITY.md) and [research roadmap](docs/roadmap.md).

## Contribute

Read [CONTRIBUTING.md](CONTRIBUTING.md). Useful contributions include independently
authored benchmark cases, measured hardware reports, calibration studies, and
backend improvements. Code is MIT-licensed; model weights have their own
[upstream terms](docs/model-licenses.md). No model weights or credentials are bundled.
