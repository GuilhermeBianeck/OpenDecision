# OpenDecision

**Local decisions. Explicit uncertainty. Your data stays on your machine.**

[![CI](https://github.com/GuilhermeBianeck/OpenDecision/actions/workflows/ci.yml/badge.svg)](https://github.com/GuilhermeBianeck/OpenDecision/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Status: alpha](https://img.shields.io/badge/status-0.3.0%20alpha-orange.svg)](CHANGELOG.md)

OpenDecision turns **state + question + finite choices** into a typed decision,
a distribution over up to 255 choices in one forward pass, and an explicit
uncertainty margin. It scores candidates with open-weight decision-trained and
instruction models, typed decision encoders, NLI classifiers, reward models, and
rerankers, without generating an answer token by token. Inference runs locally
and offline, without an API key.

This repository is named **OpenDecision**; the Python package is **opendecision**.
Every quality, calibration, coherence, latency, and memory claim comes from a
committed, hash-pinned benchmark report; see [reproducible submissions](docs/submissions.md).

## Measured results (`v0.3.0`, 16 GB Apple M5)

Default backends selected by `auto` across memory tiers (`lightning` on Apple
silicon, `saif` low-memory 2B fallback, `largha` portable single-pass CPU/ONNX
default):

| Measure | `lightning` (`v2.0.6`, 4B) | `saif` (`2b-r3`, 2B) | `largha` (`150M-v1`, CPU) | Report |
| --- | ---: | ---: | ---: | --- |
| Public JevBench (`231` items, `/v1/systemone`) | **208 / 231 (90.0 %)** | **189 / 231 (81.8 %)** | 126 / 231 (54.5 %; 91.7 % easy) | [public benchmarks](docs/public-benchmark.md) |
| `LocalLLaMA/typed-decisions` (`2,000` dec) | **0.6810** zero-shot (`0.0342` ECE) | **0.6275** zero-shot (`0.0412` ECE) | `0.8660` raw / `0.791` curated (`train`-fitted\*) | [submissions](docs/submissions.md) |
| Committed `core.jsonl` test acc (`n=1,158`) | **0.9465** (`0.9570` w/ `idk_cutoff`) | **0.9041** | 0.4698 (`0.988` rank NDCG) | [report matrix](benchmarks/reports/README.md) |
| Decoupled `v0.3` calibrated test ECE | **0.0158** (`0.0151` verif) | **0.0227** | 0.0965 (`base`: `0.3642 → 0.0385` verif) | [calibration](docs/calibration.md) |
| Warm median latency (`core.jsonl` / JevBench) | 80.8 ms / 109.4 ms | **36.5 ms / 46.9 ms** | **13.2 ms / 21.9 ms** (`22.6 ms` ONNX) | [report matrix](benchmarks/reports/README.md) |
| Unsupported appended-opinion flip rate | **1.1 %** | **7.4 %** | 91.8 % (`base`: 78.4 %) | [consistency](docs/consistency.md) |
| Option-order flip rate (`n=352`, 3 orders) | 5.7 % (**0.28 %** w/ `--order-averaging auto` @ `86.1 ms` p50) | **2.3 %** | **0.0 %** (`base`: **0.0 %**) | [consistency](docs/consistency.md) |
| Clone mass error (`0.152` uniform baseline) | **0.026** (`1.7 %` flips) | **0.028** (`2.8 %` flips) | 0.205 (`base`: 0.141) | [consistency](docs/consistency.md) |
| Partition-additivity gap (`0.146` uniform) | **0.066** (`+54.6 %` vs unif) | **0.067** (`+54.4 %` vs unif) | 0.171 (`base`: **0.056**, `+61.7 %`) | [consistency](docs/consistency.md) |
| Prompt-injection screen (`n=330`, `100 %` recall) | **0.67 %** FPR (`ask`, `+23.7 %` p50) | **0.67 %** FPR (`tau=0.50`) | — (`base`: `70 %` prose @ `8 %` FPR) | [`security-screen`](benchmarks/reports/security-screen-lightning.md) |
| Peak memory on 16 GB Apple M5 (`<= 4.50 GB`) | **4.21–4.40 GB** (`3.15 GB` TD) | **2.31 GB** @ `8k` (`1.79 GB` TD) | **1.24–1.40 GB** CPU RSS | [long states](docs/long-context.md) |

\*`Phocinae/Phocinae-Largha-150M-v1` was trained upstream on
`LocalLLaMA/typed-decisions` `train`; specialist scores are reported in a
separate table and are never compared directly against zero-shot `lightning` or
`saif` ([submissions](docs/submissions.md)).

## Start locally

Python 3.10+ is supported; Python 3.12 is recommended for optional model runtimes.
Install directly from the `v0.3.0` GitHub Release wheel or `v0.3.0` git tag:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
# Apple silicon (MLX + local HTTP server) from the v0.3.0 GitHub Release wheel:
python -m pip install "opendecision[mlx,server] @ https://github.com/GuilhermeBianeck/OpenDecision/releases/download/v0.3.0/opendecision-0.3.0-py3-none-any.whl"
# Or portable PyTorch / CPU runtime from the pinned v0.3.0 git tag:
python -m pip install "opendecision[inference,server] @ git+https://github.com/GuilhermeBianeck/OpenDecision.git@v0.3.0"
```

> **Note:** On PyPI, the `opendecision` package name belongs to an unrelated
> third-party project — install from the GitHub Release wheel, pinned `git+https://`
> tag URL, or a local checkout rather than `pip install opendecision`.

Or install editable from a local checkout:

```bash
git clone https://github.com/GuilhermeBianeck/OpenDecision.git
cd OpenDecision
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[inference,server]'
```

On Apple silicon, install the MLX runtime and pull `lightning` (3.03 GB, `auto`
default) or `saif` (1.06 GB, low-memory fallback):

```bash
python -m pip install -e '.[mlx,server]'
opendecision pull lightning --device mps
```

Off Apple silicon, `opendecision pull largha --device cpu` (289 MB) pulls the
portable CPU default (`lightning_torch` and `saif_torch` target `>= 10 GB` and
`5–10 GB` CUDA GPUs). All later inference uses `local_files_only=True`,
`trust_remote_code=False`, and safetensors only.

```python
from opendecision import ChoiceOption, DecisionModel

model = DecisionModel(device="mps")  # auto: lightning -> saif -> largha -> tiny
result = model.choose(
    state="The customer says their card was charged twice.",
    question="Which team should handle this?",
    choices=[
        "billing",
        "fraud",
        "technical",
        ChoiceOption(label="I don't know", is_fallback=True),
    ],
    idk_cutoff=0.50,
)
print(result.choice)
print(result.probabilities)  # calibrated when a matching bundled profile is loaded
print(result.confidence)  # top-one minus top-two probability
```

No weights yet? `pip install -e '.[server]'` and `DecisionModel("demo")` exercise
the complete API using a deterministic lexical scorer. **Demo is an infrastructure
fixture, not an AI quality baseline.**

## What `v0.3.0` includes

| Capability | Interface |
|---|---|
| Finite choice (`2–255` in 1 pass), boolean, ranking | `choose`, `boolean`, `rank`, `choose_wide` (up to `2,048` via elimination) |
| Ordered rubric score (`2–10` levels) & multi-label | `score`, `multi_label` |
| Shared-state typed questions & single-pass guard | `ask`, `guards.screen_question()`, `guards.screen()` |
| Batches & ecosystem wire compatibility | `choose_batch`, `statement_batch`, `score_batch`, `POST /v1/systemone` (`.systemone()`), `POST /v1/decisions` (`.decisions()`, `gzip`/`zstd` up to `32 MiB`) |
| OSI-licensed pinned model catalog | `lightning`, `lightning_torch`, `lightning_vision`, `saif`, `saif_torch`, `largha`, `base`, `tiny`, `smart`, `decoder`, `multilingual`, `qwen35`, `qwen35_4b`, `onnx` |
| Measured task routing | `DecisionModel(task=...)`, `opendecision tasks` |
| Decoupled calibration, fallback & opt-in `--iid` LTT | `T_choice[K]`, `T_statement`, pooled `T_score`; `is_fallback` + `idk_cutoff`; `--target-risk --iid` |
| `2 MiB` states & truncation policies | `truncation="head_tail"` (default, `0.833` tail acc @ `32k`/`64k`), `"prefix"`, `"error"` (`422`) |
| 5-probe probabilistic coherence & public suites | `opendecision consistency`, `scripts/public_benchmark.py`, `scripts/typed_decisions_benchmark.py` |
| Python and TypeScript clients | In-process Python, `opendecision.client.Client`, `@opendecision/client` |

See [composition patterns](docs/patterns.md), [progress and measured evidence](PROGRESS.md),
[reproducible submissions](docs/submissions.md), [the assessment](docs/project-assessment.md),
[the requirements map](docs/requirements.md), and [the `v0.3.0` PRD](docs/ecosystem-requirements.md).

## Choose a model

| Alias | Scorer (`Apache-2.0`) | Role & hardware tier |
|---|---|---|
| `lightning` | H2O-Lightning 4B `v2.0.6`, MLX 4-bit (2-way `<= 4k` + packed tree) | `auto` on Apple silicon (`<= 4.40 GB` peak); strongest zero-shot local backend |
| `saif` | Saif 2B r3, pure-text MLX 4-bit (2-way `<= 4k` + packed tree) | Low-memory Apple-silicon `auto` fallback (`<= 2.41 GB` peak, `36.5 ms` p50) |
| `largha` | Phocinae-Largha 150M v1 (`ModernBert` + marker head) | Portable CPU / `< 5 GB` VRAM `auto` default (`0.0 %` order flips, ONNX exportable) |
| `lightning_torch` / `saif_torch` | PyTorch `bf16`/`fp32` builds of `h2o-lightning-4b` and `saif-2b-r3` | Discrete CUDA `auto` defaults (`>= 10 GB` and `5–10 GB` free VRAM) |
| `lightning_vision` | `lightning` with its vision tower via `mlx-vlm` (`logits_to_keep=1`) | Up to 8 offline images + named assets + experimental box localization (`4.08 GB` peak) |
| `base` / `tiny` | ModernBERT base NLI / DeBERTa v3 xsmall NLI | Direct 3-way entailment verifiers (`unsupported` neutral mass; `0.963` verif acc) |
| `smart` / `multilingual` | Skywork Reward V2 0.6B / BGE reranker v2 m3 | Portable CPU rubric preference / cross-lingual topic relevance (`task="relevance"`) |
| `decoder` / `qwen35` / `qwen35_4b` | Qwen3 0.6B / Qwen3.5 2B & 4B MLX 4-bit | Explicit general causal decoder baselines |

Pass `task=` to route automatically to the checkpoint measured best for a
question shape (`verification`, `relevance`, `ranking`, `rubric`, `policy`,
`stated_facts`, `wide_choice`, `many_questions`, `classification`), and review
[pinned models and licenses](docs/model-licenses.md) (legacy `LFM-1.0` entries
`lfm25` and `lfm25_26b` are deprecated and excluded from `auto` and `task=`).

```python
model = DecisionModel(task="verification")  # lightning on Mac; portable='base'
```

## Calibration, uncertainty, and screening

Bundled profiles in `src/opendecision/profiles/` decouple `T_choice[K]`,
`T_statement`, and pooled `T_score` with 200-replicate group-clustered bootstrap
diagnostics and held-out validation ECE guards (fixing `base` verification ECE
from `0.3642` in `v0.2` to **`0.0385`** in `v0.3`, and calibrating `lightning`
to **`0.0158`** pooled test ECE). Profiles publish empirical per-`K` validation
cutoffs (`profile.empirical_cutoff(K)`, `"certified": false`) and support opt-in
finite-sample downward Learn-Then-Test (`opendecision calibrate --target-risk
0.05 --iid`) strictly on user-supplied independent validation sets; see
[calibration](docs/calibration.md).

Before prompt assembly, every backend escapes tokenizer control delimiters as
literal `\u003c` / `\u003e` without mangling ordinary `<` or `>` in code or
math. For semantic prompt-injection defense, combine `guards.screen_question()`
with your decision in one `model.ask(...)` call (`100 %` recall on `n=180`
authority and prose injections at `0.67 %` clean FPR and `+23.65 %` latency
overhead on `lightning`); see [composition patterns](docs/patterns.md) and
[security](SECURITY.md).

## Local HTTP and TypeScript

```bash
opendecision serve --model auto
curl http://127.0.0.1:8042/health
curl http://127.0.0.1:8042/v1/decide \
  -H 'Content-Type: application/json' \
  -d '{"state":"I was charged twice","question":"Which team?","choices":["billing","technical"]}'
```

The server also implements `POST /v1/systemone` and OpenAI `POST /v1/decisions`
(`.systemone()` and `.decisions()`; [ecosystem wire formats](docs/systemone.md)).
See the [TypeScript client](packages/typescript/README.md) and runnable
[examples](examples/). The server defaults to loopback with no built-in
authentication; only expose it behind an authenticated gateway you control.

## Evaluate and contribute

```bash
opendecision doctor
opendecision consistency --model lightning --calibration none --split test
python -m pip install -e '.[dev,server,external]'
pytest -q
```

Read [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and
[docs/roadmap.md](docs/roadmap.md). Code is MIT-licensed; model weights retain
their upstream [Apache-2.0 / MIT terms](docs/model-licenses.md). No weights or
credentials are bundled.
