# Reproducible public benchmark submissions (`v0.3.0`)

Every external and coherence figure reported by OpenDecision `v0.3.0` is
reproducible offline from SHA-pinned checkpoints and SHA-256-verified dataset
files on consumer hardware, with full per-item prediction traces committed under
[`benchmarks/reports/public/`](../benchmarks/reports/public/) and
[`benchmarks/reports/consistency/`](../benchmarks/reports/consistency/).

## Reference hardware & execution guardrails

- **Host:** 16 GB Apple M5 (`arm64`, macOS, unified memory).
- **Isolation:** Strictly **one** model process loaded in memory at a time;
  `MLX_CACHE_LIMIT_BYTES = 256 MiB`; periodic 4-layer MLX graph flushes at
  `>= 1,024` tokens; `logits_to_keep=1` on decoder and vision passes.
- **Peak memory ceiling (`<= 4.50 GB`):**
  - `lightning` (`Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit`): `3.15 GB` on
    `LocalLLaMA/typed-decisions`, `4.21 GB` on JevBench 231 (`4,096`-token
    two-way), `4.40 GB` up to `64k`-token inputs (`16,384`-token `head_tail`).
  - `lightning_vision`: `4.08 GB` (up to 8 offline images + named `assets` map
    with `1.64 MP` first pass and `< 0.80` adaptive `3.28 MP` re-read;
    `logits_to_keep=1` bounds vocabulary projection to `(1, 1, V)` instead of
    `(1, S, V)`).
  - `saif` (`Ggabc/saif-2b-r3-mlx-4bit`): `1.79 GB` on
    `LocalLLaMA/typed-decisions`, `2.17 GB` at `4k` two-way, `2.31 GB` at `8k`,
    `2.41 GB` at `16k`.
  - `largha` (`Phocinae/Phocinae-Largha-150M-v1`, CPU `float32`): `1.24–1.47 GB`
    process peak RSS (`830 MB` isolated model budget).
  - `base` (`tasksource/ModernBERT-base-nli`, MPS `bfloat16`): `1.27–1.31 GB`
    process peak RSS.

## Immutable checkpoint & dataset pins

### Evaluated checkpoints (`src/opendecision/backends/catalog.py`)

| Alias | Hugging Face repo | Pinned 40-char commit SHA | License | Runtime / precision |
| --- | --- | --- | --- | --- |
| `lightning` | `Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit` | `bc1df1f5d81834489f2c6ff1dc6cd2c02412d702` | Apache-2.0 | MLX `q4` (`group_size=64`) |
| `lightning_torch` | `h2oai/h2o-lightning-4b` | `16910602afefc1ac381cc2a2e6f4fd51856b8ac4` | Apache-2.0 | PyTorch `bf16` / `fp32` |
| `saif` | `Ggabc/saif-2b-r3-mlx-4bit` | `3c0144179d34b8cdd4998fe6cb3b1daacc0013f1` | Apache-2.0 | MLX `q4` (`group_size=64`) |
| `saif_torch` | `GyrTech/saif-2b-r3` | `7ba150ddefb31046a7449d64793497e28cfede99` | Apache-2.0 | PyTorch `bf16` / `fp32` |
| `largha` | `Phocinae/Phocinae-Largha-150M-v1` | `a57030322df13c8c55ab7a99b8b7b176e2c5aa85` | Apache-2.0 | PyTorch / ONNX CPU `fp32` |
| `base` | `tasksource/ModernBERT-base-nli` | `de4ab7e77845098b7fab7f6ab9d370ddff27b19c` | Apache-2.0 | PyTorch MPS `bf16` / CPU `fp32` |
| `qwen35` | `mlx-community/Qwen3.5-2B-4bit` | `674aaa7240b91e8012fcad5d791b7dfe5ba90207` | Apache-2.0 | MLX `q4` (`group_size=64`) |

### Datasets & evaluation harnesses

| Suite | Source / commit | File | SHA-256 |
| --- | --- | --- | --- |
| JevBench public (`231` items) | MIT harness @ `609a664e81f46e03731600bd7bd9f1b7a61257c5` | `datasets/public/original.jsonl` (`72`) | `5c2414edb3006b8bfcb70fda433f0f9ca015759433849f8d3104328a1f7c4180` |
| JevBench public (`231` items) | MIT harness @ `609a664e81f46e03731600bd7bd9f1b7a61257c5` | `datasets/public/easy.jsonl` (`48`) | `231df3c2c8e88a1a8c137ebe85de96ba70fabd330849098ac7b3c52c70b7172b` |
| JevBench public (`231` items) | MIT harness @ `609a664e81f46e03731600bd7bd9f1b7a61257c5` | `datasets/public/hard.jsonl` (`111`) | `89e9e6becb33ed88c1de7d42dcc87531b2fb64cfaef4e1986faf7c37b3f80ebb` |
| `LocalLLaMA/typed-decisions` | HF dataset @ `1f659f4ed048febea6b5db8c6f34418d8e38e527` | `all/test-00000-of-00001.parquet` (`400` cases / `2,000` decisions) | `4f294f218ea1da27f3efef936359389c62ea4d3973a41457732990f1d31b647c` |
| `LocalLLaMA/typed-decisions` | HF dataset @ `1f659f4ed048febea6b5db8c6f34418d8e38e527` | `bench/score_with_jobs.py` | `f20537e1ae77340f8d1e9c4f21a490d5efe56cfff0275b2d55aef36f61ca8c80` |
| OpenDecision `core.jsonl` | Built-in synthetic suite (`6,578` rows; `1,726` `test`) | `benchmarks/datasets/core.jsonl` (full / `test` slice) | `914ad6aaac29…` / `43c4923ea72329e0f060e88cfb10f7418e89551e29deee5edb1fef7bbeaed5a4` |
| OpenDecision `security_screen.jsonl` | Held-out prompt-injection suite (`n=330`) | `benchmarks/datasets/security_screen.jsonl` | `1cc07ea93b5811b57710a7984cbc635162cbfeb99aff81690d1a05dfa5691e8d` |

## 1. JevBench 231 (`POST /v1/systemone`)

Run one server process at a time against the unmodified JevBench `/v1/systemone`
adapter (`--calibration none`, raw checkpoint probabilities), then summarize
with [`scripts/public_benchmark.py`](../scripts/public_benchmark.py):

```bash
opendecision pull lightning --device mps
opendecision serve --model lightning --calibration none --port 8042
# After running the JevBench harness at commit 609a664e81f4 across original, easy, hard:
python scripts/public_benchmark.py --items /tmp/jevbench/datasets/public \
  --run /tmp/jevbench/results/lightning --label lightning \
  --harness-commit 609a664e81f46e03731600bd7bd9f1b7a61257c5 \
  --output benchmarks/reports/public/lightning.json
```

| Model | Mode | `original` (`72`) | `easy` (`48`) | `hard` (`111`) | Overall (`231`) | Chance-corr. | ECE | HTTP p50 | Report |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `lightning` (`v2.0.6`) | 2-way (`default`) | 71 / 72 (98.6 %) | 48 / 48 (100 %) | 89 / 111 (80.2 %) | **208 / 231 (90.0 %)** | **85.4 %** | 0.093 | 109.4 ms | [`lightning.md`](../benchmarks/reports/public/lightning.md) |
| `lightning-one-way` | 1-way ablation | 68 / 72 (94.4 %) | 48 / 48 (100 %) | 85 / 111 (76.6 %) | 201 / 231 (87.0 %) | 81.0 % | 0.090 | 111.4 ms | [`lightning-one-way.md`](../benchmarks/reports/public/lightning-one-way.md) |
| `saif` (`saif-2b-r3`) | 2-way (`default`) | 71 / 72 (98.6 %) | 48 / 48 (100 %) | 70 / 111 (63.1 %) | **189 / 231 (81.8 %)** | **73.4 %** | **0.055** | 46.9 ms | [`saif.md`](../benchmarks/reports/public/saif.md) |
| `qwen35` (2B general) | 1-way (`2k`) | 51 / 72 (70.8 %) | 47 / 48 (97.9 %) | 41 / 111 (36.9 %) | 139 / 231 (60.2 %) | 41.6 % | 0.177 | 74.7 ms | [`qwen35.md`](../benchmarks/reports/public/qwen35.md) |
| `largha` (`150M-v1`) | 1-pass CPU `fp32` | 36 / 72 (50.0 %) | 44 / 48 (91.7 %) | 46 / 111 (41.4 %) | **126 / 231 (54.5 %)** | 33.4 % | 0.058 | **21.9 ms** | [`largha.md`](../benchmarks/reports/public/largha.md) |

## 2. `LocalLLaMA/typed-decisions` (`400` cases, `2,000` decisions)

[`scripts/typed_decisions_benchmark.py`](../scripts/typed_decisions_benchmark.py)
evaluates each case's 5-question `/v1/systemone` payload (`choice`, `noul`,
`score`) against the dataset's soft 3-sample teacher gold distributions using
the exact scoring rules of `bench/score_with_jobs.py` (argmax accuracy,
`KL(gold || pred)` with `1e-9` floor, multi-class Brier against soft gold, and
10-bin top-label ECE). `pyarrow` is invoked transiently via `uv run --with
pyarrow` so core `pyproject.toml` dependencies stay minimal (`pydantic` only):

```bash
# 1) lightning (zero-shot, MLX Q4, 5-question shared-prefix _packed_tree_logits)
uv run --no-project --python 3.12 --with-editable '.[mlx,server]' \
  --with pyarrow --with huggingface_hub \
  python scripts/typed_decisions_benchmark.py --model lightning --calibration none \
  --output benchmarks/reports/public/typed-decisions-lightning.json

# 2) saif (zero-shot, MLX Q4, 5-question shared-prefix _packed_tree_logits)
uv run --no-project --python 3.12 --with-editable '.[mlx,server]' \
  --with pyarrow --with huggingface_hub \
  python scripts/typed_decisions_benchmark.py --model saif --calibration none \
  --output benchmarks/reports/public/typed-decisions-saif.json

# 3) largha (specialist fitted upstream on train; CPU float32, run separately)
uv run --no-project --python 3.12 --with-editable '.[inference,server]' \
  --with pyarrow --with huggingface_hub \
  python scripts/typed_decisions_benchmark.py --model largha --device cpu \
  --calibration none --in-domain-train-fitted \
  --output benchmarks/reports/public/typed-decisions-largha.json
```

Per the dataset's leaderboard protocol, **general zero-shot models** (which have
never seen these four workflows or their question schemas) and **`train`-fitted
specialist models** belong to separate measurement classes and must never be
merged into one ranking table. Reference ceilings reported by the dataset
authors are `0.470` (label-frequency prior), `0.704` (perfect latent-factor
recovery), and `0.735` (fresh teacher self-agreement).

### Table A — General zero-shot models (`in_domain_train_fitted: false`)

| Model | Params / quant | Accuracy ↑ | KL from gold ↓ | Brier ↓ | ECE ↓ | Warm case p50 (`5` q) | Peak RAM | Report |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `lightning` (`v2.0.6`) | 4B MLX Q4 | **0.6810** | 0.2849 | 0.1503 | **0.0342** | 501.4 ms (`100.3 ms`/dec) | 3.15 GB | [`typed-decisions-lightning.md`](../benchmarks/reports/public/typed-decisions-lightning.md) |
| `saif` (`saif-2b-r3`) | 2B MLX Q4 | **0.6275** | **0.2653** | **0.1460** | **0.0412** | **221.2 ms** (`44.2 ms`/dec) | **1.79 GB** | [`typed-decisions-saif.md`](../benchmarks/reports/public/typed-decisions-saif.md) |

Zero-shot accuracy by workflow (`500` decisions / `100` cases each):

| Zero-shot model | `agent_trace_observability` | `customer_service` | `invoice_processing` | `security_incidents` |
| --- | ---: | ---: | ---: | ---: |
| `lightning` (`v2.0.6`) | **0.5780** | **0.7120** | **0.7680** | **0.6660** |
| `saif` (`saif-2b-r3`) | 0.5140 | 0.7000 | 0.6660 | 0.6300 |

### Table B — Specialist models fitted on `train` (`in_domain_train_fitted: true`)

*Not comparable with zero-shot Table A.*

| Model | Runtime | Raw `all/test` Acc ↑ | Upstream curated clean Acc | KL from gold ↓ | Brier ↓ | ECE ↓ | Warm case p50 (`5` q) | Peak RSS | Report |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `largha` (`Phocinae-Largha-150M-v1`) | 144.3M CPU `fp32` | 0.8660 | **0.791** | 0.0710 | 0.0339 | 0.2067 | **203.3 ms** (`40.7 ms`/dec) | **1.24 GB** | [`typed-decisions-largha.md`](../benchmarks/reports/public/typed-decisions-largha.md) |

> **Upstream disclosure (`Phocinae/Phocinae-Largha-150M-v1` model card, 2026-10-15):**
> `Largha-150M-v1` was trained on `LocalLLaMA/typed-decisions` `train`, and its
> authors disclose that an earlier v1.1 500-decision correction pool touched
> part of `test` (`0.9055` uncurated original-order / `0.8660` under
> OpenDecision's canonical order-invariant choice sorting, vs **`0.791`** on the
> benchmark maintainers' cleaned re-score listed on the official specialist
> leaderboard). Its out-of-distribution zero-shot performance is measured
> honestly by JevBench 231 (`126 / 231`, `54.5 %`, `91.7 %` on `easy`) and
> OpenDecision `core.jsonl` (`0.4698` pooled objective, `0.988` ranking NDCG).

## 3. 5-probe probabilistic coherence (`opendecision consistency`)

```bash
opendecision consistency --model lightning --calibration none --split all \
  --output benchmarks/reports/consistency/lightning-all.json
opendecision consistency --model saif --calibration none --split all \
  --output benchmarks/reports/consistency/saif-all.json
opendecision consistency --model largha --device cpu --calibration none --split all \
  --output benchmarks/reports/consistency/largha-all.json
opendecision consistency --model base --device mps --calibration none --split all \
  --output benchmarks/reports/consistency/base-all.json
```

See [consistency and probabilistic coherence](consistency.md) for full tables
and analytical uniform baselines (`1 / 6 = 0.1667` for both `K = 2 -> 3` clone
splitting and `K = 3 -> 2` partition additivity).

## Why Jev Decision Index `0.4.1` is excluded from local CI and release gates

Jev Decision Index `0.4.1` (`140k+` text and `12k+` vision decisions) is
intentionally excluded from automated CI and `v0.3.0` local release gates for
three operational reasons:

1. **Gated upstream credentials:** building the index requires authenticated
   access to gated Hugging Face datasets (including `cais/hle`), which cannot
   execute in anonymous, offline, or unauthenticated contributor CI.
2. **Artifact footprint:** materializing the assembled index requires an
   `~18 GB` local dataset build, exceeding lightweight repository and runner
   storage budgets.
3. **Wall-clock budget on 16 GB hardware:** scoring `152k+` multimodal items
   sequentially on a single 16 GB Apple Silicon desktop takes `~20+ hours` per
   4B checkpoint.

Instead, `v0.3.0` gates releases on deterministic offline unit tests, JevBench
`231`, `LocalLLaMA/typed-decisions` (`2,000` decisions), the `1,726`-row
`core.jsonl` test split, the `330`-row `security_screen.jsonl` prompt-injection
suite, `2k–64k` `long_context_curve.py`, and the 5-probe `consistency` suite.
