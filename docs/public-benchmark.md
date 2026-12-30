# Public decision benchmark

A public, MIT-licensed decision benchmark publishes 231 of its items in three
tiers: `original` (72 short hand-written decisions), `easy` (48) and `hard`
(111 multi-step policy, numeric, temporal and probability decisions, some with
states near 4,000 tokens). Its harness speaks `POST /v1/systemone`, so it runs
against `opendecision serve` unchanged. This page records OpenDecision's
results on those 231 items. Reports with every prediction are in
[`benchmarks/reports/public/`](../benchmarks/reports/public/).

## Method

- The harness's own `/v1/systemone` adapter, unmodified, at harness commit
  `609a664`; each report records the SHA-256 of every item file.
- A local server, one request at a time, on a 16 GB Apple-silicon Mac.
  Latency is the harness's caller-side wall time.
- An invalid or failed answer counts as wrong. None occurred.
- *Chance-corrected* accuracy is `(accuracy − chance) / (1 − chance)`, with
  chance the mean of `1 / options` over a tier's items, so tiers with
  different option counts compare fairly. ECE is top-label, 10 equal bins.
- `scripts/public_benchmark.py` turns the harness's per-tier results into the
  committed reports.

## Results

`largha` (`Phocinae/Phocinae-Largha-150M-v1`), the 144.3M single-pass encoder
and the portable CPU / low-VRAM `auto` default, running on CPU (`float32`,
canonical single-pass choice ordering, default 2,048-token context, without a
calibration profile,
[`benchmarks/reports/public/largha.json`](../benchmarks/reports/public/largha.json)):

| Tier | Correct | Accuracy | Chance | Chance-corrected | ECE | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 36 / 72 | 50.0 % | 31.1 % | 27.4 % | 0.138 | 16 ms | 22 ms |
| easy | 44 / 48 | 91.7 % | 28.4 % | 88.4 % | 0.154 | 16 ms | 21 ms |
| hard | 46 / 111 | 41.4 % | 33.6 % | 11.8 % | 0.074 | 87 ms | 420 ms |
| **all** | **126 / 231** | **54.5 %** | 31.8 % | 33.4 % | **0.058** | **22 ms** | 419 ms |

`qwen35`, the general 2B backend (retained as an explicit alias), with its
default 2,048-token context:

| Tier | Correct | Accuracy | Chance | Chance-corrected | ECE | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 51 / 72 | 70.8 % | 31.1 % | 57.7 % | 0.125 | 62 ms | 64 ms |
| easy | 47 / 48 | 97.9 % | 28.4 % | 97.1 % | 0.043 | 63 ms | 75 ms |
| hard | 41 / 111 | 36.9 % | 33.6 % | 5.0 % | 0.311 | 355 ms | 740 ms |
| **all** | **139 / 231** | **60.2 %** | 31.8 % | 41.6 % | 0.177 | 75 ms | 636 ms |

The same backend with `--max-length 8192`, so that no hard-tier state is
truncated, scores 137 / 231 (59.3 %): hard drops to 39 / 111 and its p50 rises
to 799 ms. Truncation is not what limits the hard tier.

`saif` (`Ggabc/saif-2b-r3-mlx-4bit`), the pure-text Apache-2.0 decision-merged
2B backend and the low-memory Apple-silicon `auto` fallback (`two_way=True`,
`saif-di-v1`), at its default 8,192-token context and without a calibration
profile ([`benchmarks/reports/public/saif.json`](../benchmarks/reports/public/saif.json)):

| Tier | Correct | Accuracy | Chance-corrected | ECE | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 71 / 72 | 98.6 % | 98.0 % | 0.031 | 44 ms | 47 ms |
| easy | 48 / 48 | 100 % | 100 % | 0.005 | 37 ms | 45 ms |
| hard | 70 / 111 | 63.1 % | 44.4 % | 0.131 | 163 ms | 1,038 ms |
| **all** | **189 / 231** | **81.8 %** | **73.4 %** | **0.055** | **47 ms** | **789 ms** |

`lightning` (`Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit`, `v2.0.6`), the
decision-trained 4B backend and the Apple-silicon default (`two_way=True`,
`cygnet-trimmed-v2`), at its default 8,192-token context and without a
calibration profile:

| Tier | Correct | Accuracy | Chance-corrected | ECE | p50 | p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original | 71 / 72 | 98.6 % | 98.0 % | 0.098 | 83 ms | 109 ms |
| easy | 48 / 48 | 100 % | 100 % | 0.086 | 82 ms | 104 ms |
| hard | 89 / 111 | 80.2 % | 70.1 % | 0.093 | 414 ms | 2,761 ms |
| **all** | **208 / 231** | **90.0 %** | **85.4 %** | 0.093 | 109 ms | 2,089 ms |

One-way causal ablation on the same `v2.0.6` checkpoint (`two_way=False`,
`cygnet-trimmed-v2`, [`benchmarks/reports/public/lightning-one-way.json`](../benchmarks/reports/public/lightning-one-way.json)):

| Tier | Two-way (`default`) | One-way (`two_way=False`) | Two-way Δ |
| --- | ---: | ---: | ---: |
| original | 71 / 72 (98.6 %) | 68 / 72 (94.4 %) | +3 (+4.2 pp) |
| easy | 48 / 48 (100.0 %) | 48 / 48 (100.0 %) | 0 (0.0 pp) |
| hard | 89 / 111 (80.2 %) | 85 / 111 (76.6 %) | +4 (+3.6 pp) |
| **all** | **208 / 231 (90.0 %)** | **201 / 231 (87.0 %)** | **+7 (+3.0 pp)** |

Peak Metal memory at `4,096` tokens (two-way) was `4.21 GB` (`4.12 GB` at
`8,192` tokens), well within the `4.50 GB` budget on a 16 GB Apple-silicon Mac.

## Reading the result

- On CPU-only hosts `largha` answers in one encoder pass at a **`22 ms`**
  end-to-end HTTP median (`16 ms` on `original` and `easy`), reproducing its
  upstream disclosed `126 / 231` (`54.5 %`) score with `0.058` pooled ECE and
  `91.7 %` on `easy`, while multi-step arithmetic and rule-chaining on
  `original` and `hard` remain out of reach for a 144M encoder.
- On short decisions `qwen35` is fast and well calibrated: the easy
  tier is near ceiling with ECE 0.043.
- On the hard tier it is barely above chance (5 % chance-corrected) and
  confidently wrong (ECE 0.311). Multi-hop, temporal-numeric and probability
  items score 22 %, 20 % and 10 %. A 2B general model read off one forward
  pass does not do this arithmetic and rule-chaining.
- Giving it the whole state does not help, so the remedy is a stronger
  decision-trained checkpoint, not a longer context.
- `saif` replaces `qwen35` as the low-memory Apple-silicon `auto` fallback: in
  a `1.06 GB` pure-text 4-bit checkpoint (`2.17 GB` peak Metal memory at
  `4,096` tokens, `2.31 GB` at `8,192`, `2.41 GB` at `16,384`), it lifts
  accuracy from `139 / 231` (`60.2 %`) to **`189 / 231` (`81.8 %`)**, cuts ECE
  from `0.177` to **`0.055`**, and lowers median server latency to **`47 ms`**.
- `lightning` (`v2.0.6`) is the full 4B Apple-silicon default. It clears the
  89.2 % (`206 / 231`) upgrade bar with **90.0 % (`208 / 231`)**, answers
  **70.1 %** of the hard tier above chance where `qwen35` answers 5 %, gains
  **+7 items** (`208` vs `201`) from two-way full attention over causal reading,
  and keeps a warm median of `109 ms`.

A partial run of `qwen35_4b` (56 / 72, 48 / 48 and 38 of the first 87 hard
items) was stopped when the MLX buffer cache grew past what a 16 GB machine
can spare alongside a desktop session; it is not reported as a result. The MLX
backend now bounds that cache, and backends refuse to load when free memory is
below their measured peak.

## Two-way reading architecture

Hybrid Qwen3.5 decoders interleave three causal `GatedDeltaNet` linear-attention
layers with one full-attention layer. When internal two-way reading is enabled
(`two_way=True`, capped at `TWO_WAY_MAX_TOKENS = 4,096`), full-attention layers
run unmasked (`mask=None` in MLX Metal SDPA; `is_causal=False` with unallocated
`attention_mask=None` in PyTorch SDPA/eager) while `GatedDeltaNet` layers retain
their causal `ssm_mask` recurrence. Neither runtime materializes an `[S, S]`
mask tensor, and only the final token's hidden state (`hidden_states[:, -1:, :]`
or `logits_to_keep=1`) is projected to vocabulary logits.

- **KV-cache invariant:** because state tokens attend forward to question and
  option tokens in full-attention layers, prompts up to `4,096` tokens never
  reuse a cached state KV prefix (`shared_state_encoding=False`, `cache=None`);
  prompts above `4,096` tokens automatically fall back to one-way causal
  execution with prefix caching intact.
- **Startup bidirectionality probe:** at `load()`, an 8-token probe compares
  two-way against one-way last-token logits and raises `BackendError` if they do
  not diverge, catching any silent causal fallback.
- **Measured Apple-silicon probe and 4,096-token Metal memory** (isolated
  single-model runs, `MLX_CACHE_LIMIT_BYTES = 256 MiB`, graph flushed every
  4 layers at `>= 1,024` tokens):
  - `qwen35` (`mlx-community/Qwen3.5-2B-4bit`): startup probe `38.2 ms` cold
    (`22.5 ms` warm, `max |Δlogit| = 3.84`), `2.17 GB` peak Metal memory at
    `4,096` tokens.
  - `saif` (`Ggabc/saif-2b-r3-mlx-4bit`, pure-text 2B): `max |Δlogit| = 0.66`,
    `2.17 GB` peak Metal memory at `4,096` tokens (`2.31 GB` at `8,192` tokens,
    `2.41 GB` at `16,384` tokens, within the `2.60 GB` fallback budget).
  - `lightning` (`Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit`, `v2.0.6`): startup
    probe `73.3 ms` cold (`49.1 ms` warm, `max |Δlogit| = 1.08`), `4.21 GB`
    peak Metal memory at `4,096` tokens (`4.12 GB` at `8,192` tokens, within
    the `4.50 GB` budget).
- **Checkpoint alignment:** H2O-Lightning 4B `v2.0.6` was trained two-way under
  the Cygnet trimmed contract (`cygnet-trimmed-v2`) and enables `two_way=True`
  by default through `MODEL_SPECS["lightning"]["two_way"]`, lifting accuracy on
  the 231 public items from `201 / 231` (`87.0 %`, one-way) to `208 / 231`
  (`90.0 %`, two-way).
