# Requirements map

Current status as of **`0.3.0`** + shipped `M10` wave (30 December 2026). Detailed
`M6`–`M10` acceptance records and deferred `v0.4+` targets live in
[ecosystem-requirements.md](ecosystem-requirements.md). This table separates
shipped, measured behavior from experimental or deferred work.

| Requirement area | Status (`0.3.0` + `M10`) | Evidence / limitation |
| --- | --- | --- |
| Local-first finite-choice runtime | Implemented | Python SDK, offline cached adapters (`local_files_only=True`, `trust_remote_code=False`, safetensors), demo fixture |
| Typed schemas and validation | Implemented | Pydantic request/result models; `2 MiB` state cap (`262 KiB` in strict `error` mode), duplicate, blank, nesting, and fallback probability checks |
| Native + `/v1/systemone` + `/v1/decisions` API | Implemented | `2–255` single-pass `choice`, `score`, `noul`/`predicate`/`boolean`, `rank`, `multi_label`, `ask`, structured JSON criteria, `gzip`/`zstd` up to `32 MiB`, `usage` + `processed_input_tokens` ([systemone.md](systemone.md)) |
| Shared backend protocol | Implemented | MLX/PyTorch hybrid decision decoders (`lightning`, `saif`), single-pass `largha` encoder, NLI, reward, reranker, causal decoder, demo, and generalized SHA-256 ONNX adapter |
| Decision-trained platform defaults | Implemented & measured | `auto` picks `lightning` (`v2.0.6`, `0.9465` test acc, `208/231` JevBench, `0.6810` `typed-decisions`, `0.0158` ECE, `<= 4.40 GB` peak) on Mac, `saif` (`0.9041`, `189/231`, `2.31 GB`) under low memory, `lightning_torch` / `saif_torch` on CUDA, and `largha` (`25.1 ms` CPU / `22.6 ms` ONNX, `0.0%` order flips) on CPU |
| OSI-gated model catalog | Implemented & measured | CI enforces `Apache-2.0` / `MIT` + 40-char SHA pins (`tests/test_catalog_licenses.py`); legacy `LFM-1.0` entries (`lfm25`, `lfm25_26b`) emit `DeprecationWarning` and are excluded from `auto` and `task=` |
| Two-way attention, re-read & shared prefix | Implemented | Internal `<= 4,096`-token two-way full-attention prefill (`+7` JevBench items on `lightning`), opt-in `--reread-below` (`reread_max_tokens=2000`), and `_packed_tree_logits` shared-prefix `ask()` execution |
| Backend routing & wide choice | Implemented | Refreshed 9-task `v0.3` table in `opendecision.routing` (`task=`); single-pass `2..255` `WIDE_LABELS` + surface-variant `logsumexp`; `choose_wide` elimination up to `2,048` options |
| Device, precision & memory guards | Implemented | `auto` picks CUDA → MPS → CPU (`bf16` GPU / `f32` CPU); `memory.py` probes macOS `vm_stat`, Linux `MemAvailable`, CUDA `mem_get_info`, and Windows `GlobalMemoryStatusEx` |
| Decoupled calibration & `--iid` LTT | Implemented & measured | Separate `T_choice[K]`, `T_statement`, and pooled `T_score` with 200-replicate cluster-bootstrap ECE guard (`base` verification ECE `0.3642 → 0.0385`), empirical per-`K` cutoffs (`certified=False`), and opt-in `--iid` downward LTT ([calibration.md](calibration.md)) |
| Fallbacks, escaping & injection screen | Implemented & measured | `ChoiceOption(is_fallback=True)` + `idk_cutoff` (`100%` ambiguous fallback on `lightning` at `0.82 pp` clean coverage loss); literal `\u003c`/`\u003e` control-token escaping; single-pass 4-class `ask()` / `guards.screen()` (`100%` recall, `0.67%–2.00%` FPR, `+23.65%` p50 on `n=330`) |
| 5-probe consistency & coherence | Implemented & measured | `opendecision consistency` measures negation gap, order flips, appended opinions, clone stability, and partition additivity ([consistency.md](consistency.md)); `--order-averaging auto` (`0.28%` flips @ `86.1 ms` p50) and `--order-averaging K` |
| Long context & truncation modes | Implemented & measured | `truncation="head_tail"` default (`0.833` tail acc at `32k` & `64k` vs `0.333` `"prefix"`), `"prefix"`, and `"error"` (`422` `InputTooLongError`); chunked MLX prefill ([long-context.md](long-context.md)) |
| Images, named `assets` & `box` | Implemented (`assets`) / Experimental (`box`) | `lightning_vision` accepts up to `8` offline images + named `assets` deduplication (`1.64 MP` base pass, memory-guarded `< 0.80` adaptive `3.28 MP` re-read, `logits_to_keep=1` + post-expansion `max_length` guard, `4.08 GB` peak); synthetic `box` IoU `0.89` ([images.md](images.md)) |
| CLI & local HTTP server | Implemented | `models`, `pull`, `doctor`, `decide`, `rank`, `boolean`, `serve`, `benchmark`, `calibrate`, `consistency`, `tasks`; loopback FastAPI server |
| Python & TypeScript clients | Implemented | `opendecision.client.Client` and dependency-free `@opendecision/client` (`0.3.0`) with `systemone()`, `decisions()`, typed errors, and contract tests |
| Benchmark data & public suites | Implemented & measured | `6,578`-row synthetic corpus, `330`-row security screen corpus, JevBench `231`, and `LocalLLaMA/typed-decisions` (`2,000` decisions; [public-benchmark.md](public-benchmark.md), [submissions.md](submissions.md)) |
| Generative LLM baseline adapter | Optional | Explicit credentials and command required; no remote calls by default |
| Content-addressed CPU ONNX | Implemented | SHA-256 manifest-bound offline CPU export and runtime across `tiny`, `base`, `multilingual`, and `largha` (`22.6 ms` CPU p50) |
| Release artifacts & OIDC workflows | Implemented (`0.3.0`) | Clean-venv-verified `.whl`, `.tar.gz`, and `.tgz` built in `.github/workflows/release.yml` and attached to GitHub Releases (`PyPI` / `npm` OIDC jobs gated on repo variables pending PyPI `opendecision` namespace resolution) |
| CoreML / dynamic batching / `>16 GB` models | Deferred (`v0.4+`) | Tracked for `v0.4+` (Tier-2 `>16 GB` checkpoints, CoreML, dynamic server batching, and independent deployment corpora) |

Adapters score candidates using different objectives; presence in the registry
is not a quality guarantee on arbitrary tasks. See [PROGRESS.md](../PROGRESS.md)
for measured evidence and limitations.

## Acceptance checks

```bash
python -m pip install -e '.[dev,server,external]'
pytest
npm test --prefix packages/typescript
opendecision doctor
opendecision benchmark --model demo --limit 24 \
  --output local-reports/demo-smoke
```

Real-model acceptance requires an explicit `opendecision pull` and records the
revision, device, precision, latency scope, and dataset hash. The `demo` backend
verifies plumbing only and is excluded from quality claims.
