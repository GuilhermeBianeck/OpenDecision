# Requirements map

Current status as of **`0.2.0`** (24 October 2026). Forward `v0.3.0` targets live
in [ecosystem-requirements.md](ecosystem-requirements.md). This table separates
shipped, measured behavior from experimental or planned work.

| Requirement area | Status (`0.2.0`) | Evidence / limitation |
| --- | --- | --- |
| Local-first finite-choice runtime | Implemented | Python SDK, offline cached adapters (`local_files_only=True`), demo fixture |
| Typed schemas and validation | Implemented | Pydantic request/result models; duplicate, blank, size, nesting, and probability checks |
| Native + `/v1/systemone` API | Implemented | `choice`, `score`, `noul`/`boolean`, `rank`, `multi_label`, `ask`, structured JSON criteria, `gzip`/`zstd` up to `32 MiB`, `usage` tokens ([systemone.md](systemone.md)) |
| Shared backend protocol | Implemented | NLI, reward, reranker, causal decoder, MLX decision, demo, and experimental ONNX adapter |
| Decision-trained Apple-silicon default | Implemented & measured | `auto` selects `lightning` (`0.940` test acc, `204/231` public, `0.0085` ECE, `4.46 GB` peak), falling back to `qwen35` (`0.799`, `139/231`) when memory is short; `base` (`0.675`) off Apple silicon |
| MLX candidates | Implemented & measured | `lightning`, `qwen35`, `qwen35_4b` (`0.853`), `lfm25` (`0.596`, legacy); reports in [benchmarks/reports/](../benchmarks/reports/README.md) and [lightning report](../benchmarks/reports/lightning-mps-test-calibrated.md) |
| Shared-state encoding | Implemented for decoders | `mlx_decoder.py` caches the 1-way KV prefix across rotations/questions; cross-encoders score per candidate |
| Backend routing & wide choice | Implemented | Measured task table in `opendecision.routing` (`task=`); `choose_wide` eliminates in rounds beyond 26 options |
| Device, precision & memory guards | Implemented | `auto` picks CUDA → MPS → CPU (`bf16` GPU / `f32` CPU); `memory.py` refuses unsafe loads (CUDA/Windows checks planned in `#52`) |
| Calibration | Implemented | Per-`K` temperature scaling with dataset hash & validation report; `lightning` profile in `src/opendecision/profiles/lightning.json` plus 12 profiles under `calibration/` (`base` verification decoupling tracked in `#58`) |
| Abstention & prompt-injection guards | Implemented | Top probability and margin thresholds; `opendecision.guards.screen` (`97.5%` bracketed, `54%` prose recall; `#68` targets single-pass screen) |
| Consistency & robustness probes | Implemented | `opendecision consistency` measures negation gap, order flips, and appended opinions ([consistency.md](consistency.md)); `--order-averaging K` |
| Long context | Implemented (chunked) | `16k` (`lightning`) / `32k` (`qwen35`) chunked MLX prefill and curve script ([long-context.md](long-context.md)); `head_tail` / `422` tracked in `#69` |
| Images & `box` | Experimental | `lightning_vision` accepts up to 4 offline images (`<= 1 MP`); synthetic `box` IoU `0.89` ([images.md](images.md)); `logits_to_keep=1` fix in `#70` |
| CLI & local HTTP server | Implemented | `models`, `pull`, `doctor`, `decide`, `rank`, `boolean`, `serve`, `benchmark`, `calibrate`, `consistency`, `tasks`; loopback FastAPI server |
| Python & TypeScript clients | Implemented | `opendecision.client.Client` and dependency-free TS client with `systemone()`, typed errors, and contract tests |
| Benchmark data & public suite | Implemented | `6,578`-row synthetic corpus (`538` seeds, `101` groups) plus JevBench `231` public items ([public-benchmark.md](public-benchmark.md)) |
| Generative LLM baseline adapter | Optional | Explicit credentials and command required; no remote calls by default |
| Quantization / ONNX | Experimental | Tiny-only manifest-bound CPU artifact; broader export tracked in `#52` |
| Published PyPI / npm packages | Planned (`#77`) | Checkout installation works now; trusted-publisher `0.3.0` release scheduled in `M9` |
| CoreML / fine-tuning / distillation | Deferred (`M10+`) | Requires dedicated hardware runs and independent deployment data |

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
