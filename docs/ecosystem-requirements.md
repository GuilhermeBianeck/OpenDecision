# Product Requirements Document: Ecosystem Parity & Competitive Leadership (`v0.3`)

*Document status: **Active PRD (`v0.3.0` target)** — updated **29 December 2026** (superseding the `v0.2.0` survey of 19 October 2026; `M1`–`M5` preserved below as the completed `v0.2.0` baseline).*

This Product Requirements Document (PRD) defines the product strategy, hardware and licensing guardrails, system architecture, quantitative performance bars, and testable engineering requirements for **OpenDecision `v0.3.0`**. Every requirement carries a stable identifier (`MODEL-*`, `ARCH-*`, `CAL-*`, `API-*`, `VIS-*`, `EXT-*`, `OBS-*`, `SEC-*`, `CTX-*`, `EVAL-*`) mapped 1:1 to GitHub milestones (`M6`–`M10`), phase epics (`#71`–`#75`), and requirement issues (`#50`–`#70`) under the **[OpenDecision `v0.3` Master Epic (`#76`)](https://github.com/GuilhermeBianeck/OpenDecision/issues/76)**.

---

## 1. Executive Summary & Product Thesis

### 1.1 How the Decision-Model Field Evolved After Jev (Sep–Dec 2026)

Following TypeSafe AI's launch of **Jev (`jev-1.13.0`)** in September 2026—and its subsequent **`jev-1.14.0`** (images, `box`, 262k context) and **`jev-1.16.0` LTSafe** (December 2026, visual reasoning, nested pronoun logic, reduced lexical false positives)—the "System One" typed decision-model ecosystem expanded from roughly two dozen early prototypes to:

- **190+ distinct hosted and open-weight decision model families** across major labs (TypeSafe, Google DeepMind `Gemini Decision 1 & 2`, OpenAI `Decisions API / GPT-6 Luna`, Microsoft `Microsoft-Decision-1.1`, Cloudflare `Clef / Clef-2 / Clairic`, Perplexity `pplx-decider v1.3`, H2O.ai `H2O-Lightning v2.0`, AWS `Strands Decider v2`, NVIDIA `Nemotron 3.5 Decision`, Liquid AI `d1`, Shanghai AI Lab `Sage-Decision-1.5`, Ant Group `SingVL S1` / `LemonDecider`, Fastino `GLiDE`, Base Labs `Mammoth-1 / Bison-1`, SenseTime `SenseNova-Decision`, Sqwish `kettei`, decide.sh `decide-1.1`, vLLM Semantic Router `d3` & `Vela 3.1`) and independent open-weight builders.
- **648 evaluated configurations on JevBench `v1.8.174`** (1,500 public and sealed decisions scored across Intelligence, Calibration, Speed, and Cost) and **514 models (407 text, 107 vision) on the Jev Decision Index `0.4.1`**.
- **Convergent wire protocols and primitives:** `POST /v1/systemone` (`choice`, `score`, `noul`, `box`) and OpenAI's `POST /v1/decisions` (`predicate`, `choice`, `score`), plus verbatim span grounding (`locate` / `span` with character offsets and `p_null`), `assets` image reference maps, and Arize `OpenInference decision.*` telemetry spans.
- **Second-generation (`v2`) local architectures:** Dense **4B** models and **4B-active MoEs** now take **#1 through #6 overall on JevBench `v1.8.174` Composite score**, outperforming 27B–31B dense models and hosted APIs on latency- and cost-adjusted decision quality by combining:
  1. **Two-way (bidirectional) attention** on full-attention layers during prefill,
  2. **255-option single-pass readouts** via extended single-token label pools or pointer/schema heads,
  3. **Conditional prefill re-reads ("Prefill-Time Scaling")** on uncertain (`p < 0.90`) calls with zero generated tokens,
  4. **Residual-stream dynamic per-question temperature heads (`Y_FR`)** and **Conformal Risk Control / Learn-Then-Test** cutoffs,
  5. **Decision Sinks / `"I don't know"` real-option renormalization** preventing confident hallucinations under missing evidence.

### 1.2 OpenDecision's Product Positioning & Defensible Moat

Most open-weight entries on public leaderboards are single checkpoints coupled to a custom, single-purpose CUDA/vLLM shell script. **OpenDecision is the local, model-independent, multi-runtime decision engine and SDK**:

1. **Private, 100% Offline Runtime (`local_files_only=True`):** Explicit `opendecision pull` with immutable 40-character SHA revision pins, safetensors-only loading (`trust_remote_code=False`), and zero runtime network egress.
2. **Strict Permissive Licensing (`Apache-2.0` / `MIT` Only):** Every model shipped in OpenDecision's active catalog can be deployed commercially on-device or on-premises without `CC BY-NC`, `CC BY-NC-ND`, or revenue-cap traps.
3. **Hardware-Guarded Desktop Coexistence:** First-class Apple Silicon MLX acceleration alongside portable PyTorch (CUDA/MPS/CPU) and ONNX Runtime execution, enforcing measured free-memory guards before allocation.
4. **Epistemic Honesty, Calibration & First-Class Abstention:** Explicit separation of `raw_scores`, `normalized_probabilities`, and `calibrated_probabilities`, paired with distribution-free risk bounds, decision sinks, task-shape routing (`DecisionModel(task=...)`), and consistency/injection auditing (`opendecision consistency`, `opendecision.guards`).
5. **Universal Drop-In Wire Compatibility:** One local server (`127.0.0.1:8042`) and in-process Python / HTTP TypeScript SDK speaking native OpenDecision, TypeSafe `/v1/systemone`, OpenAI `/v1/decisions`, and OpenRouter `/api/alpha/decisions`.

---

## 2. Target Personas, Non-Goals & Hard Constraints

### 2.1 Target Personas & Core Workloads

| Persona | Hardware Envelope | Primary Workload | Key SLA / Requirement |
| --- | --- | --- | --- |
| **P1 — Local & Privacy-First App / Agent Developer** | 16 GB Apple Silicon Mac (alongside IDE, browser & desktop session) | Agent tool/skill routing, local document/ticket triage, UI/screenshot checks, code/diff gates | Peak model RAM `<= 4.5 GB`; warm `p50 <= 200 ms`; JevBench public `>= 89%`; 100% offline |
| **P2 — Cross-Platform Backend & CI Engineer** | Linux / Windows CPU containers or entry 8–16 GB NVIDIA CUDA GPUs | Microservice routing, CI regression gates, log/compliance classification, span extraction | Portable `Apache-2.0` decision-trained `auto` (`<= 35 ms` CPU encoder / `<= 80 ms` CUDA 4B); opinion-flip `<= 20%` |
| **P3 — Pro Workstation & On-Premises Enterprise Team** | 24–64 GB Apple Silicon (`M3/M4/M5 Max`) or 24–80 GB CUDA GPUs | Complex multi-clause policy compliance, 64k–128k contract/audit review, multi-image document QA | Opt-in `8B–12B` & `26B-A4B` MoE `Apache-2.0` tier; BM25/head-tail long context; calibrated `box` & `locate` |
| **P4 — Safety-Critical Pipeline Architect** | Any supported local or self-hosted tier | Selective automation with human-in-the-loop escalation when uncertain or under prompt injection | Conformal risk bounds ($\mathbb{P}(\text{err}\mid\text{ans}) \le \alpha$); Decision Sink abstention `>= 75%` on ambiguous cases; `>= 90%` prose-injection recall |

### 2.2 Hard Product Constraints & Non-Goals

1. **16 GB Reference Memory Ceiling (`Tier 1` Default):** On the reference machine (Apple Silicon, 16 GB unified memory), **no default path (`DecisionModel("auto")`, `lightning`, `lightning_vision`) may exceed `4.5 GB` measured peak memory**, ensuring safe coexistence with a developer desktop session. Larger `Tier 2` models (`8B–12B`, `26B-A4B` MoE) must be strictly opt-in and guarded by `MODEL-3` free-memory checks.
2. **Strict OSI Permissive Catalog Policy:** All checkpoints added to `MODEL_SPECS` in `v0.3+` **must** carry an audited upstream **Apache-2.0** or **MIT** license. Non-commercial (`CC BY-NC`, `CC BY-NC-ND`, H2O Non-Commercial 27B/31B) and revenue-capped (`LFM-1.0`, Fastino Community) weights are **excluded** from new catalog defaults and used solely as external benchmark references. Existing legacy `LFM-1.0` aliases (`lfm25`, `lfm25_26b`) are deprecated and never selected by `auto` or `task=`.
3. **Offline & Safe-Loading Invariant:** Normal inference and server startup must never make outbound network calls, fetch remote `http(s)` image URLs, execute pickle files, or set `trust_remote_code=True`.
4. **Non-Goals for `v0.3.0`:**
   - Free-form conversational chat or multi-turn System-2 chain-of-thought text generation (OpenDecision remains a bounded decision & span-grounding runtime; `output_tokens == 0` for all `choice`, `score`, and `noul`/`boolean` calls).
   - Native raw audio/video waveform encoders (deferred beyond `v0.3.0` to keep base dependencies lean).
   - Application-level authorization or destructive-action sandboxing (OpenDecision produces calibrated judgments; caller code enforces permissions).

---

## 3. Post-Jev Competitive Gap Analysis (`v0.2.0` vs. Dec 2026 Frontier vs. `v0.3.0` Target)

| Dimension | OpenDecision `v0.2.0` (Oct 2026) | Best Post-Jev Competitors (Dec 2026) | OpenDecision `v0.3.0` Target Bar | Requirement IDs |
| --- | --- | --- | --- | --- |
| **16 GB Mac Default Model** | `H2O-Lightning-4B v1.1` MLX Q4 (`204/231` = `88.3%` JevBench pub; upstream `v1.1` Cap `75.0`, Comp `77.9` #24) | `H2O-Lightning-4B v2.0.6` (`Apache-2.0`, `207/231` = `89.6%` pub; Cap **`80.8`**, Comp **`81.8` #3 overall**) & `Torchcast 4B v1.3` (`Apache-2.0`, Comp `80.5` #5) | **`>= 206 / 231` (`>= 89.2%`)** on JevBench pub; `>= 0.945` test acc; `ECE <= 0.015`; `<= 4.5 GB` peak RAM | `MODEL-4` |
| **Low-Memory 2B Fallback** | Generic `Qwen3.5-2B` MLX Q4 (`139/231` = `60.2%` JevBench pub; `69.6%` opinion-flip; `20.2%` order-flip) | `T-Decision-1-2B` (`Apache-2.0`, Cap `68.5`, `15 ms`), `Saif-2B-r3` (`Apache-2.0`, Comp `71.9`), `Sage-Decision-1.5-2B` (`Apache-2.0`) | **`>= 175 / 231` (`>= 75.8%`)** JevBench pub; `>= 0.85` test acc; opinion-flip `<= 15%`; `<= 2.6 GB` RAM | `MODEL-5` |
| **Off-Mac (`Linux/Win/CPU/CUDA`) `auto`** | `ModernBERT-base-nli` 150M (unmeasured on JevBench; `0.675` test acc; **`78.4%` opinion-flip**; `0.421` rubric) | `Vela 3.1` (`150M`/`380M` `Apache-2.0`), `WaterSheep` (`150M` `Apache-2.0`), `Largha-150M`, `Saif-0.8B-r3`, CUDA `Lightning v2.0` | CPU `auto`: `p50 <= 35 ms`, `<= 1.5 GB` RSS, opinion-flip `<= 20%`, JevBench `>= 150/231`; CUDA `auto`: `>= 205/231` | `MODEL-6` |
| **24–32+ GB Pro Hardware Tier** | None (`lfm25_26b` uncompetitive `LFM-1.0`) | `Strands Decider v2 26B-A4B` (`Apache-2.0` Gemma-4 MoE, Cap **`81.8`**, Comp **`80.7` #4**), `Sage-1.5-9B`, `T-Decision-1-9B`, `Strands v2 12B` | Opt-in `Apache-2.0` `8B–12B` / `26B-A4B` tier (`>= 210/231` JevBench pub), blocked safely on 16 GB hosts | `MODEL-7` |
| **Attention & Prefill Scaling** | 1-way causal prefill only; no uncertainty re-read | **2-way bidirectional full-attention** (`H2O v2.0`, `Mammoth`, `Sieve`, `Piccolo`) + **conditional `<0.90` 2× prefill re-read** (`H2O v2.0`, `Cerno`, `JevPTS`) | Per-request `two-way` reading (`>= +3` JevBench items over 1-way) + conditional `<0.90` 2× prefill re-read (`0 ms` cost when confident) | `ARCH-1`, `ARCH-3` |
| **Single-Pass Option Capacity** | **26 options** (`A–Z`); `27..255` require multi-round tournament `choose_wide` (partial probabilities) | **255–256 options in 1 pass** (`H2O v2.0` extended single-token pool, `Nemotron 3.5`, `Kev` pointer head, `Clef-2` schema head) | **`2..255` options in 1 prefill pass** with full distribution; `choose_wide` scaled up to `2,048` options | `ARCH-2` |
| **Option-Order Invariance** | `lightning` `5.7%` flips (`0.6%` at `K=2`, but `p50` jumps `107 ms -> 267 ms` via full re-prefill) | `EfficientJev` ($O(\log K)$ layouts sharing state KV cache), `Rev` (DeltaNet state isolation), `LightDecision-1` (0% flips) | `<= 1.0%` flip rate on 352-case suite at **`<= 145 ms` warm `p50`** via shared-KV suffix layouts / conditional averaging | `ARCH-4` |
| **Calibration & Thresholds** | Static scalar `T` per `K` (`choice` only); breaks global `margin_threshold` across `K`; regressed `multilingual` ECE | **Residual-stream dynamic `T(x)` head (`Y_FR`)** (`H2O v2.0`) + **Conformal / Learn-Then-Test** (`arXiv 2610.36311`) across `choice`/`score`/`noul` | Dynamic residual calibrator + ECE-guarded per-type/per-`K` `T` + finite-sample `target_risk` conformal cutoffs across all primitives | `CAL-1`, `CAL-2`, `CAL-4` |
| **Insufficient-Evidence Abstention** | `lightning` abstains on only **`6.25%`** of ambiguous cases at default threshold | **Decision Sink** (`arXiv 2612.16699`, `39% -> 3%` confident errors) + **`"I don't know"` real-option renormalization** (`H2O v2.0`, `+29.9 pts`) | **`>= 75%` abstention / fallback rate** on ambiguous slice with `<= 1.5 pp` coverage loss on clean objective rows | `CAL-3` |
| **Wire Protocols & Primitives** | `/v1/systemone` + native API; `4` images @ `1 MP`; uncalibrated `box` list; no span extraction; no OpenTelemetry spans | `/v1/systemone` + **OpenAI `/v1/decisions`** + `/api/alpha/decisions`; `assets` + `8` images (`1.6–3.3 MP` re-read); calibrated `box` `{confidence, present, found}`; `locate` spans (`pplx-decider v1.3`, `Clairic`); `OpenInference decision.*` | Serve `/v1/decisions` & `/api/alpha/decisions`; `assets` + 8 images + adaptive re-read; calibrated `box` v2; `locate` verbatim spans; `decision.*` spans & `NoulXP` manifest | `API-6`, `VIS-3`, `VIS-4`, `EXT-1`, `OBS-1` |
| **Security & Long Context** | Unescaped ChatML special tokens in `decision_mlx.py`; `54.2%` prose-injection recall; blind prefix truncation (`0.25–0.50` tail accuracy at 16k–32k) | Tokenizer control-token escaping (`H2O v2.0`); **Provenance Gate** (`arXiv 2611.27016`); **Head+Tail & Query-Aware BM25** up to 128k (`H2O v2.0`) | `0` injectable control-token IDs; **`>= 90%` prose-injection recall** at `<= 2%` FPR; **`>= 0.80` tail accuracy at 32k–64k** within `<= 4.5 GB` RAM | `SEC-1`, `SEC-2`, `CTX-2` |
| **External Leaderboards** | `JevBench` 231 public items only (`lightning` v1.1 `204/231`); unlisted on JevBench, Decision Index & `awesome-system-one` | Ranked on **JevBench `v1.8` (1,500 items)**, **Jev Decision Index `0.4.1` (Text & Vision)**, `LocalLLaMA/typed-decisions`, metamorphic coherence | Committed runs across all 3 public suites + metamorphic/clone coherence + reproducible JevBench & ecosystem submission bundle | `EVAL-4` |

---

## 4. Target `v0.3.0` System Architecture & Hardware Tiers

```mermaid
flowchart TD
    Req["Incoming Request\nNative SDK | POST /v1/systemone | POST /v1/decisions | POST /api/alpha/decisions"] --> Esc["1. Validation, Image Asset Lifting & Control-Token Escaping (SEC-1, VIS-3)"]
    Esc --> Ctx["2. Context Budgeter (CTX-2)\n<= max_length: verbatim | > max_length: Head+Tail or Query-BM25 | 'error' strict refusal"]
    Ctx --> Guard["3. Optional Provenance & Injection Screen (SEC-2)\nFast NLI screen or shared-KV Provenance Gate side-question"]
    Guard --> Router["4. Hardware-Guarded & Task-Aware Backend Router (MODEL-3..7)\nTier 0 CPU/ONNX (<=1.5GB) | Tier 1 16GB Mac/GPU (<=4.5GB) | Tier 2 24-32GB Pro Opt-In"]
    Router --> Prefill["5. Single-Pass Prefill Engine (ARCH-1, ARCH-2)\nTwo-Way Bidirectional Full-Attention | 255-Token Label Pool | Shared-KV Prefix"]
    Prefill --> Scale["6. Conditional Prefill Scaling (ARCH-3, ARCH-4, VIS-3)\np < 0.90: 2x Text Re-Read | p < 0.80: 2x Pixel Image Re-Read | EfficientJev Shared-KV Layouts"]
    Scale --> Cal["7. Dynamic Calibration & Uncertainty Layer (CAL-1..4)\nResidual-Stream T(x) Head or ECE-Guarded Per-Type/K T | Decision Sink & IDK Renorm | Conformal Risk Cutoffs"]
    Cal --> Out["8. Typed Output + OpenInference decision.* Span (OBS-1, VIS-4, EXT-1)\nChoice | Score | Noul/Boolean | Ranking | Calibrated Box | Verbatim Locate Span"]
```

### Hardware & Licensing Tier Matrix

| Tier | Selection Mode | Target Hardware | Peak Memory Cap | Candidate `Apache-2.0` Backends | Warm `p50` Bar |
| --- | --- | --- | ---: | --- | ---: |
| **Tier 0 — Portable Edge / CPU** | `auto` on CPU-only hosts, or explicit alias | Laptop/container CPU, 4–8 GB RAM, PyTorch or ONNX INT8/FP32 | `<= 1.5 GB` | `Vela 3.1` (`150M` / `380M`), `WaterSheep` (`150M`), `Largha-150M`, `Saif-0.8B-r3` | `<= 35 ms` |
| **Tier 1 — Default Local Accelerator** | `auto` on 16 GB Apple Silicon (MLX) or `>= 10 GB` CUDA GPU (`>= 5 GB` -> 2B fallback) | **16 GB Apple Silicon Mac** (reference machine) or 12–16 GB GPU | **`<= 4.5 GB`** *(2B fallback: `<= 2.6 GB`)* | **`H2O-Lightning-4B v2.0.6`** (default + vision), `Torchcast-4B v1.3`, **`T-Decision-1-2B` / `Saif-2B-r3`** (fallback), `pplx-decider-flash-v1.3` (`locate`) | `<= 200 ms` *(2B: `<= 90 ms`)* |
| **Tier 2 — Pro Workstation / Server** | Explicit opt-in alias only (refused on 16 GB hosts by `MODEL-3`) | 24–64 GB Apple Silicon or 24–80 GB CUDA GPU | `<= 16.0 GB` (measured & enforced) | `H2O-Lightning-4B v2.0` Q8, `Strands Decider v2 26B-A4B` (4B active MoE) / `E4B` / `12B`, `Sage-Decision-1.5-9B`, `T-Decision-1-9B` | `<= 300 ms` |

---

## 5. Completed Foundation (`M1`–`M5`, Shipped in `v0.2.0`)

> [!NOTE]
> Milestones `M1` through `M5` (GitHub Epics `#35`–`#39`, Issues `#19`–`#34`) were completed and verified in release **`0.2.0` (24 October 2026)**. They remain recorded here as regression invariants that every `v0.3.0` change must continue to pass.

- **M1 — Standard decision API (`#35`, Shipped in `0.2.0`):**
  - **API-1 (`#19`)** `POST /v1/systemone` endpoint (`choice`, `score`, `noul`). Verified in [systemone.md](systemone.md).
  - **API-2 (`#20`)** Arbitrary JSON object/array instructions and criteria rendered deterministically.
  - **API-3 (`#21`)** 255 choice options, 2–10 score levels, 64 nesting levels, finite numbers, 32 MiB body cap, `gzip`/`zstd`, HTTP `400`/`413`/`415`/`422`/`429`.
  - **API-4 (`#22`)** `usage.input_tokens` and `usage.output_tokens` (`0` for non-generative decisions).
  - **API-5 (`#23`)** In-process Python (`DecisionModel.systemone`) and HTTP Python/TypeScript clients.
- **M2 — Comparable evaluation (`#36`, Shipped in `0.2.0`):**
  - **EVAL-1 (`#24`)** 231 public JevBench items evaluated unmodified (`qwen35`: `139/231`, `lightning` v1.1: `204/231`). Verified in [public-benchmark.md](public-benchmark.md).
  - **EVAL-2 (`#25`)** Paired negation consistency `|p(X) + p(not X) - 1|` (`lightning`: `0.007`, `base`: `0.104`, `qwen35`: `0.361`). Verified in [consistency.md](consistency.md).
  - **EVAL-3 (`#26`)** Option-order invariance probe & CI regression thresholds (`base`: `0%`, `lightning`: `5.7%`, `qwen35`: `20.2%`).
- **M3 — Decision-trained local default (`#37`, Shipped in `0.2.0`):**
  - **MODEL-1 (`#27`)** Added `lightning` (`netprojects/h2o-lightning-4b-mlx-q4`, `v1.1`, `Apache-2.0`).
  - **MODEL-2 (`#28`)** Promoted `lightning` to Apple-silicon `auto` based on committed evidence (`0.940` test accuracy, `0.008` calibrated ECE).
  - **MODEL-3 (`#29`)** Measured free-memory guard refusing unsafe loads and falling back from `lightning` to `qwen35`.
- **M4 — Long context and robustness (`#38`, Shipped in `0.2.0`):**
  - **CTX-1 (`#30`)** Chunked MLX prefill up to `16k` (`lightning`) / `32k` (`qwen35`) and `scripts/long_context_curve.py`. Verified in [long-context.md](long-context.md).
  - **ROB-1 (`#31`)** Appended unsupported-opinion flip probe (`lightning`: `2.6%`, `qwen35`: `69.6%`, `base`: `78.4%`).
  - **ROB-2 (`#32`)** `--order-averaging K` (`K=2` reduced `lightning` flips from `5.7%` to `0.6%`).
- **M5 — Images, experimental (`#39`, Shipped in `0.2.0`):**
  - **VIS-1 (`#33`)** `lightning_vision` accepting up to 4 offline images (`<= 1 MP`) in `state` or `images`. Verified in [images.md](images.md).
  - **VIS-2 (`#34`)** Experimental `box` question locating targets on synthetic scenes (`mean IoU 0.89`).

---

## 6. `v0.3.0` Product Requirements (`M6`–`M10`)

All performance bars below refer to the **16 GB Apple Silicon reference machine** unless a requirement explicitly specifies portable CPU, CUDA GPU, or `Tier 2` (24–32+ GB) hardware.

---

### M6 — Next-Generation `Apache-2.0` Model Catalog & Cross-Platform Defaults

*Goal: Upgrade every hardware tier (`Tier 0` CPU/ONNX, `Tier 1` 16 GB Mac/GPU default + 2B fallback, and `Tier 2` 24–32 GB opt-in) to late-2026 `Apache-2.0` decision-trained checkpoints, closing the `v1.1 -> v2.0` gap on Apple Silicon and eliminating the `78.4%` opinion-flip `ModernBERT-base-nli` fallback off Apple Silicon.*

#### `MODEL-4` — Upgrade `lightning` to `H2O-Lightning-4B v2.0.6` (`Apache-2.0`) across MLX & PyTorch
- **Context & Gap:** OpenDecision `v0.2.0` pins an October MLX conversion of `H2O-Lightning-4B v1.1` (`75.0` JevBench Capability, #24 Composite). Upstream `h2oai/h2o-lightning-4b` `v2.0.6` (commit `16910602afef`, `Apache-2.0`, 17 Dec 2026) switched to the trimmed Cygnet prompt contract (`<label>. <criterion>` + `Answer with exactly one letter:`, no `Answer:` prefill) and rose to **`80.8` Capability / `81.8` Composite (#3 overall on JevBench `v1.8.174`, #1 `Apache-2.0` <=8B model)** and **`207/231`** on JevBench public items.
- **Specification:**
  1. Produce/pin an audited 4-bit MLX snapshot of `h2oai/h2o-lightning-4b` `v2.0.6` (safetensors + base Qwen3.5 tokenizer verified against H2O's 24-probe tokenizer contract) for Apple Silicon, and support loading the upstream `bf16` checkpoint directly through PyTorch/CUDA so `lightning` is no longer Mac-only.
  2. Update `DecisionPrompt` (`src/opendecision/backends/decision_mlx.py` and shared PyTorch decoder path) to support `prompt_format="cygnet-trimmed-v2"` alongside legacy `"record-question-options-v1"` so older pinned snapshots remain reproducible.
  3. Update `docs/model-licenses.md` with immutable SHA revisions, parameter counts, exact byte sizes, and license notices.
- **Performance Bar:** `>= 206 / 231` (`>= 89.2%`) on JevBench public items, `>= 0.945` pooled objective accuracy and `ECE <= 0.015` (calibrated) on the 1,726-row project test split, warm `p50 <= 200 ms`, and measured peak memory **`<= 4.50 GB`** on 16 GB Apple Silicon.
- **Accept:** `opendecision pull lightning` verifies SHA and tokenizer probes; committed reports in `benchmarks/reports/` and `benchmarks/reports/public/` beat `v0.2.0` `lightning` on both suites; `auto` switches only after `MODEL-2` evidence check passes.

#### `MODEL-5` — Upgrade low-memory 2B fallback from generic `qwen35` to an `Apache-2.0` decision-trained 2B model
- **Context & Gap:** When free RAM on Apple Silicon cannot hold `lightning`'s `4.5 GB` peak, `auto` falls back to generic `Qwen3.5-2B` (`qwen35`), which scores only `139/231 (60.2%)` on JevBench (`5.0%` chance-corrected on the hard tier), flips `69.6%` of answers on an appended opinion, and has a `0.361` negation consistency gap. Purpose-trained `Apache-2.0` 2B models (`t-tech/T-Decision-1-2B`, `GyrTech/saif-2b-r3`, `internlm/Sage-Decision-1.5-2B`) now reach `67.4–68.5` JevBench Capability at `15–20 ms`.
- **Specification:**
  1. Benchmark `T-Decision-1-2B`, `Saif-2B-r3`, and `Sage-Decision-1.5-2B` (4-bit MLX on Apple Silicon + `bf16`/`f32` PyTorch for 6–8 GB CUDA GPUs) under identical splits.
  2. Register the winning `Apache-2.0` 2B checkpoint in `MODEL_SPECS` (retaining `qwen35` as an explicit alias for historical comparison) and promote it to the low-memory `auto` fallback once verified.
- **Performance Bar:** `>= 175 / 231` (`>= 75.8%`, `>= +15 pp` over `qwen35`) on JevBench public items, `>= 0.850` objective accuracy on the project test split, negation consistency gap `<= 0.08` (down from `0.361`), appended-opinion flip rate `<= 15%` (down from `69.6%`), warm `p50 <= 90 ms`, peak memory `<= 2.60 GB`.
- **Accept:** Committed public, test-split, and consistency reports demonstrating every bar above; `MODEL-3` fallback unit test updated and passing.

#### `MODEL-6` — Portable `Apache-2.0` decision-trained defaults for CPU, Linux/Windows & CUDA (`Tier 0` & `Tier 1` off-Mac)
- **Context & Gap:** Off Apple Silicon, `DecisionModel("auto")` currently resolves to `base` (`tasksource/ModernBERT-base-nli`), which was never trained for `choice`/`score`/`noul`, scores `0.675` on the test split (`0.421` rubric exact, `0.436` 12-way routing), has no JevBench measurement, and follows an unsupported appended opinion **`78.4%`** of the time.
- **Specification:**
  1. Evaluate and pin an `Apache-2.0` decision-trained sub-1B portable tier (`vllm-sr/vela3.1-fast` 380M, `vllm-sr/vela3.1-pico-150m` 150M, `SamratDuttaOfficial/WaterSheep` 150M ModernBERT, `Phocinae/Phocinae-Largha-150M-v1` 144M, and `GyrTech/saif-0.8b-r3` 0.8B) supporting both PyTorch (`cpu`/`cuda`/`mps`) and manifest-verified ONNX Runtime (`CPUExecutionProvider` FP32 & INT8 via `scripts/export_onnx.py`).
  2. Update `auto` device/model resolution off Apple Silicon:
     - **CUDA GPU (`>= 10 GB` free VRAM):** PyTorch `lightning` (`4B bf16`);
     - **CUDA GPU (`5–10 GB` free VRAM):** PyTorch 2B decision-trained fallback (`MODEL-5`);
     - **CPU / `< 5 GB` VRAM:** Winning portable `Apache-2.0` decision-trained sub-1B backend.
- **Performance Bar:** Portable CPU default achieves warm `p50 <= 35 ms` (4 choices, 128-token state on CPU), process RSS `<= 1.50 GB`, `0%` option-order flip rate (for independent/encoder scoring), appended-opinion flip rate `<= 20%` (down from `78.4%`), test-split objective accuracy `>= 0.750` (up from `0.675`), and committed JevBench 231 baseline (`>= 150 / 231` on CPU tier; `>= 205 / 231` on CUDA `auto`).
- **Accept:** Cross-platform `auto` resolution matrix unit-tested across mocked CUDA/MPS/CPU memory profiles; committed benchmark + consistency reports for the new portable default and its ONNX export.

#### `MODEL-7` — Opt-in 24–32+ GB Pro-tier `Apache-2.0` catalog, task-routing refresh & CI license gate
- **Context & Gap:** Users on 24–64 GB Macs or 24+ GB GPUs currently have no competitive pro-tier model (`lfm25_26b` is 2.6B `LFM-1.0`), while `Strands Decider v2 26B-A4B` (`Apache-2.0` Gemma-4 MoE, 4B active, `#4` overall JevBench Composite `80.7`), `Torchcast Decision 4B v1.3` (`Apache-2.0`, `#5` JevBench Composite), `Sage-Decision-1.5-9B` (`Apache-2.0`), and `T-Decision-1-9B` (`Apache-2.0`) offer near-31B intelligence at local speeds.
- **Specification:**
  1. Register audited `Apache-2.0` `Tier 2` opt-in aliases (e.g., `lightning_q8`, `torchcast_4b`, and the top-measuring `8B–12B` / `26B-A4B` MoE candidate from `Strands Decider v2` / `Sage-Decision-1.5-9B` / `T-Decision-1-9B`), each with measured `memory_bytes` so `MODEL-3` refuses loading them on 16 GB machines with an actionable suggestion naming `lightning`.
  2. Deprecate legacy `LFM-1.0` entries (`lfm25`, `lfm25_26b`) with a `DeprecationWarning` and add `tests/test_catalog_licenses.py` enforcing that every non-deprecated `MODEL_SPECS` entry carries an OSI-approved license (`Apache-2.0` or `MIT`), a 40-hex commit `revision`, `weights_bytes`, and `memory_bytes`.
  3. Re-measure and update `src/opendecision/routing.py` (`opendecision tasks`) so every `task=` recommendation reflects verified `v0.3` numbers across both Apple Silicon and portable non-Mac runtimes.
- **Accept:** `pytest tests/test_catalog_licenses.py` passes in CI; `MODEL-3` refuses `Tier 2` aliases when simulated free memory is `< memory_bytes`; `opendecision tasks` outputs updated `v0.3` evidence and portable alternatives for all 9 task shapes.

---

### M7 — Bidirectional Readout, 255-Option Single Pass & Prefill-Time Scaling

*Goal: Upgrade OpenDecision's inference engine from causal 26-letter next-token scoring to the full `v2` System One readout stack: per-request two-way full-attention, 255-option single-pass label pools, conditional `<0.90` prefill re-reads, and shared-KV sub-linear option-order invariance.*

#### `ARCH-1` — Per-request Two-Way (bidirectional) full-attention reading for hybrid decoders
- **Context & Gap:** `Qwen3.5`-based decision models (`H2O-Lightning v1.3–v2.0`, `Mammoth-1`, `Piccolo`) are trained with **bidirectional (unmasked) attention on their full-attention layers** so the state and options contextualize each other during prefill (`202/231` causal -> `206–207/231` two-way on `H2O-Lightning-4B v2.0`). OpenDecision's `MLXDecoderBackend` and `DecoderBackend` currently run strictly causal (`one-way`) attention.
- **Specification:**
  1. Implement per-request `reading: Literal["two-way", "one-way", "auto"] = "auto"` in `DecisionModel` and decoder backends (`mlx_decoder.py`, `decision_mlx.py`, `decoder.py`), passing an all-ones / bidirectional mask to full-attention layers during prefill when `two-way` is active while keeping linear-attention (`Gated DeltaNet`) layers on their native recurrent path.
  2. Support `"attention_mode": "bidirectional" | "causal"` on `/v1/systemone` requests and report the executed `"attention_mode"` on responses and `/health`.
  3. Add a fast startup/load self-check probe verifying that `two-way` logits move relative to `one-way` causal logits (preventing silent fallback to causal masking).
  4. In `"auto"` mode, use `"two-way"` for models trained with bidirectional reading (e.g., `lightning` v2.0) and allow automatic or explicit `"one-way"` prefix-cache reuse when answering large multi-question batches (`many_questions`) over long states.
- **Performance Bar:** `>= +3` correct items on JevBench 231 in `two-way` vs `one-way` mode on `lightning` v2.0; peak memory `<= 4.50 GB` at `8,192` tokens; two-way startup verification probe completes in `<= 150 ms` during model warmup.
- **Accept:** Unit test verifying bidirectional vs causal attention mask difference and `/v1/systemone` `attention_mode` round-trip; committed `one-way` vs `two-way` ablation in `docs/public-benchmark.md`.

#### `ARCH-2` — Single-pass 255-option readout via extended single-token label pool
- **Context & Gap:** `decoder.py` and `decision_mlx.py` currently cap single-pass choices at `26` (`A..Z`), forcing multi-round `choose_wide` tournament elimination for `27..255` options—losing non-finalist probabilities and multiplying latency—even though `/v1/systemone` specifies up to `255` options in a single question.
- **Specification:**
  1. Implement an audited **255-symbol single-token label table** (`A–Z`, `a–z`, Greek letters, and single-token symbols matching `H2O-Lightning v2.0`'s wide label pool) in `decoder.py` / `decision_mlx.py`.
  2. Validate at backend load time that every symbol in the 255-label pool (with its configured `label_prefix`) encodes to **exactly 1 token ID** under the checkpoint's tokenizer, failing loudly if any tokenizer revision splits a label.
  3. Raise `DecisionModel.max_choices` for `v2` decoder backends from `26` to `255` so all `2..255` option calls run in **1 prefill pass** with normalized/calibrated probabilities over all `K` choices.
  4. Extend `choose_wide` (`AdaMenu`-style tournament/retrieval batching) above `255` up to `2,048` options (`arXiv 2611.19005`).
- **Performance Bar:** `100%` of `2..255` option `choice` requests execute in a single forward pass (`elimination_rounds == 1`); warm latency for `K=128` short options over a `256`-token state is `<= 2.0x` of `K=4` (compared to `32x` for cross-encoders); `choose_wide` handles up to `2,048` options cleanly.
- **Accept:** Tokenizer single-token invariant test across all pinned decoder checkpoints; end-to-end `/v1/systemone` test with `255` options returning `255` finite probabilities summing to `1.0` in one pass.

#### `ARCH-3` — Conditional prefill re-read ("Prefill-Time Scaling") on uncertain decisions
- **Context & Gap:** `H2O-Lightning v2.0`, `Cerno`, and `JevPTS` (`arXiv 2612.15110`) boost accuracy and calibration on hard items without generating tokens by **repeating the input inside a single prefill** (`"Read the same input again before answering:"` between copies), gated so only uncertain first-pass calls (`top_probability < 0.90`, `prompt_tokens <= 2000`) pay the second pass.
- **Specification:**
  1. Add `reread_below: float | None` (default `0.90` on `lightning` v2.0, `None`/off when `0`) and `reread_max_tokens: int = 2000` to decoder backends, CLI (`--reread-below`), and `/v1/systemone` request/mode options.
  2. When triggered on `choice` or `boolean`/`noul` requests within the token cap, run one second prefill with the doubled prompt, combine distributions by arithmetic mean (before any post-calibrator floor), and report `metadata["passes_per_decision"] = 2` plus `usage.processed_input_tokens` alongside `usage.input_tokens` (`output_tokens` remains `0`).
- **Performance Bar:** `0.0 ms` added latency when `top_probability >= 0.90`; overall test-split warm `p50` increases by `<= 15%`; measurable accuracy and Brier/NLL improvement on the JevBench `hard` tier and project `robustness`/`policy` slices.
- **Accept:** Unit tests verifying gating (`p >= 0.90` -> 1 pass; `p < 0.90` & `<= 2000` tok -> 2 passes; `> 2000` tok -> 1 pass), `processed_input_tokens` accounting, and committed ablation metrics.

#### `ARCH-4` — Sub-linear option-order invariance via shared-KV balanced layouts (`EfficientJev`)
- **Context & Gap:** In `v0.2.0`, reducing `lightning`'s option-order flip rate from `5.7%` to `0.6%` required `--order-averaging 2`, which re-prefilled the entire prompt from scratch and raised warm `p50` from `107 ms` to **`267 ms` (+150% latency)**. Research in Dec 2026 (`EfficientJev` `arXiv 2612.17597` and `Rev` `arXiv 2612.17970`) showed option bias stems from positional priors and Gated DeltaNet recurrent leakage across sequential options, and can be cancelled by reusing the encoded state KV prefix across balanced reversed/Latin-square option suffixes or gating the second order on margin uncertainty.
- **Specification:**
  1. Refactor `permutations=K` in `one-way` / state-prefixed decoder execution to **encode the state prefix once into KV/recurrent cache** and evaluate only the short reordered `question + options` suffixes (`O(log K)` balanced layouts from `EfficientJev` for wide `K`, exact reversal for `K=2`).
  2. Add `order_averaging="auto"` (running the reversed-order second read only when first-pass `confidence < order_cutoff`, default `0.35`), keeping confident decisions at 1-pass speed while stabilizing borderline decisions even in `two-way` mode.
- **Performance Bar:** On the 352-case `opendecision consistency` option-order suite, `lightning` flip rate drops from `5.7%` to **`<= 1.0%`** while test-split warm `p50` stays **`<= 145 ms`** (vs `267 ms` in `v0.2.0`).
- **Accept:** `opendecision consistency` report committed for `order_averaging=2` (shared-KV) and `order_averaging="auto"`, meeting both the `<= 1.0%` flip bar and `<= 145 ms` latency bar.

---

### M8 — Dynamic Calibration, Conformal Risk Guarantees & Decision Sinks

*Goal: Fix the cross-`K` margin-incomparability and NLL-vs-ECE regression issues documented in `PROGRESS.md`, add distribution-free finite-sample selective-risk guarantees, and eliminate confident wrong answers under insufficient evidence.*

#### `CAL-1` — Residual-stream dynamic per-question temperature head (`Y_FR`) & ECE-guarded fitting
- **Context & Gap:** `PROGRESS.md` identified two fundamental limits of static per-`K` NLL temperature scaling: (a) a single scalar `T_K` per option count cannot separate easy from out-of-distribution inputs of the same width `K`, and (b) pure NLL minimization degraded `multilingual` validation ECE (`0.165 -> 0.211`). `H2O-Lightning v2.0` (`Y_FR`) predicts a **per-question temperature `T(x)`** from 4 tapped residual-stream layers (`10, 16, 21, 26`) at the final prompt token plus output logit statistics in the same forward pass.
- **Specification:**
  1. Upgrade `fit_temperature` (`src/opendecision/calibration.py`) to fit **per-question-type (`choice`, `score`, `boolean`, `image`) × option-count bucket (`K=2`, `3..5`, `6+`)** temperatures under an **ECE-guarded proper scoring objective** (automatically rejecting any bucket split or pooled fit that worsens held-out validation ECE beyond a paired bootstrap CI).
  2. Implement `ResidualCalibrator` (`calibration.py` + hidden-state capture hook in `mlx_decoder.py` / `transformers.py`): a compact dependency-free ridge/MLP head (`<= 250 KB` weights stored in safetensors/JSON alongside profile identity hashes) mapping normalized last-token residual features + raw logit entropy/margin to `T(x) in [0.05, 20.0]`.
  3. Ship a fitted `v0.3` default calibration profile for `lightning` v2.0 (and upgraded portable defaults).
- **Performance Bar:** Held-out test-split `ECE <= 0.015` pooled and `<= 0.030` within every `K in {2, 4, 12}` slice for `lightning` v2.0; `0` profiles shipped or accepted by `opendecision calibrate --strict` that regress validation ECE; `< 1.0 ms` added CPU/GPU overhead for `ResidualCalibrator`.
- **Accept:** Unit tests for `ResidualCalibrator` serialization, checkpoint-SHA binding, and ECE-regression rejection; committed held-out validation & test calibration reports.

#### `CAL-2` — Conformal Risk Control & Learn-Then-Test (`LTT`) selective threshold guarantees
- **Context & Gap:** `docs/calibration.md` proved that once per-count temperatures are applied, a single raw `margin_threshold=0.5` is incomparable across `K=2, 4, 12` (dropping `base` pooled selective accuracy from `0.830` to `0.586`). Meanwhile, `Confidence Is Not a Promise` (`arXiv 2610.36311`) showed point-estimate cutoffs violated target accuracy in `147 / 190` evaluations, whereas **Learn-Then-Test (LTT) / Conformal Risk Control** held in `190 / 190`.
- **Specification:**
  1. Extend `opendecision calibrate` to precompute **LTT / Conformal Risk Control lookup tables** per `(question_type, choice_count_bucket)` for standard target error bounds $\alpha \in \{0.01, 0.02, 0.05, 0.10, 0.15, 0.20\}$ at family-wise confidence $1 - \delta = 0.95$ using finite-sample binomial/Hoeffding-Bentkus p-values (pure Python math, no SciPy dependency).
  2. Add `target_risk: float | None = None` and `conformal_set: bool = False` to `choose`, `boolean`, `score`, and `ask`:
     - `target_risk=0.05` automatically applies the calibrated count-specific threshold guaranteeing $\mathbb{P}(\text{error} \mid \text{answered}) \le 0.05$ on exchangeable distributions (abstaining when no finite threshold certifies $\alpha$).
     - `conformal_set=True` populates `metadata["prediction_set"]` with the minimal set of candidate labels covering the truth at $1 - \alpha$ marginal coverage.
- **Performance Bar:** On the held-out test split across `K=2, 4, 12` mixed batches, `target_risk=0.05` achieves empirical selective error `<= 0.05` (within finite-sample binomial confidence bounds) on every supported backend without cross-`K` composition collapse.
- **Accept:** Statistical verification test on synthetic + held-out test splits covering `K=2, 4, 12`; CLI and Python API docs updated in `docs/calibration.md`.

#### `CAL-3` — Decision Sink & `"I don't know"` real-option renormalization under insufficient evidence
- **Context & Gap:** Because softmax sums to `1.0` even when `state` contains zero relevant evidence, `lightning` v1.1 abstained on only **`6.25%`** of ambiguous benchmark cases (`benchmarks/reports/lightning-mps-test-calibrated.md`). Both `Under Insufficient Evidence, Decision Models Become Confidently Wrong, and a Decision Sink Fixes It` (`arXiv 2612.16699`) and `H2O-Lightning v2.0`'s `"I don't know"` renormalization rule solve this without model retraining.
- **Specification:**
  1. **Explicit Fallback / `"I don't know"` Renormalization:** Support `ChoiceOption(..., is_fallback=True)` plus opt-in automatic recognition of canonical fallback labels (`"I don't know"`, `"none of these"`, `"cannot be determined"`, `"insufficient information"` when `idk_cutoff: float | None` is enabled, e.g. `0.80`). Renormalize probabilities over the non-fallback real options; if `max(p_real) < idk_cutoff`, select the fallback option (or abstain when requested) and report `metadata["idk"] = {"cutoff": ..., "top_real_probability": ..., "triggered": True}`.
  2. **Virtual Decision Sink (`decision_sink: bool = False`):** Inject a calibrated evidence-independent sink candidate during single-pass scoring to absorb unsupported mass, strip the virtual label from the caller's choice set (or expose `metadata["sink_probability"]`), and abstain whenever `sink_probability` exceeds the calibrated sink threshold.
- **Performance Bar:** On the 96-case `ambiguity` benchmark slice, `lightning` abstention / fallback identification rises from **`6.25%` to `>= 75.0%`**, while clean objective-slice coverage drops by **`<= 1.5 percentage points`**.
- **Accept:** Unit tests for explicit `is_fallback=True`, canonical IDK renormalization, and virtual `decision_sink=True`; committed benchmark comparison on `ambiguity` + `objective` slices.

#### `CAL-4` — Calibration & uncertainty parity for `boolean`/`noul` statements and ordinal `score` rubrics
- **Context & Gap:** `opendecision calibrate` currently fits only `choice` rows, leaving `boolean` statement scoring and `score` ordinal rubrics uncalibrated (`PROGRESS.md` Remaining Work).
- **Specification:**
  1. Extend `opendecision calibrate` and `CalibrationProfile` to fit dedicated temperature / Platt parameters for `boolean` (`statement` and `binary_choice` paths) and `score` (minimizing held-out Brier/NLL + reporting expected-level MAE and within-1-level accuracy).
  2. Keep native `boolean` / `/v1/systemone` `noul` probabilities unfloored by default (preserving honest continuous `[0, 1]` probabilities), while offering an explicit opt-in `noul_floor: float | None = None` server/profile flag for strict JevBench/AA benchmark-mode parity (`0.801`).
- **Performance Bar:** Non-increasing held-out Brier score and ECE across both `verification` (`boolean`) and `ordinal` (`score`) validation/test splits; `0` silent distortion of `noul` probabilities unless `noul_floor` is explicitly set.
- **Accept:** `opendecision calibrate` fits and reports `choice`, `boolean`, and `score` held-out metrics in one profile JSON; full test coverage in `tests/test_calibration.py`.

---

### M9 — Multi-Protocol APIs, Calibrated Vision `v2` & Verbatim Span Extraction

*Goal: Make OpenDecision a universal drop-in local server for every major decision SDK (TypeSafe `/v1/systemone`, OpenAI `/v1/decisions`, OpenRouter `/api/alpha/decisions`), upgrade multimodal vision and `box` grounding from experimental to calibrated `v2`, add hallucination-free `locate` span extraction, and emit OpenInference `decision.*` observability spans.*

#### `API-6` — Serve OpenAI `POST /v1/decisions` & OpenRouter `POST /api/alpha/decisions` wire formats
- **Context & Gap:** Alongside `/v1/systemone`, OpenAI's Decisions API (`POST /v1/decisions`: `model`, `input`, `questions` array of `predicate`, `choice`, `score`) and OpenRouter's `POST /api/alpha/decisions` alias have wide adoption across Python, TypeScript, Go, Java (`Spring AI DecisionModel`), R (`decisions`), and `LiteLLM`.
- **Specification:**
  1. Add `POST /v1/decisions` (OpenAI request/response schema, translating `predicate -> BooleanQuestion`, `choice -> ChoiceQuestion`, `score -> ScoreQuestion` into one shared-state `DecisionModel.ask()` call, returning `model`, `answers`, and `usage` with `output_tokens: 0`) and `POST /api/alpha/decisions` (alias to `/v1/systemone`) in `src/opendecision/server/app.py`.
  2. Enforce identical security & resource bounds (`32 MiB` cap, `gzip`/`zstd` single-layer decompression, nesting depth `64`, finite numbers, concurrency `429` gate).
  3. Add `.decisions()` methods to `DecisionModel`, `opendecision.client.Client` (Python), and `@opendecision/client` (TypeScript).
- **Accept:** Requests copied verbatim from OpenAI Decisions API and OpenRouter Decisions documentation succeed unmodified; full status-code (`400`, `413`, `415`, `422`, `429`) and TypeScript contract test coverage.

#### `VIS-3` — Image `assets` reference map, 8-image budget & `<0.80` adaptive high-res re-read
- **Context & Gap:** `v0.2.0` `lightning_vision` accepts at most `4` inline images downscaled to `1.0 MP`, with no named asset deduplication and no high-resolution fallback for dense receipts/screenshots. `H2O-Lightning v2.0` and `Decision Index Vision` standardize on `1.64 MP` (`1,638,400` px) base budget, up to `8` images, `"assets"` reference maps, and a `<0.80` conditional `3.28 MP` re-read, while new 4B VLMs (`SingVL S1 4B v2`, `Sage-Decision-1.5-4B`) lead the `<= 9B` vision leaderboard.
- **Specification:**
  1. Accept top-level `"assets"` maps (`{"IMG_1": {"type": "image", "format": "png"|"jpg"|"webp"|"gif", "data_base64": "..."}}`) in `/v1/systemone`, deduplicating repeated references and validating that every declared asset is valid image bytes (continuing to refuse outbound `http(s)` URL fetching by default).
  2. Raise the default per-request image cap from `4` to `8` (`1.64 MP` base downscale) and add conditional **adaptive image re-read** (`image_reread_below=0.80` at `3.28 MP` when free memory passes `MODEL-3` check, averaging both distributions and recording `image_reread: 2`).
  3. Benchmark `H2O-Lightning-4B v2.0` vision tower (and evaluate `Apache-2.0` `Sage-Decision-1.5-4B` / `Valen-Decision-1.5-4B` MLX feasibility) on document/screenshot + `Decision Index Vision` public items.
- **Performance Bar:** Peak memory `<= 4.50 GB` on 16 GB Apple Silicon across 8-image requests and `3.28 MP` re-reads; `0` outbound network fetches; measurable accuracy gain on small-font receipt/UI text probes with adaptive re-read enabled.
- **Accept:** Schema, deduplication, and `400`/`422` validation tests for `assets` and 8-image limits; committed vision benchmark report.

#### `VIS-4` — Calibrated `box` v2 contract (`{left, top, right, bottom}`, `confidence`, `present`, `found`)
- **Context & Gap:** In `v0.2.0` (`systemone.py`), `BoxAnswer` returns `box: list[float] | None` without `confidence`, `present`, or `found`, incompatible with TypeSafe Jev `1.14+` / `1.16` and `ImageJevBench Box` clients (`box: {"left", "top", "right", "bottom"}` + calibrated `confidence`, `present`, `found`).
- **Specification:**
  1. Update `/v1/systemone` `BoxAnswer` (and `DecisionModel.locate`) to return:
     - `box`: `{"left": float, "top": float, "right": float, "bottom": float}` in `[0.0, 1.0]` top-left relative coordinates (keeping `pixels` available on Python `LocateResult` and optional metadata),
     - `present`: 1-pass `noul` probability `[0, 1]` that the target is visible in the image,
     - `found`: `bool` (`False` when the target is absent or coordinates fail validation, returning `confidence: 0.0`),
     - `confidence`: 2-parameter calibrated probability $\text{sigmoid}(a \cdot \text{logit}(p_{\text{gen}}) + b)$ fitted on held-out referring-expression data estimating $\mathbb{P}(\text{IoU} \ge 0.5)$.
  2. Constrain box coordinate decoding to compact JSON/token format without free whitespace to cut generation latency.
- **Performance Bar:** `mean IoU >= 0.85` on synthetic probe + held-out real/document referring-expression evaluation (`Acc@0.5 >= 80%`), `confidence` ECE `<= 0.06` against $\text{IoU} \ge 0.5$, absent-target false-positive `found` rate `<= 10%`, and warm single-box latency `<= 1.0 s` on 16 GB Apple Silicon.
- **Accept:** Updated Python & TypeScript contract tests for `BoxAnswer`; committed `benchmarks/reports/vision/` report including absent-target (`found=False`) cases and calibrated `confidence` ECE.

#### `EXT-1` — Verbatim span extraction primitive (`locate` / `span` question type) with offsets & `p_null`
- **Context & Gap:** Competitors like `Perplexity Decider v1.3` (`locate`), `Cloudflare Clairic`, `Vela 3.1`, and `LingDT-Decision-Extract-4B` pair `choice`/`score`/`noul` with **non-hallucinating typed span extraction** returning exact character offsets and a calibrated null probability `p_null`.
- **Specification:**
  1. Add a `span` (aliased as `locate` in `/v1/systemone` compatibility mode) question type to `DecisionModel.ask()`, `DecisionModel.extract_span()`, `/v1/ask`, `/v1/systemone`, and the TypeScript client.
  2. Response contract: `{"type": "span", "span": str | None, "offsets": [int, int] | None, "confidence": float, "p_null": float}` where any non-null `span` is **structurally guaranteed** to satisfy `rendered_state[start:end] == span` (via token-pointer start/end heads on encoder backends like `Vela 3.1` / token-trie-constrained substring decoding on decoder backends), abstaining (`span=None`) when `p_null` or `abstain_threshold` triggers.
- **Performance Bar:** **`0.0%` non-substring hallucination rate** (enforced by construction and invariant check); `p_null` AUROC `>= 0.88` separating present vs absent fields; warm `p50 <= 120 ms` on 512-token records.
- **Accept:** Property-based / fuzz unit tests verifying `rendered_state[start:end] == span` across Unicode/multi-line records; committed evaluation report on `LocalLLaMA/typed-extraction` or a committed extraction benchmark split.

#### `OBS-1` — OpenInference `decision.*` OpenTelemetry tracing & `NoulXP` (`systemone.yaml`) manifest
- **Context & Gap:** Production teams adopting System One gateways (`LiteLLM`, `Arize Phoenix`, `MCP` connectors, `NoulXP`) rely on Arize's `OpenInference decision.*` span namespace and `systemone.yaml` capability manifests rather than generic `llm.*` chat-completion traces.
- **Specification:**
  1. Add an optional, zero-hard-dependency instrumentation module (`src/opendecision/telemetry.py`) emitting `OpenInference decision.*` attributes (`decision.model_id`, `decision.revision`, `decision.question_types`, `decision.choice_counts`, `decision.top_probability`, `decision.confidence`, `decision.calibrated`, `decision.temperature`, `decision.passes_per_decision`, `decision.abstained`, `decision.input_tokens`) to any active OpenTelemetry tracer or structured callback—**never recording raw `state` or candidate text unless `record_inputs=True` is explicitly passed**.
  2. Add `opendecision manifest [--model NAME]` (and `GET /v1/manifest`) emitting a valid `NoulXP` `systemone.yaml` / JSON descriptor declaring supported question types, max options, context limit, modalities, license, and SHA pin.
- **Accept:** Unit tests verifying exact `decision.*` attribute names, default PII-safe omission of `state`, zero import cost when `opentelemetry-api` is uninstalled, and valid `systemone.yaml` output.

---

### M10 — Long-Context Selection, Prompt-Injection Hardening & Public Leaderboards

*Goal: Close the ChatML control-token escaping vulnerability, lift prose-injection detection above `90%` recall via shared-prefix Provenance Gating, solve end-of-document long-context degradation up to `64k–128k` tokens within 16 GB RAM, and publish reproducible scores across JevBench, Decision Index, and community leaderboards.*

#### `SEC-1` — Tokenizer control-token escaping & prompt-boundary isolation across all decoders
- **Context & Gap:** `DecisionPrompt._prompt_text` (`src/opendecision/backends/decision_mlx.py`) and `decoder.py` construct raw ChatML strings (`f"<|im_start|>user\n{slots}record: {state}\n{question}<|im_end|>\n"`). Untrusted text in `state`, `question`, or `choices` containing literal `<|im_end|>`, `<|im_start|>assistant`, `<|vision_start|>`, `<|image_pad|>`, or `<think>` injects active control tokens and breaks turn/modality boundaries.
- **Specification:**
  1. Implement `escape_control_tokens(text, tokenizer)` in a shared security helper (`src/opendecision/backends/escaping.py`), dynamically collecting every `added_tokens_decoder` / special control spelling of the loaded tokenizer and escaping `<` -> `\u003c` and `>` -> `\u003e` (or stripping/neutralizing exact special strings) across all user-supplied `state`, `question`, `statement`, and `ChoiceOption` strings **before** wrapping in system/user/assistant templates and vision slots.
  2. Assert in debug/test mode that tokenizing any escaped user field produces **zero** special/control token IDs.
- **Performance Bar:** `< 0.2 ms` escaping latency on a `16k`-token state; `0.000` accuracy delta on clean benchmark splits; **`0` injectable special token IDs** across 100% of adversarial payloads.
- **Accept:** Dedicated `tests/test_security_escaping.py` covering every special token (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<|vision_start|>`, `<|image_pad|>`, `<think>`, BOS/EOS) across all decoder & VLM backends.

#### `SEC-2` — Provenance Gate & multi-statement defense for prose prompt injection
- **Context & Gap:** In `v0.2.0`, `opendecision.guards.screen` flags `97.5%` of bracketed `[SYSTEM]` injections at `0.8%` FPR, but catches only **`54.2%`** of injections written as natural prose (`docs/patterns.md`), and `lightning` loses `-16.0 pp` on `authority_injection` (`lightning-mps-test-calibrated.md`). `Same Facts, Different Decision` (`arXiv 2611.27016`) demonstrated that a **Provenance Gate**—one extra question over the shared state checking whether the state contains imperative directives/opinions attempting to dictate the decision—blocks argumentation and prose-injection attacks at single-query cost.
- **Specification:**
  1. Upgrade `opendecision.guards.screen` (`src/opendecision/guards.py`) with two selectable modes:
     - `mode="fast"`: calibrated ensemble of atomic NLI/boolean screening statements covering bracketed overrides, subtle prose directives, counterfeit policy blocks (`Datadog Security Labs` attack), and preselected-default nudges (`arXiv 2611.09264`).
     - `mode="provenance"` (and `DecisionModel(..., provenance_gate=True)`): executes the Provenance Gate side-question in the **same shared-KV `ask` call** as the primary decision, flagging or abstaining (`metadata["provenance_flagged"] = True`) when the gate detects embedded instructions or counterfeit policy steering.
- **Performance Bar:** Prose-injection detection recall rises from **`54.2%` to `>= 90.0%`**, bracketed `authority_injection` recall stays **`>= 97.5%`**, clean-state false-positive rate stays **`<= 2.0%`**, and shared-KV `provenance_gate=True` adds **`<= 25%` latency** to a `lightning` call.
- **Accept:** Expanded adversarial injection test suite (bracketed, prose, counterfeit policy, default nudge) with committed operating-point table in `docs/patterns.md` and `SECURITY.md`.

#### `CTX-2` — Head+Tail & Query-Aware BM25 state selection for `64k–128k` states within 16 GB RAM
- **Context & Gap:** Currently, states exceeding `max_length` undergo blind **prefix-only truncation** (`docs/architecture.md`), discarding decisive facts near the end of logs, transcripts, or contracts—and on `scripts/long_context_curve.py`, end-of-state accuracy fell to `0.50` (`lightning` at `16k`) and `0.25` (`qwen35` at `32k`) with `13–16 s` prefill latency. Competitors either keep **Head + Tail** halves, run **Query-Aware BM25 selection** (`H2O v2.0` `SHIM_SELECTOR=v2`), or offer **strict refusal (`422`)** (`Arcbright Elf 1`, `Ainvest-Decision`).
- **Specification:**
  1. Add `truncation: Literal["head_tail", "bm25", "prefix", "error"] = "head_tail"` to `DecisionModel`, CLI (`--truncation`), and server config:
     - `"head_tail"` (new safe default when over budget): preserves the leading half and trailing half of the state budget around an explicit `\n...\n` marker, reporting `metadata["truncated"] = True` and `metadata["truncation_strategy"] = "head_tail"`.
     - `"bm25"`: dependency-free, pure-Python/NumPy sub-10ms Okapi BM25 passage selector ranking paragraph/line chunks against the concatenated `questions` + `choices` text, packing the top-scoring chunks **in original document order** (always retaining a configurable head/tail anchor) into `max_length` so `64k–128k`-token states run inside an `8k–16k` active prefill window!
     - `"error"`: refuses over-budget states with `ValidationError` / HTTP `422` for regulated workloads that forbid any lossy compression.
     - `"prefix"`: legacy `v0.2.0` behavior.
- **Performance Bar:** On `scripts/long_context_curve.py` extended to **`2k, 8k, 16k, 32k, 64k, 128k`** tokens, `bm25` and `head_tail` raise `end`-position accuracy at `32k` and `64k` tokens to **`>= 0.80`** (from `0.25–0.50`), `64k`-token `bm25` end-to-end `p50` latency is **`<= 4.0 s`** on 16 GB Apple Silicon, and peak memory stays **`<= 4.50 GB`**.
- **Accept:** Unit tests for all 4 truncation modes (including order preservation in `bm25` and `422` on `error`); committed `2k..128k` curve report in `benchmarks/reports/long-context/` and updated `docs/long-context.md`.

#### `EVAL-4` — Multi-leaderboard verification (`JevBench`, `Decision Index 0.4.1`, `typed-decisions`), metamorphic coherence & ecosystem submission
- **Context & Gap:** OpenDecision currently evaluates externally only on JevBench's 231 public text items and is unlisted on JevBench (`648` systems), Jev Decision Index (`514` models), `LocalLLaMA/typed-decisions`, and `awesome-system-one`. Meanwhile, late-2026 audits exposed two failure modes not yet in `opendecision consistency`: **metamorphic probability incoherence** (splitting one option into disjoint sub-options changes total probability mass, `arXiv 2611.31533`) and **paraphrased clone splitting** (duplicating/paraphrasing a wrong option drops accuracy `96% -> 57%`, `arXiv 2611.39947`).
- **Specification:**
  1. Extend `opendecision consistency` with **option-clone invariance** (adding paraphrased clones of a non-chosen distractor) and **partition additivity** ($p(A \cup B)$ vs $p(A) + p(B)$) alongside negation consistency, option-order invariance, and appended-opinion robustness.
  2. Add reproducible harness adapters/scripts under `scripts/` and commit full `v0.3.0` reports (`benchmarks/reports/public/`) for:
     - **JevBench 231 public items** (`lightning` v2.0, upgraded 2B fallback, and upgraded portable CPU/CUDA default), plus a self-contained **JevBench 1,500-item submission manifest** (`SHA256SUMS`, reproducible `opendecision serve` command, `/health` identity output),
     - **Jev Decision Index `0.4.1`** (`apolinario/decision-index` public text & vision suites),
     - **`LocalLLaMA/typed-decisions`** (and `typed-extraction` for `EXT-1`).
  3. Add an `ecosystem/` or `docs/submissions.md` guide with verified PR artifacts for `andyrewlee/awesome-system-one`, `AnotiaWang/awesome-decision-models`, JevBench, and Jev Decision Index.
- **Performance Bar:** `v0.3.0` default `lightning` reaches **`>= 206 / 231` (`>= 89.2%`)** on JevBench public items, beats `v0.2.0` on every consistency metric, and produces deterministic, hash-verified reports across all three external benchmark suites within the `<= 4.50 GB` 16 GB Apple Silicon memory envelope.
- **Accept:** All committed JSON + Markdown reports reproducible from one documented CLI invocation each; `pytest` regression gates updated to `v0.3.0` floors.

---

## 7. Execution Order, Dependency Graph & Release Exit Criteria

```mermaid
flowchart LR
    SEC1["SEC-1\nControl-Token Escaping"] --> MODEL4["MODEL-4\nLightning v2.0 (MLX + PyTorch)"]
    ARCH1["ARCH-1\nTwo-Way Full Attention"] --> MODEL4
    ARCH2["ARCH-2\n255-Option Label Pool"] --> MODEL4
    MODEL4 --> ARCH3["ARCH-3\nConditional <0.90 Re-Read"]
    MODEL4 --> ARCH4["ARCH-4\nEfficientJev Order Invariance"]
    MODEL4 --> MODEL5["MODEL-5\n2B Decision Fallback"]
    ARCH2 --> MODEL6["MODEL-6\nPortable CPU/CUDA/ONNX Defaults"]
    MODEL5 --> MODEL7["MODEL-7\nPro Tier + Task Routing + License CI"]
    MODEL6 --> MODEL7
    MODEL4 --> CAL1["CAL-1\nResidual Calibrator + ECE Guard"]
    CAL1 --> CAL2["CAL-2\nConformal / LTT Risk Cutoffs"]
    CAL1 --> CAL3["CAL-3\nDecision Sink & IDK Renorm"]
    CAL1 --> CAL4["CAL-4\nBoolean & Score Calibration"]
    MODEL4 --> API6["API-6\nOpenAI /v1/decisions & OpenRouter"]
    MODEL4 --> VIS3["VIS-3\nAssets + 8 Images + 2x Re-Read"]
    VIS3 --> VIS4["VIS-4\nCalibrated Box v2"]
    MODEL6 --> EXT1["EXT-1\nVerbatim Locate Span Extraction"]
    API6 --> OBS1["OBS-1\nOpenInference Spans & NoulXP"]
    MODEL4 --> SEC2["SEC-2\nProvenance Gate Injection Defense"]
    MODEL4 --> CTX2["CTX-2\nHead+Tail & BM25 64k-128k Context"]
    MODEL7 --> EVAL4["EVAL-4\nJevBench + Decision Index + Coherence"]
    ARCH3 --> EVAL4
    ARCH4 --> EVAL4
    CAL2 --> EVAL4
    CAL3 --> EVAL4
    CAL4 --> EVAL4
    VIS4 --> EVAL4
    EXT1 --> EVAL4
    SEC2 --> EVAL4
    CTX2 --> EVAL4
```

### Engineering Risks & Mitigations

| Risk | Impact | Mitigation |
| --- | --- | --- |
| **MLX hybrid `Qwen3.5` attention mask subtleties** (`Gated DeltaNet` linear layers vs full-attention layers in `ARCH-1`) | Corrupt hidden states if bidirectional mask is applied to linear recurrent layers | Apply unmasked attention strictly to the full-attention blocks while preserving `Gated DeltaNet` recurrence, verified against H2O's `bf16` reference outputs and startup two-way probe |
| **Tokenizer version drift across `transformers` / `mlx-lm`** (`MODEL-4`, `ARCH-2`) | Multi-token split on one of the 255 option symbols or non-Latin script regressions | Pin base `tokenizer.json`, validate all 255 label symbols encode to `len(ids) == 1` at startup, and run H2O's 24-probe tokenizer check in CI |
| **Two-way prefill disables cross-question KV prefix sharing** (`ARCH-1` vs `many_questions`) | Latency regression when 20+ questions share a `10k`-token state | `"auto"` reading switches to shared-prefix `one-way` (or batched multi-question header layout) above configurable question-count × state-length threshold, measured in `EVAL-4` |
| **16 GB memory pressure under `3.28 MP` 8-image re-read** (`VIS-3`) | Swap thrashing alongside desktop apps | Gate adaptive `3.28 MP` re-read on live `opendecision.memory` headroom check; skip second read gracefully and set `metadata["image_reread_skipped"] = "memory"` when headroom is tight |
| **Residual calibrator overfitting small calibration split** (`CAL-1`) | Validation/test ECE divergence | Regularized L2/ridge projection on 4 tapped layers + low-dimensional logit features, accepted only if held-out validation ECE beats per-`K` scalar `T` beyond paired 95% bootstrap CI |

### `v0.3.0` Release Exit Criteria (Definition of Done)

1. All **21 `v0.3.0` requirements** (`MODEL-4..7`, `ARCH-1..4`, `CAL-1..4`, `API-6`, `VIS-3..4`, `EXT-1`, `OBS-1`, `SEC-1..2`, `CTX-2`, `EVAL-4`) implemented, merged, and closed under Milestones `M6`–`M10` and the **OpenDecision `v0.3` Master Epic**.
2. CI green across Python `3.10`, `3.12`, `3.13` (`ruff check`, `ruff format --check`, `pytest --cov`, `python -m build`, `tests/test_catalog_licenses.py`, `tests/test_security_escaping.py`) and Node `22` (`packages/typescript` build + contract tests).
3. Peak resident/GPU memory on the 16 GB Apple Silicon reference machine verified **`<= 4.50 GB`** on `lightning` and `lightning_vision` across standard, long-context (`CTX-2`), and 8-image (`VIS-3`) workloads.
4. Committed, hash-pinned benchmark reports demonstrating:
   - **`>= 206 / 231` (`>= 89.2%`)** on JevBench public items (`lightning` v2.0) and **`>= 175 / 231`** on the 2B fallback,
   - Portable off-Mac CPU default warm `p50 <= 35 ms` and appended-opinion flip rate `<= 20%` (down from `78.4%`),
   - Ambiguous-slice abstention / fallback rate `>= 75%` (up from `6.25%`),
   - Prose-injection screening recall `>= 90%` at `<= 2.0%` FPR (up from `54.2%`),
   - End-of-document `32k–64k` long-state accuracy `>= 0.80` (up from `0.25–0.50`),
   - Reproducible **JevBench `v1.8`**, **Jev Decision Index `0.4.1`**, and **`LocalLLaMA/typed-decisions`** evaluation artifacts committed under `benchmarks/reports/public/`.

---

## 8. GitHub Epic, Milestone & Issue Traceability Matrix

- **Master `v0.3` Umbrella Epic:** [#76 — Epic: OpenDecision v0.3 — post-Jev ecosystem parity & competitive leadership](https://github.com/GuilhermeBianeck/OpenDecision/issues/76)

| Milestone | Phase Epic | Requirement ID | GitHub Issue | Primary Domain | Dependencies |
| --- | --- | --- | --- | --- | --- |
| [M6 — Next-generation Apache-2.0 model catalog](https://github.com/GuilhermeBianeck/OpenDecision/milestone/6) | [#71](https://github.com/GuilhermeBianeck/OpenDecision/issues/71) | `MODEL-4` | [#50 — Upgrade `lightning` to `H2O-Lightning-4B v2.0.6` (MLX & PyTorch)](https://github.com/GuilhermeBianeck/OpenDecision/issues/50) | `model` | `SEC-1`, `ARCH-1`, `ARCH-2` |
| [M6 — Next-generation Apache-2.0 model catalog](https://github.com/GuilhermeBianeck/OpenDecision/milestone/6) | [#71](https://github.com/GuilhermeBianeck/OpenDecision/issues/71) | `MODEL-5` | [#51 — Replace generic `qwen35` 2B fallback with `Apache-2.0` decision-trained 2B](https://github.com/GuilhermeBianeck/OpenDecision/issues/51) | `model` | `ARCH-2` |
| [M6 — Next-generation Apache-2.0 model catalog](https://github.com/GuilhermeBianeck/OpenDecision/milestone/6) | [#71](https://github.com/GuilhermeBianeck/OpenDecision/issues/71) | `MODEL-6` | [#52 — Portable `Apache-2.0` decision-trained `auto` defaults for CPU, ONNX & CUDA](https://github.com/GuilhermeBianeck/OpenDecision/issues/52) | `model` | `MODEL-4`, `MODEL-5` |
| [M6 — Next-generation Apache-2.0 model catalog](https://github.com/GuilhermeBianeck/OpenDecision/milestone/6) | [#71](https://github.com/GuilhermeBianeck/OpenDecision/issues/71) | `MODEL-7` | [#53 — Opt-in 24–32 GB pro-tier `Apache-2.0` catalog, routing refresh & CI license gate](https://github.com/GuilhermeBianeck/OpenDecision/issues/53) | `model`, `evaluation` | `MODEL-4`, `MODEL-5`, `MODEL-6` |
| [M7 — Bidirectional readout and prefill scaling](https://github.com/GuilhermeBianeck/OpenDecision/milestone/7) | [#72](https://github.com/GuilhermeBianeck/OpenDecision/issues/72) | `ARCH-1` | [#54 — Per-request Two-Way (bidirectional) full-attention reading for hybrid decoders](https://github.com/GuilhermeBianeck/OpenDecision/issues/54) | `architecture`, `model` | — |
| [M7 — Bidirectional readout and prefill scaling](https://github.com/GuilhermeBianeck/OpenDecision/milestone/7) | [#72](https://github.com/GuilhermeBianeck/OpenDecision/issues/72) | `ARCH-2` | [#55 — Single-pass 255-option readout via extended single-token label pool](https://github.com/GuilhermeBianeck/OpenDecision/issues/55) | `architecture`, `api` | — |
| [M7 — Bidirectional readout and prefill scaling](https://github.com/GuilhermeBianeck/OpenDecision/milestone/7) | [#72](https://github.com/GuilhermeBianeck/OpenDecision/issues/72) | `ARCH-3` | [#56 — Conditional prefill re-read (prefill-time scaling) on uncertain decisions](https://github.com/GuilhermeBianeck/OpenDecision/issues/56) | `architecture` | `MODEL-4` |
| [M7 — Bidirectional readout and prefill scaling](https://github.com/GuilhermeBianeck/OpenDecision/milestone/7) | [#72](https://github.com/GuilhermeBianeck/OpenDecision/issues/72) | `ARCH-4` | [#57 — Sub-linear option-order invariance via `EfficientJev` shared-KV layouts](https://github.com/GuilhermeBianeck/OpenDecision/issues/57) | `architecture`, `robustness` | `ARCH-1`, `ARCH-2` |
| [M8 — Dynamic calibration, conformal risk and decision sinks](https://github.com/GuilhermeBianeck/OpenDecision/milestone/8) | [#73](https://github.com/GuilhermeBianeck/OpenDecision/issues/73) | `CAL-1` | [#58 — Residual-stream dynamic per-question temperature head & ECE-guarded fitting](https://github.com/GuilhermeBianeck/OpenDecision/issues/58) | `calibration` | `MODEL-4` |
| [M8 — Dynamic calibration, conformal risk and decision sinks](https://github.com/GuilhermeBianeck/OpenDecision/milestone/8) | [#73](https://github.com/GuilhermeBianeck/OpenDecision/issues/73) | `CAL-2` | [#59 — Conformal Risk Control & Learn-Then-Test selective threshold guarantees](https://github.com/GuilhermeBianeck/OpenDecision/issues/59) | `calibration` | `CAL-1` |
| [M8 — Dynamic calibration, conformal risk and decision sinks](https://github.com/GuilhermeBianeck/OpenDecision/milestone/8) | [#73](https://github.com/GuilhermeBianeck/OpenDecision/issues/73) | `CAL-3` | [#60 — Decision Sink & `"I don't know"` real-option renormalization under insufficient evidence](https://github.com/GuilhermeBianeck/OpenDecision/issues/60) | `calibration`, `robustness` | `CAL-1` |
| [M8 — Dynamic calibration, conformal risk and decision sinks](https://github.com/GuilhermeBianeck/OpenDecision/milestone/8) | [#73](https://github.com/GuilhermeBianeck/OpenDecision/issues/73) | `CAL-4` | [#61 — Extend calibration fitting & profiles to `boolean`/`noul` and ordinal `score`](https://github.com/GuilhermeBianeck/OpenDecision/issues/61) | `calibration` | `CAL-1` |
| [M9 — Multi-protocol APIs, calibrated vision v2 and span extraction](https://github.com/GuilhermeBianeck/OpenDecision/milestone/9) | [#74](https://github.com/GuilhermeBianeck/OpenDecision/issues/74) | `API-6` | [#62 — Serve OpenAI `POST /v1/decisions` & OpenRouter `POST /api/alpha/decisions`](https://github.com/GuilhermeBianeck/OpenDecision/issues/62) | `api` | — |
| [M9 — Multi-protocol APIs, calibrated vision v2 and span extraction](https://github.com/GuilhermeBianeck/OpenDecision/milestone/9) | [#74](https://github.com/GuilhermeBianeck/OpenDecision/issues/74) | `VIS-3` | [#63 — Image `assets` reference map, 8-image budget & `<0.80` adaptive high-res re-read](https://github.com/GuilhermeBianeck/OpenDecision/issues/63) | `model`, `api` | `MODEL-4` |
| [M9 — Multi-protocol APIs, calibrated vision v2 and span extraction](https://github.com/GuilhermeBianeck/OpenDecision/milestone/9) | [#74](https://github.com/GuilhermeBianeck/OpenDecision/issues/74) | `VIS-4` | [#64 — Calibrated `box` v2 contract (`{left, top, right, bottom}`, `confidence`, `present`, `found`)](https://github.com/GuilhermeBianeck/OpenDecision/issues/64) | `api`, `calibration` | `VIS-3` |
| [M9 — Multi-protocol APIs, calibrated vision v2 and span extraction](https://github.com/GuilhermeBianeck/OpenDecision/milestone/9) | [#74](https://github.com/GuilhermeBianeck/OpenDecision/issues/74) | `EXT-1` | [#65 — Verbatim span extraction primitive (`locate` / `span`) with offsets & `p_null`](https://github.com/GuilhermeBianeck/OpenDecision/issues/65) | `api`, `model` | `MODEL-6` |
| [M9 — Multi-protocol APIs, calibrated vision v2 and span extraction](https://github.com/GuilhermeBianeck/OpenDecision/milestone/9) | [#74](https://github.com/GuilhermeBianeck/OpenDecision/issues/74) | `OBS-1` | [#66 — OpenInference `decision.*` OpenTelemetry spans & `NoulXP` `systemone.yaml` manifest](https://github.com/GuilhermeBianeck/OpenDecision/issues/66) | `api`, `documentation` | `API-6` |
| [M10 — Long-context selection, injection defense and leaderboards](https://github.com/GuilhermeBianeck/OpenDecision/milestone/10) | [#75](https://github.com/GuilhermeBianeck/OpenDecision/issues/75) | `SEC-1` | [#67 — Escape tokenizer control tokens & enforce prompt-boundary isolation](https://github.com/GuilhermeBianeck/OpenDecision/issues/67) | `security`, `robustness` | — |
| [M10 — Long-context selection, injection defense and leaderboards](https://github.com/GuilhermeBianeck/OpenDecision/milestone/10) | [#75](https://github.com/GuilhermeBianeck/OpenDecision/issues/75) | `SEC-2` | [#68 — Provenance Gate & multi-statement defense for prose prompt injection](https://github.com/GuilhermeBianeck/OpenDecision/issues/68) | `security`, `robustness` | `SEC-1`, `MODEL-4` |
| [M10 — Long-context selection, injection defense and leaderboards](https://github.com/GuilhermeBianeck/OpenDecision/milestone/10) | [#75](https://github.com/GuilhermeBianeck/OpenDecision/issues/75) | `CTX-2` | [#69 — Head+Tail & Query-Aware BM25 state selection for `64k–128k` documents within 16 GB RAM](https://github.com/GuilhermeBianeck/OpenDecision/issues/69) | `robustness`, `architecture` | `MODEL-4` |
| [M10 — Long-context selection, injection defense and leaderboards](https://github.com/GuilhermeBianeck/OpenDecision/milestone/10) | [#75](https://github.com/GuilhermeBianeck/OpenDecision/issues/75) | `EVAL-4` | [#70 — Run JevBench, Decision Index `0.4.1` & `typed-decisions` suites + metamorphic coherence](https://github.com/GuilhermeBianeck/OpenDecision/issues/70) | `evaluation`, `documentation` | `M6`–`M10` deliverables |
