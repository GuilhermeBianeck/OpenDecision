# Model licenses and immutable identities

Verified against the upstream Hugging Face model cards, configs, and Hub file metadata on **2026-09-18** and updated on **2026-12-30** for `v0.3.0` checkpoints. OpenDecision code is MIT licensed. Model weights are separate downloads, are not included in the Python distribution, and retain their own licenses.

| Alias | Upstream model card | License declared upstream | Weight file size | Parameters |
| --- | --- | --- | ---: | ---: |
| `tiny` | [cross-encoder/nli-deberta-v3-xsmall](https://huggingface.co/cross-encoder/nli-deberta-v3-xsmall/blob/a150876415327c80daeff35ca6f68f5ed8cf5c24/README.md) | Apache-2.0 | 283,353,172 bytes | 70,831,107 |
| `base` | [tasksource/ModernBERT-base-nli](https://huggingface.co/tasksource/ModernBERT-base-nli/blob/de4ab7e77845098b7fab7f6ab9d370ddff27b19c/README.md) | Apache-2.0 | 598,442,860 bytes | 149,607,171 |
| `largha` | [Phocinae/Phocinae-Largha-150M-v1](https://huggingface.co/Phocinae/Phocinae-Largha-150M-v1/tree/a57030322df13c8c55ab7a99b8b7b176e2c5aa85) | Apache-2.0 | 288,603,268 bytes | 144,292,870 |
| `smart` | [Skywork/Skywork-Reward-V2-Qwen3-0.6B](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-0.6B/blob/8c14a4e9e6321deaf572544339b16b8d6bbe8886/README.md) | Apache-2.0 | 1,192,137,232 bytes | 596,050,944 |
| `multilingual` | [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3/blob/953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e/README.md) | Apache-2.0 | 2,271,071,852 bytes | 567,755,777 |
| `decoder` | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/blob/c1899de289a04d12100db370d81485cdf75e47ca/README.md) | Apache-2.0 | 1,503,300,328 bytes | 596,049,920 |
| `saif` | [Ggabc/saif-2b-r3-mlx-4bit](https://huggingface.co/Ggabc/saif-2b-r3-mlx-4bit/tree/3c0144179d34b8cdd4998fe6cb3b1daacc0013f1) | Apache-2.0 | 1,059,405,200 bytes | 2B |
| `saif_torch` | [GyrTech/saif-2b-r3](https://huggingface.co/GyrTech/saif-2b-r3/tree/7ba150ddefb31046a7449d64793497e28cfede99) | Apache-2.0 | 3,763,687,248 bytes | 2B |
| `qwen35` | [mlx-community/Qwen3.5-2B-4bit](https://huggingface.co/mlx-community/Qwen3.5-2B-4bit/tree/674aaa7240b91e8012fcad5d791b7dfe5ba90207) | Apache-2.0 | 1,722,271,785 bytes | 2B |
| `lfm25` *(deprecated)* | [LiquidAI/LFM2.5-1.2B-Instruct-MLX-4bit](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct-MLX-4bit/tree/7ccafdb04c36936f4f1c4685198c6c9a40275932) | LFM-1.0 *(deprecated)* | 658,540,250 bytes | 1.2B |
| `qwen35_4b` | [mlx-community/Qwen3.5-4B-4bit](https://huggingface.co/mlx-community/Qwen3.5-4B-4bit/tree/0e7ffd5c629ef7719d4cbc04069232580bfa9d9c) | Apache-2.0 | 3,034,300,695 bytes | 4B |
| `lightning` | [Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit](https://huggingface.co/Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit/tree/bc1df1f5d81834489f2c6ff1dc6cd2c02412d702) | Apache-2.0 | 3,034,301,568 bytes | 4B |
| `lightning_torch` | [h2oai/h2o-lightning-4b](https://huggingface.co/h2oai/h2o-lightning-4b/tree/16910602afefc1ac381cc2a2e6f4fd51856b8ac4) | Apache-2.0 | 9,319,828,160 bytes | 4B |
| `lightning_vision` | [Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit](https://huggingface.co/Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit/tree/bc1df1f5d81834489f2c6ff1dc6cd2c02412d702) | Apache-2.0 | 3,034,301,568 bytes | 4B |
| `lfm25_26b` *(deprecated)* | [LiquidAI/LFM2.5-2.6B-MLX-4bit](https://huggingface.co/LiquidAI/LFM2.5-2.6B-MLX-4bit/tree/04efa23776ce61ec34ec95ec34c859854c89542b) | LFM-1.0 *(deprecated)* | 1,583,152,892 bytes | 2.6B |

Sizes above count `model.safetensors` only; tokenizers and metadata add disk space. Values are from each model's official Hub API `?blobs=true` response. DeBERTa also has a 512-element integer buffer, excluded from the parameter count. These are actual upstream artifact sizes, not the smaller quantization targets in the project proposal. The multilingual model is substantially larger than the default base model.

Every active (non-deprecated) catalog entry declares an OSI-approved `Apache-2.0` or `MIT` license and is enforced in CI by `tests/test_catalog_licenses.py`. Legacy `LFM-1.0` aliases (`lfm25`, `lfm25_26b`) are deprecated, emit a `DeprecationWarning` recommending `saif` or `lightning` (`Apache-2.0`), and are excluded from `auto`, low-memory suggestions, and `task=` routing. Tier-2 `> 16 GB` checkpoints (such as `Strands 26B-A4B`) remain deferred to `v0.4+` outside the active 16 GB-first catalog (`lightning_torch` is the PyTorch CUDA entry of the existing 4B `H2O-Lightning-4B v2.0.6` checkpoint for `>= 10 GB` CUDA GPUs). The decoder parameter count was computed from the loaded checkpoint (`sum(p.numel())`); its safetensors file stores bfloat16 weights, so float32 inference roughly doubles resident memory over the file size. Under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), commercial use and redistribution are permitted subject to its conditions, including retaining applicable copyright, license, and notice material, identifying modifications, and respecting its patent and trademark provisions. An upstream model-card license declaration does not independently establish rights to every underlying training example. The repository does not relicense upstream datasets or promise legal clearance for a particular application.

The pinned snapshots did not contain standalone LICENSE/NOTICE files when inspected; the model cards are retained during download. Before redistributing weights in another product, preserve their declared Apache license and applicable upstream notices. Updates to model identities require another license and serialization review.

## Revision pins

```text
tiny             a150876415327c80daeff35ca6f68f5ed8cf5c24
base             de4ab7e77845098b7fab7f6ab9d370ddff27b19c
largha           a57030322df13c8c55ab7a99b8b7b176e2c5aa85
smart            8c14a4e9e6321deaf572544339b16b8d6bbe8886
multilingual     953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e
decoder          c1899de289a04d12100db370d81485cdf75e47ca
saif             3c0144179d34b8cdd4998fe6cb3b1daacc0013f1
saif_torch       7ba150ddefb31046a7449d64793497e28cfede99
qwen35           674aaa7240b91e8012fcad5d791b7dfe5ba90207
lfm25            7ccafdb04c36936f4f1c4685198c6c9a40275932  (deprecated; LFM-1.0)
qwen35_4b        0e7ffd5c629ef7719d4cbc04069232580bfa9d9c
lfm25_26b        04efa23776ce61ec34ec95ec34c859854c89542b  (deprecated; LFM-1.0)
lightning        bc1df1f5d81834489f2c6ff1dc6cd2c02412d702
lightning_torch  16910602afefc1ac381cc2a2e6f4fd51856b8ac4
lightning_vision bc1df1f5d81834489f2c6ff1dc6cd2c02412d702
```

`lightning` is a 4-bit MLX conversion (`affine`, `bits=4`, `group_size=64`,
128-group hybrid activation-aware weight quantization across all 32 layers) of
[h2oai/h2o-lightning-4b](https://huggingface.co/h2oai/h2o-lightning-4b/tree/16910602afefc1ac381cc2a2e6f4fd51856b8ac4)
`v2.0.6` (`16910602afefc1ac381cc2a2e6f4fd51856b8ac4`, Apache-2.0), itself a
decision fine-tune of
[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)
(`851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, Apache-2.0). The conversion is not
affiliated with H2O.ai. The pinned repository ships weights-only safetensors,
the verbatim upstream `tokenizer.json` (`sha256: 5f9e4d4901a9...`, verified
against all 24 upstream tokenizer probes), JSON/Jinja configuration, and all
upstream license and notice files (`LICENSE`, `LICENSE-APACHE-2.0`,
`LICENSE-cygnet`, `LICENSE-flexdm`, `LICENSE-wcole3`, `NOTICE`), with zero
Python code files; `pull` and offline loading enforce the same file allow-list.
`lightning_vision` is the same pinned snapshot, loaded through `mlx-vlm` with
its `bfloat16` vision tower preserved (accepting up to 8 offline images and
named `assets` maps at `1.64 MP`, with `< 0.80` adaptive `3.28 MP` re-reading
within `4.08 GB` peak Metal memory).

`saif` is a 4-bit MLX conversion (`affine`, `bits=4`, `group_size=64`,
96-group hybrid activation-aware weight quantization across all 24 pure-text
`GatedDeltaNet` + full-attention + `SwiGLU` layers) of
[GyrTech/saif-2b-r3](https://huggingface.co/GyrTech/saif-2b-r3/tree/7ba150ddefb31046a7449d64793497e28cfede99)
(`7ba150ddefb31046a7449d64793497e28cfede99`, Apache-2.0), a pure-text
`Qwen3_5ForCausalLM` task-vector merge of Apache-2.0 decision checkpoints on
`Qwen/Qwen3.5-2B` credited in its upstream `NOTICE` (`t-tech/T-Decision-1-2B`,
`vllm-sr/d3.1-nano`, `apertixai/cerno-2b-v1.0`,
`Valen-Team/Valen-Decision-1.5-2B`, `yabel/stealth-sheep-2b-release`). The
conversion is not affiliated with the Saif authors and ships weights-only
safetensors (`1,059,405,200` bytes), the verbatim upstream `tokenizer.json`
(`sha256: 5f9e4d4901a9...`), JSON/Jinja configuration, and upstream `LICENSE`
and `NOTICE`, with zero Python code files. `saif_torch` pins the upstream
`bfloat16` `GyrTech/saif-2b-r3` safetensors (`3,763,687,248` bytes) for
5–8 GB CUDA GPUs and PyTorch runtimes (`DecisionModel("saif", device="cuda")`).

`opendecision pull <alias>` explicitly downloads the pinned safetensors weights, tokenizer files, configuration, and available license/model-card files into the standard Hugging Face cache. It then loads the checkpoint and runs a public smoke input. The report includes the revision, declared license, unique snapshot file bytes, scores, device, and runtime precision. A successful smoke test verifies inference plumbing; it makes no decision-quality claim.

`largha` pins [Phocinae/Phocinae-Largha-150M-v1](https://huggingface.co/Phocinae/Phocinae-Largha-150M-v1/tree/a57030322df13c8c55ab7a99b8b7b176e2c5aa85)
(`a57030322df13c8c55ab7a99b8b7b176e2c5aa85`, Apache-2.0), a 144,292,870-parameter
typed decision encoder fine-tuned on `LocalLLaMA/typed-decisions` (Apache-2.0)
from `jhu-clsp/mmBERT-small` (MIT, JHU CLSP; upstream `LICENSE` and `NOTICE`
retained during `pull`). Its `288,603,268`-byte `float16` `model.safetensors`
pairs a 22-layer `ModernBertModel` (`8,192`-position RoPE + sliding/full
attention, `tokenizer/` subfolder) with a 3-way question-type embedding, a
2-layer Transformer decision head, and a marker-gathered scorer. `lightning_torch`
pins the upstream `bfloat16` `h2oai/h2o-lightning-4b` `v2.0.6` safetensors
(`9,319,828,160` bytes across two shards, Apache-2.0) for `>= 10 GB` CUDA GPUs.

Normal inference uses `local_files_only=True`, `trust_remote_code=False`, and `use_safetensors=True`. It never silently downloads a model or loads upstream Python modules or pickle weights. `auto` selects `lightning` on Apple silicon when the device is `auto` or `mps` and free memory holds it, `saif` there when free memory fits `2.42 GB` peak instead of `lightning`'s `4.21 GB`, `largha` or `tiny` below that; on CUDA GPUs, `auto` selects `lightning_torch` (`>= 10 GB` free VRAM), `saif_torch` (`5–10 GB` free VRAM), `largha` (`< 5 GB` free VRAM), or `tiny`; on CPU and other off-Mac hosts, `auto` selects `largha` (falling back to `tiny` when free RAM cannot hold `largha`, while retaining `base` and `tiny` as explicit aliases). It never downloads a fallback. Missing cached weights produce an explicit pull instruction.

## Scoring and serialization

- **Largha:** build one single-pass sequence `<bos> {qtype} question: {instructions} <eos> <mask> {option_0} ... <mask> {option_{K-1}} <eos> {state} <eos>` (`qtype` in `choice`, `score`, `noul`; up to 255 options per pass), run `ModernBertModel` plus the 2-layer Transformer decision head, gather the hidden states at each option's `<mask>` position through the MLP scorer, and divide by the checkpoint's per-type temperature (`0.8660` / `0.8081` / `0.6625`). Unordered `choice` options are canonically sorted before sequence assembly and un-permuted after readout, guaranteeing `0.0%` option-order flip rate in a single forward pass; ordered `score` levels (`level 0..K-1`) and `[false, true]` `noul` statements keep their trained positions. Both `largha` and NLI/reranker encoders can be exported offline to SHA-256 content-addressed CPU ONNX artifacts via `scripts/export_onnx.py`.
- **DeBERTa:** tokenize a premise/hypothesis pair. Read the configured entailment logit (index 1 in the pin). The configured limit is 512 tokens.
- **ModernBERT:** tokenize the same pair. Read the configured entailment logit (index 0 in the pin). The checkpoint config limit is **2,048** tokens, irrespective of larger context claims for other ModernBERT checkpoints. Reference compilation is disabled for portability.
- **Skywork:** use the pinned `chat_template.jinja` with one user message containing state and question and one assistant message containing the candidate. No system message is added. Score the scalar classification head; no text is generated. The upstream card recommends at most 16,384 tokens even though the architecture supports more.
- **BGE:** score a query consisting of question and state against a candidate passage using its scalar relevance head. This is an experimental adaptation of retrieval relevance to decision scoring, not evidence of general reasoning ability.
- **Qwen3 decoder:** build a ChatML prompt by hand (the pinned tokenizer exposes `<|im_start|>`/`<|im_end|>`): a system line instructing the model to treat the context as data and answer with a letter, then a user turn holding `Context:` and the rendered state. That prefix is run once per distinct state and kept as the KV cache. Each question appends `Question: …`, a labeled option list drawn from the 255-option single-token `WIDE_LABELS` pool, and an assistant turn pre-filled with an empty `<think></think>` block (thinking disabled, as the upstream template does). The raw score of an option is the surface-variant `logsumexp` of its label token group as the next token; the cache is cropped back to the prefix after every question. `permutations=k` (or `"auto"`) averages log-probabilities over balanced option rotations. Booleans ask "According to the context, is the following statement true, false, or unknown?" with options `true / unknown / false`, mapped to the entailment / neutral / contradiction slots. The model never generates text. Up to 255 options per question (`WIDE_LABELS`).

Measured on the reference machine (MPS, float32, warm, one `choose` per cell): the decoder's latency is nearly flat in the number of options because options are prompt tokens, not forward passes — 64-token state: 170 ms (k=2) → 269 ms (k=26); 1,500-token state: 1,263 ms → 1,413 ms. Thirteen boolean questions over a 1,500-token shared state took 2.8 s through `ask`, against 41 s for `base`, whose cross-encoder re-reads the state for every candidate. The decoder is slower than `base` for a single short two-way question (170 ms vs 24 ms) and, on a ten-statement probe, a weaker true/false verifier (7/10 vs 10/10 at a 0.5 threshold, with a usable `unsupported` signal on four of five negatives). These are probe numbers, not benchmark results.

`{choice}` below is the candidate text: the bare label, or `label: description. Not for: …. Examples: …` when a `ChoiceOption` supplies those fields. Structured state is rendered to `key: value` text before serialization. NLI `template="default"` uses `Given the situation, the answer to "{question}" is "{choice}".`; `template="short"` uses `{question} {choice}`. For booleans and multi-label questions, NLI checkpoints score the statement itself as the hypothesis with no template and read all three logits: entailment against contradiction gives the yes probability, and the neutral share is reported as `unsupported`. Reward and reranker backends have no such labels and score booleans as a two-way `yes`/`no` choice. Skywork's short template uses plain state plus question instead of labeled blocks. BGE currently has one serialization for either template setting. The default length is the checkpoint context capped at 2,048 tokens (512 for `tiny`, 2,048 for the others); a benchmark or calibration profile records the limit actually applied. Long inputs preserve the full question and choice and truncate only the state according to `truncation` (`"head_tail"` by default, retaining both head and tail context; `"prefix"` for head-only truncation; `"error"` to reject inputs over the limit with `InputTooLongError` / HTTP `422`), emitting a warning and reporting the number of affected candidates when truncated. A minimum of 32 state tokens (or the complete shorter state) is reserved. Overlong questions or choices are rejected instead of silently truncated.

All adapters flatten candidates across requests into real tensor batches and return raw scores. Neither these scores nor a softmax of them are calibrated correctness probabilities. NLI entailment, learned preference, and retrieval relevance are different objectives; adapting them to arbitrary decisions requires evaluation.

- **lightning:** reproduce the Cygnet v2 trimmed prompt contract (`"cygnet-trimmed-v2"`) that `h2oai/h2o-lightning-4b` `v2.0.6` was trained on. A fixed system turn (`"You are a calibration engine: given a state, a question and lettered options, reply with exactly one option letter (no prose, words, punctuation, or explanation)."`), then one user turn holding the state (plain string verbatim, structured records/lists as compact JSON), a blank line, the question, a blank line, one `<label>. <criterion>` line per option across the 255-label trained pool (`A`–`Z`, `a`–`z`, 23 Greek letters, and 180 single-token BPE subwords), a blank line, `"Answer with exactly one letter:"`, and an assistant turn ending in an empty `<think>\n\n</think>\n\n` block with empty prefill. Prompts up to `4,096` tokens run internal two-way full attention (`two_way=True`: unmasked `self_attn` layers interleaved with causal `GatedDeltaNet` recurrence), falling back to causal prefix caching above `4,096` tokens. The raw score of each option is the surface-variant `logsumexp` over that label's token-id group at the first output position. A boolean statement uses options `"the statement holds"` and `"it does not"` (or caller-supplied `/v1/systemone` `noul` criteria); it has no unknown slot, so `unsupported` is zero. The default context is 8,192 tokens. Legacy `"record-question-options-v1"` remains available for `v1.x` checkpoints.
- **saif / saif_torch:** reproduce the Decision Index code-readout prompt contract (`"saif-di-v1"`) shipped with `GyrTech/saif-2b-r3`. A fixed system turn (`"You are a decision engine. Read the state, then answer the question by replying with exactly one option key from the list. Do not explain."`), then one user turn of `State:`, `Question:`, `Options:` (`<label>: <criterion>` across the 255 single-token option labels), and `"Reply with exactly one option key."`, followed by an assistant turn ending in `<think>\n\n</think>\n\n` (`enable_thinking=False`). Prompts up to `4,096` tokens run internal two-way full attention (`two_way=True`), falling back to causal prefix caching above `4,096` tokens. Boolean statements map `A: No / false` and `B: Yes / true` (with polarity restored to `[true, -1e4, false]`), matching the upstream Meteor/Saif `noul` layout. The default context is 8,192 tokens.

The remaining MLX entries (`qwen35`, `qwen35_4b`) are opt-in general-decoder
baselines on Apple silicon using the upstream tokenizer chat template, 4-bit
affine weights, and a native MLX cache (`benchmarks/reports/qwen35*-mps-test.json`).
Deprecated `lfm25` and `lfm25_26b` checkpoints retain the `LFM-1.0` license
(not covered by `Apache-2.0`), emit `DeprecationWarning`, and are excluded from
`auto` and `task=` routing.

## Device and precision policy

`device="auto"` selects CUDA when available, then MPS, then CPU, and resolves precision alongside it: bfloat16 on a GPU, float32 on CPU. On the 1,726-row test split that is quality-neutral (`base` accuracy and NLL identical to four decimals, `decoder` within ±0.004 on every metric) and lowers warm p50 from 24.5/28.7/107.0/58.8/158.1 ms to 11.0/13.9/42.1/19.6/65.9 ms for tiny/base/smart/multilingual/decoder. Pass `precision="float32"` for the portable baseline; a calibration profile is bound to the precision it was fitted under. The MPS preference is based on a measurement, not on availability: warm single-request latency for `choose` on the reference 16 GB Apple Silicon machine, float32, eager attention, 18 September 2026, three repetitions per cell.

| Model | State × choices | CPU ms | MPS ms | Speed-up |
| --- | --- | ---: | ---: | ---: |
| `tiny` | 32 tok × 4 | 48.3 | 20.8 | 2.3× |
| `tiny` | 256 tok × 4 | 184.1 | 158.7 | 1.2× |
| `tiny` | 400 tok × 8 | 693.1 | 566.6 | 1.2× |
| `base` | 32 tok × 4 | 113.3 | 32.3 | 3.5× |
| `base` | 256 tok × 4 | 474.4 | 183.6 | 2.6× |
| `base` | 1000 tok × 8 | 5176.6 | 1934.6 | 2.7× |
| `smart` | 32 tok × 4 | 391.6 | 138.1 | 2.8× |
| `smart` | 256 tok × 4 | 1463.0 | 738.7 | 2.0× |
| `smart` | 1000 tok × 8 | 13445.3 | 6545.3 | 2.1× |

Other hardware must be measured separately; `opendecision doctor` reports the device `auto` will pick. Numerical results on MPS and CPU can differ at float32 rounding level. The default runtime precision follows the device, as above; float32 remains the portable baseline and is what CPU installations get. The Skywork artifact stores bfloat16 weights but is converted to float32 by default, increasing resident weight memory beyond its file size. Explicit float16 or bfloat16 is permitted on supported hardware, reported in result metadata, and requires separate quality/calibration checks. Float16 on CPU is rejected.

`demo` uses deterministic token overlap solely for installation, API, and test infrastructure. It has no model weights and no learned decision quality, and must not be included as a competitive model in quality claims.
