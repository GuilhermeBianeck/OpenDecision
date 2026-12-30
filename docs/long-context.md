# Long states

The decoder backends read the state once and score every option against it,
so a long state costs one prefill pass. The MLX backend encodes long prompts in
2,048-token chunks, keeping activation memory flat as the state grows. Each
backend accepts the context limit measured to fit comfortably on a 16 GB machine
alongside a desktop session; the underlying Qwen3.5 checkpoints support up to
262,144 tokens.

| Backend | Default `max_length` | Context limit | Measured peak Metal memory |
| --- | ---: | ---: | ---: |
| `qwen35`, `qwen35_4b` | 2,048 | 32,768 | 2.59 GB / 2.41 GiB (`qwen35` at 32k) |
| `lightning` (`v2.0.6`) | 8,192 | 16,384 | 4.40 GB / 4.09 GiB (`lightning` up to 64k inputs at 16k context) |

Pass `max_length` (or `--max-length`) to use more than a backend's default
window up to its `context_limit`.

## State size ceiling and truncation modes

When `truncation != "error"`, request schemas accept rendered states up to
**2 MiB (`2,097,152` characters)** so `64k–128k`-token logs, transcripts, and
structured records reach token-level fitting instead of failing schema
validation up front. Question and candidate option texts are always preserved
in full; only the state is trimmed when the assembled prompt exceeds
`max_length`.

Configure `truncation` on `DecisionModel(..., truncation="head_tail")`, per
request (`truncation="head_tail" | "prefix" | "error"`), or via `--truncation`
on `opendecision` CLI commands and `opendecision serve`:

- **`"head_tail"` (default):** Reserves token room for the system prompt,
  question, options, and an ellipsis separator, then keeps the **first half**
  of the state token budget + `"\n...\n"` + **last half** of the state token
  budget (`len(prompt_ids) <= max_length`, with control-token escaping
  re-applied across the cut boundary). Preserves both opening context (headers,
  schema, ticket summary) and closing context (latest events, final verdict or
  request).
- **`"prefix"`:** Legacy `v0.2` behavior keeping only the leading state tokens
  that fit inside `max_length` and dropping everything past the cutoff.
- **`"error"`:** Strict fail-closed mode. Enforces the `262,144`-character
  state cap at validation time and raises `InputTooLongError` (a `ValueError`
  subclass mapped to **HTTP `422`** by `opendecision serve`) whenever the
  un-truncated prompt—including post-image token expansion on
  `lightning_vision`—exceeds `max_length`.

Each `DecisionResult.metadata` reports `"truncation"` (the active policy) and
`"truncated"` (`True` when the state was trimmed to fit `max_length`).

## Accuracy and latency by length

`scripts/long_context_curve.py` hides a labelled test-split choice state inside
irrelevant office-logistics archive notes at a seeded position (`start`,
`middle`, or `end`) and scores the decision at each target length. When
`--max-length` is omitted, the script clamps the model window to
`min(max(lengths), context_limit)` so `32k` and `64k` probes exercise
configured truncation cleanly on 16k-limit backends such as `lightning`. The
full row-level reports live in
[`benchmarks/reports/long-context/`](../benchmarks/reports/long-context/).

### `lightning` (`v2.0.6`, 36 cases, `max_length=16,384`, `head_tail`)

Measured in an isolated single-model process on the 16 GB Apple Silicon (M5)
reference machine (`seed=0`, 12 cases each at `start`, `middle`, and `end`;
peak Metal memory **4.40 GB** / **4.09 GiB**):

| State tokens | Truncated | Accuracy | State at start | Middle | End | p50 latency |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 2k (`2,048`) | No (two-way) | 1.000 | 1.00 | 1.00 | 1.00 | 1.4 s |
| 8k (`8,192`) | No (1-way prefill) | 0.750 | 0.83 | 0.58 | 0.83 | 6.0 s |
| 16k (`16,384`) | No (1-way prefill) | 0.667 | 0.83 | 0.33 | 0.83 | 13.3 s |
| 32k (`32,768`) | Yes (`head_tail` → 16k) | 0.583 | 0.83 | 0.08 | 0.83 | 13.6 s |
| 64k (`65,536`) | Yes (`head_tail` → 16k) | 0.611 | 0.92 | 0.08 | 0.83 | 13.4 s |

At `2k` tokens (`<= 4,096`), `lightning` scores prompts with bidirectional
two-way full attention over text layers and answers all 36 probes (`1.000`) in
`1.4 s` p50. Above `4,096` tokens it switches to chunked causal prefill: raw
**`8k–16k` prefill takes `6.0–13.3 s`** (`6–13 s`) on the 16 GB Apple Silicon
reference Mac. Once states exceed `16,384` tokens (`32k` and `64k`),
`head_tail` bounds prefill latency flat at `~13.4–13.6 s` and retains **`0.83`
(`10/12`) accuracy at both `start` and `end`**, trading away the excised middle
of the filler archive (`0.08`).

### `head_tail` vs `prefix` at `32k` and `64k` (`lightning`, 36 cases)

Running the identical 36 probes at `32k` and `64k` with `--truncation prefix`
(`max_length=16,384`) shows why `head_tail` is the default:

| State tokens | Truncation | Overall accuracy | Start | Middle | End |
| ---: | :--- | ---: | ---: | ---: | ---: |
| 32k (`32,768`) | `head_tail` | 0.583 | 0.83 | 0.08 | **0.83** |
| 32k (`32,768`) | `prefix` | 0.583 | 0.92 | 0.50 | **0.33** |
| 64k (`65,536`) | `head_tail` | **0.611** | 0.92 | 0.08 | **0.83** |
| 64k (`65,536`) | `prefix` | **0.444** | 0.92 | 0.08 | **0.33** |

Under `prefix`, any evidence past the first `16,384` tokens is discarded, so
`end` accuracy collapses from **`0.83` to `0.33`** at both `32k` and `64k`
(and at `64k`, `middle` also sits around token `32k` and is lost under both
policies, dropping `prefix` overall accuracy to `0.444` vs `0.611` for
`head_tail`).

### `qwen35` (24 cases, `max_length=32,768`)

| State tokens | Accuracy | State at start | Middle | End | p50 latency |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2k (`2,048`) | 0.708 | 0.88 | 0.75 | 0.50 | 0.9 s |
| 8k (`8,192`) | 0.667 | 0.75 | 0.88 | 0.38 | 3.2 s |
| 32k (`32,768`) | 0.542 | 0.62 | 0.75 | 0.25 | 16.3 s |

## What this means in practice

- **Budget for `6–13 s` prefill at `8k–16k` tokens:** Long states work offline
  within 4.4 GB of unified memory on `lightning`, but raw `8k–16k` causal
  prefill takes `6.0–13.3 s` on 16 GB Apple Silicon (and `32k` takes `~16.3 s`
  on `qwen35`). Keep states under `4,096` tokens (`~1.4 s`, two-way full
  attention) when interactive sub-2 s latency matters.
- **Keep `head_tail` for logs, threads, and chronological records:** When
  headers sit at the top and the triggering event sits at the bottom of a `32k`
  or `64k` payload, `head_tail` preserves both halves; if key facts may be
  buried solely in the middle of a `>16k`-token document, retrieve or extract
  relevant sections first, or set `truncation="error"` to fail closed (`422`)
  rather than score a partial document.
