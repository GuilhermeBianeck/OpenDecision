# Ecosystem wire formats: `POST /v1/systemone` and `POST /v1/decisions`

Typed-decision runtimes and gateways have converged on two wire shapes: the
shared `POST /v1/systemone` format and OpenAI's `POST /v1/decisions` format.
OpenDecision serves both next to its native API, so programs written against
either contract can point at a local server unchanged. Every question is
translated into the equivalent native question and answered by one `ask` call
over the shared context, inheriting the same backends, calibration profiles,
explicit fallback options, and routing as the native API.

## Request

```json
{
  "state": "I have been trying to connect my Stripe account for 3 days.",
  "model": "any-name",
  "questions": {
    "department": {
      "type": "choice",
      "instructions": "Which team should handle this?",
      "criteria": {
        "billing": "Charges, refunds and invoices",
        "integrations": {"what": "Connecting third-party accounts", "not_for": "Login problems"},
        "sales": null
      }
    },
    "frustration": {
      "type": "score",
      "instructions": "How frustrated does the customer appear?",
      "criteria": ["calm", "irritated", "angry"]
    },
    "is_urgent": {
      "type": "noul",
      "instructions": "The message conveys urgency.",
      "criteria": {"true": "a deadline or a blocked business is named"}
    }
  }
}
```

- `state` is text, a record, or a list of texts, exactly as in the native API.
- `model` is accepted as given; the response names the checkpoint that answered.
- `choice` picks one option. `criteria` maps each option name to a description,
  or `null` for none; optional `fallback` and `idk_cutoff` select the named
  fallback option when renormalized non-fallback top probability falls below
  `idk_cutoff`.
- `score` rates on ordered levels, lowest first.
- `noul` is a statement; the answer is the probability that it is true.
  Optional `criteria.true` and `criteria.false` spell out the boundary.

`instructions`, option descriptions and score levels may be any JSON value.
Records render as `key: value` lines in your key order and lists as `- item`
lines, so a rubric written as `{"what", "not_for", "examples"}` reaches the
model with its field names.

## Response

```json
{
  "model": "mlx-community/Qwen3.5-2B-4bit",
  "answers": {
    "department": {"type": "choice", "choice": "integrations",
                   "probabilities": {"billing": 0.19, "integrations": 0.74, "sales": 0.08},
                   "confidence": 0.55},
    "frustration": {"type": "score", "score": 1.19, "legend": {"0": "calm", "1": "irritated", "2": "angry"},
                    "probabilities": {"0": 0.06, "1": 0.68, "2": 0.25}, "confidence": 0.43},
    "is_urgent": {"type": "noul", "noul": 0.56}
  },
  "usage": {"input_tokens": 78, "processed_input_tokens": 78, "output_tokens": 0}
}
```

This is the `qwen35` backend's actual answer to the request above, rounded to
two places.

Answers come back under the question keys, in request order. `confidence` is
the margin between the two most probable answers. The shared format has no
abstention, so the most probable option is always reported; use the native
`/v1/ask` when you want abstention thresholds or raw scores.

`usage.input_tokens` counts the rendered state once plus each instruction,
option and level, with the checkpoint's own tokenizer. `usage.processed_input_tokens`
equals `usage.input_tokens` on single-pass decisions and includes additional
prompt tokens whenever conditional prefill re-reading (`--reread-below`),
adaptive image re-reading (`--image-reread-below`), or multi-order option
averaging (`--order-averaging`) runs. `output_tokens` is always zero (except
for experimental `box` questions): answers are read off prefill forward passes
and no text is generated.

## Limits and errors

| Limit | Value |
| --- | --- |
| Options per `choice` | 2–255 |
| Levels per `score` | 2–10 |
| JSON nesting | 64 levels |
| Numbers | finite only |
| Body | 32 MiB, before and after decompression |
| `Content-Encoding` | one layer of `gzip`, `x-gzip` or `zstd` |

| Status | Meaning |
| --- | --- |
| 400 | The body is not JSON, or its compression is corrupt or truncated. |
| 413 | The body is over 32 MiB, before or after decompression. |
| 415 | The body is not `application/json`, or uses an unknown or stacked encoding. |
| 422 | Valid JSON that breaks a limit or the schema. |
| 429 | Every inference slot is busy; retry after the `Retry-After` interval. |

`zstd` bodies need Python 3.14 or the `zstandard` package on the server.

## Images

With the `lightning_vision` backend, `state` may contain images, the request
may carry a top-level `images` list or a named `assets` reference map (up to 8
deduplicated offline images referenced via `[REF]`, `{{REF}}`, `asset:REF`, or
`{"type": "asset", "asset": "REF"}`), and the experimental `box` question
locates something in the request's one image. See [images](images.md).

## OpenAI Decisions format: `POST /v1/decisions`

`POST /v1/decisions` accepts OpenAI's Decisions envelope (`model`, `input`, and
an ordered `questions` array of `predicate`, `choice`, and `score` questions)
under the exact same `32 MiB`, `gzip`/`zstd`, `64`-level nesting, finite-number,
and `400`/`413`/`415`/`422`/`429` guards as `/v1/systemone`.

```json
{
  "model": "gpt-6-luna",
  "input": "Customer card was charged twice for invoice #778.",
  "questions": [
    {"id": "is_urgent", "type": "predicate", "statement": "A duplicate charge occurred."},
    {
      "id": "team",
      "type": "choice",
      "question": "Which team should own this?",
      "options": [
        {"id": "billing", "description": "Charges, refunds and invoices"},
        {"id": "technical", "description": "Product and API bugs"},
        {"id": "triage", "is_fallback": true}
      ],
      "idk_cutoff": 0.75
    },
    {"id": "severity", "type": "score", "question": "Impact?", "levels": ["low", "medium", "high"]}
  ]
}
```

- `input` may be plain text, a structured JSON object/array, or OpenAI content
  blocks (`input_text` / `text`, inline base64 `data:image/...;base64,...`
  `input_image` / `image_url` blocks, and named `asset` blocks resolved against
  an optional top-level `assets` map). Remote `http://` and `https://` image
  URLs are never fetched and return HTTP `422`.
- Question `id`s are optional and default to `"0"`, `"1"`, ...; duplicate IDs
  are rejected with `422`.
- Responses return `{"id": "dec_...", "object": "decision", "model": ..., "answers": [...], "usage": {"input_tokens": ..., "processed_input_tokens": ..., "output_tokens": 0, "total_tokens": ..., "output_tokens_details": {"reasoning_tokens": 0}}}`.

## Clients

```python
from opendecision import DecisionModel
from opendecision.client import Client

DecisionModel("auto").systemone(request)  # /v1/systemone in process
DecisionModel("auto").decisions(openai_request)  # /v1/decisions in process
Client("http://127.0.0.1:8042").systemone(request)
Client("http://127.0.0.1:8042").decisions(openai_request)
```

```ts
import {OpenDecision} from "@opendecision/client";
const client = new OpenDecision();
const s1 = await client.systemone(request);
const dec = await client.decisions(openaiRequest);
```

The Python client gzip-compresses bodies over 64 KiB.
