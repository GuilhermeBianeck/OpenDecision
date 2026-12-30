# Images (experimental)

`lightning_vision` reads images in the state. It is the `lightning` checkpoint
(`Ggabc/h2o-lightning-4b-v2.0.6-mlx-4bit`), which ships its own vision tower,
loaded once through `mlx-vlm` on Apple silicon:

```bash
python -m pip install -e '.[vision]'
opendecision pull lightning_vision --device mps   # same files as lightning
opendecision serve --model lightning_vision --image-reread-below 0.80
```

It answers every question type with `lightning`'s Cygnet v2 prompt contract, so
text-only answers match `lightning` to within 0.04 in log-probability. Use
`lightning` for pure text: it caches a shared state across questions and runs
two-way full attention up to 4,096 tokens, whereas `lightning_vision` encodes
each multimodal prompt in full.

## Sending images and named `assets` maps

Up to **eight** PNG, JPEG, GIF or WebP images per request (`MAX_IMAGES = 8`),
20 MiB each, verified by magic bytes. Remote `http://` and `https://` URLs are
always refused with HTTP `422` (`ValueError` in Python) so local inference makes
zero outbound network requests. A text-only backend given images or `assets`
answers `422` and names `lightning_vision`.

Images may be supplied in three ways across `POST /v1/systemone`,
`POST /v1/decisions`, and native calls (`DecisionModel.choose`, `boolean`,
`ask`, `rank`, and `POST /v1/decide`, `/v1/boolean`, `/v1/ask`):

1. **Named top-level `assets` reference map (deduplicated):**
   Map reference keys to `{"type": "image", "format": "png"|"jpg"|"jpeg"|"webp"|"gif", "data_base64": "..."}`
   (also accepting `data` or `url` carrying base64 or a `data:image/...;base64,` URI).
   Reference keys are matched across `state`/`input`, `question`/`instructions`/`statement`,
   and `choices`/`options`/`criteria` (as bare `IMG_1`, `[IMG_1]`, `{{IMG_1}}`,
   `asset:IMG_1`, or `{"type": "asset", "asset": "IMG_1"}`), while leaving dict
   keys and option IDs untouched. Each distinct referenced asset is decoded
   **once** into `[image N]` in order of first appearance, so referencing
   `IMG_1` three times counts as `1` image toward the 8-image budget. Declared
   formats that mismatch magic bytes, unused assets, or dangling `asset:` keys
   are rejected with `422`.

```json
{
  "state": {
    "front": "[IMG_1]",
    "summary": "Compare [IMG_1] with {{IMG_2}}"
  },
  "model": "lightning_vision",
  "assets": {
    "IMG_1": {"type": "image", "format": "png", "data_base64": "iVBORw0..."},
    "IMG_2": {"type": "image", "format": "webp", "data_base64": "UklGR..."}
  },
  "questions": {
    "category": {
      "type": "choice",
      "instructions": "What kind of expense is shown in IMG_1?",
      "criteria": {"meals": "Matches IMG_1", "travel": null, "equipment": null}
    },
    "over_limit": {"type": "noul", "instructions": "The total in IMG_1 is above 50 euros."}
  }
}
```

2. **Inline in `state` or OpenAI `input` blocks:** as a `data:image/...;base64,`
   URI, bare base64, or image parts such as
   `{"type": "input_image", "image_url": "data:..."}` /
   `{"type": "image_url", "image_url": {"url": "data:..."}}`.
3. **Top-level `images` list:** `model.ask(state=..., questions=..., images=[uri])`
   or `model.choose(..., assets={"IMG_1": ...})`.

## `1.64 MP` base budget & `< 0.80` adaptive `3.28 MP` re-read

- **Pass 1 (`1.64 MP`):** Single-image requests downscale images above
  `1,638,400` pixels (`~1,600` image tokens; multi-image requests share a
  `4,915,200`-pixel request budget across up to 8 images so 8-image prompts stay
  within `8,192` tokens and `<= 4.50 GB` Metal memory) and project only the
  final token (`logits_to_keep=1`).
- **Pass 2 (`3.28 MP`, `< 0.80` gate):** On `choice` and `boolean`/`noul`
  decisions with `image_reread_below=0.80` (configurable via
  `DecisionModel(..., image_reread_below=...)` and `--image-reread-below`; `0`
  or `None` disables), if Pass-1 top probability is strictly below `0.80`, at
  least one image exceeds `1,638,400` native pixels, and `opendecision.memory`
  plus `mx.get_active_memory()` confirm safe headroom below the **`4.50 GB`**
  Metal ceiling, the image is re-read once at **`3,276,800` pixels (`3.28 MP`)**
  and the two probability distributions are averaged (`0.5 * (p_1 + p_2)`).
- **Telemetry:** `DecisionResult.metadata["image_reread"]` records `1` (single
  pass), `2` (`3.28 MP` re-read executed, `passes_per_decision == 2`, Pass-2
  tokens added to `reread_input_tokens` and `usage.processed_input_tokens`), or
  `"skipped_memory"` (Pass 2 skipped safely under memory pressure).

## Box questions

A `box` question, or `DecisionModel.locate(state=..., target=..., image=uri)`,
returns where the named thing is in the request's single image:
`[left, top, right, bottom]` as fractions of the image and as pixels of the
original, or `null` when the model gives no usable box. This is the one
question type that generates text, so `usage.output_tokens` is non-zero when a
request carries one.

## Measured (16 GB Apple M5, `v2.0.6` Q4)

On generated pictures, `4.94 MP` (`2600 x 1900`) fine-print receipts and dense
24-tile UI dashboards, and 8-image `assets` requests
(`scripts/image_probe.py`, `scripts/vision_receipt_ui_probe.py`,
`scripts/box_probe.py`; committed reports in
[`benchmarks/reports/vision/`](../benchmarks/reports/vision/)):

| Probe | Budget / Regime | Result | Peak Metal |
| --- | --- | --- | ---: |
| Shape, 24 images (`choice`) | `1.64 MP` (`< 0.80` `3.28 MP`) | **100.0 %** (`24/24`) | `3.87 GB` |
| Colour, 24 images (`choice`) | `1.64 MP` (`< 0.80` `3.28 MP`) | **100.0 %** (`24/24`) | `3.87 GB` |
| Count one to four, 24 images (`score`) | `1.64 MP` | **100.0 %** (`24/24`) | `3.87 GB` |
| "More than N objects", 24 images (`boolean`) | `1.64 MP` (`< 0.80` `3.28 MP`) | **95.8 %** (`23/24`) | `3.87 GB` |
| `4.94 MP` micro-print receipts & UI (`32` decisions) | `v0.2` `1.0 MP` (`1.00` pass) | `43.8 %` (`14/32`, NLL `1.382`) | `3.82 GB` |
| `4.94 MP` micro-print receipts & UI (`32` decisions) | `1.64 MP` single (`1.00` pass) | `50.0 %` (`16/32`, NLL `1.307`) | `3.83 GB` |
| `4.94 MP` micro-print receipts & UI (`32` decisions) | `1.64 MP` + `< 0.80` `3.28 MP` (`1.47` passes) | **59.4 %** (`19/32`, NLL `1.111`, `+15.6 pp` vs `1.0 MP`) | **`4.08 GB`** |
| 8-image `assets` suite (`8` reqs x `8` images, `25` refs -> `8`) | `/v1/systemone` & `/v1/decisions` | **100.0 %** (`16/16`: `8/8` 8-way choice, `8/8` boolean) | **`3.97 GB`** |
| Locating one target among distractors (`box`, 24 scenes) | `generate` (`<= 48` tokens) | all found, mean IoU **0.89** | `4.02 GB` |

Four questions about one `640 x 480` image take `1.88 s` p50 (`3.87 GB` peak).
On `4.94 MP` (`2600 x 1900`) fine-print receipts and dense 24-service UI
dashboards (`8–9 px` typography), raising the base budget from `1.0 MP` to
`1.64 MP` lifts accuracy from `43.8 %` to `50.0 %`, and enabling the `< 0.80`
adaptive `3.28 MP` re-read triggers a second pass on `15/32` (`46.9 %`)
uncertain decisions (`1.47` mean passes), lifting overall accuracy to `59.4 %`
(`87.5 %` on fine-print boolean checks) while keeping peak Metal memory at
**`4.08 GB`** (and **`3.97 GB`** across 8-image `assets` requests), strictly
within the `4.50 GB` 16 GB Apple Silicon budget.
