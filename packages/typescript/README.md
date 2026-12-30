# @opendecision/client

Typed, dependency-free HTTP client for OpenDecision's local server. Requires Node 20+ or a modern browser with `fetch`. This alpha package is built from source; registry publication is a separate release step.

```sh
cd packages/typescript
npm ci
npm run build
npm test
```

Install from the `v0.3.0` GitHub Release tarball with `npm install https://github.com/GuilhermeBianeck/OpenDecision/releases/download/v0.3.0/opendecision-client-0.3.0.tgz`, or from a local checkout using `npm install /absolute/path/to/OpenDecision/packages/typescript`. Start a server with `opendecision serve` after downloading its model (`opendecision pull largha --device cpu` or `opendecision pull lightning --device mps`).

```ts
import {OpenDecision, OpenDecisionHTTPError} from "@opendecision/client";

const client = new OpenDecision({baseUrl: "http://127.0.0.1:8042", timeoutMs: 30_000});
const result = await client.choose({
  state: "The customer's card was charged twice.",
  question: "Which team?",
  choices: ["billing", "technical", "other"],
  abstain_threshold: 0.8,
});
console.log(result.choice); // null when abstained
console.log(result.normalized_probabilities);
console.log(result.calibrated_probabilities); // null unless the server loaded a profile
```

Methods: `health()`, `models()`, `choose(request)`, `chooseBatch(requests)`, `boolean(request)`, `score(request)`, `ask(request)`, `rank(request)`, `multiLabel(request)`, `systemone(request)`, and `decisions(request)`. The server accepts at most 64 batch requests, 128 labels or questions per state, and a total request body up to 1 MiB (`32 MiB` on `/v1/systemone` and `/v1/decisions`).

`systemone(request)` sends the shared `/v1/systemone` decision format (`choice`, `score` and `noul` questions under your own keys), and `decisions(request)` sends OpenAI's `/v1/decisions` format (`model`, `input`, and `predicate`, `choice`, `score` questions returning `usage.output_tokens = 0` and `usage.output_tokens_details.reasoning_tokens = 0`; inline base64 `data:image/...` blocks only, no remote URL fetches). Both routes accept bodies up to 32 MiB. See [the format reference](../../docs/systemone.md).

`ask(request)` sends independent typed questions (`{type: "choice" | "boolean" | "score", ...}`) about one `state` under your own ids and returns a record of answers discriminated by `type`. A full inference queue returns HTTP 429 with `Retry-After: 1`.

HTTP failures throw `OpenDecisionHTTPError` with `.status` and `.body`. Timeouts throw `OpenDecisionTimeoutError`; the default is 30 seconds, including response body reading. The client does not retry automatically. Returned TypeScript types describe the server contract; arbitrary responses are not runtime schema-validated.

`state` may be a string, a record (`Record<string, unknown>`, rendered as `key: value` lines in your field order), or a list of strings. Each entry of `choices` may be a bare label or a `ChoiceOption` with `description`, `not_for`, and `examples`; results are keyed by `label`.

`score(request)` rates the state on ordered `levels` (2–10 descriptions, lowest first) and returns `level` (most probable index or null when abstained), `legend`, the distribution keyed by level index, and `score`, the probability-weighted index.

`BooleanResult.method` is `"statement"` when the server's model scores the statement directly against the state; `unsupported` is then the probability that the state settles neither way, and `unsupported_threshold` abstains above it. Servers whose model lacks statement scoring return `"binary_choice"`, `unsupported: null`, and reject `unsupported_threshold` with HTTP 422. `health()` reports `supports_statements`.

`confidence` is the top-two probability margin. `probabilities` contains calibrated scores only when the server has a matching calibration profile; otherwise it equals `normalized_probabilities`. Neither field is an automatic guarantee of correctness. `BooleanResult.probability` is the yes probability even after abstention.

The server binds to loopback by default, has no authentication, and sends no prompts to external services. Browser use across origins requires a reverse proxy or an explicit CORS policy configured by your application; the default server does not grant cross-origin access.

MIT license. See [the repository](https://github.com/GuilhermeBianeck/OpenDecision) for the Python SDK and model licensing information.
