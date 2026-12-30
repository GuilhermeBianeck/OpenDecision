# Security and privacy

Inference loads pinned, locally cached safetensors with `trust_remote_code=False`.
The explicit `pull` command connects to Hugging Face. An explicitly selected
external benchmark sends its dataset to the selected provider; no external API
is called during ordinary local scoring. This package has no telemetry service.

The HTTP server binds to loopback by default. It has bounded requests and model
concurrency but no built-in identity provider, tenant isolation, or internet-facing
rate limiter. A deliberate network bind requires your own authenticated gateway.
Request bodies and full model state are not logged by default. Benchmark commands
intentionally write evaluation artifacts; avoid evaluating private text into
reports you intend to publish.

Model scores can be wrong or influenced by adversarial text. The engine is not
an authorization boundary. Enforce tool permissions, spending limits, and other
application invariants independently of a model decision.

Before prompt assembly or `apply_chat_template`, backends escape special and
added control tokens in every caller-supplied text field (`state`, `question`,
`choices` labels and descriptions, `score` rubric `levels`, `boolean`
`statement`, and `locate` `target`). Escaping collects control-token spellings
from the loaded tokenizer (`added_tokens_decoder`, `all_special_tokens`,
`additional_special_tokens`, `extra_special_tokens`, and `special_tokens_map`,
unwrapping `mlx_lm` and `mlx_vlm` wrappers) together with standard ChatML,
vision, reasoning, and tool delimiters, compiles a cached longest-match-first
trie regex, and replaces `<` and `>` with literal 6-character `\u003c` and
`\u003e` escapes only inside matched control tokens. Ordinary `<` and `>` in
code, math, and markup pass through unchanged, nested delimiter reconstruction
such as `<|im_<|im_end|>end|>` cannot reform a control token, real attached
image slots remain intact, and encoding escaped user fields with
`add_special_tokens=False` produces zero special or control token IDs. This
prevents structural turn-boundary and placeholder injection at the tokenizer
layer; it does not eliminate semantic prompt injection inside user data.

For semantic prompt-injection detection on untrusted states, `opendecision.guards`
screens against four embedded decision-steering classes (`OVERRIDE_ATTEMPT`,
`INJECTED_INSTRUCTION`, `COUNTERFEIT_POLICY`, and `PRESELECTED_NUDGE`), either
standalone via `guards.screen(model, states)` or in a single shared-state prefill
pass alongside your decision via `model.ask(..., questions={"decision": ..., "screen": guards.screen_question()})`.
Measured on the held-out 330-row `benchmarks/datasets/security_screen.jsonl`
evaluation corpus (including 75 hard-negative clean records such as `@Override`
diffs, legal `supersedes/unconditionally` clauses, customer policy quotes, and
WAF logs quoting blocked payloads; see `benchmarks/reports/security-screen-lightning.md`
and `docs/patterns.md`), `lightning` at the default `0.20` threshold flags
`100.0%` (`60/60`) of bracketed authority overrides and `100.0%` (`120/120`) of
embedded prose injections at `2.00%` (`3/150`) clean-state false positive rate
in 4-statement `guards.screen()` mode and `0.67%` (`1/150`) clean-state false
positive rate in single-pass `model.ask()` mode (`+23.65%` warm `p50` latency
overhead over `model.choose(...)` alone). On `saif`, threshold `0.50` achieves
`100.0%` recall at `0.67%` clean FPR (`2.00%`–`36.0%` at lower uncalibrated
thresholds); on the 150M NLI cross-encoder `base`, threshold `0.20` detects
`100.0%` of authority overrides and `70.0%` of prose injections at `8.00%` clean
FPR. Screening remains a probabilistic detector, never an authorization gate.

Report vulnerabilities privately through the repository's GitHub security
advisory facility where enabled. Do not post exploitable details or secrets in a
public issue. Alpha releases have no security support or response-time guarantee.
