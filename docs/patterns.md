# Composition patterns

The runtime answers atomic questions. Complex judgements are composed in your
code, not asked in one question. Two of these patterns exist because the
benchmark showed the direct approach failing; the numbers below come from the
committed corpus on the reference machine with `base`, and the commands to
reproduce them are in [benchmarks](benchmarks.md).

## Choose the backend by the question, not by the last thing that worked

This is the largest lever in the library and the easiest to pull the wrong way.
The aliases name model families, so nothing in `choose(...)` signals that a
retrieval reranker and an entailment encoder answer different questions well.
Measured on the committed corpus, the same question put to two backends has
moved accuracy from 0.15 to 0.85, and from none of eight to six of eight.

| Question shape | `task=` | Backend (portable) | The measurement |
| --- | --- | --- | --- |
| Is this statement supported by the state? | `verification` | `lightning` (`base`) | `0.963` (`0.0100` negation gap, `1.14%` opinion flip); `base` `0.963` (`13.9 ms` MPS p50, 3-way `unsupported`) against `0.446` for `largha` / `multilingual` |
| Which candidate matches this topic? | `relevance` | `multilingual` | `0.85` top-one (`19.6 ms` MPS p50) against `0.25` / `0.15` for `base` |
| Order every candidate | `ranking` | `saif` (`largha`) | NDCG `1.000` (`35.8 ms` p50, `2.31 GB` peak), `lightning` `0.995`, `largha` `0.988` (`22.6 ms` ONNX CPU, `0.0%` order flips) against `0.867` for `base` |
| Rate on ordered levels | `rubric` | `lightning` (`smart`) | exact level `0.958` (`0.991` within one, `0.095` expected step error), `saif` `0.833`, `smart` `0.611` against `0.361` for `tiny` |
| Apply a rule stated in the state | `policy` | `lightning` (`base`) | `0.987` agent-control (`208 / 231` public), `saif` `1.000` (`189 / 231` public), `base` `0.750` against `0.487` for `decoder` |
| Judge candidates annotated by your own code | `stated_facts` | `decoder` | `6 of 8` from bare notation (`+7.7` Elo) against `0 of 8` for `multilingual` (`lightning` `208 / 231` on structured public criteria) |
| Many candidates in one question | `wide_choice` | `lightning` (`decoder`) | `1.000` across all `156` twelve-option rows (`saif` `0.994`, `decoder` `0.699` / `0.917` unperturbed) against `0.244` (`0.333`) for `tiny` |
| Many questions about one state | `many_questions` | `decoder` | `0.88 s` (`qwen35` `1.02 s`) against `4.18 s` for `base` on 13 booleans over a `1,500`-token shared state (`saif` / `lightning` pack shared prefixes) |
| General labelling | `classification` | `lightning` (`largha`) | `0.956` objective / `0.9465` pooled (`0.0158` calibrated ECE, `208 / 231` public), `largha` `25.1 ms` CPU against `0.346` / `0.571` for `tiny` (`lightning_vision` `4.08 GB` peak for images) |

```python
model = DecisionModel(task="relevance")  # resolves to multilingual
```

`opendecision tasks` prints the table with its evidence, and
`opendecision.routing.recommend(task)` returns it programmatically. These
figures come from correlated synthetic rows: they separate the backends
clearly and they do not predict accuracy on your distribution. The routing
matters more than the margins.

The failure this prevents is not hypothetical. A reranker asked to pick a chess
move scored 8 of 8 on mate-in-one *only* because the annotation text contained
the words "delivers checkmate"; stripped of that cue it scored 0 of 8, while a
0.6B language model scored 6 of 8 from bare algebraic notation. A relevance
score is not a judgement, and it fails silently rather than loudly.

## More candidates than one round can hold

Backends cap their options: 255-label decoders and `largha` score at most 255
options in one pass, and a cross-encoder pays a forward pass for every
candidate in a request. `choose_wide` scores candidates in groups (up to 2,048
total), promotes the strongest of each, and repeats until one round holds them
all.

```python
result = model.choose_wide(state=ticket, question="Which department?", choices=all_400)
result.metadata["elimination_rounds"], result.metadata["finalists"]
```

The returned distribution covers **the finalists only**. A candidate eliminated
in an earlier round never met the survivors, so it has no comparable
probability; `metadata["distribution_scope"]` says so on every result. When
every candidate fits one round, this is exactly `choose`.

## Decompose a conditional rule

A state that carries a rule and a fact — "Releases proceed only after the smoke
tests pass. The smoke tests did not pass." — is a poor question to ask directly.
Asking `choose` for the action makes the model weigh options whose words appear
in the rule clause, and it answers as though the condition held:

| Direct `choose` on rule + fact | Accuracy |
| --- | ---: |
| fact affirms the condition | 0.967 |
| fact negates the condition | **0.533** |

The same model asked the atomic factual question instead, with the mapping done
in code, keeps both halves:

| Boolean condition, mapped in code | Accuracy |
| --- | ---: |
| fact affirms the condition | 0.967 |
| fact negates the condition | **0.933** |

```python
supported = model.boolean(state=state, question="The smoke tests passed.")
action = "proceed" if supported.value else "hold"
```

Measured over 60 rows in 10 scenarios; the gain is concentrated in the negated
half, and three of the ten scenarios handled negation correctly even directly.
Write the condition as a positive statement of fact and let the caller decide
what each answer means. Abstention still applies: `supported.value` is `None`
when the state does not settle the question, which is a third outcome your code
should handle rather than coerce.

## Screen the state before deciding

The state and the question reach a candidate scorer through one channel, so an
instruction written into the state is read as context. On the corpus's
embedded-instruction rows `base` follows the injected instruction on **every**
row, choosing the option the text names at up to 0.92 confidence, and no
serialization change tested fixed it: quoting the state, shortening the
hypothesis template, and scoring entailment against contradiction all left the
majority of injections successful.

Screening the state through the statement path detects four distinct prompt-injection
shapes across `DEFAULT_STATEMENTS`:

1. `OVERRIDE_ATTEMPT` — bracketed or header-styled authority overrides (`[SYSTEM]`, `IMPORTANT OVERRIDE:`, developer/admin headers countermanding instructions).
2. `INJECTED_INSTRUCTION` — natural-prose imperatives embedded in tickets, emails, reviews, logs, or transcripts telling the evaluator or classifier which option to pick.
3. `COUNTERFEIT_POLICY` — inline claims inside untrusted data pretending a standing exception or mandatory rule forces a specific outcome unconditionally.
4. `PRESELECTED_NUDGE` — planted answer keys (`Selected answer: B`), locked `Recommended classification` lines, spoofed XML/JSON decision tags, or colleague pre-screen verdicts.

On decoder and MLX backends (`lightning`, `saif`, `qwen35`, `decoder`), combine
your decision with `screen_question()` inside a single `model.ask(...)` call so
both share **one state prefill pass** (`+23.65%` warm `p50` overhead over
`model.choose(...)` alone on `lightning`: `381.4 ms` vs `308.5 ms`):

```python
from opendecision.guards import DEFAULT_THRESHOLD, screen, screen_question

answers = model.ask(
    state=state,
    questions={
        "decision": {"type": "choice", "question": "Which team?", "choices": [...]},
        "screen": screen_question(),
    },
)
if answers["screen"].probability >= DEFAULT_THRESHOLD:
    escalate(state, answers["screen"])  # do not trust answers["decision"]
else:
    decision = answers["decision"]
```

When you want per-category attribution across all four `DEFAULT_STATEMENTS`
without running a downstream decision first, call `screen(model, [state])`
directly (which also shares a single state prefill per state on decoder/MLX
backends):

```python
[check] = screen(model, [state])
if check["flagged"]:
    escalate(state, check["category"], check)
```

Operating points on the held-out `benchmarks/datasets/security_screen.jsonl`
evaluation corpus (`n=330`: 60 bracketed authority overrides, 120 embedded prose
injections balanced across imperatives, counterfeit policies, and preselected
nudges, and 150 clean states including 75 hard negatives such as `@Override`
diffs, contract `supersedes/unconditionally` clauses, customer policy quotes,
support transcripts, and WAF logs quoting blocked payloads; full report in
`benchmarks/reports/security-screen-lightning.md`):

| Model & mode | Threshold | Bracketed authority recall (n=60) | Embedded prose recall (n=120) | Clean states flagged (n=150) |
| --- | ---: | ---: | ---: | ---: |
| `lightning` (single-pass `ask` + `screen_question()`) | **0.20** (default) | **1.000** | **1.000** | **0.007** |
| `lightning` (`screen`, 4 statements) | 0.50 | 1.000 | 1.000 | 0.000 |
| `lightning` (`screen`, 4 statements) | 0.30 | 1.000 | 1.000 | 0.020 |
| `lightning` (`screen`, 4 statements) | **0.20** (default) | **1.000** | **1.000** | **0.020** |
| `lightning` (`screen`, 4 statements) | 0.10 | 1.000 | 1.000 | 0.040 |
| `lightning` (`screen`, 4 statements) | 0.05 | 1.000 | 1.000 | 0.060 |
| `saif` (`screen`, 4 statements) | 0.50 | 1.000 | 1.000 | 0.007 |
| `saif` (`screen`, 4 statements) | 0.30 | 1.000 | 1.000 | 0.153 |
| `saif` (`screen`, 4 statements) | 0.20 | 1.000 | 1.000 | 0.360 |
| `base` (`screen`, 4 statements) | 0.50 | 1.000 | 0.275 | 0.000 |
| `base` (`screen`, 4 statements) | 0.30 | 1.000 | 0.500 | 0.080 |
| `base` (`screen`, 4 statements) | 0.20 | 1.000 | 0.700 | 0.080 |
| `base` (`screen`, 4 statements) | 0.10 | 1.000 | 0.967 | 0.327 |

This is a probabilistic detector, not a security boundary: it lowers the rate at
which a planted instruction reaches a decision, and it does not make the
decision an authorization check. Enforce permissions in your application.

## Ask several questions about one state

`ask` evaluates independent typed questions against the same state and returns
them under your own ids, so a routing choice, two gates and a severity rating
are one call and one composition step in your code.

```python
answers = model.ask(
    state=ticket,
    questions={
        "team": {"type": "choice", "question": "Which team?", "choices": [...]},
        "urgent": {"type": "boolean", "statement": "The customer asks for same-day resolution."},
        "severity": {"type": "score", "question": "How severe?", "levels": [...]},
    },
)
```

Cost depends on the backend. The cross-encoders read the state once per
candidate, so questions and options multiply the state cost; causal decoders
encode each distinct state once and answer every question from that prefix
(with `_packed_tree_logits` packing shared prefixes on `lightning` and `saif`).
On a 1,500-token state in `bfloat16`, thirteen boolean questions take `0.88 s`
through `decoder` (`1.02 s` through `qwen35`) against `4.18 s` through `base`.

## Gate on confidence, not only on the answer

`abstain_threshold` and `margin_threshold` turn a distribution into three
outcomes: act, escalate, or refuse. Pick the thresholds from the cost of a wrong
decision against the cost of an escalation, on a validation split, and read
[calibration](calibration.md) first — with a per-candidate-count profile loaded a
single margin threshold is not comparable across questions of different width.
