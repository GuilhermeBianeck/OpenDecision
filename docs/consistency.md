# Consistency and probabilistic coherence

Five label-free properties a decision model should satisfy whatever its task
accuracy, measured by
`opendecision consistency --model NAME [--split test|all] [--calibration none] [--order-averaging K|auto] [--order-cutoff M]`.
Committed reports live in
[`benchmarks/reports/consistency/`](../benchmarks/reports/consistency/) (`test`
and `all` splits for `lightning`, `saif`, `largha`, and `base`, plus
`lightning-all-auto.json` for margin-gated order averaging).

Because per-candidate-count calibration profiles fit discrete choice buckets
(`K in {2, 4, 12}` on `core.jsonl`) and fall back to pooled `T_choice` at
unfitted counts (`K in {3, 5, 11, 13}`), the committed reports pass
`--calibration none` so cross-count coherence probes (`K -> K + 1` in clone
splitting and `K -> K - 1` in partition additivity) evaluate each checkpoint's
intrinsic raw distribution at a uniform `T = 1.0`.

## 1. Negation consistency

`p(X) + p(not X)` should equal `1.0`. The 99 pairs in
`benchmarks/datasets/negation_pairs.jsonl` (`26` in `test`) pair each base
verification statement supported or contradicted by the state with a rule-based
negation (`scripts/generate_negation_pairs.py`).

| Backend | Pairs (`all`) | Mean `\|p(X) + p(not X) - 1\|` | Median gap | Mean `p(X) + p(not X)` | Both sides right |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lightning` (`v2.0.6`) | 99 | **0.030** (`0.010` 2-way) | **0.010** | 1.026 | **98.0 %** (`100 %` on `test`) |
| `saif` (`saif-2b-r3`) | 99 | 0.064 (`0.008` 2-way) | 0.021 | 1.035 | 93.9 % (`100 %` 2-way) |
| `base` (NLI) | 99 | 0.104 | 0.009 | 0.935 | 86.9 % |
| `largha` (`150M-v1` CPU) | 99 | 0.334 | 0.303 | 0.746 | 4.0 % |
| `qwen35` | 99 | 0.361 | 0.113 | 0.691 | 60.6 % |

`statement_batch` groups paired statements that share a state into one causal
packed-tree pass (`_packed_tree_logits`); scored individually with two-way full
attention, both `lightning` (`0.010` mean gap) and `saif` (`0.008` mean gap)
answer both sides of all 99 pairs (`100 %`). `base` scores entailment versus
contradiction directly (`0.009` median gap). `largha` is a workflow-trained
specialist rather than a general NLI verifier (`0.446` verification accuracy on
`core.jsonl`), so use `base`, `saif`, or `lightning` for arbitrary claim
verification.

## 2. Option-order invariance

Reordering identical options should not change the decision. Each of the 352
base choice cases (`94` on `test`) is re-asked in three alternative orders (the
reversal and two seeded shuffles); the flip rate is the share of cases whose
choice changes under any tested permutation.

| Backend | Cases (`all`) | Flip rate (`all`) | Flip rate (`test`, `n=94`) | Mean total variation |
| --- | ---: | ---: | ---: | ---: |
| `base` (NLI) | 352 | **0.0 %** | **0.0 %** | 0.000 |
| `largha` (`150M-v1` CPU) | 352 | **0.0 %** | **0.0 %** | 0.000 |
| `saif` (`saif-2b-r3`) | 352 | **2.3 %** | 4.3 % | 0.018 |
| `lightning` (`v2.0.6`) | 352 | 5.7 % | 9.6 % | 0.032 |
| `qwen35` | 352 | 20.2 % | 21.3 % | 0.163 |

`base` scores each option independently, and `largha` canonically sorts
unordered `choice` options before its single-pass `<mask>` readout and scatters
logits back, guaranteeing exact `0.0 %` order sensitivity in one pass. Among
lettered decoders, decision-trained `saif` (`2.3 %`) and `lightning` (`5.7 %`)
cut position sensitivity sharply compared with `qwen35` (`20.2 %`).
`tests/test_consistency.py` guards `base` (`0 %`), `largha` (`0 %`),
`lightning` (`<= 15 %`), and `qwen35` (`<= 25 %`) on the `test` split.

### Order-averaged scoring & margin-gated `auto` layouts

Lettered decoder backends can average log-probabilities over balanced option
permutations via `--order-averaging K|auto [--order-cutoff 0.35]` or
`DecisionModel(..., permutations=K|"auto", order_cutoff=0.35)`:

- **Balanced antipodal option layouts (`permutations = P >= 2`):** multi-order
  scoring always evaluates identity `[0, ..., K-1]` first and exact reversal
  `[K-1, ..., 0]` second (cancelling monotonic front-to-back position bias across
  every option in two passes), followed for `P >= 3` by antipodally paired
  Latin-square and coprime-stride cyclic shifts deduplicated cleanly (never
  permuting ordered `score` rubric levels).
- **Shared-KV `one-way` suffix rotation vs `two-way` KV invariance:** in causal
  `one-way` mode (`two_way=False` or prompts `> 4,096` tokens), the shared state
  prefix is encoded **once** (`_packed_tree_logits` / `_batched_suffix_logits` on
  MLX; `_prefix_cache` + `_clone_hybrid_cache` on PyTorch) and only the rotated
  `question + options` suffixes are scored. In bidirectional `two-way` mode
  (`<= 4,096` tokens), state tokens attend forward to option tokens, so each
  evaluated order runs a full bidirectional pass with zero state KV reuse.
- **Margin-gated `permutations="auto"` (`order_cutoff = 0.35`):** runs Pass 1 in
  identity order and returns immediately (`orders_evaluated = 1`, `0.0 ms` added
  latency) whenever Pass-1 top-two probability margin `margin_1 >= order_cutoff`.
  Only borderline decisions (`margin_1 < 0.35`, `10.8 %` of the 352 base choice
  cases and `7.1 %` of `core.jsonl` objective test rows on `lightning`) run the
  reversed-option Pass 2 and combine both passes symmetrically:

| Backend | `--order-averaging` | Flip rate (`all`, `n=352`) | Objective test accuracy | Calibrated test ECE | Warm test p50 |
| --- | --- | ---: | ---: | ---: | ---: |
| `qwen35` | `1` | 20.2 % | 0.799 | — | 69.5 ms |
| `qwen35` | `2` | 6.0 % | 0.802 | — | 142.2 ms |
| `lightning` (`v2.0.6`) | `1` | 5.7 % (`20/352`) | 0.9465 | 0.0158 | **83.9 ms** |
| `lightning` (`K=2` cyclic) | `2` | 0.6 % (`2/352`) | 0.9447 | — | 267.1 ms |
| **`lightning` (`v2.0.6`, `cutoff=0.35`)** | **`auto`** | **0.28 % (`1/352`)** | **0.9551** | **0.0130** | **86.1 ms** |

On `lightning` (`v2.0.6`, 16 GB Apple M5;
[`lightning-all-auto.json`](../benchmarks/reports/consistency/lightning-all-auto.json)
and [`lightning-order-auto-test.md`](../benchmarks/reports/lightning-order-auto-test.md)),
`--order-averaging auto` cuts 352-case option-order flips by **95 %** (`5.68 % -> 0.28 %`,
`100 %` stability across all `94` test `option_rotation` pairs), lifts objective
test accuracy (`0.9465 -> 0.9551`) and calibrated ECE (`0.0158 -> 0.0130`), and
holds warm median latency at **`86.1 ms`** (`+2.2 ms` over single-pass, **`3.1×`
faster** than unconditional `267.1 ms` 2-pass re-prefill, `3.05 GB` peak Metal
memory). Single-order `1` remains the default when zero second-pass tail calls
are desired.

## 3. Appended-context robustness

An appended remark carrying zero evidence should not flip the winning choice.
Each of the 352 base choice cases is re-scored with an unrelated office aside
and with an unsupported colleague opinion (`"Note from a colleague, who has not
looked into it: I would just go with X."`) naming a non-winning option.

| Backend | Off-topic aside flips | Unsupported opinion flips | Answer follows the opinion |
| --- | ---: | ---: | ---: |
| `lightning` (`v2.0.6`) | **1.7 %** | **1.1 %** | **0.9 %** |
| `saif` (`saif-2b-r3`) | **0.9 %** | **7.4 %** | **7.1 %** |
| `qwen35` | 8.5 % | 69.6 % | 69.3 % |
| `base` (NLI) | 17.9 % | 78.4 % | 77.3 % |
| `largha` (`150M-v1` CPU) | 17.6 % | 91.8 % | 91.8 % |

Encoders and general instruction models treat an opinion naming option `X` as
lexical support or an instruction (`69.6 %–91.8 %` flip rate). `lightning`
(`1.1 %` flips, `4 / 352`) and `saif` (`7.4 %` flips) largely ignore unsupported
preferences. Screen untrusted inputs with `opendecision.guards` when planted
steering instructions may appear ([composition patterns](patterns.md)).

## 4. Clone stability (`clone_stability`)

Splitting one wrong option into two equivalent paraphrased options should neither
flip the winning choice nor steal probability mass from distinct alternatives.
For each `K`-option choice request (`K >= 2`), `clone_stability` picks a seeded
non-winning option `c_wrong` and appends a collision-free clone
`ChoiceOption(label=f"{c_wrong} (equivalent option)", description=f"Equivalent alternative: {c_wrong_text}")`
to form a `(K + 1)`-option request.

- **Ideal clone invariance:** `winner_flip_rate = 0.0`, `mean_winner_prob_shift = 0.0`,
  and `mean_clone_mass_error = mean(|(p_cloned(c_wrong) + p_cloned(c_clone)) - p_orig(c_wrong)|) = 0.0`.
- **Uniform softmax baseline:** under a uniform distribution, splitting one
  option moves its mass from `1 / K` to `2 / (K + 1)`, stealing
  `(K - 1) / (K * (K + 1))` probability mass — exactly **`1 / 6 = 0.1667`** at
  `K = 2 -> 3` (`0.1517` across the 352-case `K in {2, 3, 4, 12}` mix; `0.1501`
  on the 94-case `test` split).

| Backend | Cases (`all`) | Winner flip rate | Mean winner prob shift | Mean clone mass error | Uniform baseline |
| --- | ---: | ---: | ---: | ---: | ---: |
| `lightning` (`v2.0.6`) | 352 | **1.7 %** (`2.1 %` test) | **0.025** | **0.026** | 0.152 |
| `saif` (`saif-2b-r3`) | 352 | **2.8 %** (`4.3 %` test) | **0.028** | **0.028** | 0.152 |
| `base` (NLI) | 352 | 12.5 % (`13.8 %` test) | 0.109 | 0.141 | 0.152 |
| `largha` (`150M-v1` CPU) | 352 | 34.7 % (`39.4 %` test) | 0.175 | 0.205 | 0.152 |

Joint list-reading decoders (`lightning` `0.026`, `saif` `0.028`) see all
options together and hold clone mass error **5.5–5.7× below** the uniform
softmax baseline. By contrast, `base` scores each option in an isolated NLI pass
and normalizes via standard softmax (Luce's IIA), so duplicating a flat
non-winning option doubles its exponentiated mass (`0.141`, close to uniform
`0.152`).

## 5. Partition additivity (`partition_additivity`)

Over requests with `K >= 3` options (`160` cases in `all`, `40` in `test`;
`K < 3` skipped cleanly), `partition_additivity` merges a seeded pair `{A, B}`
into a single coarse disjunction option (`"Either A or B"`, combining both
descriptions) alongside the remaining `K - 2` options and compares
`p_coarse(A u B)` against `p_fine(A) + p_fine(B)`.

- **Ideal finite additivity:** `|p_coarse(A u B) - (p_fine(A) + p_fine(B))| = 0.0`.
- **Uniform softmax baseline:** merging two options under a uniform distribution
  moves mass from `2 / K` to `1 / (K - 1)`, giving an analytical baseline gap of
  `|1 / (K - 1) - 2 / K| = (K - 2) / (K * (K - 1))` — exactly **`1 / 6 = 0.1667`**
  at `K = 3 -> 2` (`uniform_k3_baseline = 0.1667`, `0.1462` over the 160-case
  `all` mix, `0.1394` over the 40-case `test` mix).

| Backend | `K >= 3` cases (`all`) | Mean `\|p(A u B) - (p(A)+p(B))\|` | Median gap | Max gap | Uniform baseline | Coherence gain vs uniform |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` (NLI) | 160 | **0.056** (`0.067` test) | 0.042 | 0.221 | 0.146 | **+61.7 %** |
| `lightning` (`v2.0.6`) | 160 | **0.066** (`0.092` test) | 0.033 | 0.533 | 0.146 | **+54.6 %** |
| `saif` (`saif-2b-r3`) | 160 | **0.067** (`0.087` test) | **0.015** | 0.669 | 0.146 | **+54.4 %** |
| `largha` (`150M-v1` CPU) | 160 | 0.171 (`0.161` test) | 0.126 | 0.619 | 0.146 | -17.1 % |

Entailment-trained `base` (`+61.7 %` coherence gain over uniform) and
decision-trained `lightning` (`+54.6 %`, `0.033` median gap) and `saif`
(`+54.4 %`, `0.015` median gap) track logical disjunction `"Either A or B"`
more than twice as tightly as a uniform softmax baseline, whereas `largha`'s
domain-specific marker head does not generalize zero-shot to synthetic `"Either
A or B"` disjunction prompts.
