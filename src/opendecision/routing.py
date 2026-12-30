"""Which backend suits which question, and the measurement behind each answer.

Backend choice is the largest single lever in this library and the easiest to
get wrong, because the aliases describe model families rather than tasks. The
same question asked of two backends has swung accuracy from 0.15 to 0.85 and
from 0 of 8 to 6 of 8 in the committed benchmarks. The table below records what
was measured across OSI-licensed checkpoints, so the choice can be made from
evidence instead of intuition.

Figures come from the committed test-split reports
(``benchmarks/reports/*-test*.json``), the 231-item public decision suite
(``benchmarks/reports/public/*.json``), and the consistency reports
(``benchmarks/reports/consistency/*.json``) unless the note says otherwise.
Synthetic rows are correlated: they separate the backends clearly, and they do
not predict accuracy on your own distribution. Measure before relying on one.
"""

from __future__ import annotations

from dataclasses import dataclass

from opendecision.errors import BackendError


@dataclass(frozen=True)
class TaskProfile:
    """A task shape, the backend measured best for it, and why.

    ``portable`` is the best backend that runs anywhere. It differs from
    ``backend`` when the strongest option needs MLX, which is Apple silicon only.
    """

    task: str
    backend: str
    summary: str
    evidence: str
    runners_up: tuple[str, ...] = ()
    portable: str | None = None

    @property
    def portable_backend(self) -> str:
        """The recommendation for a machine without MLX."""
        return self.portable or self.backend

    def describe(self) -> str:
        alternatives = f" Runners-up: {', '.join(self.runners_up)}." if self.runners_up else ""
        elsewhere = f" Off Apple silicon use '{self.portable}'." if self.portable else ""
        return (
            f"{self.task}: use '{self.backend}'. {self.summary} "
            f"{self.evidence}{alternatives}{elsewhere}"
        )


TASKS: dict[str, TaskProfile] = {
    "verification": TaskProfile(
        task="verification",
        backend="lightning",
        summary="Deciding whether a statement is supported by the state.",
        evidence="Verification family (352 statements) and 99-pair negation consistency: "
        "lightning 0.963 accuracy with 0.0100 negation gap (100% both-sides right, 1.14% "
        "opinion flip), base 0.963 (0.104 negation gap, native 3-way NLI unsupported signal, "
        "13.9 ms MPS p50, CPU ONNX exportable), qwen35 0.989 (highest raw slice accuracy, "
        "0.361 negation gap), qwen35_4b 0.983, tiny 0.932, saif 0.898 (0.0076 negation gap, "
        "100% both-sides), smart 0.812, decoder 0.696; largha and multilingual score 0.446 on "
        "zero-shot NLI claim verification, so use base off Apple silicon (or lightning_torch "
        "on >=10 GB CUDA).",
        runners_up=("base", "qwen35", "qwen35_4b", "saif", "lightning_torch", "tiny"),
        portable="base",
    ),
    "relevance": TaskProfile(
        task="relevance",
        backend="multilingual",
        summary="Picking which candidate best matches the state, by topic rather than by "
        "anything stated outright.",
        evidence="Matching 20 headlines to the right one of 15 brands: multilingual 0.85 "
        "top-one (19.6 ms MPS p50, CPU ONNX exportable), qwen35 0.80, base 0.25 scoring the "
        "same choice, base 0.15 scoring each brand as its own rubric. Cross-lingual topic "
        "reranking is what BGE-M3 was trained for.",
        runners_up=("qwen35", "largha"),
    ),
    "ranking": TaskProfile(
        task="ranking",
        backend="saif",
        summary="Ordering every candidate, not just choosing one.",
        evidence="Ranking family NDCG (52 cases): saif 1.000 (35.8 ms p50, 2.31 GB peak), "
        "lightning 0.995 (80.5 ms p50), largha 0.988 (single-pass 25.1 ms PyTorch CPU / "
        "22.6 ms ONNX CPU, 1.37 GB RSS, 0.0% option-order flips), qwen35 0.984, multilingual "
        "0.983 (4.13 GB RSS), decoder 0.982, qwen35_4b 0.942, tiny 0.940, smart 0.926, base "
        "0.867. The top six sit within 52-row noise; largha is the fastest and smallest "
        "single-pass portable ranker.",
        runners_up=("lightning", "largha", "multilingual", "qwen35", "decoder"),
        portable="largha",
    ),
    "rubric": TaskProfile(
        task="rubric",
        backend="lightning",
        summary="Rating the state on ordered levels.",
        evidence="Ordinal family exact level (216 cases): lightning 0.958 (0.991 within one "
        "level, 0.095 expected step error, 80.5 ms p50), saif 0.833 (0.958 within one, 35.8 ms p50), "
        "qwen35_4b 0.769, smart 0.611 (0.898 within one), decoder 0.509, qwen35 0.481, base "
        "0.421, largha 0.398, multilingual 0.370, tiny 0.361. On CUDA GPUs use lightning_torch "
        "(>=10 GB VRAM) or saif_torch (5-10 GB); on CPU use smart.",
        runners_up=("saif", "lightning_torch", "saif_torch", "qwen35_4b", "smart"),
        portable="smart",
    ),
    "policy": TaskProfile(
        task="policy",
        backend="lightning",
        summary="Applying a rule stated in the state to the facts also stated there.",
        evidence="Agent-control family (156 rows) and public multi-step policy suite: saif "
        "1.000 agent-control and 1.000 policy agreement (189/231 public, 35.8 ms p50, 2.31 GB "
        "peak, 0.0076 negation gap, 7.39% opinion flip), lightning 0.987 agent-control and "
        "0.977 policy agreement (208/231 public, 80.2% vs 63.1% hard multi-step tier, 1.14% "
        "opinion flip), qwen35 0.814, qwen35_4b 0.801, base 0.750 (0.909 policy agreement), "
        "multilingual 0.679, tiny 0.635, smart 0.628, largha 0.545 (0.886 policy agreement), "
        "decoder 0.487. On CUDA use lightning_torch or saif_torch; on CPU decompose negated "
        "rules for base (docs/patterns.md).",
        runners_up=("saif", "lightning_torch", "saif_torch", "base", "largha"),
        portable="base",
    ),
    "stated_facts": TaskProfile(
        task="stated_facts",
        backend="decoder",
        summary="Choosing between candidates whose merit is written out in the candidate "
        "text, such as annotations computed by your own code.",
        evidence="Mate-in-one over annotated moves: decoder 6 of 8 from bare notation (+7.7 "
        "Elo in full games) against multilingual 0 of 8 bare (-98.9 Elo) and 8 of 8 only when "
        "the answer appeared verbatim. On structured option criteria across the 231-item "
        "public suite, lightning scores 208/231 (90.0%), saif 189/231 (81.8%), and largha "
        "126/231 (91.7% easy tier in 25.1 ms PyTorch CPU / 22.6 ms ONNX CPU).",
        runners_up=("lightning", "saif", "lightning_torch", "saif_torch", "largha"),
    ),
    "wide_choice": TaskProfile(
        task="wide_choice",
        backend="lightning",
        summary="Many candidates for one question, where a cross-encoder would pay a "
        "forward pass each.",
        evidence="Twelve-option routing across all 156 k=12 test rows (unperturbed 12-row "
        "slice in parentheses): lightning 1.000 (1.000), saif 0.994 (1.000), qwen35_4b 0.814 "
        "(0.833), qwen35 0.756 (0.917), decoder 0.699 (0.917), multilingual 0.506 (0.750), "
        "base 0.436 (0.583), largha 0.365 (0.500, 0.0% order flips in one 25.1 ms CPU / "
        "22.6 ms ONNX pass), tiny 0.244 (0.333). All 255-label decoders and largha score up "
        "to 255 options in one pass; use DecisionModel.choose_wide beyond 255.",
        runners_up=("saif", "lightning_torch", "saif_torch", "decoder", "largha"),
        portable="decoder",
    ),
    "many_questions": TaskProfile(
        task="many_questions",
        backend="decoder",
        summary="Several questions about one state, where the state should be read once.",
        evidence="Thirteen boolean questions over a 1,500-token shared state: decoder 0.88 s, "
        "qwen35 1.02 s, base 4.18 s. Causal decoders reuse one encoded KV prefix across "
        "questions; decision-trained saif (0.9041 test acc, 35.8 ms p50) and lightning "
        "(0.9465 test acc, 80.5 ms p50) run two-way full attention up to 4,096 tokens for "
        "accuracy and switch to shared-prefix caching above 4,096 tokens (or with "
        "two_way=False).",
        runners_up=("saif", "lightning", "qwen35", "saif_torch", "lightning_torch"),
    ),
    "classification": TaskProfile(
        task="classification",
        backend="lightning",
        summary="General labelling of a state into categories.",
        evidence="Objective family (364 rows) and pooled test accuracy (1,158 rows): lightning "
        "0.956 / 0.9465 (0.0158 calibrated ECE, 208/231 public, 80.5 ms p50, 4.21 GB peak, "
        "1.14% opinion flip), saif 0.901 / 0.9041 (189/231 public, 35.8 ms p50, 2.31 GB peak, "
        "7.39% opinion flip), qwen35_4b 0.854 / 0.853, qwen35 0.813 / 0.799, decoder 0.618 / "
        "0.608, multilingual 0.582 / 0.509, base 0.569 / 0.675, smart 0.538 / 0.617, largha "
        "0.489 / 0.470 (126/231 public, 91.7% easy tier, 25.1 ms PyTorch CPU / 22.6 ms ONNX "
        "CPU, 1.37 GB RSS, 0.0% order flips), tiny 0.346 / 0.571; for image states on Apple "
        "silicon use lightning_vision (4.08 GB peak).",
        runners_up=("saif", "lightning_torch", "saif_torch", "largha", "base"),
        portable="largha",
    ),
}


def recommend(task: str) -> TaskProfile:
    """Return the measured recommendation for a task shape."""
    profile = TASKS.get(task)
    if profile is None:
        raise BackendError(
            f"Unknown task {task!r}. Choose one of: {', '.join(sorted(TASKS))}. "
            "Run 'opendecision tasks' for the measurements behind each."
        )
    return profile


def profiles() -> list[TaskProfile]:
    """Every task profile, in a stable order."""
    return [TASKS[key] for key in sorted(TASKS)]
