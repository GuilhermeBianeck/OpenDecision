"""Decision-trained checkpoints, scored with the exact prompt they were trained on.

A general instruction model answers whatever wording it is given; a model
fine-tuned for decisions has learned one prompt, and any other costs accuracy.
This backend reproduces that prompt for the H2O-Lightning family:

* a fixed system turn, then one user turn of ``record:``, ``question:`` and
  ``options:`` lines, each option written ``A) name: description``;
* the chat template with thinking closed, and an empty assistant prefill;
* the answer is the surface-variant ``logsumexp`` distribution over the 255
  trained single-token option labels (``A``–``Z``, ``a``–``z``, 23 Greek
  letters, and 180 trained 2–3 character BPE subwords).

A yes/no statement is a two-option question, ``true`` and ``false``. Prefix
caching, state truncation, the memory guard and the bounded MLX cache are the
general MLX backend's.
"""

from __future__ import annotations

import math
from typing import Any

from opendecision.backends.decoder import WIDE_LABELS
from opendecision.backends.mlx_decoder import MLXDecoderBackend
from opendecision.errors import BackendError

SYSTEM = (
    "You are a decision engine. You read a record and answer one question about it by "
    "choosing exactly one option. Reply with a single letter."
)
SYSTEM_V2 = (
    "You are a calibration engine: given a state, a question and lettered options, "
    "reply with exactly one option letter (no prose, words, punctuation, or explanation)."
)
ASK_V2 = "Answer with exactly one letter:"
PREFILL = ""
STATEMENT_OPTIONS = ("true: the statement holds", "false: it does not")
STATEMENT_OPTIONS_V2 = ("the statement holds", "it does not")
PROMPT_FORMATS = ("record-question-options-v1", "cygnet-trimmed-v2")
# The statement contract has no "unknown" answer; this keeps the triple finite
# while giving it no probability mass.
NO_UNKNOWN = -1e4
# Unlike a general 2B model, this checkpoint uses long states: on the public
# benchmark an 8,192-token context answers 204 of 231 items against 197 at
# 2,048, at a measured 4.46 GB peak.
DEFAULT_MAX_LENGTH = 8192


class DecisionPrompt:
    """The prompt contract the checkpoint was trained on, shared by every runtime.

    Mixed in ahead of a decoder backend, which supplies loading, tokenisation
    and ``_run_group``; this class supplies what the model reads and how its
    answer is read back.
    """

    label_prefix = ""
    prompt_format = "record-question-options-v1"
    PROMPT_METADATA = {
        "prompt_format": "record-question-options-v1",
        "scoring": "next-token surface-variant logsumexp of the option label",
        "statement_options": list(STATEMENT_OPTIONS),
    }

    @property
    def _statement_options(self) -> tuple[str, str]:
        if self.prompt_format == "cygnet-trimmed-v2":
            return STATEMENT_OPTIONS_V2
        return STATEMENT_OPTIONS

    def _question_text(self, question: str, options: list[str]) -> str:
        pool = getattr(self, "labels", WIDE_LABELS)
        if self.prompt_format == "cygnet-trimmed-v2":
            lines = [question.rstrip(), ""]
            lines.extend(f"{pool[i]}. {option}" for i, option in enumerate(options))
            lines.extend(["", ASK_V2])
            return "\n".join(lines)
        lines = [f"{pool[i]}) {option}" for i, option in enumerate(options)]
        return f"question: {question}\noptions:\n" + "\n".join(lines)

    def _candidates(self, request: Any) -> list[str]:
        if self.prompt_format == "cygnet-trimmed-v2":
            return list(request.candidate_texts)
        # v1 trained on "name: description" lines; a bare option repeats its name.
        texts = []
        for choice, text in zip(request.choices, request.candidate_texts):
            label = choice if isinstance(choice, str) else choice.label
            texts.append(text if text != label else f"{label}: {label}")
        return texts

    @staticmethod
    def _prompt_text(
        state: str,
        question: str,
        images: int = 0,
        *,
        prompt_format: str = "record-question-options-v1",
    ) -> str:
        # Images go first in the user turn, one vision slot each.
        slots = "<|vision_start|><|image_pad|><|vision_end|>" * images
        if prompt_format == "cygnet-trimmed-v2":
            user = f"{state.rstrip()}\n\n{question}".strip()
            return (
                f"<|im_start|>system\n{SYSTEM_V2}<|im_end|>\n"
                f"<|im_start|>user\n{slots}{user}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n{PREFILL}"
            )
        return (
            f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{slots}record: {state}\n{question}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{PREFILL}"
        )

    def _render_prompt(self, state: str, question: str, images: int = 0) -> str:
        return self._prompt_text(state, question, images=images, prompt_format=self.prompt_format)

    def _prompt_ids(self, state: str, question: str) -> list[int]:
        return self._encode(self._render_prompt(self._escape(state), self._escape(question)))

    def score_statements(self, requests: list[Any]) -> list[list[float]]:
        """Return [true, unknown, false] log-probabilities; unknown is never chosen."""
        if not requests:
            return []
        with self._lock:
            self.load()
            self._truncated_states = 0
            statement_options = list(self._statement_options)
            results: list[list[float] | None] = [None] * len(requests)
            for state_text, indexes in self._grouped(
                [self._escape(r.state_text) for r in requests]
            ).items():
                suffixes = [
                    self._question_text(self._escape(requests[index].statement), statement_options)
                    for index in indexes
                ]
                self._active_counts = [len(statement_options)] * len(suffixes)
                try:
                    rows = self._guard(lambda: self._run_group(state_text, suffixes))
                finally:
                    self._active_counts = None
                for index, row in zip(indexes, rows):
                    results[index] = [row[0], NO_UNKNOWN, row[1]]
            self._warn_truncation("statements")
            rows = [row for row in results if row is not None]
            if len(rows) != len(requests) or not all(
                math.isfinite(value) for row in rows for value in row
            ):
                raise BackendError("Backend returned missing or non-finite statement scores.")
            return rows


class DecisionMLXBackend(DecisionPrompt, MLXDecoderBackend):
    def __init__(
        self,
        *,
        max_length: int | None = None,
        prompt_format: str = "record-question-options-v1",
        two_way: bool = False,
        **kwargs: Any,
    ):
        if prompt_format not in PROMPT_FORMATS:
            raise BackendError(
                f"prompt_format must be one of {PROMPT_FORMATS}, got {prompt_format!r}."
            )
        self.prompt_format = prompt_format
        super().__init__(
            max_length=DEFAULT_MAX_LENGTH if max_length is None else max_length,
            two_way=two_way,
            **kwargs,
        )

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            **super().metadata,
            **self.PROMPT_METADATA,
            "prompt_format": self.prompt_format,
            "statement_options": list(self._statement_options),
        }
