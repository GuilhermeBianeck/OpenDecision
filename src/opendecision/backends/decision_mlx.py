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

from opendecision.backends.decoder import (
    DECISION_ASK_SAIF_V1 as ASK_SAIF_V1,
)
from opendecision.backends.decoder import (
    DECISION_ASK_V2 as ASK_V2,
)
from opendecision.backends.decoder import (
    DECISION_NO_UNKNOWN as NO_UNKNOWN,
)
from opendecision.backends.decoder import (
    DECISION_PREFILL as PREFILL,
)
from opendecision.backends.decoder import (
    DECISION_PROMPT_FORMATS as PROMPT_FORMATS,
)
from opendecision.backends.decoder import (
    DECISION_STATEMENT_OPTIONS_SAIF_V1 as STATEMENT_OPTIONS_SAIF_V1,
)
from opendecision.backends.decoder import (
    DECISION_STATEMENT_OPTIONS_V1 as STATEMENT_OPTIONS,
)
from opendecision.backends.decoder import (
    DECISION_STATEMENT_OPTIONS_V2 as STATEMENT_OPTIONS_V2,
)
from opendecision.backends.decoder import (
    DECISION_SYSTEM_SAIF_V1 as SYSTEM_SAIF_V1,
)
from opendecision.backends.decoder import (
    DECISION_SYSTEM_V1 as SYSTEM,
)
from opendecision.backends.decoder import (
    DECISION_SYSTEM_V2 as SYSTEM_V2,
)
from opendecision.backends.decoder import (
    DEFAULT_ORDER_CUTOFF,
    DEFAULT_REREAD_MAX_TOKENS,
    HEADER_READ_AGAIN,
    SAIF_WIDE_LABELS,
    WIDE_LABELS,
    OrderAveraging,
    decision_candidate_texts,
    decision_request_state_text,
    decision_statement_options,
    decision_statement_spec,
)
from opendecision.backends.mlx_decoder import MLXDecoderBackend
from opendecision.errors import BackendError

__all__ = [
    "ASK_SAIF_V1",
    "ASK_V2",
    "DEFAULT_MAX_LENGTH",
    "DecisionMLXBackend",
    "DecisionPrompt",
    "HEADER_READ_AGAIN",
    "NO_UNKNOWN",
    "PREFILL",
    "PROMPT_FORMATS",
    "SAIF_WIDE_LABELS",
    "STATEMENT_OPTIONS",
    "STATEMENT_OPTIONS_SAIF_V1",
    "STATEMENT_OPTIONS_V2",
    "SYSTEM",
    "SYSTEM_SAIF_V1",
    "SYSTEM_V2",
    "WIDE_LABELS",
]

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
        return decision_statement_options(self.prompt_format)

    def _question_text(self, question: str, options: list[str]) -> str:
        pool = getattr(self, "labels", WIDE_LABELS)
        if self.prompt_format == "saif-di-v1":
            lines = ["Question:", question.strip(), "", "Options:"]
            lines.extend(f"{pool[i]}: {option}" for i, option in enumerate(options))
            lines.extend(["", ASK_SAIF_V1])
            return "\n".join(lines)
        if self.prompt_format == "cygnet-trimmed-v2":
            lines = [question.strip(), ""]
            lines.extend(f"{pool[i]}. {option}" for i, option in enumerate(options))
            lines.extend(["", ASK_V2])
            return "\n".join(lines)
        lines = [f"{pool[i]}) {option}" for i, option in enumerate(options)]
        return f"question: {question}\noptions:\n" + "\n".join(lines)

    def _request_state_text(self, request: Any) -> str:
        return decision_request_state_text(request, self.prompt_format)

    def _candidates(self, request: Any) -> list[str]:
        return decision_candidate_texts(request, self.prompt_format)

    @staticmethod
    def _prompt_text(
        state: str,
        question: str,
        images: int = 0,
        *,
        prompt_format: str = "record-question-options-v1",
        reread: bool = False,
    ) -> str:
        # Images go first in the user turn, one vision slot each.
        slots = "<|vision_start|><|image_pad|><|vision_end|>" * images
        if prompt_format == "saif-di-v1":
            trimmed = state.strip()
            body = "(empty)" if not trimmed or trimmed in ("{}", "[]") else trimmed
            user = f"State:\n{body}\n\n{question}".strip()
            if reread:
                user = f"{user}{HEADER_READ_AGAIN}{user}"
            return (
                f"<|im_start|>system\n{SYSTEM_SAIF_V1}<|im_end|>\n"
                f"<|im_start|>user\n{slots}{user}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n{PREFILL}"
            )
        if prompt_format == "cygnet-trimmed-v2":
            user = f"{state.strip()}\n\n{question}".strip()
            if reread:
                user = f"{user}{HEADER_READ_AGAIN}{user}"
            return (
                f"<|im_start|>system\n{SYSTEM_V2}<|im_end|>\n"
                f"<|im_start|>user\n{slots}{user}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n\n</think>\n\n{PREFILL}"
            )
        user = f"record: {state}\n{question}"
        if reread:
            user = f"{user}{HEADER_READ_AGAIN}{user}"
        return (
            f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
            f"<|im_start|>user\n{slots}{user}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n{PREFILL}"
        )

    def _render_prompt(
        self, state: str, question: str, images: int = 0, *, reread: bool = False
    ) -> str:
        return self._prompt_text(
            state,
            question,
            images=images,
            prompt_format=self.prompt_format,
            reread=reread,
        )

    def _prompt_ids(self, state: str, question: str, *, reread: bool = False) -> list[int]:
        return self._encode(
            self._render_prompt(self._escape(state), self._escape(question), reread=reread)
        )

    def score_statements(self, requests: list[Any]) -> list[list[float]]:
        """Return [true, unknown, false] log-probabilities; unknown is never chosen."""
        if not requests:
            return []
        with self._lock:
            self.load()
            self._truncated_states = 0
            self._last_statement_truncated = [False] * len(requests)
            self._last_statement_passes = [1] * len(requests)
            self._last_statement_reread_tokens = [0] * len(requests)
            results: list[list[float] | None] = [None] * len(requests)
            for (state_text, mode), indexes in self._grouped_requests(requests).items():
                specs = [
                    decision_statement_spec(requests[index], self.prompt_format, self._escape)
                    for index in indexes
                ]
                suffixes = [self._question_text(q, opts) for q, opts, _ in specs]
                self._active_counts = [len(opts) for _, opts, _ in specs]
                self._active_reread_eligible = [
                    self.reread_below is not None and not getattr(requests[index], "images", None)
                    for index in indexes
                ]
                self._active_truncation = mode
                self._group_truncated = False
                self._group_passes = [1] * len(suffixes)
                self._group_reread_tokens = [0] * len(suffixes)
                self._group_prompt_tokens = [0] * len(suffixes)
                self._share_prefix = len(indexes) > 1
                try:
                    rows = self._guard(lambda: self._run_group(state_text, suffixes))
                finally:
                    self._active_counts = None
                    self._active_reread_eligible = None
                    self._active_truncation = None
                    self._share_prefix = False
                    self._clear_group_runtime_state()
                group_was_truncated = self._group_truncated
                group_passes = list(self._group_passes)
                group_reread_tokens = list(self._group_reread_tokens)
                for pos, (index, row, (_, _, true_first)) in enumerate(zip(indexes, rows, specs)):
                    self._last_statement_truncated[index] = group_was_truncated
                    self._last_statement_passes[index] = (
                        group_passes[pos] if pos < len(group_passes) else 1
                    )
                    self._last_statement_reread_tokens[index] = (
                        group_reread_tokens[pos] if pos < len(group_reread_tokens) else 0
                    )
                    results[index] = (
                        [row[0], NO_UNKNOWN, row[1]] if true_first else [row[1], NO_UNKNOWN, row[0]]
                    )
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
        permutations: OrderAveraging = 1,
        order_cutoff: float | None = DEFAULT_ORDER_CUTOFF,
        two_way: bool = False,
        reread_below: float | None = None,
        reread_max_tokens: int | None = DEFAULT_REREAD_MAX_TOKENS,
        **kwargs: Any,
    ):
        if prompt_format not in PROMPT_FORMATS:
            raise BackendError(
                f"prompt_format must be one of {PROMPT_FORMATS}, got {prompt_format!r}."
            )
        self.prompt_format = prompt_format
        super().__init__(
            max_length=DEFAULT_MAX_LENGTH if max_length is None else max_length,
            permutations=permutations,
            order_cutoff=order_cutoff,
            two_way=two_way,
            prompt_format=prompt_format,
            reread_below=reread_below,
            reread_max_tokens=reread_max_tokens,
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
