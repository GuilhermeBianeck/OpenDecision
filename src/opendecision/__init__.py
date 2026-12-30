"""OpenDecision: local finite-choice scoring with explicit uncertainty."""

from .api import DecisionModel
from .calibration import CalibrationProfile, fit_ltt_cutoff, fit_temperature
from .decisions_openai import OpenAIDecisionsRequest, OpenAIDecisionsResponse
from .errors import CalibrationError, InputTooLongError
from .schemas import (
    MAX_STATE_CHARACTERS,
    MAX_STRICT_STATE_CHARACTERS,
    BooleanQuestion,
    BooleanResult,
    BoxResult,
    ChoiceOption,
    ChoiceQuestion,
    DecisionRequest,
    DecisionResult,
    ImageAsset,
    QuestionsRequest,
    RankedChoice,
    RankingResult,
    ScoreQuestion,
    ScoreRequest,
    ScoreResult,
    StatementRequest,
    TruncationMode,
)

__version__ = "0.3.0"
__all__ = [
    "DecisionModel",
    "ChoiceOption",
    "DecisionRequest",
    "DecisionResult",
    "ImageAsset",
    "BooleanResult",
    "BoxResult",
    "RankedChoice",
    "RankingResult",
    "ChoiceQuestion",
    "BooleanQuestion",
    "ScoreQuestion",
    "QuestionsRequest",
    "OpenAIDecisionsRequest",
    "OpenAIDecisionsResponse",
    "ScoreRequest",
    "ScoreResult",
    "StatementRequest",
    "TruncationMode",
    "MAX_STATE_CHARACTERS",
    "MAX_STRICT_STATE_CHARACTERS",
    "CalibrationError",
    "InputTooLongError",
    "CalibrationProfile",
    "fit_ltt_cutoff",
    "fit_temperature",
]
