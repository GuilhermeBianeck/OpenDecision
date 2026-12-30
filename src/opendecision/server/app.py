"""Local-only by default HTTP service with resident, bounded inference."""

from __future__ import annotations

from contextlib import asynccontextmanager, contextmanager
from threading import BoundedSemaphore
from typing import Annotated, Any, Iterator, Literal

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from opendecision import DecisionModel, __version__
from opendecision.decisions_openai import (
    DECISIONS_MAX_BODY_BYTES,
    DECISIONS_PATH,
    OpenAIDecisionsRequest,
    OpenAIDecisionsResponse,
)
from opendecision.decisions_openai import (
    answer as answer_decisions,
)
from opendecision.errors import OpenDecisionError
from opendecision.images import (
    MAX_IMAGES,
    AssetBinder,
    prepare_initial_images,
    resolve_assets,
    validate_images,
)
from opendecision.registry import list_models
from opendecision.schemas import (
    MAX_QUESTIONS_PER_STATE,
    TRUNCATION_MODES,
    Answer,
    BooleanResult,
    DecisionRequest,
    DecisionResult,
    ImageAsset,
    QuestionsRequest,
    RankingResult,
    ScoreRequest,
    ScoreResult,
    StateValue,
    TruncationMode,
    validate_state,
)
from opendecision.server.body import MAX_JSON_DEPTH, RequestBody
from opendecision.systemone import SystemOneRequest, SystemOneResponse, answer

MAX_BATCH_SIZE = 64
# Decision endpoints accept up to 2 MiB text states (#69) and up to 8 base64 images (#63).
DECISION_MAX_BODY_BYTES = 33_554_432
SYSTEMONE_PATH = "/v1/systemone"
SYSTEMONE_MAX_BODY_BYTES = DECISION_MAX_BODY_BYTES
NATIVE_DECISION_PATHS: tuple[str, ...] = (
    "/v1/decide",
    "/v1/decide/batch",
    "/v1/ask",
    "/v1/boolean",
    "/v1/score",
    "/v1/rank",
    "/v1/multi-label",
)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requests: list[DecisionRequest] = Field(min_length=1, max_length=MAX_BATCH_SIZE)


class BooleanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    state: StateValue
    question: str = Field(min_length=1, max_length=8_192)
    abstain_threshold: float | None = Field(default=None, ge=0, le=1)
    margin_threshold: float | None = Field(default=None, ge=0, le=1)
    unsupported_threshold: float | None = Field(default=None, ge=0, le=1)
    truncation: TruncationMode | None = None
    images: list[str] = Field(default_factory=list, max_length=MAX_IMAGES)
    assets: dict[str, ImageAsset] | None = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def bind_assets_map(cls, data: Any) -> Any:
        if isinstance(data, cls) or not isinstance(data, dict):
            return data
        raw_assets = data.get("assets")
        has_assets = "assets" in data and raw_assets is not None
        resolved = resolve_assets(raw_assets) if has_assets else {}
        binder = AssetBinder(resolved, has_assets_field=has_assets)
        binder.images = prepare_initial_images(data.get("images"), binder)
        updated = dict(data)
        if "state" in updated:
            updated["state"] = binder.walk(updated["state"])
        if "question" in updated:
            updated["question"] = binder.walk(updated["question"])
        final_images = binder.finalize()
        if has_assets or final_images or "images" in updated:
            updated["images"] = final_images
        if "assets" in updated:
            updated["assets"] = None
        return updated

    _validate_images = field_validator("images")(classmethod(lambda cls, v: validate_images(v)))

    @field_validator("state")
    @classmethod
    def renderable_state(cls, value: StateValue) -> StateValue:
        return validate_state(value)

    @model_validator(mode="after")
    def enforce_strict_state_limit(self) -> BooleanRequest:
        if self.truncation == "error":
            validate_state(self.state, truncation="error")
        return self

    @field_validator("question")
    @classmethod
    def nonblank_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must not be blank")
        return value


class MultiLabelRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    state: StateValue
    labels: list[Annotated[str, Field(min_length=1, max_length=8_192)]] = Field(
        min_length=1, max_length=MAX_QUESTIONS_PER_STATE
    )
    abstain_threshold: float | None = Field(default=None, ge=0, le=1)
    margin_threshold: float | None = Field(default=None, ge=0, le=1)
    unsupported_threshold: float | None = Field(default=None, ge=0, le=1)
    truncation: TruncationMode | None = None

    @field_validator("state")
    @classmethod
    def renderable_state(cls, value: StateValue) -> StateValue:
        return validate_state(value)

    @model_validator(mode="after")
    def enforce_strict_state_limit(self) -> MultiLabelRequest:
        if self.truncation == "error":
            validate_state(self.state, truncation="error")
        return self

    @field_validator("labels")
    @classmethod
    def unique_labels(cls, labels: list[str]) -> list[str]:
        if any(not label.strip() for label in labels):
            raise ValueError("Labels must not be blank")
        if len(labels) != len(set(labels)):
            raise ValueError("Labels must be unique")
        return labels


_UNSET: Any = object()


def create_app(
    model_name: str = "base",
    device: str = "auto",
    calibration: Any = None,
    *,
    decision_model: Any = None,
    max_concurrency: int = 4,
    batch_size: int = 32,
    max_length: int | None = None,
    template: str = "default",
    truncation: TruncationMode = "head_tail",
    precision: str | None = None,
    order_averaging: int | Literal["auto"] = 1,
    order_cutoff: float | None = _UNSET,
    reread_below: float | None = _UNSET,
    reread_max_tokens: int | None = _UNSET,
    image_reread_below: float | None = _UNSET,
) -> FastAPI:
    """Create an HTTP service; load its model once when the lifespan starts.

    ``decision_model`` supports embedding and deterministic integration tests.
    The service has no authentication and is intended for loopback binding.
    Saturated inference slots fail with 429 instead of growing an unbounded queue.
    """
    from opendecision.backends.decoder import validate_order_options, validate_reread_options
    from opendecision.backends.vision_mlx import validate_image_reread_below

    if max_concurrency < 1:
        raise ValueError("max_concurrency must be positive")
    if truncation not in TRUNCATION_MODES:
        raise ValueError(f"truncation must be one of {TRUNCATION_MODES}, got {truncation!r}")
    if order_averaging != 1 or order_cutoff is not _UNSET:
        validate_order_options(
            order_averaging,
            None if order_cutoff is _UNSET else order_cutoff,
        )
    if reread_below is not _UNSET or reread_max_tokens is not _UNSET:
        validate_reread_options(
            None if reread_below is _UNSET else reread_below,
            None if reread_max_tokens is _UNSET else reread_max_tokens,
        )
    if image_reread_below is not _UNSET:
        validate_image_reread_below(image_reread_below)
    slots = BoundedSemaphore(max_concurrency)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if decision_model is not None:
            app.state.engine = decision_model
        else:
            extra_kwargs: dict[str, Any] = {}
            if order_averaging != 1:
                extra_kwargs["permutations"] = order_averaging
            if order_cutoff is not _UNSET:
                extra_kwargs["order_cutoff"] = order_cutoff
            if reread_below is not _UNSET:
                extra_kwargs["reread_below"] = reread_below
            if reread_max_tokens is not _UNSET:
                extra_kwargs["reread_max_tokens"] = reread_max_tokens
            if image_reread_below is not _UNSET:
                extra_kwargs["image_reread_below"] = image_reread_below
            app.state.engine = await run_in_threadpool(
                DecisionModel,
                model_name,
                device=device,
                calibration=calibration,
                batch_size=batch_size,
                max_length=max_length,
                template=template,
                truncation=truncation,
                precision=precision,
                **extra_kwargs,
            )
            await run_in_threadpool(app.state.engine.backend.ensure_loaded)
        yield
        app.state.engine = None

    app = FastAPI(
        title="OpenDecision local API",
        description=(
            "Resident local decision scoring. Normalized scores are not calibrated "
            "unless a matching calibration profile is loaded. Intended for localhost; "
            "network deployments require their own authentication and TLS."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    app.add_middleware(
        RequestBody,
        path_limits={
            **dict.fromkeys(NATIVE_DECISION_PATHS, DECISION_MAX_BODY_BYTES),
            SYSTEMONE_PATH: SYSTEMONE_MAX_BODY_BYTES,
            DECISIONS_PATH: DECISIONS_MAX_BODY_BYTES,
        },
        strict_paths=frozenset({SYSTEMONE_PATH, DECISIONS_PATH}),
    )

    @contextmanager
    def inference_slot() -> Iterator[Any]:
        if not slots.acquire(blocking=False):
            raise HTTPException(
                status_code=429,
                detail="Inference capacity is busy; retry shortly",
                headers={"Retry-After": "1"},
            )
        try:
            yield app.state.engine
        finally:
            slots.release()

    @app.exception_handler(RecursionError)
    async def recursion_error_handler(_request: Any, _error: RecursionError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": f"JSON nesting exceeds {MAX_JSON_DEPTH} levels"},
        )

    @app.exception_handler(ValueError)
    async def request_semantics_error_handler(_request: Any, error: ValueError) -> JSONResponse:
        # Requests that pass schema validation but the loaded model cannot honour.
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @app.exception_handler(OpenDecisionError)
    async def decision_error_handler(_request: Any, error: OpenDecisionError) -> JSONResponse:
        return JSONResponse(
            status_code=503,
            content={"error": {"type": type(error).__name__, "message": str(error)}},
        )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": model_name,
            "inference": "local",
            "telemetry": False,
            "supports_statements": bool(getattr(app.state.engine, "supports_statements", False)),
        }

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        return {"models": list_models(), "active_model": model_name}

    @app.post("/v1/decide", response_model=DecisionResult)
    def decide(request: DecisionRequest) -> DecisionResult:
        with inference_slot() as engine:
            return engine.choose(**request.model_dump())

    @app.post("/v1/decide/batch", response_model=list[DecisionResult])
    def batch(request: BatchRequest) -> list[DecisionResult]:
        with inference_slot() as engine:
            return engine.choose_batch(request.requests)

    @app.post("/v1/rank", response_model=RankingResult)
    def rank(request: DecisionRequest) -> RankingResult:
        with inference_slot() as engine:
            return engine.rank(**request.model_dump())

    @app.post("/v1/ask", response_model=dict[str, Answer])
    def ask(request: QuestionsRequest) -> dict[str, Answer]:
        with inference_slot() as engine:
            return engine.ask(
                state=request.state,
                questions=request.questions,
                images=request.images,
                truncation=request.truncation,
            )

    @app.post(SYSTEMONE_PATH, response_model=SystemOneResponse)
    def systemone(request: SystemOneRequest) -> SystemOneResponse:
        """The shared typed-decision request served across the decision-model ecosystem."""
        with inference_slot() as engine:
            return answer(engine, request)

    @app.post(DECISIONS_PATH, response_model=OpenAIDecisionsResponse)
    def decisions(request: OpenAIDecisionsRequest) -> OpenAIDecisionsResponse:
        """OpenAI Decisions API wire format, evaluated locally in one ask call."""
        with inference_slot() as engine:
            return answer_decisions(engine, request)

    @app.post("/v1/score", response_model=ScoreResult)
    def score(request: ScoreRequest) -> ScoreResult:
        with inference_slot() as engine:
            return engine.score(**request.model_dump())

    @app.post("/v1/boolean", response_model=BooleanResult)
    def boolean(request: BooleanRequest) -> BooleanResult:
        with inference_slot() as engine:
            return engine.boolean(**request.model_dump())

    @app.post("/v1/multi-label", response_model=dict[str, BooleanResult])
    def multi_label(request: MultiLabelRequest) -> dict[str, BooleanResult]:
        with inference_slot() as engine:
            return engine.multi_label(**request.model_dump())

    return app
