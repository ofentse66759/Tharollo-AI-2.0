"""FastAPI adapter for the Tharollo AI prototype: model inference, research summaries, website assistant."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .assistant.ports import AssistantUnavailable, ChatTurn
from .assistant.use_case import MAX_QUESTION, MAX_TURNS, AnswerNavigationQuestion, InvalidQuestion
from .cases import use_cases as uc
from .cases.http import CaseServices, case_router
from .cases.ports import CaseRepository, TopicSuggester
from .cases.seed import demo_data
from .cases.sql_repository import SqlCaseRepository, make_engine
from .classifier import classify, load_model, model_directory
from .evaluation import model_evaluation
from .identity import SessionIssuer
from .monitoring import historical_response_summary
from .rate_limit import RateLimiter
from .similarity import similar_themes

log = logging.getLogger("tharollo")


class ModelTopicSuggester:
    """TopicSuggester backed by the Sentence-BERT + Linear SVM classifier."""

    def categories(self, text: str) -> list[str]:
        return list(classify(text)["categories"])


def database_url() -> str:
    """DATABASE_URL (Postgres on Render), else a local SQLite file for development."""
    url = os.environ.get("DATABASE_URL", "").strip()
    if url:
        return url
    path = Path(os.environ.get("THAROLLO_SQLITE_PATH", Path(__file__).resolve().parent / ".data" / "tharollo.db"))
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path.as_posix()}"


def build_case_services(repository: CaseRepository, suggester: TopicSuggester | None) -> CaseServices:
    """Composition root for the case use cases."""
    return CaseServices(
        load=uc.LoadWorkspace(repository), submit=uc.SubmitReport(repository, suggester),
        join=uc.JoinCase(repository), withdraw=uc.WithdrawFromCase(repository), update=uc.UpdateCase(repository),
        mark_read=uc.MarkNotificationsRead(repository), schedule=uc.ScheduleMeeting(repository),
        note_meeting=uc.NoteMeeting(repository), nudge=uc.SendNudge(repository),
    )


case_repository = SqlCaseRepository(make_engine(database_url()))
identity = SessionIssuer.from_env()
if not os.environ.get("THAROLLO_SESSION_SECRET"):
    log.warning("THAROLLO_SESSION_SECRET is not set: sessions end whenever the API restarts.")


def build_assistant() -> AnswerNavigationQuestion | None:
    """Composition root for the assistant; None (feature off) unless key and model are configured."""
    # Trim stray whitespace/quotes: an env file with CRLF endings (e.g. `docker run --env-file`)
    # leaves "\r" on the key, which makes every request fail as a "connection error".
    model = os.environ.get("THAROLLO_ASSISTANT_MODEL", "").strip().strip("\"'")
    api_key = os.environ.get("OPENAI_API_KEY", "").strip().strip("\"'")
    if not api_key or not model:
        return None
    from openai import OpenAI  # imported only when the feature is on

    from .assistant.openai_navigator import OpenAINavigator

    client = OpenAI(api_key=api_key, timeout=20.0, max_retries=1)
    effort = os.environ.get("THAROLLO_ASSISTANT_REASONING_EFFORT", "").strip() or None
    return AnswerNavigationQuestion(OpenAINavigator(client, model, effort))


assistant = build_assistant()
assistant_limits = RateLimiter(
    per_minute=int(os.environ.get("THAROLLO_ASSISTANT_PER_MINUTE", "6")),
    per_day_per_client=int(os.environ.get("THAROLLO_ASSISTANT_PER_DAY", "60")),
    per_day_total=int(os.environ.get("THAROLLO_ASSISTANT_DAILY_TOTAL", "2000")),
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load once before accepting requests so the first classification is not
    # unexpectedly slow. All artifacts are local; inference never downloads.
    load_model()
    case_repository.create_schema()
    if os.environ.get("THAROLLO_SEED_DEMO", "true").lower() == "true" and case_repository.seed_if_empty(
            demo_data(uc.utc_now())):
        log.info("Loaded the fictional demo cases into an empty database.")
    yield


app = FastAPI(
    title="Tharollo AI API",
    description=(
        "Advisory grievance classification, aggregated historical context, the website guide, and the shared "
        "case store (access-code sign-in; role-based visibility enforced on the server)."
    ),
    version="0.2.0",
    lifespan=lifespan,
)
def allowed_origins() -> list[str]:
    """Comma-separated THAROLLO_ALLOWED_ORIGINS, e.g. the hosted frontend URL; defaults to local dev."""
    raw = os.environ.get("THAROLLO_ALLOWED_ORIGINS", "http://127.0.0.1:4176,http://localhost:4176")
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)
app.include_router(case_router(
    build_case_services(case_repository, ModelTopicSuggester()), identity,
    sign_in_limits=RateLimiter(per_minute=10, per_day_per_client=100, per_day_total=20_000),
    report_limits=RateLimiter(
        per_minute=int(os.environ.get("THAROLLO_REPORTS_PER_MINUTE", "5")),
        per_day_per_client=int(os.environ.get("THAROLLO_REPORTS_PER_DAY", "40")),
        per_day_total=int(os.environ.get("THAROLLO_REPORTS_DAILY_TOTAL", "5000")),
    ),
))


class ClassificationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class SimilarityRequest(BaseModel):
    text: str = Field(min_length=3, max_length=2000)
    limit: int = Field(default=3, ge=1, le=5)


class AssistantTurn(BaseModel):
    speaker: Literal["user", "assistant"]
    text: str = Field(min_length=1, max_length=1000)


class AssistantRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION)
    role: Literal["student", "src", "management", "sasria", "stakeholder", "admin"] | None = None
    history: list[AssistantTurn] = Field(default_factory=list, max_length=MAX_TURNS * 2)


@app.get("/assistant/status")
def assistant_status() -> dict[str, Any]:
    return {"enabled": assistant is not None}


@app.post("/assistant")
def ask_assistant(body: AssistantRequest, request: Request) -> dict[str, Any]:
    if assistant is None:
        raise HTTPException(status_code=503, detail="The assistant is not configured.")
    client = request.client.host if request.client else "unknown"
    if not assistant_limits.allow(client):
        raise HTTPException(status_code=429, detail="Too many questions. Please wait a minute and try again.")
    try:
        answer = assistant.execute(
            body.question, body.role, [ChatTurn(turn.speaker, turn.text) for turn in body.history]
        )
    except InvalidQuestion as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except AssistantUnavailable as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return {
        "reply": answer.reply,
        "links": [{"path": link.path, "title": link.title} for link in answer.links],
        "safety_support": answer.safety_support,
    }


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "Tharollo AI local model API",
        "model_directory_configured": model_directory().is_dir(),
        "privacy": "Classification and assistant text is not stored. Submitted reports are stored in the case database.",
        "mode": "prototype; access-code sign-in, no official integrations",
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    directory = model_directory()
    validation_path = directory / "validation_results.csv"
    comparison_path = directory / "model_comparison.csv"
    return {
        "model": "Sentence-BERT + Linear SVM",
        "review_required": True,
        "automatic_routing": False,
        "artifacts_available": all(
            (directory / filename).exists()
            for filename in ("semantic.joblib", "onnx_encoder/model.onnx")
        ),
        "runtime": "ONNX Runtime (CPU); embeddings verified identical to the PyTorch encoder",
        "validation_file_available": validation_path.is_file(),
        "comparison_file_available": comparison_path.is_file(),
        "validation_note": "Development grouped cross-validation only; not independently externally validated or calibrated for deployment.",
    }


@app.get("/model-evaluation")
def evaluation() -> dict[str, Any]:
    try:
        return model_evaluation()
    except (FileNotFoundError, ValueError) as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=503, detail="Model evaluation is unavailable.") from error


@app.post("/classify")
def classify_text(request: ClassificationRequest) -> dict[str, Any]:
    try:
        return classify(request.text)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=503, detail="The local classifier is unavailable.") from error


@app.post("/similarity")
def similarity(request: SimilarityRequest) -> dict[str, Any]:
    try:
        return similar_themes(request.text, request.limit)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=503, detail="Historical similarity is unavailable.") from error


@app.get("/monitoring/historical-response")
def monitoring() -> dict[str, Any]:
    try:
        return historical_response_summary()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=503, detail="Historical response summary is unavailable.") from error
