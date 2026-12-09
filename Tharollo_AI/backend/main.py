"""Local-only FastAPI adapter for the Tharollo AI student prototype."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from .classifier import classify, load_model, model_directory
from .monitoring import historical_response_summary
from .similarity import similar_themes


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Load once before accepting requests so the first classification is not
    # unexpectedly slow. All artifacts are local; inference never downloads.
    load_model()
    yield


app = FastAPI(
    title="Tharollo AI Local Model API",
    description=(
        "A local demonstration API for advisory grievance classification and "
        "aggregated historical context. No authentication, case database, or integrations."
    ),
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:4176", "http://localhost:4176"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ClassificationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class SimilarityRequest(BaseModel):
    text: str = Field(min_length=3, max_length=2000)
    limit: int = Field(default=3, ge=1, le=5)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "Tharollo AI local model API",
        "model_directory_configured": model_directory().is_dir(),
        "privacy": "Request text is not stored by this service.",
        "mode": "local demonstration; no authentication or official integrations",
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
            for filename in ("semantic.joblib", "sentence_encoder")
        ),
        "validation_file_available": validation_path.is_file(),
        "comparison_file_available": comparison_path.is_file(),
        "validation_note": "Development grouped cross-validation only; not independently externally validated or calibrated for deployment.",
    }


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
