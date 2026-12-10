"""Advisory inference using the locally exported Sentence-BERT + Linear SVM."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from .onnx_encoder import OnnxSentenceEncoder, TextEncoder
from .preprocessing import normalize_text, requests_safety_support

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = (
    REPOSITORY_ROOT
    / "AIWhisperers_project"
    / "backend"
    / "model notebook"
    / "AI whisper EDA data"
    / "final_models"
)

# The student-facing app uses a smaller, reviewed category list. Sensitive
# safety labels deliberately map to categories that the app already protects.
FRONTEND_CATEGORIES = {
    "Academic": ["Academic concerns"],
    "Accommodation": ["Accommodation"],
    "Fees & debt": ["Student debt and financial exclusion"],
    "Funding / NSFAS": ["NSFAS and funding"],
    "Governance": ["Administrative challenges"],
    # Political activity is not tracked by this service. Keep the UI label broad.
    "Political & social": ["Other"],
    "Registration & admission": ["Registration"],
    "Safety & GBV": ["Gender-based violence", "Campus safety"],
    "Services & infrastructure": ["Other"],
    "Workers & outsourcing": ["Other"],
}


def model_directory() -> Path:
    return Path(os.environ.get("THAROLLO_MODEL_DIR", str(DEFAULT_MODEL_DIR))).expanduser()


@lru_cache(maxsize=1)
def load_model() -> tuple[Any, TextEncoder]:
    directory = model_directory()
    classifier_path = directory / "semantic.joblib"
    encoder_path = directory / "onnx_encoder"
    if not classifier_path.is_file() or not (encoder_path / "model.onnx").is_file():
        raise FileNotFoundError(
            "Model artifacts are missing. Set THAROLLO_MODEL_DIR to the folder containing "
            "semantic.joblib and onnx_encoder/ (see scripts/export_onnx.py)."
        )

    classifier = joblib.load(classifier_path)
    return classifier, OnnxSentenceEncoder(encoder_path)


def _map_labels(labels: list[str]) -> list[str]:
    mapped: list[str] = []
    for label in labels:
        for category in FRONTEND_CATEGORIES.get(label, ["Other"]):
            if category not in mapped:
                mapped.append(category)
    return mapped


def classify(text: str) -> dict[str, Any]:
    cleaned = normalize_text(text)
    if len(cleaned) < 3:
        return {
            "categories": ["Other"],
            "suggested_categories": ["Other"],
            "stakeholders": ["Relevant university team"],
            "pathway": "Add a little more detail so a person can understand the concern.",
            "question": "What happened, and what outcome would help you?",
            "review_required": True,
            "confidential_support": False,
            "method": "Sentence-BERT + Linear SVM (advisory)",
        }

    classifier, encoder = load_model()
    vector = encoder.encode([cleaned])
    scores = np.asarray(classifier.decision_function(vector))[0]
    top_indices = np.argsort(scores)[::-1][:3]
    raw_suggestions = [str(classifier.classes_[index]) for index in top_indices]

    sensitive = requests_safety_support(text)
    if sensitive:
        raw_suggestions = ["Safety & GBV"] + [
            label for label in raw_suggestions if label != "Safety & GBV"
        ]
    elif raw_suggestions[0] != "Safety & GBV":
        # A low-ranked safety guess must not pre-tick GBV/Campus safety: the frontend
        # treats those as confidential, so an unrelated report would be hidden.
        raw_suggestions = [label for label in raw_suggestions if label != "Safety & GBV"]
    suggested_categories = _map_labels(raw_suggestions)
    categories = suggested_categories[:]
    if sensitive:
        # Keep the safety suggestion visible and ensure the UI applies its
        # existing confidentiality controls before a report can be submitted.
        categories = ["Gender-based violence", "Campus safety"] + [
            item for item in categories if item not in {"Gender-based violence", "Campus safety"}
        ]

    if sensitive:
        stakeholders = ["University specialist support team"]
        pathway = (
            "This may need a confidential support pathway. Review or change the suggested "
            "topics before submitting; no automatic routing takes place."
        )
    elif "NSFAS and funding" in categories:
        stakeholders = ["University financial aid team"]
        pathway = "A person can review the funding concern and agree who should respond next."
    else:
        stakeholders = ["Relevant university team"]
        pathway = "A person should review the concern, confirm the right team, and agree a response date."

    return {
        "categories": categories,
        "suggested_categories": suggested_categories,
        "stakeholders": stakeholders,
        "pathway": pathway,
        "question": "What has already been tried, and what outcome would help you most?",
        "review_required": True,
        "confidential_support": sensitive,
        "method": "Sentence-BERT + Linear SVM (advisory)",
        "model_note": "Experimental classifier; predictions are suggestions, not decisions or case routing.",
    }
