"""Text normalisation shared by the exported model and inference service."""

from __future__ import annotations

import re

ABBREVIATIONS = {
    "gbv": "gender based violence",
    "gbvh": "gender based violence and harassment",
    "nsfas": "nsfas national student financial aid scheme",
    "finex": "financial exclusion",
    "src": "src student representative council",
    "res": "residence",
    "reses": "residences",
    "reg": "registration",
    "exam": "examination",
    "exams": "examinations",
    "wifi": "wi fi",
}

SAFETY_TERMS = re.compile(
    r"\b(?:gbv|gbvh|gender[ -]based violence|sexual (?:harassment|assault|violence|abuse)|"
    r"rape|raped|stalking|domestic violence|physical assault|assaulted|death threats?)\b",
    re.IGNORECASE,
)


def clean_text(text: str) -> str:
    """Match the notebook's case-folded, punctuation-normalised text format."""
    return " ".join(re.sub(r"[^\w\s]", " ", str(text).casefold()).split())


def normalize_text(text: str) -> str:
    cleaned = clean_text(text)
    pattern = r"\b(?:" + "|".join(map(re.escape, ABBREVIATIONS)) + r")\b"
    return re.sub(pattern, lambda match: ABBREVIATIONS[match.group()], cleaned)


def requests_safety_support(text: str) -> bool:
    return bool(SAFETY_TERMS.search(text) or SAFETY_TERMS.search(normalize_text(text)))
