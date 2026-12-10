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

# Covers noun and verb forms ("sexual harassment", "sexually harassed", "harassing me").
# Deliberately avoids bare "abuse" / "threat" / "violence", which also describe funds,
# exam threats or protest reports and would over-trigger the confidential pathway.
SAFETY_TERMS = re.compile(
    r"\b(?:gbvh?|gender[ -]?based violence|"
    r"sexual(?:ly)? (?:harass\w*|assault\w*|violen\w*|abus\w*|exploit\w*)|"
    r"harass(?:ed|es|ing|ment)|rap(?:e|ed|es|ing|ist)|molest\w*|grop(?:e|ed|ing)|"
    r"stalk(?:ed|ing|er|s)?|domestic (?:violence|abuse)|"
    r"physical(?:ly)? (?:assault\w*|attack\w*|abus\w*)|assaulted|"
    r"death threats?|threat(?:s|ened)? to (?:kill|hurt|rape)|"
    r"(?:touched|followed) me (?:without|against)|unsafe (?:at|in|on|walking))\b",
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
