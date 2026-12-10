# File: Tharollo_AI/tests/test_safety_terms.py
"""The confidential-support trigger must catch common phrasings without over-triggering."""

import pytest

from backend.preprocessing import requests_safety_support

SHOULD_TRIGGER = [
    "I was sexually harassed by another student near the library",
    "A lecturer keeps harassing me after class",
    "There is ongoing sexual harassment in residence",
    "My friend was raped at a party off campus",
    "Someone has been stalking me between lectures",
    "A man groped me on the campus shuttle",
    "I was physically assaulted by a security guard",
    "He threatened to kill me if I report it",
    "GBV is not taken seriously here",
    "Gender based violence in our res",
    "I feel unsafe walking to res at night",
    "He touched me without consent",
]

SHOULD_NOT_TRIGGER = [
    "NSFAS has not paid my allowance",
    "There is abuse of funds by the SRC",
    "The exam is a threat to my bursary",
    "Police violence at the protest",
    "I cannot register because of outstanding fees",
    "Therapist appointments are delayed",
    "The drape in the lecture hall is broken",
]


@pytest.mark.parametrize("text", SHOULD_TRIGGER)
def test_triggers_confidential_support(text: str) -> None:
    assert requests_safety_support(text)


@pytest.mark.parametrize("text", SHOULD_NOT_TRIGGER)
def test_does_not_over_trigger(text: str) -> None:
    assert not requests_safety_support(text)
