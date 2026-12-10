# File: Tharollo_AI/tests/test_classify_safety.py
"""Safety categories from the model must not over-trigger the confidential pathway.

Uses a fake classifier and encoder so the test needs no model artifacts.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from backend import classifier as clf

CLASSES = np.array(["Academic", "Governance", "Safety & GBV", "Funding / NSFAS"])
CONFIDENTIAL = {"Gender-based violence", "Campus safety"}


def fake_model(scores: list[float]):
    model = SimpleNamespace(classes_=CLASSES, decision_function=lambda _v: np.array([scores]))
    encoder = SimpleNamespace(encode=lambda *_a, **_k: np.zeros((1, 4)))
    return model, encoder


@pytest.fixture
def use_scores(monkeypatch):
    def apply(scores: list[float]) -> None:
        monkeypatch.setattr(clf, "load_model", lambda: fake_model(scores))
    return apply


def test_low_ranked_safety_guess_is_dropped(use_scores) -> None:
    use_scores([0.9, 0.5, 0.4, 0.1])  # Safety is third
    result = clf.classify("The drape in the lecture hall is broken")
    assert not CONFIDENTIAL & set(result["categories"])
    assert result["confidential_support"] is False


def test_top_ranked_safety_guess_is_kept(use_scores) -> None:
    use_scores([0.1, 0.2, 0.9, 0.3])  # Safety is first
    result = clf.classify("Something happened to me near the library")
    assert CONFIDENTIAL <= set(result["categories"])


def test_keyword_match_forces_safety_even_if_model_misses(use_scores) -> None:
    use_scores([0.9, 0.5, 0.1, 0.4])  # Safety is last
    result = clf.classify("I was sexually harassed by another student")
    assert result["categories"][:2] == ["Gender-based violence", "Campus safety"]
    assert result["confidential_support"] is True
    assert result["stakeholders"] == ["University specialist support team"]
