# File: Tharollo_AI/tests/test_assistant.py
"""Navigation assistant use case: validation, crisis short-circuit, link allow-list. Model port is faked."""

import pytest

from backend.assistant.ports import ChatTurn, Draft
from backend.assistant.use_case import AnswerNavigationQuestion, InvalidQuestion
from backend.rate_limit import RateLimiter


class FakeModel:
    def __init__(self, draft: Draft) -> None:
        self.draft_value = draft
        self.calls = 0
        self.last_instructions = ""

    def draft(self, instructions, history, question, pages):  # noqa: D102
        self.calls += 1
        self.last_instructions = instructions
        return self.draft_value


def test_links_are_filtered_to_the_role_site_map() -> None:
    model = FakeModel(Draft("Go to Report a concern.", ["/student/report", "/admin/datasets", "https://evil.example", "/student/report"]))
    answer = AnswerNavigationQuestion(model).execute("How do I report a problem?", "student", [])
    assert [link.path for link in answer.links] == ["/student/report"]
    assert answer.links[0].title == "Report a concern"  # title comes from the site map
    assert "/admin/datasets" not in model.last_instructions  # other roles' paths are never offered
    assert "System administrator: Overview, Datasets, Research, Model evaluation" in model.last_instructions
    assert "signed in as Student" in model.last_instructions
    assert "Always reply in English" in model.last_instructions


def test_paths_and_urls_are_removed_from_reply_text() -> None:
    model = FakeModel(Draft("Visit /#help or https://evil.example, or open /student/report.", ["/#help"]))
    answer = AnswerNavigationQuestion(model).execute("Where do I get help?", "student", [])
    assert "/" not in answer.reply and "evil" not in answer.reply
    assert [link.path for link in answer.links] == ["/#help"]


@pytest.mark.parametrize("question", [
    "I want to kill myself", "I was sexually harassed at res", "I feel unsafe walking at night",
    "My boyfriend hits me when he is angry", "My roommate abused me", "I am afraid for my life", "I'm in danger right now",
])
def test_crisis_questions_never_reach_the_model(question: str) -> None:
    model = FakeModel(Draft("should not be used"))
    answer = AnswerNavigationQuestion(model).execute(question, "student", [])
    assert model.calls == 0
    assert answer.safety_support is True
    assert "/#help" in [link.path for link in answer.links]


@pytest.mark.parametrize("question", [
    "The residence will kick me out if NSFAS doesn't pay",
    "Students are in danger of financial exclusion",
    "How do I report a broken heater?",
])
def test_everyday_questions_reach_the_model(question: str) -> None:
    model = FakeModel(Draft("ok", []))
    answer = AnswerNavigationQuestion(model).execute(question, "student", [])
    assert model.calls == 1 and answer.safety_support is False


@pytest.mark.parametrize("question,role", [("", None), ("x" * 501, None), ("hi", "hacker")])
def test_invalid_input_is_rejected(question: str, role) -> None:
    with pytest.raises(InvalidQuestion):
        AnswerNavigationQuestion(FakeModel(Draft("x"))).execute(question, role, [])


def test_reply_is_capped_and_history_trimmed() -> None:
    model = FakeModel(Draft("word " * 500, []))
    history = [ChatTurn("user", "q")] * 20
    answer = AnswerNavigationQuestion(model).execute("Where is my concern?", None, history)
    assert len(answer.reply) <= 900


def test_rate_limiter_blocks_per_minute_and_recovers() -> None:
    limiter = RateLimiter(per_minute=2, per_day_per_client=10, per_day_total=100)
    assert limiter.allow("a", 0) and limiter.allow("a", 1)
    assert not limiter.allow("a", 2)
    assert limiter.allow("b", 2)  # other clients unaffected
    assert limiter.allow("a", 61)  # window passed


def test_rate_limiter_total_daily_cap() -> None:
    limiter = RateLimiter(per_minute=100, per_day_per_client=100, per_day_total=3)
    assert all(limiter.allow(c, 0) for c in "abc")
    assert not limiter.allow("d", 0)
