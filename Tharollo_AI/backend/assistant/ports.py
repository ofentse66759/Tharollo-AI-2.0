"""Data types and the model port for the navigation assistant. No AI framework imports here."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

from .site_map import Page


@dataclass(frozen=True)
class ChatTurn:
    speaker: Literal["user", "assistant"]
    text: str


@dataclass(frozen=True)
class Draft:
    """What the model proposes; the use case validates it before anything reaches the browser."""

    reply: str
    link_paths: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Link:
    path: str
    title: str


@dataclass(frozen=True)
class AssistantAnswer:
    reply: str
    links: list[Link]
    safety_support: bool


class AssistantUnavailable(Exception):
    """The language model could not answer (missing config, timeout, provider error)."""


class NavigatorModel(Protocol):
    def draft(self, instructions: str, history: list[ChatTurn], question: str, pages: tuple[Page, ...]) -> Draft: ...
