"""Ports the case use cases depend on. Implemented in infrastructure (sql_repository.py, main.py)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from .domain import Case, Meeting, Notification


class CaseRepository(Protocol):
    """Shared store for cases and activity. Read-modify-write methods must be atomic per record."""

    def list_cases(self) -> list[Case]: ...

    def add_case(self, case: Case, notifications: list[Notification]) -> None: ...

    def change_case(self, case_id: str, change: Callable[[Case], tuple[Case, list[Notification]] | None]) -> Case | None:
        """Apply `change` to the stored case under a lock. `change` returns the new case plus notifications
        to add, or None to leave it unchanged. Returns the stored case after the call (None if missing)."""
        ...

    def list_notifications(self) -> list[Notification]: ...

    def add_notifications(self, notifications: list[Notification]) -> None: ...

    def mark_read(self, notification_ids: list[str], reader: str) -> None: ...

    def list_meetings(self) -> list[Meeting]: ...

    def add_meeting(self, meeting: Meeting, notifications: list[Notification]) -> None: ...

    def change_meeting(self, meeting_id: str, change: Callable[[Meeting], Meeting | None]) -> None: ...

    def list_nudges(self) -> list[str]: ...

    def add_nudge(self, label: str, notification: Notification) -> None: ...


class TopicSuggester(Protocol):
    """Suggests topics for report text (the ML model). Used to decide confidentiality server-side."""

    def categories(self, text: str) -> list[str]: ...
