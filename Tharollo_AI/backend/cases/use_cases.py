"""One class per case operation. Dependencies arrive through the constructor; rules live in domain.py."""

from __future__ import annotations

import secrets
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

from . import domain
from .domain import LIMITS, Actor, Case, CaseNotFound, InvalidReport, NotAllowed, clip
from .ports import CaseRepository, TopicSuggester

Clock = Callable[[], datetime]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid.uuid4())


class _UseCase:
    def __init__(self, repository: CaseRepository, clock: Clock = utc_now) -> None:
        self._repository = repository
        self._clock = clock


class LoadWorkspace(_UseCase):
    def execute(self, actor: Actor) -> dict[str, Any]:
        return domain.workspace(self._repository.list_cases(), self._repository.list_notifications(),
                                self._repository.list_meetings(), self._repository.list_nudges(), actor, self._clock())


class SubmitReport(_UseCase):
    def __init__(self, repository: CaseRepository, suggester: TopicSuggester | None, clock: Clock = utc_now) -> None:
        super().__init__(repository, clock)
        self._suggester = suggester

    def execute(self, actor: Actor, report: dict[str, Any]) -> str:
        if actor.role not in ("student", "src"):
            raise NotAllowed("Only students and SRC representatives can submit reports.")
        title, description = clip(report.get("title"), LIMITS["title"]), clip(report.get("description"), LIMITS["description"])
        categories = list(dict.fromkeys(report.get("categories") or []))
        if not report.get("consent") or not categories:
            raise InvalidReport("Review the categories and consent before submitting.")
        if len(description) < 12 or not title or not report.get("university"):
            raise InvalidReport("Select a university and describe the concern.")
        # Confidentiality is decided here, not trusted from the browser: the reporter's choice, their
        # topics, or the model's reading of the text can each make a report confidential.
        inferred: list[str] = []
        if self._suggester is not None:
            try:
                inferred = self._suggester.categories(description)
            except Exception:  # the model is advisory; reporting must keep working without it
                inferred = []
        confidential = bool(report.get("confidential")) or domain.requires_confidential(categories) \
            or domain.requires_confidential(inferred)
        now = self._clock()
        stamp = domain.iso(now)
        case_id = "TH-" + secrets.token_hex(4).upper()
        case: Case = {
            "id": case_id, "title": title, "description": description, "reporter": actor.id,
            "university": report["university"], "campus": clip(report.get("campus"), 120), "categories": categories,
            "created": stamp, "status": "Submitted", "confidential": confidential,
            "collective": not confidential and bool(report.get("collective")), "participants": [], "privateNotes": {},
            "updates": [{"id": new_id(), "at": stamp, "author": domain.ROLE_LABELS[actor.role],
                         "text": "Report received and classification reviewed by the reporter.", "public": True,
                         "status": "Submitted"}],
            "referrals": [], "commitments": [], "interventions": [], "consent": True,
            "channel": clip(report.get("channel"), 40) or "Web",
        }
        if report.get("attachment"):
            case["attachment"] = clip(report["attachment"], 200)
        submitted = domain.notice(case, "student", "Concern submitted",
                                  f"Your concern is on record. You can follow updates using {case_id}.", new_id(), stamp)
        self._repository.add_case(case, [submitted])
        return case_id


class JoinCase(_UseCase):
    def execute(self, actor: Actor, case_id: str, note: str | None) -> None:
        stored = self._repository.change_case(case_id, lambda c: (
            (updated, []) if (updated := domain.joined(c, actor, note)) else None))
        if stored is None:
            raise CaseNotFound(case_id)


class WithdrawFromCase(_UseCase):
    def execute(self, actor: Actor, case_id: str) -> None:
        stored = self._repository.change_case(case_id, lambda c: (
            (updated, []) if (updated := domain.withdrawn(c, actor)) else None))
        if stored is None:
            raise CaseNotFound(case_id)


class UpdateCase(_UseCase):
    def execute(self, actor: Actor, case_id: str, changes: dict[str, Any]) -> None:
        allowed = {"value": True}

        def change(original: Case):
            now = self._clock()
            case = domain.changed(original, actor, changes, new_id(), now)
            if case is None:
                allowed["value"] = False
                return None
            return case, domain.update_notices(case, actor, changes, [new_id(), new_id()], now)

        stored = self._repository.change_case(case_id, change)
        if stored is None or (not allowed["value"] and not domain.permitted(stored, actor)):
            raise CaseNotFound(case_id)  # hide whether an invisible case exists
        if not allowed["value"]:
            raise NotAllowed("This change is not available for your role or the case's current status.")


class MarkNotificationsRead(_UseCase):
    def execute(self, actor: Actor, notification_id: str | None) -> None:
        view = LoadWorkspace(self._repository, self._clock).execute(actor)
        targets = [n for n in view["notifications"] if notification_id in (None, n["id"])]
        stored_ids = {n["id"] for n in self._repository.list_notifications()}
        # Deadline notices are computed; store them on first read so their read state is kept.
        self._repository.add_notifications([n for n in targets if n["id"] not in stored_ids])
        self._repository.mark_read([n["id"] for n in targets], actor.id)


class ScheduleMeeting(_UseCase):
    def execute(self, actor: Actor, meeting: dict[str, Any]) -> None:
        if actor.role not in ("src", "management", "stakeholder"):
            raise NotAllowed("Your role cannot schedule meetings.")
        stamp = domain.iso(self._clock())
        record = {"id": new_id(), "title": clip(meeting.get("title"), 120), "date": clip(meeting.get("date"), 10),
                  "agenda": clip(meeting.get("agenda"), 1000), "notes": "", "role": actor.role}
        if actor.organisation:
            record["organisation"] = actor.organisation
        recipients = ["stakeholder"] if actor.role == "stakeholder" else ["src", "management"]
        notices = [{"id": new_id(), "title": "Meeting invitation", "text": f"{record['title']} · {record['date']}",
                    "at": stamp, "to": to, "readBy": [], **({"organisation": actor.organisation} if actor.organisation else {})}
                   for to in recipients]
        self._repository.add_meeting(record, notices)


class NoteMeeting(_UseCase):
    def execute(self, actor: Actor, meeting_id: str, notes: str) -> None:
        def change(meeting):
            return {**meeting, "notes": clip(notes, LIMITS["text"])} if domain.visible_meetings([meeting], actor) else None

        if actor.role not in ("src", "management", "stakeholder"):
            raise NotAllowed("Your role cannot edit meeting notes.")
        self._repository.change_meeting(meeting_id, change)


class SendNudge(_UseCase):
    def execute(self, actor: Actor, label: str) -> None:
        if actor.role != "sasria":
            raise NotAllowed("Only collaborators can send nudges.")
        label = clip(label, 120)
        if not label:
            raise InvalidReport("Choose what to nudge about.")
        self._repository.add_nudge(label, {
            "id": new_id(), "title": "Collaborator nudge", "text": "Review the aggregate response delay: " + label,
            "at": domain.iso(self._clock()), "to": "management", "readBy": []})
