"""Case-sharing rules: who may see and change what. Pure functions, no framework or storage code.

These rules used to run only in the browser (`components/layout/app-provider.tsx`); with a shared
database they must run on the server, so a visitor cannot read other people's reports by picking
a role. Cases are plain JSON-shaped dicts with the same fields as the frontend `Grievance` type.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

Role = Literal["student", "src", "management", "sasria", "stakeholder", "admin"]
ROLES: tuple[Role, ...] = ("student", "src", "management", "sasria", "stakeholder", "admin")
ROLE_LABELS: dict[str, str] = {
    "student": "Student", "src": "SRC representative", "management": "University management",
    "sasria": "Sasria collaborator", "stakeholder": "External stakeholder", "admin": "System administrator",
}
STATUSES = (
    "Submitted", "Acknowledged", "Under Review", "Assigned", "Awaiting Stakeholder Response",
    "Intervention Proposed", "Action in Progress", "Resolution Proposed", "Resolved", "Escalated", "Reopened",
)
CATEGORIES = (
    "NSFAS and funding", "Student debt and financial exclusion", "Accommodation", "Registration", "Academic concerns",
    "Food insecurity", "Student welfare", "Mental health support", "Accessibility and disability support",
    "Discrimination", "Campus safety", "Gender-based violence", "Administrative challenges", "Other",
)
CONFIDENTIAL_CATEGORIES = ("Gender-based violence", "Discrimination", "Campus safety", "Mental health support")
ORGANISATIONS = ("NSFAS", "DHET", "Accommodation provider", "University Ombud", "Student support services",
                 "Other authorised organisation")
LIMITS = {"title": 100, "description": 2000, "note": 500, "text": 2000}
SA_TIME = timezone(timedelta(hours=2))  # South Africa has no daylight saving

Case = dict[str, Any]
Notification = dict[str, Any]
Meeting = dict[str, Any]


class CaseError(Exception):
    """Base class for rule violations the presentation layer maps to HTTP errors."""


class CaseNotFound(CaseError):
    pass


class NotAllowed(CaseError):
    pass


class InvalidReport(CaseError):
    pass


@dataclass(frozen=True)
class Actor:
    """Who is acting. `id` is a stable per-person (students: per-device) identifier from the session."""

    id: str
    role: Role
    organisation: str | None = None

    @property
    def label(self) -> str:
        return self.organisation or ROLE_LABELS[self.role]


def clip(value: str | None, limit: int) -> str:
    return (value or "").strip()[:limit]


def requires_confidential(categories: list[str]) -> bool:
    return any(c in CONFIDENTIAL_CATEGORIES for c in categories) or (bool(categories) and categories[0] == "Student welfare")


def iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def date_input(now: datetime, offset_days: int = 0) -> str:
    """Calendar date (YYYY-MM-DD) in South African time, like the frontend's dateInput()."""
    return (now.astimezone(SA_TIME) + timedelta(days=offset_days)).strftime("%Y-%m-%d")


# ---------------------------------------------------------------- visibility

def permitted(case: Case, actor: Actor) -> bool:
    if actor.role == "student":
        return case["reporter"] == actor.id or (not case["confidential"] and actor.id in case["participants"])
    if actor.role == "src":
        return not case["confidential"] and case["collective"]
    if actor.role == "management":
        return True
    if actor.role == "stakeholder":
        return not case["confidential"] and any(r["organisation"] == actor.organisation for r in case["referrals"])
    return False


def community_view(case: Case, actor: Actor) -> Case:
    own = case["reporter"] == actor.id
    view = copy.deepcopy(case)
    view.update(
        reporter=case["reporter"] if own else "",
        privateNotes={},
        updates=[u for u in view["updates"] if u["public"]],
        participants=[p if p == actor.id else f"anonymous-{i}" for i, p in enumerate(case["participants"])],
    )
    view.pop("attachment", None)
    return view


def redact(case: Case, actor: Actor) -> Case:
    if actor.role == "management":
        return copy.deepcopy(case)
    view = community_view(case, actor)
    note = case["privateNotes"].get(actor.id)
    view["privateNotes"] = {actor.id: note} if note else {}
    if case["reporter"] == actor.id and case.get("attachment"):
        view["attachment"] = case["attachment"]
    return view


def aggregate_view(case: Case) -> Case:
    """Sasria/admin see only patterns: no text, people or organisations."""
    view = copy.deepcopy(case)
    view.update(id="", title="", description="", reporter="", participants=[], privateNotes={}, updates=[],
                referrals=[], interventions=[],
                commitments=[{**c, "id": "", "owner": "", "description": ""} for c in case["commitments"]])
    view.pop("attachment", None)
    for commitment in view["commitments"]:
        commitment.pop("evidence", None)
    if view.get("assignment"):
        view["assignment"] = {**view["assignment"], "owner": ""}
    return view


def visible_meetings(meetings: list[Meeting], actor: Actor) -> list[Meeting]:
    if actor.role not in ("src", "management", "stakeholder"):
        return []
    return [m for m in meetings if actor.role != "stakeholder"
            or (m["role"] == "stakeholder" and m.get("organisation") == actor.organisation)]


def deadline_notices(cases: list[Case], actor: Actor, now: datetime) -> list[Notification]:
    """Upcoming/overdue deadlines on the actor's visible cases (computed, not stored until read)."""
    if actor.role not in ("student", "management", "src", "stakeholder"):
        return []
    today, soon = date_input(now), date_input(now, 2)
    notices: list[Notification] = []
    for case in cases:
        if case["status"] == "Resolved":
            continue
        deadlines = []
        if case.get("assignment") and actor.role != "stakeholder":
            deadlines.append(("assignment", case["assignment"]["due"], "Response expected"))
        deadlines += [(c["id"], c["due"], "Commitment due") for c in case["commitments"]
                      if c["state"] == "Promised" and (actor.role != "stakeholder" or c["owner"] == actor.organisation)]
        for key, due, wording in deadlines:
            if not due or due > soon:
                continue
            late = due < today
            notices.append({
                "id": f"deadline:{actor.role}:{case['id']}:{key}:{due}:{str(late).lower()}", "caseId": case["id"],
                "title": "Overdue action" if late else "Upcoming deadline",
                "text": f"{wording} on {due} for {case['id']}.", "at": due, "to": actor.role, "readBy": [],
            })
    return notices


def visible_notifications(stored: list[Notification], visible_cases: list[Case], actor: Actor,
                          now: datetime) -> list[Notification]:
    case_ids = {c["id"] for c in visible_cases}
    current = deadline_notices(visible_cases, actor, now)
    current_ids = {n["id"] for n in current}
    scoped = [n for n in stored if n["to"] == actor.role
              and (not n.get("organisation") or n["organisation"] == actor.organisation)
              and (not n.get("caseId") or n["caseId"] in case_ids)]
    stored_ids = {n["id"] for n in scoped}
    kept = [n for n in scoped if not n["id"].startswith("deadline:") or n["id"] in current_ids]
    return kept + [n for n in current if n["id"] not in stored_ids]


def workspace(cases: list[Case], notifications: list[Notification], meetings: list[Meeting],
              nudges: list[str], actor: Actor, now: datetime) -> dict[str, Any]:
    """Everything one person may see, already redacted for their role."""
    mine = [redact(c, actor) for c in cases if permitted(c, actor)]
    community = ([community_view(c, actor) for c in cases if c["collective"] and not c["confidential"]]
                 if actor.role in ("student", "src") else [])
    aggregate = ([aggregate_view(c) for c in cases if not c["confidential"]]
                 if actor.role in ("sasria", "admin") else [])
    month = date_input(now)[:7]
    return {
        "cases": mine, "community": community, "aggregate": aggregate,
        "confirmedMonthly": sum(1 for c in cases if (c.get("confirmedAt") or "").startswith(month)),
        "meetings": visible_meetings(meetings, actor), "nudges": nudges,
        "notifications": visible_notifications(notifications, mine, actor, now),
    }


# ---------------------------------------------------------------- changes

def notice(case: Case, to: Role, title: str, text: str, notice_id: str, at: str,
           organisation: str | None = None) -> Notification:
    item = {"id": notice_id, "at": at, "caseId": case["id"], "title": title, "text": text, "to": to, "readBy": []}
    if organisation:
        item["organisation"] = organisation
    return item


def can_join(case: Case, actor: Actor) -> bool:
    return (actor.role == "student" and case["collective"] and not case["confidential"]
            and actor.id not in case["participants"] and case["reporter"] != actor.id)


def joined(case: Case, actor: Actor, note: str | None) -> Case | None:
    if not can_join(case, actor):
        return None
    updated = copy.deepcopy(case)
    updated["participants"].append(actor.id)
    if clip(note, LIMITS["note"]):
        updated["privateNotes"][actor.id] = clip(note, LIMITS["note"])
    return updated


def withdrawn(case: Case, actor: Actor) -> Case | None:
    if actor.role != "student" or actor.id not in case["participants"]:
        return None
    updated = copy.deepcopy(case)
    updated["participants"] = [p for p in case["participants"] if p != actor.id]
    updated["privateNotes"].pop(actor.id, None)
    return updated


def changed(original: Case, actor: Actor, changes: dict[str, Any], update_id: str, now: datetime) -> Case | None:
    """The case after `changes`, or None if this role may not make them (same rules as the frontend)."""
    role = actor.role
    status = changes.get("status")
    if not permitted(original, actor):
        return None
    if role == "student" and (original["status"] != "Resolution Proposed" or status not in ("Resolved", "Reopened")):
        return None
    if role != "student" and status == "Resolved":
        return None
    if role != "management" and any(changes.get(k) for k in ("assignment", "referral", "priority", "intervention")):
        return None
    if role == "stakeholder" and status:
        return None
    if role == "src" and status and status != "Escalated":
        return None
    if original["status"] == "Resolved" and status and status != "Resolved":
        return None

    new_status = status or original["status"]
    text = clip(changes.get("text"), LIMITS["text"])
    if not text:
        if changes.get("commitment"):
            text = "Commitment recorded: " + changes["commitment"]["description"]
        elif changes.get("assignment"):
            text = "Assigned to " + changes["assignment"]["owner"] + "."
        elif changes.get("referral"):
            text = "External assistance requested from " + changes["referral"]["organisation"] + "."
        elif changes.get("acknowledgeReferral"):
            text = "Referral acknowledged."
        else:
            text = new_status
    stamp = iso(now)
    case = copy.deepcopy(original)
    case["status"] = new_status
    if changes.get("assignment"):
        case["assignment"] = changes["assignment"]
    if changes.get("priority"):
        case["priorityOverride"] = changes["priority"]
    if new_status == "Acknowledged":
        case["acknowledgementAt"] = original.get("acknowledgementAt") or stamp
    if new_status == "Resolved":
        case["confirmedAt"] = original.get("confirmedAt") or stamp
    if changes.get("commitment"):
        commitment = changes["commitment"]
        case["commitments"] = [c for c in original["commitments"] if c["id"] != commitment["id"]] + [commitment]
    if changes.get("referral") and not original["confidential"]:
        referral = changes["referral"]
        case["referrals"] = [r for r in original["referrals"] if r["organisation"] != referral["organisation"]] + [
            {**referral, "acknowledged": False}]
    elif changes.get("acknowledgeReferral"):
        case["referrals"] = [{**r, "acknowledged": True} if r["organisation"] == actor.organisation else r
                             for r in original["referrals"]]
    if changes.get("intervention"):
        case["interventions"] = original["interventions"] + [changes["intervention"]]
    case["updates"] = original["updates"] + [{
        "id": update_id, "at": stamp, "author": actor.label, "text": text,
        "public": role == "student" or changes.get("public") is True, "status": new_status,
    }]
    return case


def update_notices(case: Case, actor: Actor, changes: dict[str, Any], ids: list[str], now: datetime) -> list[Notification]:
    """Who hears about an update: students' replies go to management; public updates go to the student."""
    status, text, stamp = case["status"], case["updates"][-1]["text"], iso(now)
    if actor.role == "student":
        return [notice(case, "management", status, text, ids[0], stamp)]
    notices = []
    if changes.get("public"):
        notices.append(notice(case, "student", status, text, ids[0], stamp))
    if changes.get("referral"):
        notices.append(notice(case, "stakeholder", "New referral",
                              "An institution requested assistance from " + changes["referral"]["organisation"] + ".",
                              ids[1], stamp))
    return notices
