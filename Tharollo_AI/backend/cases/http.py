"""HTTP routes for shared cases (presentation layer). Validates input, resolves the session, maps errors.

No `from __future__ import annotations` here: FastAPI must see the real `Signed` dependency type,
which is defined inside case_router().
"""

from dataclasses import dataclass
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from ..identity import InvalidSession, SessionIssuer, SignInRejected
from ..rate_limit import RateLimiter
from . import use_cases as uc
from .domain import CATEGORIES, ORGANISATIONS, STATUSES, Actor, CaseNotFound, InvalidReport, NotAllowed

Text = lambda n: Field(default=None, max_length=n)  # noqa: E731 - short field helper
DateStr = Annotated[str, Field(pattern=r"^\d{4}-\d{2}-\d{2}$")]
RoleName = Literal["student", "src", "management", "sasria", "stakeholder", "admin"]


@dataclass
class CaseServices:
    load: uc.LoadWorkspace
    submit: uc.SubmitReport
    join: uc.JoinCase
    withdraw: uc.WithdrawFromCase
    update: uc.UpdateCase
    mark_read: uc.MarkNotificationsRead
    schedule: uc.ScheduleMeeting
    note_meeting: uc.NoteMeeting
    nudge: uc.SendNudge


class SessionBody(BaseModel):
    role: RoleName
    organisation: str | None = Text(80)
    code: str | None = Text(200)
    token: str | None = Text(2000)  # an existing student session to renew (keeps the same student id)


class ReportBody(BaseModel):
    title: str = Field(max_length=200)
    description: str = Field(max_length=4000)
    university: str = Field(pattern=r"^[a-z]{2,12}$")
    campus: str = Field(default="", max_length=120)
    categories: list[str] = Field(min_length=1, max_length=len(CATEGORIES))
    confidential: bool = False
    collective: bool = False
    consent: bool
    channel: str = Field(default="Web", max_length=40)
    attachment: str | None = Text(200)

    @field_validator("categories")
    @classmethod
    def known_categories(cls, value: list[str]) -> list[str]:
        if any(item not in CATEGORIES for item in value):
            raise ValueError("Unknown category.")
        return value


class Assignment(BaseModel):
    owner: str = Field(min_length=1, max_length=120)
    department: str = Field(max_length=120)
    due: DateStr


class Commitment(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    description: str = Field(min_length=1, max_length=500)
    owner: str = Field(max_length=120)
    due: DateStr
    state: Literal["Promised", "Implemented", "Verified"]
    evidence: str | None = Text(500)


class Referral(BaseModel):
    organisation: str
    responsibility: str = Field(max_length=500)

    @field_validator("organisation")
    @classmethod
    def known_organisation(cls, value: str) -> str:
        if value not in ORGANISATIONS:
            raise ValueError("Unknown organisation.")
        return value


class Intervention(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    text: str = Field(max_length=1000)
    rationale: str = Field(max_length=1000)
    verdict: Literal["Accepted", "Modified", "Rejected"]


class PriorityChange(BaseModel):
    value: Literal["Routine", "Priority review", "Urgent support"]
    reason: str = Field(max_length=500)


class UpdateBody(BaseModel):
    status: Literal[STATUSES] | None = None  # type: ignore[valid-type]
    text: str | None = Text(2000)
    public: bool | None = None
    assignment: Assignment | None = None
    commitment: Commitment | None = None
    referral: Referral | None = None
    intervention: Intervention | None = None
    priority: PriorityChange | None = None
    acknowledgeReferral: bool | None = None


class JoinBody(BaseModel):
    note: str | None = Text(500)


class MeetingBody(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    date: DateStr
    agenda: str = Field(default="", max_length=1000)


class NotesBody(BaseModel):
    notes: str = Field(max_length=2000)


class NudgeBody(BaseModel):
    label: str = Field(min_length=1, max_length=120)


class ReadBody(BaseModel):
    id: str | None = Text(200)


def case_router(services: CaseServices, identity: SessionIssuer, sign_in_limits: RateLimiter,
                report_limits: RateLimiter) -> APIRouter:
    router = APIRouter()

    def actor(authorization: Annotated[str | None, Header()] = None) -> Actor:
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(401, "Sign in to continue.")
        try:
            return identity.verify(authorization.removeprefix("Bearer ").strip())
        except InvalidSession as error:
            raise HTTPException(401, "Your session has ended. Please sign in again.") from error

    Signed = Annotated[Actor, Depends(actor)]

    def client(request: Request) -> str:
        return request.client.host if request.client else "unknown"

    def run(action) -> Any:
        try:
            return action()
        except CaseNotFound as error:
            raise HTTPException(404, "That case was not found.") from error
        except NotAllowed as error:
            raise HTTPException(403, str(error)) from error
        except InvalidReport as error:
            raise HTTPException(400, str(error)) from error

    def user(person: Actor) -> dict[str, Any]:
        result: dict[str, Any] = {"id": person.id, "name": person.label, "role": person.role}
        if person.organisation:
            result["organisation"] = person.organisation
        return result

    @router.get("/session/roles")
    def roles() -> dict[str, Any]:
        """Which roles can sign in (staff roles appear only when their access code is configured)."""
        return {"roles": identity.configured_roles()}

    @router.post("/session")
    def sign_in(body: SessionBody, request: Request) -> dict[str, Any]:
        if not sign_in_limits.allow(client(request)):
            raise HTTPException(429, "Too many sign-in attempts. Please wait a minute and try again.")
        try:
            if body.role == "student" and body.token:
                try:
                    token, person = identity.renew_student(body.token)
                except InvalidSession:
                    token, person = identity.sign_in("student", None, None)
            else:
                token, person = identity.sign_in(body.role, body.organisation, body.code)
        except SignInRejected as error:
            raise HTTPException(401, str(error)) from error
        return {"token": token, "user": user(person)}

    @router.get("/workspace")
    def workspace(person: Signed) -> dict[str, Any]:
        return {"user": user(person), **services.load.execute(person)}

    @router.post("/cases")
    def submit(body: ReportBody, person: Signed, request: Request) -> dict[str, str]:
        if not report_limits.allow(client(request)):
            raise HTTPException(429, "Too many reports from this connection. Please try again later.")
        return {"id": run(lambda: services.submit.execute(person, body.model_dump()))}

    @router.post("/cases/{case_id}/join")
    def join(case_id: str, body: JoinBody, person: Signed) -> dict[str, bool]:
        run(lambda: services.join.execute(person, case_id, body.note))
        return {"ok": True}

    @router.post("/cases/{case_id}/withdraw")
    def withdraw(case_id: str, person: Signed) -> dict[str, bool]:
        run(lambda: services.withdraw.execute(person, case_id))
        return {"ok": True}

    @router.post("/cases/{case_id}/updates")
    def update(case_id: str, body: UpdateBody, person: Signed) -> dict[str, bool]:
        run(lambda: services.update.execute(person, case_id, body.model_dump(exclude_none=True)))
        return {"ok": True}

    @router.post("/notifications/read")
    def mark_read(body: ReadBody, person: Signed) -> dict[str, bool]:
        run(lambda: services.mark_read.execute(person, body.id))
        return {"ok": True}

    @router.post("/meetings")
    def schedule(body: MeetingBody, person: Signed) -> dict[str, bool]:
        run(lambda: services.schedule.execute(person, body.model_dump()))
        return {"ok": True}

    @router.post("/meetings/{meeting_id}/notes")
    def note_meeting(meeting_id: str, body: NotesBody, person: Signed) -> dict[str, bool]:
        run(lambda: services.note_meeting.execute(person, meeting_id, body.notes))
        return {"ok": True}

    @router.post("/nudges")
    def nudge(body: NudgeBody, person: Signed) -> dict[str, bool]:
        run(lambda: services.nudge.execute(person, body.label))
        return {"ok": True}

    return router
