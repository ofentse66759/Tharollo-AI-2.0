# File: Tharollo_AI/tests/test_cases_domain.py
"""Visibility and change rules for shared cases (pure domain, no database)."""

from datetime import datetime, timezone

import pytest

from backend.cases import domain
from backend.cases.domain import Actor
from backend.cases.seed import demo_data

NOW = datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc)
STUDENT = Actor("stu-a", "student")
OTHER_STUDENT = Actor("stu-b", "student")
SRC = Actor("src-team", "src")
MANAGER = Actor("management-team", "management")
NSFAS = Actor("stakeholder-NSFAS", "stakeholder", "NSFAS")
DHET = Actor("stakeholder-DHET", "stakeholder", "DHET")
SASRIA = Actor("sasria-team", "sasria")


def case(**extra):
    base = {"id": "TH-1", "title": "Title", "description": "Private detail", "reporter": STUDENT.id,
            "university": "smu", "campus": "Ga-Rankuwa", "categories": ["Accommodation"], "created": "2026-12-01T00:00:00Z",
            "status": "Submitted", "confidential": False, "collective": False, "participants": [], "privateNotes": {},
            "updates": [{"id": "u1", "at": "x", "author": "Student", "text": "public", "public": True, "status": "Submitted"},
                        {"id": "u2", "at": "x", "author": "Mgmt", "text": "internal", "public": False, "status": "Submitted"}],
            "referrals": [], "commitments": [], "interventions": [], "consent": True, "channel": "Web",
            "attachment": "file.pdf"}
    base.update(extra)
    return base


def test_confidential_case_is_visible_only_to_reporter_and_management():
    secret = case(confidential=True, collective=True, referrals=[{"organisation": "NSFAS", "responsibility": "", "acknowledged": False}])
    assert domain.permitted(secret, STUDENT) and domain.permitted(secret, MANAGER)
    for other in (OTHER_STUDENT, SRC, NSFAS, SASRIA):
        assert not domain.permitted(secret, other)


def test_stakeholder_sees_only_cases_referred_to_their_organisation():
    referred = case(referrals=[{"organisation": "NSFAS", "responsibility": "Check", "acknowledged": False}])
    assert domain.permitted(referred, NSFAS) and not domain.permitted(referred, DHET)


def test_redaction_hides_other_peoples_details():
    shared = case(collective=True, participants=["stu-b", "stu-c"], privateNotes={"stu-b": "my note", "stu-c": "theirs"})
    view = domain.redact(shared, OTHER_STUDENT)
    assert view["reporter"] == "" and "attachment" not in view
    assert view["privateNotes"] == {"stu-b": "my note"}
    assert view["participants"] == ["stu-b", "anonymous-1"]
    assert [u["id"] for u in view["updates"]] == ["u1"]  # internal update hidden
    own = domain.redact(shared, STUDENT)
    assert own["reporter"] == STUDENT.id and own["attachment"] == "file.pdf"
    assert domain.redact(shared, MANAGER) == shared


def test_aggregate_view_strips_text_and_people():
    view = domain.aggregate_view(case(commitments=[{"id": "c", "description": "d", "owner": "o", "due": "2026-12-01",
                                                    "state": "Promised", "evidence": "e"}]))
    assert view["title"] == view["description"] == view["reporter"] == ""
    assert view["updates"] == [] and "evidence" not in view["commitments"][0]


def test_workspace_scopes_every_section_by_role():
    cases, notifications, meetings = demo_data(NOW)
    student_view = domain.workspace(cases, notifications, meetings, [], Actor("sample-student", "student"), NOW)
    assert "TH-1046" in [c["id"] for c in student_view["cases"]]          # own confidential case
    assert "TH-1046" not in [c["id"] for c in student_view["community"]]  # never in community
    stranger = domain.workspace(cases, notifications, meetings, [], OTHER_STUDENT, NOW)
    assert stranger["cases"] == [] and stranger["notifications"] == []    # nothing of someone else's
    assert stranger["meetings"] == []
    sasria = domain.workspace(cases, notifications, meetings, [], SASRIA, NOW)
    assert sasria["cases"] == [] and all(c["title"] == "" for c in sasria["aggregate"])
    assert all(not c["confidential"] for c in sasria["aggregate"])


@pytest.mark.parametrize("actor,changes,allowed", [
    (STUDENT, {"status": "Resolved"}, False),                       # only after a resolution is proposed
    (MANAGER, {"status": "Resolved"}, False),                       # only the student confirms resolution
    (SRC, {"status": "Escalated"}, False),                          # SRC cannot see a non-collective case
    (MANAGER, {"status": "Acknowledged", "public": True}, True),
    (NSFAS, {"assignment": {"owner": "x", "department": "y", "due": "2026-12-12"}}, False),
])
def test_change_permissions(actor, changes, allowed):
    assert (domain.changed(case(), actor, changes, "id", NOW) is not None) is allowed


def test_student_confirms_resolution_and_management_is_notified():
    proposed = case(status="Resolution Proposed")
    resolved = domain.changed(proposed, STUDENT, {"status": "Resolved"}, "u9", NOW)
    assert resolved["status"] == "Resolved" and resolved["confirmedAt"].startswith("2026-12-10")
    notices = domain.update_notices(resolved, STUDENT, {"status": "Resolved"}, ["n1", "n2"], NOW)
    assert [n["to"] for n in notices] == ["management"]


def test_referral_on_confidential_case_is_ignored():
    secret = case(confidential=True)
    changed = domain.changed(secret, MANAGER, {"referral": {"organisation": "NSFAS", "responsibility": "x"}}, "u", NOW)
    assert changed["referrals"] == []


def test_join_and_withdraw():
    shared = case(collective=True)
    joined = domain.joined(shared, OTHER_STUDENT, "  affected too ")
    assert joined["participants"] == ["stu-b"] and joined["privateNotes"] == {"stu-b": "affected too"}
    assert domain.joined(joined, OTHER_STUDENT, None) is None          # no double join
    assert domain.joined(shared, STUDENT, None) is None                # reporter cannot join own case
    assert domain.joined(case(collective=True, confidential=True), OTHER_STUDENT, None) is None
    left = domain.withdrawn(joined, OTHER_STUDENT)
    assert left["participants"] == [] and left["privateNotes"] == {}


def test_deadline_notices_follow_due_dates():
    overdue = case(assignment={"owner": "Team", "department": "D", "due": "2026-12-08"})
    notices = domain.deadline_notices([overdue], MANAGER, NOW)
    assert notices[0]["title"] == "Overdue action" and notices[0]["id"].endswith(":true")
    assert domain.deadline_notices([overdue], SASRIA, NOW) == []
