# File: Tharollo_AI/tests/test_cases_api.py
"""End-to-end through HTTP: sign-in, sharing across 'devices', and server-side visibility.

Uses the real SQL repository and router; only the ML model is a fake. In-memory SQLite by default;
set THAROLLO_TEST_DATABASE_URL to a throwaway Postgres database to run the same tests on Postgres
(its tables are dropped and recreated).
"""

import os

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.cases.seed import demo_data
from backend.cases.sql_repository import SqlCaseRepository, make_engine, metadata
from backend.cases.use_cases import utc_now
from backend.cases.http import case_router
from backend.identity import SessionIssuer
from backend.main import build_case_services
from backend.rate_limit import RateLimiter

CODES = {"src": "src-code", "management": "mgmt-code", "stakeholder": "stake-code", "sasria": "", "admin": ""}


class FakeSuggester:
    def __init__(self, categories):
        self.result = categories

    def categories(self, text):
        return self.result


@pytest.fixture
def api():
    engine = make_engine(os.environ.get("THAROLLO_TEST_DATABASE_URL", "sqlite://"))
    metadata.drop_all(engine)
    repository = SqlCaseRepository(engine)
    repository.create_schema()
    repository.seed_if_empty(demo_data(utc_now()))
    suggester = FakeSuggester(["Accommodation"])
    app = FastAPI()
    many = RateLimiter(1000, 1000, 1000)
    app.include_router(case_router(build_case_services(repository, suggester), SessionIssuer("s" * 40, CODES), many, many))
    client = TestClient(app)
    client.suggester = suggester
    return client


def sign_in(api, role, code=None, organisation=None):
    response = api.post("/session", json={"role": role, "code": code, "organisation": organisation})
    assert response.status_code == 200, response.text
    return {"Authorization": "Bearer " + response.json()["token"]}


REPORT = {"title": "No hot water", "description": "There has been no hot water in block C for a week.",
          "university": "smu", "campus": "Ga-Rankuwa", "categories": ["Accommodation"], "consent": True}


def test_report_from_one_device_reaches_management_on_another(api):
    student = sign_in(api, "student")
    case_id = api.post("/cases", json=REPORT, headers=student).json()["id"]
    manager = sign_in(api, "management", "mgmt-code")
    assert case_id in [c["id"] for c in api.get("/workspace", headers=manager).json()["cases"]]
    # Management replies publicly; the student (on their own device) sees the update and a notification.
    reply = {"status": "Acknowledged", "text": "We are sending a plumber today.", "public": True}
    assert api.post(f"/cases/{case_id}/updates", json=reply, headers=manager).status_code == 200
    mine = api.get("/workspace", headers=student).json()
    case = next(c for c in mine["cases"] if c["id"] == case_id)
    assert case["status"] == "Acknowledged" and case["updates"][-1]["text"] == "We are sending a plumber today."
    assert any(n["caseId"] == case_id and n["title"] == "Acknowledged" for n in mine["notifications"])


def test_other_students_cannot_see_a_report(api):
    case_id = api.post("/cases", json=REPORT, headers=sign_in(api, "student")).json()["id"]
    stranger = sign_in(api, "student")
    view = api.get("/workspace", headers=stranger).json()
    assert case_id not in [c["id"] for c in view["cases"] + view["community"]]
    assert api.post(f"/cases/{case_id}/updates", json={"status": "Reopened"}, headers=stranger).status_code == 404


def test_model_can_make_a_report_confidential(api):
    api.suggester.result = ["Gender-based violence", "Campus safety"]
    student = sign_in(api, "student")
    case_id = api.post("/cases", json={**REPORT, "collective": True}, headers=student).json()["id"]
    case = next(c for c in api.get("/workspace", headers=student).json()["cases"] if c["id"] == case_id)
    assert case["confidential"] is True and case["collective"] is False
    assert case_id not in [c["id"] for c in api.get("/workspace", headers=sign_in(api, "src", "src-code")).json()["cases"]]


@pytest.mark.parametrize("role,code,organisation", [
    ("management", "wrong", None), ("management", None, None),
    ("sasria", "anything", None),          # no code configured: role is disabled
    ("stakeholder", "stake-code", "Not a real org"),
])
def test_sign_in_rejections(api, role, code, organisation):
    response = api.post("/session", json={"role": role, "code": code, "organisation": organisation})
    assert response.status_code == 401


def test_requests_need_a_valid_session(api):
    assert api.get("/workspace").status_code == 401
    assert api.get("/workspace", headers={"Authorization": "Bearer forged.token"}).status_code == 401
    token = sign_in(api, "student")["Authorization"]
    body, signature = token.removeprefix("Bearer ").split(".")
    tampered = {"Authorization": f"Bearer {body}x.{signature}"}
    assert api.get("/workspace", headers=tampered).status_code == 401


def test_student_session_renewal_keeps_identity(api):
    first = api.post("/session", json={"role": "student"}).json()
    renewed = api.post("/session", json={"role": "student", "token": first["token"]}).json()
    assert renewed["user"]["id"] == first["user"]["id"]


def test_role_rules_are_enforced_server_side(api):
    student = sign_in(api, "student")
    case_id = api.post("/cases", json=REPORT, headers=student).json()["id"]
    # A student cannot assign or resolve; management cannot mark resolved for the student.
    assert api.post(f"/cases/{case_id}/updates", json={"status": "Resolved"}, headers=student).status_code == 403
    manager = sign_in(api, "management", "mgmt-code")
    assert api.post(f"/cases/{case_id}/updates", json={"status": "Resolved"}, headers=manager).status_code == 403
    assert api.post("/nudges", json={"label": "Funding"}, headers=manager).status_code == 403
    assert api.post("/cases", json=REPORT, headers=manager).status_code == 403


def test_referral_reaches_only_that_stakeholder(api):
    manager = sign_in(api, "management", "mgmt-code")
    case_id = api.post("/cases", json=REPORT, headers=sign_in(api, "student")).json()["id"]
    referral = {"referral": {"organisation": "DHET", "responsibility": "Review funding rules."}}
    assert api.post(f"/cases/{case_id}/updates", json=referral, headers=manager).status_code == 200
    dhet = api.get("/workspace", headers=sign_in(api, "stakeholder", "stake-code", "DHET")).json()
    nsfas = api.get("/workspace", headers=sign_in(api, "stakeholder", "stake-code", "NSFAS")).json()
    assert case_id in [c["id"] for c in dhet["cases"]] and case_id not in [c["id"] for c in nsfas["cases"]]
    assert any(n["title"] == "New referral" for n in dhet["notifications"])


def test_join_community_concern_and_mark_read(api):
    student = sign_in(api, "student")
    view = api.get("/workspace", headers=student).json()
    assert "TH-1042" in [c["id"] for c in view["community"]]
    assert api.post("/cases/TH-1042/join", json={"note": "Me too"}, headers=student).status_code == 200
    joined = next(c for c in api.get("/workspace", headers=student).json()["cases"] if c["id"] == "TH-1042")
    assert len([p for p in joined["participants"] if not p.startswith("anonymous-")]) == 1
    manager = sign_in(api, "management", "mgmt-code")
    assert api.get("/workspace", headers=manager).json()["notifications"]  # deadline notices exist
    assert api.post("/notifications/read", json={}, headers=manager).status_code == 200
    after = api.get("/workspace", headers=manager).json()["notifications"]
    manager_id = api.get("/workspace", headers=manager).json()["user"]["id"]
    assert all(manager_id in n["readBy"] for n in after)


def test_concurrent_updates_are_not_lost(api):
    """Two managers updating the same case at once: both updates must survive (row lock)."""
    from concurrent.futures import ThreadPoolExecutor

    case_id = api.post("/cases", json=REPORT, headers=sign_in(api, "student")).json()["id"]
    manager = sign_in(api, "management", "mgmt-code")

    def post(n):
        return api.post(f"/cases/{case_id}/updates", json={"text": f"note {n}"}, headers=manager).status_code

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert set(pool.map(post, range(16))) == {200}
    case = next(c for c in api.get("/workspace", headers=manager).json()["cases"] if c["id"] == case_id)
    assert sorted(u["text"] for u in case["updates"][1:]) == sorted(f"note {n}" for n in range(16))


def test_invalid_input_is_rejected(api):
    student = sign_in(api, "student")
    assert api.post("/cases", json={**REPORT, "categories": ["Hacking"]}, headers=student).status_code == 422
    assert api.post("/cases", json={**REPORT, "description": "short"}, headers=student).status_code == 400
    assert api.post("/cases", json={**REPORT, "consent": False}, headers=student).status_code == 400
