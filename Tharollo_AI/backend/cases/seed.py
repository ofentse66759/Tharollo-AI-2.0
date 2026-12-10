"""Fictional demo cases loaded into an empty database (mirrors the frontend's data/demo.ts)."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from .domain import date_input, iso

CAMPUS = {"smu": "Ga-Rankuwa", "spu": "Central Campus", "nmu": "South Campus", "cput": "District Six"}


def demo_data(now: datetime) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    def ago(days: int) -> str:
        return iso(now - timedelta(days=days))

    def due(days: int) -> str:
        return date_input(now, days)

    def sample(case_id, title, description, university, category, status, days, **extra):
        case = {
            "id": case_id, "title": title, "description": description, "reporter": "sample-student",
            "university": university, "campus": CAMPUS[university], "categories": [category], "created": ago(days),
            "status": status, "confidential": False, "collective": False, "participants": [], "privateNotes": {},
            "commitments": [], "referrals": [], "interventions": [], "consent": True, "channel": "Web",
            "updates": [{"id": case_id + "-start", "at": ago(days), "author": "Student",
                         "text": "Fictional concern recorded in Tharollo AI.", "public": True, "status": "Submitted"}],
        }
        case.update(extra)
        return case

    cases = [
        sample("TH-1042", "Outstanding NSFAS allowances",
               "The delayed allowance is affecting food and residence costs. Students need an update before their next payment is due.",
               "smu", "NSFAS and funding", "Awaiting Stakeholder Response", 12, collective=True,
               categories=["NSFAS and funding", "Accommodation"],
               participants=[f"fiction-{i}" for i in range(1, 6)],
               assignment={"owner": "Financial Aid team", "department": "Financial Aid", "due": due(-3)},
               referrals=[{"organisation": "NSFAS", "responsibility": "Check the allowance payment batch and report its status.",
                           "acknowledged": False}],
               commitments=[{"id": "COM-1", "description": "Verify the outstanding payment batch with NSFAS.",
                             "owner": "Financial Aid team", "due": due(-2), "state": "Promised"}],
               updates=[{"id": "u-1", "at": ago(12), "author": "Student", "text": "Collective concern recorded.",
                         "public": True, "status": "Submitted"},
                        {"id": "u-2", "at": ago(9), "author": "SRC representative",
                         "text": "The SRC consolidated the concern for Financial Aid.", "public": True, "status": "Under Review"}]),
        sample("TH-1043", "Emergency residence assistance",
               "A room allocation is needed while the normal process is completed.", "spu", "Accommodation",
               "Action in Progress", 5,
               assignment={"owner": "Residence Services", "department": "Student Housing", "due": due(3)},
               acknowledgementAt=ago(4),
               referrals=[{"organisation": "Accommodation provider", "responsibility": "Check temporary room availability.",
                           "acknowledged": True}]),
        sample("TH-1044", "Registration blocked by fee balance",
               "The registration hold remains after proof of funding was provided.", "nmu",
               "Student debt and financial exclusion", "Submitted", 4),
        sample("TH-1045", "Library access restored", "Students requested longer evening access during assessments.",
               "smu", "Academic concerns", "Resolution Proposed", 10,
               assignment={"owner": "Library Services", "department": "Academic Support", "due": due(2)},
               acknowledgementAt=ago(8),
               updates=[{"id": "u-5", "at": ago(1), "author": "University management",
                         "text": "Evening study access is available until 21:00. Please let us know whether this resolves the concern.",
                         "public": True, "status": "Resolution Proposed"}],
               commitments=[{"id": "COM-5", "description": "Publish extended library hours.", "owner": "Library Services",
                             "due": due(-1), "state": "Implemented", "evidence": "Synthetic library notice posted."}]),
        sample("TH-1046", "Confidential support request",
               "A fictional student requested a private introduction to campus support.", "smu", "Student welfare",
               "Assigned", 2, confidential=True,
               assignment={"owner": "Specialist Student Support", "department": "Student Support", "due": due(1)}),
        sample("TH-1047", "Food support collection hours",
               "The collection slot clashes with lectures. A later collection time was agreed and confirmed.", "cput",
               "Food insecurity", "Resolved", 17, confirmedAt=ago(1), acknowledgementAt=ago(15), collective=True,
               participants=["fiction-6", "fiction-7", "fiction-8"],
               assignment={"owner": "Student Support", "department": "Student Support", "due": due(-6)}),
    ]
    notifications = [{"id": "note-1", "caseId": "TH-1045", "title": "Resolution proposed",
                      "text": "The Library Services response is ready for your review.", "at": ago(1), "to": "student",
                      "readBy": []}]
    meetings = [{"id": "meet-1", "title": "Funding and temporary accommodation", "date": due(4),
                 "agenda": "Confirm the payment review and discuss temporary housing support.", "notes": "", "role": "src"}]
    return cases, notifications, meetings
