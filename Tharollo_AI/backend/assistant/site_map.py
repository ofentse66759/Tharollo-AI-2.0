"""Pages the assistant may link to. Mirrors `nav` in the frontend's data/reference.ts; keep both in step."""

from __future__ import annotations

from dataclasses import dataclass

ROLES = ("student", "src", "management", "sasria", "stakeholder", "admin")


@dataclass(frozen=True)
class Page:
    path: str
    title: str
    purpose: str


PUBLIC_PAGES: tuple[Page, ...] = (
    Page("/", "Home", "What Tharollo AI is, how it works and student rights."),
    Page("/#help", "Human assistance", "How to reach a person for help instead of using the website."),
    Page("/login", "Login / switch role", "Choose a role (student, SRC, university management, Sasria, external stakeholder, administrator) to open its workspace."),
    Page("/universities", "Campus directory", "Find a public university or campus and its official sources."),
    Page("/settings", "Settings and privacy", "Theme, text size, notification and privacy preferences."),
)

ROLE_PAGES: dict[str, tuple[Page, ...]] = {
    "student": (
        Page("/student/dashboard", "Overview", "Summary of your concerns and updates."),
        Page("/student/report", "Report a concern", "Describe a concern in your own words (typed or dictated), review suggested topics, then submit. Can be kept confidential."),
        Page("/student/community", "Community concerns", "See anonymised concerns other students raised and join one that matches yours."),
        Page("/student/concerns", "My concerns", "Track your submitted concerns, read updates, and confirm whether an outcome resolved it or ask for more help."),
        Page("/student/notifications", "Notifications", "Updates about your concerns."),
        Page("/student/support", "Support and rights", "Support options, your rights, and how to talk to someone."),
    ),
    "src": (
        Page("/src/dashboard", "Overview", "Summary of collective concerns."),
        Page("/src/grievances", "Collective concerns", "Review grouped student concerns."),
        Page("/src/assisted-reporting", "Assisted reporting", "Create a report on a student's behalf, with their consent."),
        Page("/src/memorandum", "Memorandum", "Prepare and review a memorandum of collective concerns."),
        Page("/src/collaboration", "Engagement centre", "Schedule and record engagement with the university."),
    ),
    "management": (
        Page("/management/dashboard", "Overview", "Summary of the grievance queue and deadlines."),
        Page("/management/grievances", "Grievances", "Open the queue, assign a responsible team and deadline, record commitments and propose a resolution."),
        Page("/management/interventions", "Intervention evidence", "Historical examples of responses and their documented outcomes."),
        Page("/management/analytics", "Analytics", "Charts of concerns by topic, status and response time."),
        Page("/management/collaboration", "Collaboration", "Meetings and engagement with SRC and stakeholders."),
    ),
    "sasria": (
        Page("/sasria/dashboard", "Overview", "Aggregate service-response delays and nudges."),
        Page("/sasria/financial-impact", "Historical losses", "The 2016 reported-loss snapshot by institution."),
        Page("/sasria/simulator", "Impact simulator", "Run an illustrative financial scenario."),
    ),
    "stakeholder": (
        Page("/stakeholder/dashboard", "Overview", "Summary of cases referred to your organisation."),
        Page("/stakeholder/referrals", "Referrals", "Assigned, non-confidential cases for your organisation."),
        Page("/stakeholder/collaboration", "Collaboration", "Meetings and engagement on referred cases."),
    ),
    "admin": (
        Page("/admin/dashboard", "Overview", "Platform overview and confirmed-resolution measure."),
        Page("/admin/datasets", "Datasets", "Browse and import research datasets."),
        Page("/admin/research", "Research", "Research analytics, including historical stakeholder response times."),
        Page("/admin/model-evaluation", "Model evaluation", "Cross-validated results of the topic classification model."),
    ),
}


ROLE_LABELS = {
    "student": "Student",
    "src": "SRC representative",
    "management": "University management",
    "sasria": "Sasria collaborator",
    "stakeholder": "External stakeholder",
    "admin": "System administrator",
}


def other_workspaces(role: str | None) -> str:
    """Titles (no paths) of other roles' pages, so the guide can say which role to choose on Login."""
    return "\n".join(
        f"- {ROLE_LABELS[other]}: " + ", ".join(page.title for page in pages)
        for other, pages in ROLE_PAGES.items()
        if other != role
    )


def pages_for(role: str | None) -> tuple[Page, ...]:
    """Public pages plus the signed-in role's workspace pages (unknown roles get public pages only)."""
    return PUBLIC_PAGES + ROLE_PAGES.get(role or "", ())
