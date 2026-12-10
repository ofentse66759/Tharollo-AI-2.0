"""SQL adapter for CaseRepository (SQLAlchemy Core). Postgres in production, SQLite for local dev and tests.

Each case is one JSON document (its updates, commitments and referrals always load and save together),
so there is no ORM mapping layer. Changes lock the row (`SELECT ... FOR UPDATE` on Postgres) so two
people editing the same case cannot overwrite each other.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from contextlib import nullcontext

from sqlalchemy import (JSON, Column, DateTime, Integer, MetaData, String, Table, create_engine, delete, func,
                        insert, select, update)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
from sqlalchemy.pool import StaticPool

from .domain import Case, Meeting, Notification

Document = JSON().with_variant(JSONB(), "postgresql")
metadata = MetaData()
cases = Table("cases", metadata,
              Column("id", String(20), primary_key=True),
              Column("doc", Document, nullable=False),
              Column("version", Integer, nullable=False, default=1),
              Column("updated_at", DateTime(timezone=True), server_default=func.now(), nullable=False))
notifications = Table("notifications", metadata,
                      Column("seq", Integer, primary_key=True, autoincrement=True),
                      Column("id", String(200), unique=True, nullable=False),
                      Column("doc", Document, nullable=False))
meetings = Table("meetings", metadata,
                 Column("id", String(64), primary_key=True),
                 Column("doc", Document, nullable=False))
nudges = Table("nudges", metadata, Column("label", String(120), primary_key=True))


def database_url(raw: str) -> str:
    """Render and others give postgres:// or postgresql:// URLs; use the psycopg 3 driver for both."""
    for prefix in ("postgres://", "postgresql://"):
        if raw.startswith(prefix):
            return "postgresql+psycopg://" + raw[len(prefix):]
    return raw


def make_engine(url: str) -> Engine:
    url = database_url(url)
    if url.startswith("sqlite"):
        options: dict = {"connect_args": {"check_same_thread": False}}
        if url in ("sqlite://", "sqlite:///:memory:"):
            options["poolclass"] = StaticPool  # one shared in-memory database (tests)
        return create_engine(url, **options)
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5, pool_recycle=1800)


class SqlCaseRepository:
    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        # SQLite ignores FOR UPDATE, so serialise read-modify-write in-process (local dev is one process).
        # Postgres relies on its row locks instead.
        self._write_lock = threading.Lock() if engine.dialect.name == "sqlite" else nullcontext()

    def create_schema(self) -> None:
        metadata.create_all(self._engine)

    def seed_if_empty(self, data: tuple[list[Case], list[Notification], list[Meeting]]) -> bool:
        with self._engine.begin() as connection:
            if connection.execute(select(func.count()).select_from(cases)).scalar_one():
                return False
            demo_cases, demo_notifications, demo_meetings = data
            connection.execute(insert(cases), [{"id": c["id"], "doc": c, "version": 1} for c in demo_cases])
            if demo_notifications:
                connection.execute(insert(notifications), [{"id": n["id"], "doc": n} for n in demo_notifications])
            if demo_meetings:
                connection.execute(insert(meetings), [{"id": m["id"], "doc": m} for m in demo_meetings])
            return True

    # --- cases
    def list_cases(self) -> list[Case]:
        with self._engine.connect() as connection:
            rows = connection.execute(select(cases.c.doc).order_by(cases.c.updated_at.desc(), cases.c.id)).scalars()
            return sorted(rows, key=lambda c: c["created"], reverse=True)

    def add_case(self, case: Case, new_notifications: list[Notification]) -> None:
        with self._engine.begin() as connection:
            connection.execute(insert(cases).values(id=case["id"], doc=case, version=1))
            self._insert_notifications(connection, new_notifications)

    def change_case(self, case_id: str,
                    change: Callable[[Case], tuple[Case, list[Notification]] | None]) -> Case | None:
        with self._write_lock, self._engine.begin() as connection:
            row = connection.execute(
                select(cases.c.doc, cases.c.version).where(cases.c.id == case_id).with_for_update()).first()
            if row is None:
                return None
            result = change(row.doc)
            if result is None:
                return row.doc
            case, new_notifications = result
            connection.execute(update(cases).where(cases.c.id == case_id)
                               .values(doc=case, version=row.version + 1, updated_at=func.now()))
            self._insert_notifications(connection, new_notifications)
            return case

    # --- notifications
    def list_notifications(self) -> list[Notification]:
        with self._engine.connect() as connection:
            return list(connection.execute(select(notifications.c.doc).order_by(notifications.c.seq.desc())).scalars())

    def add_notifications(self, new_notifications: list[Notification]) -> None:
        with self._engine.begin() as connection:
            self._insert_notifications(connection, new_notifications)

    def mark_read(self, notification_ids: list[str], reader: str) -> None:
        if not notification_ids:
            return
        with self._write_lock, self._engine.begin() as connection:
            rows = connection.execute(select(notifications.c.id, notifications.c.doc)
                                      .where(notifications.c.id.in_(notification_ids)).with_for_update()).all()
            for row in rows:
                if reader not in row.doc["readBy"]:
                    connection.execute(update(notifications).where(notifications.c.id == row.id)
                                       .values(doc={**row.doc, "readBy": [*row.doc["readBy"], reader]}))

    # --- meetings and nudges
    def list_meetings(self) -> list[Meeting]:
        with self._engine.connect() as connection:
            return sorted(connection.execute(select(meetings.c.doc)).scalars(), key=lambda m: m["date"])

    def add_meeting(self, meeting: Meeting, new_notifications: list[Notification]) -> None:
        with self._engine.begin() as connection:
            connection.execute(insert(meetings).values(id=meeting["id"], doc=meeting))
            self._insert_notifications(connection, new_notifications)

    def change_meeting(self, meeting_id: str, change: Callable[[Meeting], Meeting | None]) -> None:
        with self._write_lock, self._engine.begin() as connection:
            row = connection.execute(select(meetings.c.doc).where(meetings.c.id == meeting_id).with_for_update()).first()
            if row is not None and (changed := change(row.doc)) is not None:
                connection.execute(update(meetings).where(meetings.c.id == meeting_id).values(doc=changed))

    def list_nudges(self) -> list[str]:
        with self._engine.connect() as connection:
            return list(connection.execute(select(nudges.c.label).order_by(nudges.c.label)).scalars())

    def add_nudge(self, label: str, notification: Notification) -> None:
        with self._engine.begin() as connection:
            connection.execute(delete(nudges).where(nudges.c.label == label))
            connection.execute(insert(nudges).values(label=label))
            self._insert_notifications(connection, [notification])

    @staticmethod
    def _insert_notifications(connection, new_notifications: list[Notification]) -> None:
        if not new_notifications:
            return
        existing = set(connection.execute(select(notifications.c.id).where(
            notifications.c.id.in_([n["id"] for n in new_notifications]))).scalars())
        fresh = [{"id": n["id"], "doc": n} for n in new_notifications if n["id"] not in existing]
        if fresh:
            connection.execute(insert(notifications), fresh)
