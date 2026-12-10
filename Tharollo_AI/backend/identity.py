"""Sign-in for the shared case store: access codes for staff roles, anonymous per-device students.

Sessions are HMAC-SHA256 signed tokens (standard library only): base64url(JSON payload) + "." + signature.
They carry who is acting and expire; the server keeps no session table. Students get a random id on
first sign-in, so each device sees only its own reports. Staff roles need the code set in
THAROLLO_CODE_<ROLE>; a role whose code is unset cannot sign in (fails closed).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import time
from collections.abc import Mapping

from .cases.domain import ORGANISATIONS, ROLES, Actor

STAFF_ROLES = ("src", "management", "stakeholder", "sasria", "admin")
STUDENT_DAYS, STAFF_HOURS = 180, 12


class SignInRejected(Exception):
    pass


class InvalidSession(Exception):
    pass


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


class SessionIssuer:
    def __init__(self, secret: str, codes: Mapping[str, str]) -> None:
        if len(secret) < 32:
            raise ValueError("THAROLLO_SESSION_SECRET must be at least 32 characters.")
        self._key = secret.encode()
        self._codes = {role: code for role, code in codes.items() if code}

    @classmethod
    def from_env(cls, environ: Mapping[str, str] = os.environ) -> SessionIssuer:
        secret = environ.get("THAROLLO_SESSION_SECRET", "").strip()
        if not secret:
            # Fine for local dev; in production set it, or every restart signs everyone out.
            secret = secrets.token_urlsafe(48)
        codes = {role: environ.get(f"THAROLLO_CODE_{role.upper()}", "").strip() for role in STAFF_ROLES}
        return cls(secret, codes)

    def configured_roles(self) -> list[str]:
        return ["student", *[role for role in STAFF_ROLES if role in self._codes]]

    def sign_in(self, role: str, organisation: str | None, code: str | None, student_id: str | None = None,
                now: float | None = None) -> tuple[str, Actor]:
        now = time.time() if now is None else now
        if role not in ROLES:
            raise SignInRejected("Choose a valid role.")
        if role == "stakeholder" and organisation not in ORGANISATIONS:
            raise SignInRejected("Choose a valid organisation.")
        if role == "student":
            actor = Actor(student_id or "stu-" + secrets.token_urlsafe(12), "student")
            lifetime = STUDENT_DAYS * 86_400
        else:
            expected = self._codes.get(role)
            if not expected or not hmac.compare_digest((code or "").strip().encode(), expected.encode()):
                raise SignInRejected("That access code is not valid for this role.")
            # Staff of one role share an identity: the code identifies the team, not a person.
            actor = Actor(f"{role}-{organisation}" if organisation else f"{role}-team", role,  # type: ignore[arg-type]
                          organisation if role == "stakeholder" else None)
            lifetime = STAFF_HOURS * 3_600
        payload = {"sub": actor.id, "role": actor.role, "org": actor.organisation, "exp": int(now + lifetime)}
        return self._sign(payload), actor

    def renew_student(self, token: str, now: float | None = None) -> tuple[str, Actor]:
        """Keep the same student id with a fresh expiry (called when a student signs in again)."""
        actor = self.verify(token, now)
        if actor.role != "student":
            raise InvalidSession("Not a student session.")
        return self.sign_in("student", None, None, student_id=actor.id, now=now)

    def verify(self, token: str, now: float | None = None) -> Actor:
        now = time.time() if now is None else now
        try:
            body, signature = token.split(".")
            expected = _b64(hmac.new(self._key, body.encode(), hashlib.sha256).digest())
            if not hmac.compare_digest(signature, expected):
                raise InvalidSession("Bad signature.")
            payload = json.loads(_unb64(body))
        except (ValueError, json.JSONDecodeError) as error:
            raise InvalidSession("Malformed session.") from error
        if payload.get("exp", 0) < now or payload.get("role") not in ROLES or not isinstance(payload.get("sub"), str):
            raise InvalidSession("Session expired.")
        role = payload["role"]
        if role != "student" and role not in self._codes:
            raise InvalidSession("Role no longer enabled.")  # removing a code signs that role out
        return Actor(payload["sub"], role, payload.get("org"))

    def _sign(self, payload: dict) -> str:
        body = _b64(json.dumps(payload, separators=(",", ":")).encode())
        return body + "." + _b64(hmac.new(self._key, body.encode(), hashlib.sha256).digest())
