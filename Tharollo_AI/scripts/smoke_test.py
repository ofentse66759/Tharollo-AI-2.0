"""End-to-end check of a running API (local, Docker or Render). Standard library only.

    python scripts/smoke_test.py --base-url http://127.0.0.1:8000
    python scripts/smoke_test.py --base-url https://<your-api>.onrender.com --origin https://<your-site>.netlify.app

--origin also checks that the frontend's origin is allowed by CORS and that an
unknown origin is not. The assistant check sends at most two questions (one is
the crisis reply, which never reaches OpenAI).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

failures: list[str] = []


def check(ok: bool, message: str) -> None:
    print(("PASS " if ok else "FAIL ") + message)
    if not ok:
        failures.append(message)


def call(base: str, path: str, body: dict | None = None, method: str | None = None,
         headers: dict | None = None, timeout: float = 60) -> tuple[int, dict, dict]:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(base + path, data=data, method=method or ("POST" if data else "GET"))
    request.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, _parse(response.read()), dict(response.headers)
    except urllib.error.HTTPError as error:
        return error.code, _parse(error.read()), dict(error.headers)


def _parse(raw: bytes) -> dict:
    """JSON body, or the start of a plain-text one (e.g. a CORS preflight's "OK")."""
    try:
        payload = json.loads(raw) if raw else {}
        return payload if isinstance(payload, dict) else {"value": payload}
    except ValueError:
        return {"raw": raw[:200].decode(errors="replace")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--origin", help="frontend origin to check CORS for")
    parser.add_argument("--skip-assistant", action="store_true")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    started = time.perf_counter()  # the first call may wake a sleeping host
    status, body, _ = call(base, "/health", timeout=120)
    check(status == 200 and body.get("status") == "ok", f"/health ({time.perf_counter() - started:.1f}s)")

    status, body, _ = call(base, "/model-info")
    check(status == 200 and body.get("artifacts_available") is True, "/model-info: model artifacts available")
    check(body.get("automatic_routing") is False, "/model-info: no automatic routing")

    status, body, _ = call(base, "/model-evaluation")
    f1 = next((m.get("macro_f1") for m in body.get("comparison", []) if m.get("model") == "Linear SVM"), None)
    check(status == 200 and f1 == 67.62, f"/model-evaluation: Linear SVM macro F1 = {f1}")

    started = time.perf_counter()
    status, body, _ = call(base, "/classify", {"text": "NSFAS has not paid my allowance and I might lose my room"})
    elapsed = time.perf_counter() - started
    check(status == 200 and "NSFAS and funding" in body.get("categories", []),
          f"/classify funding -> {body.get('categories')} ({elapsed * 1000:.0f} ms)")
    check(body.get("confidential_support") is False and body.get("review_required") is True, "/classify: flags")

    status, body, _ = call(base, "/classify", {"text": "I was sexually harassed near the library"})
    check(status == 200 and body.get("confidential_support") is True
          and body.get("categories", [])[:2] == ["Gender-based violence", "Campus safety"], "/classify: safety pathway")

    status, body, _ = call(base, "/classify", {"text": "x" * 5000})
    check(status == 422, f"/classify rejects over-long input ({status})")

    status, body, _ = call(base, "/similarity", {"text": "NSFAS allowance not paid", "limit": 3})
    results = body.get("results", [])
    check(status == 200 and results and results[0].get("category") == "Funding / NSFAS", "/similarity: funding theme")
    check(all(set(r) == {"category", "similarity"} for r in results), "/similarity: no historical text returned")

    status, body, _ = call(base, "/monitoring/historical-response")
    check(status == 200 and body.get("observations", 0) > 0, f"/monitoring: {body.get('observations')} observations")

    # Shared case store (read-only checks: nothing is written to the live database).
    status, _, _ = call(base, "/workspace")
    check(status == 401, f"/workspace refuses requests without a session ({status})")
    status, body, _ = call(base, "/session", {"role": "management", "code": "definitely-not-the-code"})
    check(status == 401, "/session rejects a wrong access code")
    status, body, _ = call(base, "/session/roles")
    check(status == 200 and "student" in body.get("roles", []), f"/session/roles: {body.get('roles')}")
    status, body, _ = call(base, "/session", {"role": "student"})
    token = body.get("token", "")
    check(status == 200 and bool(token), "/session: anonymous student sign-in")
    status, body, _ = call(base, "/workspace", headers={"Authorization": "Bearer " + token})
    check(status == 200 and body.get("cases") == [] and isinstance(body.get("community"), list),
          f"/workspace: new student sees no one else's reports, {len(body.get('community', []))} community concerns")

    status, body, _ = call(base, "/assistant/status")
    enabled = bool(body.get("enabled"))
    check(status == 200, f"/assistant/status: enabled={enabled}")
    if enabled and not args.skip_assistant:
        status, body, _ = call(base, "/assistant", {"question": "I am being harassed and I am scared", "role": "student"})
        check(status == 200 and body.get("safety_support") is True, "/assistant: crisis reply without the model")
        started = time.perf_counter()
        status, body, _ = call(base, "/assistant", {"question": "How do I report a residence problem?", "role": "student"})
        links = [link.get("path") for link in body.get("links", [])]
        check(status == 200 and body.get("reply") and all(p.startswith("/") for p in links),
              f"/assistant: model answer with site links {links} ({time.perf_counter() - started:.1f}s)")

    if args.origin:
        preflight = {"Origin": args.origin, "Access-Control-Request-Method": "POST",
                     "Access-Control-Request-Headers": "content-type"}
        status, _, headers = call(base, "/classify", method="OPTIONS", headers=preflight)
        allowed = {k.lower(): v for k, v in headers.items()}.get("access-control-allow-origin")
        check(status == 200 and allowed == args.origin, f"CORS allows {args.origin}")
        preflight["Origin"] = "https://not-allowed.example"
        status, _, headers = call(base, "/classify", method="OPTIONS", headers=preflight)
        allowed = {k.lower(): v for k, v in headers.items()}.get("access-control-allow-origin")
        check(allowed is None, "CORS rejects an unknown origin")

    print("\nALL CHECKS PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
