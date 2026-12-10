# Changelog

## [Unreleased] - 2026-12-10

### Added
- **Shared case database** (`backend/cases/`, `backend/identity.py`): reports, updates, assignments, commitments, referrals, community joins, notifications and meetings are stored on the server, so a report made on one device reaches management on another and replies come back. Students are anonymous per device; staff roles sign in with access codes (`THAROLLO_CODE_<ROLE>`, a role with no code is disabled) and get HMAC-signed sessions (`THAROLLO_SESSION_SECRET`). The visibility rules the frontend applied in the browser now run on the server, including redaction and 404 for invisible cases. Confidentiality is decided server-side, including the ML model's reading of the text. Postgres (JSONB, row locks) via `DATABASE_URL`, with SQLite locally. Demo cases are seeded into an empty database. Sign-in and reports are rate-limited. New dependencies: `sqlalchemy`, `psycopg[binary]`. `render.yaml` adds a Render Postgres database, a generated session secret and the access-code variables. 28 new tests (rules, HTTP, cross-device sharing, permissions, 16 concurrent updates), passing on SQLite and Postgres 17. `smoke_test.py` adds read-only session/workspace checks.
- **Website guide**: `GET /assistant/status` and `POST /assistant` (`backend/assistant/`), using OpenAI's Responses API with structured output behind a `NavigatorModel` port. Off unless `OPENAI_API_KEY` and `THAROLLO_ASSISTANT_MODEL` are set. Crisis questions (self-harm, sexual violence, physical abuse such as "he hits me", explicit danger) get a fixed reply without calling the model; links are restricted to the role's site map; paths and URLs are stripped from reply text; the prompt states the user's role and names other roles' workspaces (titles only) so it can say which role to choose; replies are always in English (a question in another language gets "I can only answer in English" plus an English answer); `store=False`; per-IP and daily rate limits (`backend/rate_limit.py`). Tested live with `gpt-4o-mini`: accurate role-aware answers in ~1.5 s, refusals of instruction-override and history-injection attempts, and no financial advice or case lookups.
- **ONNX encoder**: `backend/onnx_encoder.py` and `scripts/export_onnx.py`. The API no longer needs PyTorch: memory dropped from ~1 GB to ~315 MB, classification takes ~8 ms, and predictions are verified identical (cosine 1.000000, 100% agreement on 433 texts).
- Deployment: `Dockerfile`, `.dockerignore`, `render.yaml`, `backend/.env.example`; `dev.ps1` loads `backend/.env`. Image verified locally: 1.07 GB, no PyTorch, runs as non-root `app`, no `.env` or `sentence_encoder/` copied in, ~310 MB memory under a 512 MB limit, all endpoints and CORS checked.

### Fixed (assistant)
- The OpenAI key and model name are trimmed of whitespace and quotes. With `docker run --env-file` and a Windows (CRLF) `.env`, the key kept a trailing `\r` and every assistant call failed as a "connection error".
- `.gitignore` for the repository (secrets, virtual environments, caches, the build-only `sentence_encoder/`).
- `requirements-build.txt` (rebuild/export) and `requirements-dev.txt` (tests), separate from the runtime `requirements.txt`.
- `GET /model-evaluation` returns the exported cross-validation results (model comparison, plus per-fold scores for the selected Linear SVM) from `model_comparison.csv` and `validation_results.csv`.
- Allowed CORS origins come from `THAROLLO_ALLOWED_ORIGINS` (comma-separated) and default to local dev. This is needed for a hosted frontend.
- `scripts/rebuild_model.py` rebuilds `semantic.joblib`, `sentence_encoder/`, `validation_results.csv` and `model_comparison.csv` from `Cleaned_Master_Dataset.csv` using only the notebook's export path. Verified to match the executed notebook: 429 examples, 178 groups, best `C=1`, Linear SVM macro F1 67.62%.
- `scripts/verify_models.py`: pre-deploy model checks (30 new grievances, safety rules, similarity, determinism, optional ONNX parity). `scripts/smoke_test.py`: end-to-end check of a running API, including CORS, for use after each deploy.
- `tests/` (pytest, 70 tests): confidential-support check, safety categories in `/classify`, `/model-evaluation`, the website guide, the rate limiter, and the shared case store.

### Changed
- `requirements.txt` is now runtime-only: `onnxruntime`, `tokenizers` and `openai` replace `sentence-transformers` (and with it PyTorch).
- `/model-info` checks for `onnx_encoder/model.onnx` and reports the runtime.
- Wider confidential-support keyword check: it now covers verb and adjective forms ("sexually harassed", "harassing me", "stalked", "groped", "threatened to kill", "unsafe walking…"). It deliberately skips bare "abuse", "threat" and "violence", which also describe funds, exams and protests.

### Fixed
- "I was sexually harassed…" did not trigger confidential support or the specialist support team, because the keyword check only matched the noun "sexual harassment".
- `/classify` put Gender-based violence and Campus safety on unrelated reports (e.g. "the drape in the lecture hall is broken") when "Safety & GBV" was the model's 2nd or 3rd guess. The frontend treats those topics as confidential, so such reports were hidden. A safety topic is now included only when it is the model's top guess or the keyword check matches.
- `GET /monitoring/historical-response` always returned 0 observations because it read grievance rows. Reported response delays are recorded on `Stakeholder_Responses` rows. It now reads quote-verified stakeholder responses (69 observations).
- `dev.ps1` now prefers `backend/.venv`, so it no longer picks an Anaconda interpreter without the backend's packages.
- The README no longer refers to a `npm run dev:backend` script, which does not exist.
