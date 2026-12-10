# Tharollo AI Python backend

FastAPI service for the Tharollo AI Next.js prototype. It serves the Sentence-BERT + Linear SVM topic classifier (encoder on ONNX Runtime, no PyTorch at runtime), read-only research summaries, an optional OpenAI-powered website guide, and the shared case store (database).

> **New to the project?** To run the backend and frontend on your computer, including access codes, follow https://github.com/ofentse66759/Tharollo-AI/blob/main/LOCAL-SETUP.md. For the demo script and deployment, see https://github.com/ofentse66759/Tharollo-AI/blob/main/TEAM-GUIDE.md.

## Set up (once)

From `Tharollo_AI/backend`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

`requirements.txt` is the runtime set the deployed API needs (no PyTorch). `requirements-dev.txt` adds pytest. `requirements-build.txt` adds what is needed to rebuild the model and export ONNX (install the CPU build of torch first, see below).

### Rebuild the model artifacts (build-time only)

Needed only if `final_models/` is missing or the dataset changes. From `Tharollo_AI/`:

```powershell
.\backend\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\backend\.venv\Scripts\python.exe -m pip install -r backend\requirements-build.txt
$data = '..\AIWhisperers_project\backend\model notebook\AI whisper EDA data'
.\backend\.venv\Scripts\python.exe scripts\rebuild_model.py --dataset "$data\Cleaned_Master_Dataset.csv" --out "$data\final_models"
.\backend\.venv\Scripts\python.exe scripts\export_onnx.py --model-dir "$data\final_models" --dataset "$data\Cleaned_Master_Dataset.csv"
```

- `scripts/rebuild_model.py` reproduces only the notebook's export path: the training cohort, Sentence-BERT (`all-MiniLM-L6-v2`) embeddings of normalised text, nested grouped CV of Random Forest / Logistic Regression / Linear SVM, and the final Linear SVM grid search. It writes `semantic.joblib`, `sentence_encoder/`, `validation_results.csv` and `model_comparison.csv`. On the 3,776-row dataset it reproduces the notebook exactly: 429 examples, 178 groups, best `C=1`, Linear SVM macro F1 67.62%.
- `scripts/export_onnx.py` exports the encoder to `onnx_encoder/` (`model.onnx`, `tokenizer.json`, `encoder.json`) and **fails unless the ONNX embeddings match the PyTorch encoder**. Measured result: minimum cosine 1.000000, max difference 1.8e-07, 100% identical predictions on 433 texts. An int8-quantised version (23 MB) was tried and rejected: it changed 5 of 429 predictions.

Serving needs `semantic.joblib`, `onnx_encoder/`, the two evaluation CSVs and `Cleaned_Master_Dataset.csv`. `sentence_encoder/` is build-only and git-ignored.

### Tests

From `Tharollo_AI/`:

```powershell
.\backend\.venv\Scripts\python.exe -m pytest tests -q
```

70 tests cover the confidential-support check, safety-category handling in `/classify`, `/model-evaluation`, the website guide (link allow-list, crisis short-circuit, validation), the rate limiter and the shared case store (rules, sign-in, cross-device sharing, permissions, concurrency). They use fakes and in-memory SQLite, so they need no model artifacts, no OpenAI key and no database server.

### Model checks (after any rebuild or re-export)

```powershell
.\backend\.venv\Scripts\python.exe scripts\verify_models.py            # runtime install is enough
.\backend\.venv\Scripts\python.exe scripts\verify_models.py --parity   # also ONNX vs PyTorch (needs requirements-build.txt)
```

It runs the classifier on 30 new grievances written for the check (3 per class, not in the training data), the safety rules, similarity search, determinism and, with `--parity`, the ONNX-vs-PyTorch comparison. Last run: top-1 23/30, top-3 28/30, parity 100%. This is a sanity check, not an accuracy estimate (use the cross-validated macro F1 of 67.62%). Known weak class: **Political & social** (10 training examples, 0/3 top-1). The site maps it to "Other", so the effect on users is small.

## Start locally

Keep the Next.js app running in one terminal. In a second terminal, from `Tharollo_AI/backend`:

```powershell
.\dev.ps1
```

The API binds to `127.0.0.1:8000`. The launcher loads `backend/.env` if present (copy `.env.example`), then uses `backend/.venv`, Anaconda, or `python` on PATH. In the frontend's `.env.local`, set `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000` and restart Next.js.

Measured locally: ~315 MB memory, ~8 ms per classification.

## Endpoints

- `GET /health` — readiness.
- `GET /model-info` — model, runtime and validation limitations.
- `GET /model-evaluation` — cross-validated metrics for the compared models, plus per-fold scores for the selected Linear SVM. Used by Admin › Model evaluation.
- `POST /classify` — advisory topic suggestions; body `{ "text": "..." }`. Used by Report a concern.
- `POST /similarity` — top historical theme matches; body `{ "text": "...", "limit": 3 }`. Raw historical demands are never returned. Not used by the frontend.
- `GET /monitoring/historical-response` — reported response times from quote-verified stakeholder-response records, excluding imputed delays (69 observations; most are same-day, so the median is 0). Used by Admin › Research.
- `GET /assistant/status` and `POST /assistant` — the website guide (below).
- Shared cases (below): `GET /session/roles`, `POST /session`, `GET /workspace`, `POST /cases`, `POST /cases/{id}/join`, `/withdraw`, `/updates`, `POST /notifications/read`, `POST /meetings`, `POST /meetings/{id}/notes`, `POST /nudges`.
- `GET /docs` — interactive API reference.

Allowed browser origins come from `THAROLLO_ALLOWED_ORIGINS` (comma-separated). The default is `http://127.0.0.1:4176,http://localhost:4176`.

## Shared cases (database)

Reports, updates, assignments, commitments, referrals, community joins, notifications and meetings are stored on the server, so a student's report reaches management on another device and replies come back. Drafts, theme and display preferences stay in each browser.

- **Sign-in.** Students need no account: the first sign-in gives the device an anonymous student id inside a signed session (180 days), so each device sees only its own reports plus anonymised community concerns. Staff roles (SRC, management, stakeholder, Sasria, admin) enter the access code set in `THAROLLO_CODE_<ROLE>`. A role with no code cannot sign in. Staff sessions last 12 hours. Sessions are HMAC-SHA256 tokens signed with `THAROLLO_SESSION_SECRET` (standard library only; no session table). Sign-in is rate-limited per IP so codes cannot be guessed quickly. The code identifies a team, not a person: everyone with the management code is "University management".
- **Who sees what** is decided on the server (`backend/cases/domain.py`), using the rules the frontend used to apply in the browser. Students see their own reports, plus cases they joined if those aren't confidential. SRC sees collective, non-confidential cases; stakeholders see non-confidential cases referred to their organisation; management sees everything; Sasria and admin see anonymised aggregates only. Other people's names, notes, attachments and internal updates are removed before a case leaves the server. Requests for a case you cannot see return 404, so its existence is not revealed.
- **Confidentiality** is decided on the server when a report is submitted. A report is confidential if the reporter ticks it, if a chosen topic requires it, or if the ML model's reading of the text suggests a safety topic. Confidential reports never appear in community lists, SRC views, referrals or aggregates.
- **Design.** `backend/cases/`: `domain.py` (rules, pure functions), `ports.py` (`CaseRepository`, `TopicSuggester`), `use_cases.py` (one class per operation), `sql_repository.py` (SQLAlchemy Core adapter), `http.py` (FastAPI routes and input validation), `seed.py` (six fictional demo cases loaded into an empty database when `THAROLLO_SEED_DEMO=true`). `backend/identity.py` issues and checks sessions. `main.py` wires everything together.
- **Storage.** Each case is one JSON document (JSONB on Postgres), because its updates and commitments are always read and written together. Changes lock the row (`SELECT … FOR UPDATE`), so simultaneous edits are not lost (tested with 16 concurrent updates). Tables are created on start-up. Production uses Postgres via `DATABASE_URL`; without it, a local SQLite file at `backend/.data/tharollo.db` is used (gitignored), so local development needs no Docker.
- **Local codes.** Add `THAROLLO_SESSION_SECRET` and the `THAROLLO_CODE_*` values to `backend/.env` (see `.env.example`).
- **Tests.** `tests/test_cases_domain.py` covers the rules. `tests/test_cases_api.py` covers HTTP, sign-in, cross-device sharing, server-side permissions and concurrency, using in-memory SQLite. To run the same tests on Postgres, set `THAROLLO_TEST_DATABASE_URL` to a throwaway database (they passed on Postgres 17).

## Website guide (OpenAI)

Answers "how do I…" questions about the site and links to pages. It is **off** unless both `OPENAI_API_KEY` and `THAROLLO_ASSISTANT_MODEL` are set, and the frontend widget only appears when it is on.

- **Design.** `backend/assistant/`: `site_map.py` (the only pages it may link to, per role; mirrors `nav` in the frontend's `data/reference.ts`), `ports.py` (the `NavigatorModel` interface, no OpenAI import), `use_case.py` (`AnswerNavigationQuestion`), `openai_navigator.py` (Responses API with structured output). A direct API call was chosen over LangChain/LlamaIndex: the task is a single structured prompt over ~40 pages.
- **Safety.** Questions mentioning danger, violence, abuse or self-harm never reach the model; they get a fixed reply pointing to campus security, emergency services and student support, plus links to Human assistance and, for students, Support and a confidential report. The model can't see cases, is told not to give advice or ask for personal details, and treats user text as a question, not instructions.
- **Output checks.** Links are kept only if they are in the user's role site map (titles come from the site map, not the model); replies are capped at 900 characters; the frontend also drops any non-site link.
- **Privacy and cost.** Requests use `store=False`, and the service logs no question text. Rate limits per client IP (`THAROLLO_ASSISTANT_PER_MINUTE`, default 6; `THAROLLO_ASSISTANT_PER_DAY`, default 60) and a total daily cap (`THAROLLO_ASSISTANT_DAILY_TOTAL`, default 2000) bound spend. Limits are in memory, which is correct for one instance; a shared store such as Redis is only needed if the API is scaled out.
- **Model.** Set `THAROLLO_ASSISTANT_MODEL` to a small, fast OpenAI model from OpenAI's current list. For reasoning models, `THAROLLO_ASSISTANT_REASONING_EFFORT=minimal` keeps answers fast.

## Deploy (Render)

`Dockerfile` (repository root) builds a slim image with the runtime requirements, the serving artifacts and the dataset; it runs as a non-root user on `$PORT`. `render.yaml` is a Render Blueprint: the API (`starter` plan, health check `/health`) plus a **Render Postgres** database (`basic-256mb`, paid). Render's free Postgres is deleted 30 days after creation, so use `free` only for a short demo. The database accepts no internet connections; the API reaches it over Render's private network, and `DATABASE_URL` and `THAROLLO_SESSION_SECRET` are filled in automatically. In Render: **New › Blueprint**, pick this repository, then set:

| Variable | Value |
|---|---|
| `THAROLLO_ALLOWED_ORIGINS` | Your Netlify URL, e.g. `https://tharollo-ai.netlify.app` |
| `THAROLLO_CODE_SRC`, `_MANAGEMENT`, `_STAKEHOLDER`, `_SASRIA`, `_ADMIN` | Long random access codes, shared only with each team. Leave a role empty to disable it. |
| `OPENAI_API_KEY` | Secret, set in the Render dashboard only |
| `THAROLLO_ASSISTANT_MODEL` | Your chosen OpenAI model |

The artifacts must be committed for the image to build. `model.onnx` is 86 MB: GitHub accepts it (limit 100 MB) with a warning; Git LFS avoids the warning.

After each deploy, check the live API (standard library only; sends at most two assistant questions):

```powershell
python scripts\smoke_test.py --base-url https://<your-api>.onrender.com --origin https://<your-site>.netlify.app
```

## Limits and privacy

The classifier is an experimental advisory model trained on a small, quote-verified historical sample. Its output is not a decision, confidence score, automatic case assignment, or replacement for human review. Students can correct its suggestions. Classification and assistant text is not retained; submitted reports are stored in the case database. Safety-related suggestions surface confidential support. Political/social model labels are presented to students only as the broad `Other` category; the service does not create protest-risk scores or monitor political activity. Historical response timing is incomplete descriptive research and does not estimate whether engagement prevents protest or predict future events.

Access codes are team passwords, not personal accounts: there is no per-person login, audit trail of who in a team acted, password reset, or email/SMS notification delivery, and no official university, NSFAS, DHET, Sasria, or Sasma integration. Reports are not encrypted beyond what the database host provides. Do not submit real student information.
