# Tharollo AI Python backend

This local FastAPI service connects the existing exported Sentence-BERT + Linear SVM model to the Next.js concern-reporting prototype.

## Start locally

Keep the Next.js app running in one VS Code terminal. In a second terminal, run:

```powershell
npm run dev:backend
```

The API binds only to `127.0.0.1:8000`. The included PowerShell launcher uses the existing Anaconda Python installation when available. If setting up another Python environment, install `Tharollo_AI/backend/requirements.txt` first and point the launcher to that interpreter.

To connect the browser report classifier, set `NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000` in the root `.env.local`, then restart Next.js. Without that setting the site keeps its browser-only baseline classifier.

## Endpoints

- `GET /health` — local service readiness.
- `GET /model-info` — model and validation limitations.
- `POST /classify` — advisory category suggestions; body `{ "text": "..." }`.
- `POST /similarity` — top historical theme matches; body `{ "text": "...", "limit": 3 }`. Raw historical demands are never returned.
- `GET /monitoring/historical-response` — aggregate reported response-time context, excluding imputed delays.
- `GET /docs` — local interactive API reference.

The model artifacts remain in the existing research workspace at `AIWhisperers_project/backend/model notebook/AI whisper EDA data/final_models/`; the cleaned historical CSV remains beside them. Paths can be overridden using `THAROLLO_MODEL_DIR` and `THAROLLO_DATASET_PATH`.

## Limits and privacy

The classifier is an experimental advisory model trained on a small, quote-verified historical sample. Its output is not a decision, confidence score, automatic case assignment, or replacement for human review. Students can correct its suggestions. The service does not write case records or retain request text; the Next.js demonstration continues to keep synthetic cases in browser storage. Safety-related suggestions surface confidential support. Political/social model labels are presented to students only as the broad `Other` category; the service does not create protest-risk scores or monitor political activity. Historical response timing is incomplete descriptive research and does not estimate whether engagement prevents protest or predict future events.

This local prototype has no secure authentication, database, notification delivery, or official university, NSFAS, DHET, Sasria, or Sasma integration. Do not submit real student information.
