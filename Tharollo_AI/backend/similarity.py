"""Privacy-preserving similarity summaries for historical grievance research."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classifier import load_model
from .preprocessing import normalize_text

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = (
    REPOSITORY_ROOT
    / "AIWhisperers_project"
    / "backend"
    / "model notebook"
    / "AI whisper EDA data"
    / "Cleaned_Master_Dataset.csv"
)


def dataset_path() -> Path:
    return Path(os.environ.get("THAROLLO_DATASET_PATH", str(DEFAULT_DATASET))).expanduser()


@lru_cache(maxsize=1)
def _historical_index() -> tuple[pd.DataFrame, np.ndarray]:
    path = dataset_path()
    if not path.is_file():
        raise FileNotFoundError(f"Historical research CSV not found: {path}")
    frame = pd.read_csv(path, low_memory=False)
    required = {"Table", "Validation_Status", "Demand", "Grievance_Category", "Source_URL", "Event_Cluster_ID"}
    if not required.issubset(frame.columns):
        raise ValueError("The historical dataset is missing required grievance fields.")

    # Match the notebook's quote-verified training cohort, remove ambiguous
    # text/category pairs, and deduplicate normalized demands.
    selected = frame.loc[
        frame["Table"].eq("Grievances")
        & frame["Validation_Status"].eq("Quote verified")
        & frame["Grievance_Category"].notna()
        & frame["Grievance_Category"].ne("Other")
        & frame["Demand"].notna()
        & frame["Source_URL"].notna()
        & frame["Event_Cluster_ID"].notna(),
        ["Demand", "Grievance_Category"],
    ].copy()
    selected["_normalised"] = selected["Demand"].map(normalize_text)
    conflict_counts = selected.groupby("_normalised")["Grievance_Category"].nunique()
    conflicts = set(conflict_counts[conflict_counts.gt(1)].index)
    selected = selected.loc[~selected["_normalised"].isin(conflicts)].drop_duplicates("_normalised")
    selected = selected.loc[selected["_normalised"].str.len().ge(3)].reset_index(drop=True)
    if selected.empty:
        raise ValueError("No quote-verified historical grievances are available for matching.")

    _classifier, encoder = load_model()
    vectors = encoder.encode(
        selected["_normalised"].tolist(),
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    # Retain categories only. The historical quote text is not returned by API.
    return selected[["Grievance_Category"]], np.asarray(vectors, dtype=np.float32)


def similar_themes(text: str, limit: int = 3) -> dict[str, Any]:
    query = normalize_text(text)
    if len(query) < 3:
        raise ValueError("Enter at least three characters to compare historical themes.")
    rows, index = _historical_index()
    _classifier, encoder = load_model()
    query_vector = encoder.encode(
        [query], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
    )[0]
    scores = index @ query_vector
    best = np.argsort(scores)[::-1][: max(1, min(limit, 5))]
    result = []
    for index_number in best:
        category = str(rows.iloc[index_number]["Grievance_Category"])
        result.append(
            {
                "category": category,
                "similarity": round(float(scores[index_number]), 3),
            }
        )
    return {
        "label": "Historical research themes",
        "results": result,
        "limitations": "Similarity is an exploratory text match, not a duplicate-case finding or evidence of current campus activity. No historical text or student details are returned.",
    }
