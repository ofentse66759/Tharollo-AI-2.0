"""Published cross-validation results for the exported classifier (read-only)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .classifier import model_directory

SELECTED_MODEL = "Linear SVM"
_METRICS = {
    "Accuracy (%)": "accuracy",
    "Macro Precision (%)": "macro_precision",
    "Macro Recall (%)": "macro_recall",
    "Macro F1 (%)": "macro_f1",
    "Training F1 (%)": "training_f1",
    "F1 Gap (pp)": "f1_gap",
}


def _rounded(row: pd.Series) -> dict[str, float]:
    return {key: round(float(row[column]), 2) for column, key in _METRICS.items() if column in row}


def model_evaluation() -> dict[str, Any]:
    directory = model_directory()
    comparison_path = directory / "model_comparison.csv"
    folds_path = directory / "validation_results.csv"
    if not comparison_path.is_file() or not folds_path.is_file():
        raise FileNotFoundError("Evaluation files are missing. Rebuild the model artifacts.")

    comparison = pd.read_csv(comparison_path)
    folds = pd.read_csv(folds_path)
    if "Model" not in comparison.columns or not {"Model", "Fold"}.issubset(folds.columns):
        raise ValueError("Evaluation files do not have the expected columns.")

    selected_folds = folds.loc[folds["Model"].eq(SELECTED_MODEL)].sort_values("Fold")
    return {
        "selected_model": f"Sentence-BERT + {SELECTED_MODEL}",
        "encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "method": "Nested grouped 5-fold cross-validation (4-fold inner grid search); groups keep linked sources, events and duplicate text in one fold.",
        "comparison": [
            {"model": str(row["Model"]), **_rounded(row)} for _, row in comparison.iterrows()
        ],
        "folds": [
            {"fold": int(row["Fold"]), **_rounded(row)} for _, row in selected_folds.iterrows()
        ],
        "limitations": "Development cross-validation on a small, quote-verified historical sample. Not independently validated, not calibrated, and suggestions always require human review.",
    }
