# File: Tharollo_AI/scripts/rebuild_model.py
"""Rebuild the deployed Sentence-BERT + Linear SVM artifacts without running the whole notebook.

Reproduces only the export path of Tharollo_AI_Grievance_Model_Executed_2.ipynb:
  cell 1   training cohort (quote-verified, conflict-free, deduplicated) + connected-component groups
  cell 41  normalize_text (imported from backend.preprocessing, which is identical)
  X_check  all-MiniLM-L6-v2 embeddings of normalised demands
  cell 73  nested grouped CV of RF / LR / Linear SVM  -> validation_results.csv, model_comparison.csv
  cell 75  final Linear SVM GridSearchCV on all rows  -> semantic.joblib
  cell 76  encoder export                             -> sentence_encoder/

Usage (from Tharollo_AI/):
  backend/.venv/Scripts/python.exe scripts/rebuild_model.py --dataset <Cleaned_Master_Dataset.csv> --out <final_models dir>
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.preprocessing import normalize_text  # noqa: E402

ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def training_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Notebook cell 1, unchanged in behaviour."""
    g = df.loc[(df.Table == "Grievances") & (df.Validation_Status == "Quote verified")].copy()
    g = g[g.Grievance_Category.ne("Other")].dropna(
        subset=["Demand", "Grievance_Category", "Source_URL", "Event_Cluster_ID"]
    )
    g["norm"] = g.Demand.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    counts = g.groupby("norm").Grievance_Category.nunique()
    g = g[~g.norm.isin(counts[counts > 1].index)].reset_index(drop=True)

    parent = list(range(len(g)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for col in ["Source_URL", "Event_Cluster_ID", "norm"]:
        seen: dict[object, int] = {}
        for i, value in enumerate(g[col]):
            if value in seen:
                parent[root(i)] = root(seen[value])
            else:
                seen[value] = i
    g["group"] = [root(i) for i in range(len(g))]
    return g.drop_duplicates("norm").reset_index(drop=True)


def candidates() -> dict[str, tuple[object, dict[str, list]]]:
    """Notebook cell 72."""
    return {
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=1),
            {"max_depth": [5, 10, None], "min_samples_leaf": [1, 3, 5]},
        ),
        "Logistic Regression": (
            LogisticRegression(class_weight="balanced", max_iter=5000, random_state=42),
            {"C": [0.01, 0.05, 0.1, 0.5, 1]},
        ),
        "Linear SVM": (
            LinearSVC(class_weight="balanced", max_iter=10000, random_state=42),
            {"C": [0.01, 0.05, 0.1, 0.5, 1]},
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.dataset, low_memory=False)
    g = training_cohort(df)
    print(f"Dataset {df.shape} | Examples: {len(g)} | Groups: {g.group.nunique()}")

    encoder = SentenceTransformer(ENCODER_NAME, device="cpu")
    X = np.asarray(
        encoder.encode(g["Demand"].map(normalize_text).tolist(), normalize_embeddings=True, convert_to_numpy=True)
    )
    y = g["Grievance_Category"].to_numpy()
    groups = g["group"].to_numpy()
    labels = np.unique(y)

    outer_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    inner_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=123)
    scorer = make_scorer(f1_score, average="macro", labels=labels, zero_division=0)

    def macro(metric, truth, pred):
        return metric(truth, pred, average="macro", labels=labels, zero_division=0) * 100

    rows = []
    splits = list(outer_cv.split(X, y, groups))
    for name, (classifier, params) in candidates().items():
        for fold, (tr, te) in enumerate(splits, start=1):
            search = GridSearchCV(classifier, params, cv=inner_cv, scoring=scorer, n_jobs=1, error_score="raise")
            search.fit(X[tr], y[tr], groups=groups[tr])
            train_pred, test_pred = search.predict(X[tr]), search.predict(X[te])
            train_f1, test_f1 = macro(f1_score, y[tr], train_pred), macro(f1_score, y[te], test_pred)
            rows.append({
                "Model": name, "Fold": fold,
                "Accuracy (%)": accuracy_score(y[te], test_pred) * 100,
                "Macro Precision (%)": macro(precision_score, y[te], test_pred),
                "Macro Recall (%)": macro(recall_score, y[te], test_pred),
                "Macro F1 (%)": test_f1, "Training F1 (%)": train_f1, "F1 Gap (pp)": train_f1 - test_f1,
                "Best Parameters": search.best_params_,
            })
        print(f"{name}: nested CV done")

    results = pd.DataFrame(rows)
    comparison = (
        results.drop(columns=["Fold", "Best Parameters"]).groupby("Model").mean()
        .sort_values("Macro F1 (%)", ascending=False)
    )
    print(comparison.round(2).to_string())

    svm, svm_params = candidates()["Linear SVM"]
    final = GridSearchCV(svm, svm_params, scoring=scorer, cv=inner_cv, n_jobs=1, refit=True)
    final.fit(X, y, groups=groups)
    model = final.best_estimator_
    print(f"Final Linear SVM best params: {final.best_params_} | samples: {len(X)} | classes: {len(model.classes_)}")

    args.out.mkdir(parents=True, exist_ok=True)
    encoder_dir = args.out / "sentence_encoder"
    if encoder_dir.exists():
        shutil.rmtree(encoder_dir)
    joblib.dump(model, args.out / "semantic.joblib")
    encoder.save(str(encoder_dir))
    results.to_csv(args.out / "validation_results.csv", index=False)
    comparison.to_csv(args.out / "model_comparison.csv")
    print(f"Exported to {args.out.resolve()}")


if __name__ == "__main__":
    main()
