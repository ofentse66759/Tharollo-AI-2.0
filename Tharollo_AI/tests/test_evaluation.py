# File: Tharollo_AI/tests/test_evaluation.py
"""/model-evaluation reads the exported CV files and reports the selected Linear SVM."""

from pathlib import Path

import pytest

from backend.evaluation import model_evaluation

HEADER = "Accuracy (%),Macro Precision (%),Macro Recall (%),Macro F1 (%),Training F1 (%),F1 Gap (pp)"


@pytest.fixture
def model_dir(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("THAROLLO_MODEL_DIR", str(tmp_path))
    return tmp_path


def test_reports_comparison_and_selected_folds(model_dir: Path) -> None:
    (model_dir / "model_comparison.csv").write_text(
        f"Model,{HEADER}\nLinear SVM,73.188,70.89,69.18,67.624,89.05,21.42\nRandom Forest,71.3,69.9,68.5,67.56,97.9,30.4\n"
    )
    (model_dir / "validation_results.csv").write_text(
        f"Model,Fold,{HEADER},Best Parameters\n"
        "Linear SVM,2,70,70,70,65,90,25,\"{'C': 1}\"\n"
        "Linear SVM,1,75,72,70,70,88,18,\"{'C': 1}\"\n"
        "Random Forest,1,81,88,79,81,99,18,\"{}\"\n"
    )
    result = model_evaluation()
    assert result["selected_model"] == "Sentence-BERT + Linear SVM"
    assert result["comparison"][0] == {
        "model": "Linear SVM", "accuracy": 73.19, "macro_precision": 70.89, "macro_recall": 69.18,
        "macro_f1": 67.62, "training_f1": 89.05, "f1_gap": 21.42,
    }
    assert [row["fold"] for row in result["folds"]] == [1, 2]  # selected model only, sorted


def test_missing_files_raise(model_dir: Path) -> None:
    with pytest.raises(FileNotFoundError):
        model_evaluation()
