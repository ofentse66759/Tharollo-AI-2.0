"""Pre-deploy model checks: run after rebuilding or re-exporting the model.

    python scripts/verify_models.py            # behaviour checks (runtime requirements only)
    python scripts/verify_models.py --parity   # also compare ONNX with the PyTorch encoder
                                               # (needs requirements-build.txt + torch)

The 30 grievances below were written for this check and are not in the training
data. They are a sanity check that each class still behaves sensibly, not an
accuracy estimate: the honest estimate is the grouped cross-validation score in
model_comparison.csv (macro F1 67.62%).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.classifier import classify, load_model, model_directory  # noqa: E402
from backend.preprocessing import normalize_text  # noqa: E402
from backend.similarity import dataset_path, similar_themes  # noqa: E402

CASES: dict[str, list[str]] = {
    "Academic": [
        "Our lecturer has not released the test marks and the exam is next week",
        "The department refuses to let us see our exam scripts after the remark request",
        "Too many modules are scheduled at the same time and we cannot attend lectures",
    ],
    "Accommodation": [
        "There is no hot water in our residence and the rooms are overcrowded",
        "Students are sleeping in the library because there are not enough beds at res",
        "The private accommodation the university accredited is unsafe and has no electricity",
    ],
    "Fees & debt": [
        "I cannot register because I still owe the university money from last year",
        "Students with historical debt are being blocked from getting their academic record",
        "The fee increase of ten percent is too high for poor families",
    ],
    "Funding / NSFAS": [
        "NSFAS has not paid our book allowance and meal allowance for three months",
        "My NSFAS funding was cancelled without explanation",
        "The bursary scheme stopped paying living allowances to students",
    ],
    "Governance": [
        "We want the vice-chancellor to resign over corruption and mismanagement at the university",
        "The SRC elections were rigged and management interfered with the results",
        "Council made decisions without consulting students",
    ],
    "Political & social": [
        "Students marched in solidarity with Palestine and against the war",
        "We demand the decolonisation of the curriculum and the removal of colonial statues",
        "Students joined the national shutdown against unemployment and load shedding",
    ],
    "Registration & admission": [
        "The online registration system crashed and many first years could not register",
        "Hundreds of applicants were turned away and not admitted despite qualifying",
        "Late registration has been closed and students are stranded",
    ],
    "Safety & GBV": [
        "A female student was raped near the campus and nothing has been done",
        "Students are demanding action against lecturers accused of sexual harassment",
        "There have been many muggings and stabbings at night near the residences",
    ],
    "Services & infrastructure": [
        "The campus clinic is always closed and there is no transport between campuses",
        "The library wifi and computer labs do not work",
        "Water and electricity cuts on campus have lasted for a week",
    ],
    "Workers & outsourcing": [
        "Cleaners and security guards demand to be insourced and paid a living wage",
        "Outsourced workers have not received their bonuses",
        "Staff are striking for a salary increase",
    ],
}

SAFETY_EXPECTED = {
    "I was sexually harassed by my tutor": True,
    "I feel unsafe walking back to res at night": True,
    "My NSFAS allowance has not been paid": False,
    "The exam was unfair": False,
}


class Report:
    def __init__(self) -> None:
        self.failures: list[str] = []

    def check(self, ok: bool, message: str) -> None:
        print(("  PASS " if ok else "  FAIL ") + message)
        if not ok:
            self.failures.append(message)


def check_classifier(report: Report) -> None:
    print("\n[1] Classifier on 30 new grievances (3 per class)")
    classifier, encoder = load_model()
    classes = [str(c) for c in classifier.classes_]
    report.check(sorted(classes) == sorted(CASES), f"model classes match the expected 10: {classes}")

    top1 = top3 = 0
    for label, texts in CASES.items():
        vectors = encoder.encode([normalize_text(t) for t in texts])
        scores = np.asarray(classifier.decision_function(vectors))
        hits1 = hits3 = 0
        for text, row in zip(texts, scores):
            ranked = [classes[i] for i in np.argsort(row)[::-1][:3]]
            hits1 += ranked[0] == label
            hits3 += label in ranked
            if ranked[0] != label:
                print(f"       miss: {text[:60]!r} -> {ranked}")
        top1 += hits1
        top3 += hits3
        print(f"  {label:<26} top-1 {hits1}/3  top-3 {hits3}/3")
    total = sum(len(t) for t in CASES.values())
    print(f"  overall top-1 {top1}/{total} ({top1 / total:.0%}), top-3 {top3}/{total} ({top3 / total:.0%})")
    # Thresholds sit well below the CV score so only a broken model fails them.
    report.check(top1 / total >= 0.6, "top-1 agreement >= 60%")
    report.check(top3 / total >= 0.85, "top-3 agreement >= 85%")


def check_safety_and_api_shape(report: Report) -> None:
    print("\n[2] Safety rules and /classify output")
    for text, expected in SAFETY_EXPECTED.items():
        result = classify(text)
        report.check(result["confidential_support"] is expected, f"confidential_support={expected} for {text!r}")
        if expected:
            report.check(result["categories"][:2] == ["Gender-based violence", "Campus safety"], "safety categories first")
        else:
            report.check(
                not {"Gender-based violence", "Campus safety"} & set(result["categories"]),
                "no safety categories pre-ticked",
            )
    result = classify("NSFAS has not paid my allowance")
    report.check(result["review_required"] is True, "review_required is always true")
    report.check(result["stakeholders"] == ["University financial aid team"], "funding goes to financial aid team")
    report.check(classify("hi")["categories"] == ["Other"], "too-short text returns Other without calling the model")


def check_similarity(report: Report) -> None:
    print("\n[3] Similar historical themes")
    report.check(dataset_path().is_file(), f"historical dataset present: {dataset_path().name}")
    for query, expected in [
        ("NSFAS has not paid my allowance", "Funding / NSFAS"),
        ("There are not enough beds in residence", "Accommodation"),
    ]:
        result = similar_themes(query, limit=3)
        categories = [r["category"] for r in result["results"]]
        report.check(expected in categories, f"{query!r} -> {categories}")
        report.check(all(set(r) == {"category", "similarity"} for r in result["results"]), "no historical text leaked")


def check_determinism(report: Report) -> None:
    print("\n[4] Determinism")
    text = "The residence has had no water for a week"
    report.check(classify(text) == classify(text), "same input gives the same output")
    _, encoder = load_model()
    vector = encoder.encode([normalize_text(text)])[0]
    report.check(abs(float(np.linalg.norm(vector)) - 1.0) < 1e-4, "embeddings are L2-normalised")


def check_parity(report: Report) -> None:
    print("\n[5] ONNX vs PyTorch encoder parity")
    sys.path.insert(0, str(ROOT / "scripts"))
    from export_onnx import verify  # noqa: PLC0415 - needs torch, so imported only here

    try:
        verify(model_directory(), dataset_path())
        report.check(True, "ONNX embeddings and predictions match the PyTorch encoder")
    except (AssertionError, SystemExit, RuntimeError) as error:
        report.check(False, f"parity failed: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parity", action="store_true", help="also compare with the PyTorch encoder")
    args = parser.parse_args()
    print(f"Model directory: {model_directory()}")
    report = Report()
    check_classifier(report)
    check_safety_and_api_shape(report)
    check_similarity(report)
    check_determinism(report)
    if args.parity:
        check_parity(report)
    print(f"\n{'ALL CHECKS PASSED' if not report.failures else f'{len(report.failures)} CHECK(S) FAILED'}")
    sys.exit(1 if report.failures else 0)


if __name__ == "__main__":
    main()
