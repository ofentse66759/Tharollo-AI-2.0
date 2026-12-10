# File: Tharollo_AI/scripts/export_onnx.py
"""Export the saved Sentence-BERT encoder to ONNX so the API runs without PyTorch.

Build-time only (needs torch + transformers + sentence-transformers, see backend/requirements-build.txt).
Writes <model_dir>/onnx_encoder/{model.onnx, tokenizer.json, encoder.json}, then verifies that the
ONNX embeddings and the classifier's predictions match the PyTorch encoder on the training texts.

Usage (from Tharollo_AI/):
  backend/.venv/Scripts/python.exe scripts/export_onnx.py --model-dir <final_models> --dataset <Cleaned_Master_Dataset.csv>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.onnx_encoder import OnnxSentenceEncoder  # noqa: E402
from backend.preprocessing import normalize_text  # noqa: E402
from scripts.rebuild_model import training_cohort  # noqa: E402


class _Wrapper(torch.nn.Module):
    """Passes inputs by keyword (transformers 5 changed BertModel's positional order)."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):  # noqa: D102
        return self.model(
            input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
        ).last_hidden_state


def export(source: Path, target: Path) -> int:
    target.mkdir(parents=True, exist_ok=True)
    reference = SentenceTransformer(str(source), device="cpu", local_files_only=True)
    max_length = int(reference.max_seq_length)
    tokenizer = AutoTokenizer.from_pretrained(str(source))
    model = AutoModel.from_pretrained(str(source)).eval()

    sample = tokenizer(["export sample"], return_tensors="pt", padding=True)
    inputs = ("input_ids", "attention_mask", "token_type_ids")
    dynamic = {name: {0: "batch", 1: "sequence"} for name in inputs}
    dynamic["last_hidden_state"] = {0: "batch", 1: "sequence"}
    with torch.no_grad():
        torch.onnx.export(
            _Wrapper(model),
            tuple(sample[name] for name in inputs),
            str(target / "model.onnx"),
            input_names=list(inputs),
            output_names=["last_hidden_state"],
            dynamic_axes=dynamic,
            opset_version=17,
            dynamo=False,
        )
    tokenizer.backend_tokenizer.save(str(target / "tokenizer.json"))
    # Pooling settings the runtime must reproduce (all-MiniLM-L6-v2: mean pooling + L2 normalisation).
    (target / "encoder.json").write_text(json.dumps({"max_length": max_length, "pooling": "mean", "normalize": True}))
    return max_length


def verify(model_dir: Path, dataset: Path) -> None:
    texts = training_cohort(pd.read_csv(dataset, low_memory=False))["Demand"].map(normalize_text).tolist()
    texts += ["GBV", "No water at res", "NSFAS has not paid my allowance", "x " * 400]  # short, slang, over-length
    reference = SentenceTransformer(str(model_dir / "sentence_encoder"), device="cpu", local_files_only=True)
    expected = reference.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    actual = OnnxSentenceEncoder(model_dir / "onnx_encoder").encode(texts)

    cosine = np.sum(expected * actual, axis=1)
    classifier = joblib.load(model_dir / "semantic.joblib")
    agree = np.mean(classifier.predict(expected) == classifier.predict(actual))
    print(f"Texts: {len(texts)} | min cosine: {cosine.min():.6f} | max abs diff: {np.abs(expected - actual).max():.2e} | prediction agreement: {agree:.2%}")
    if cosine.min() < 0.9999 or agree < 1.0:
        raise SystemExit("ONNX encoder does not match the PyTorch encoder; do not deploy it.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    args = parser.parse_args()
    max_length = export(args.model_dir / "sentence_encoder", args.model_dir / "onnx_encoder")
    print(f"Exported ONNX encoder (max_length={max_length}) to {args.model_dir / 'onnx_encoder'}")
    verify(args.model_dir, args.dataset)


if __name__ == "__main__":
    main()
