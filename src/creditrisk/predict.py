"""Batch / single-record scoring with the saved model.

    python -m creditrisk.predict --input data/sample_applications.csv --output scored.csv
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import pandas as pd

from . import schema as S
from .config import ROOT


class Scorer:
    def __init__(self, model_dir: str | Path | None = None):
        # CREDITRISK_MODEL_DIR lets CI point the scorer at a model trained in the same environment
        d = Path(model_dir) if model_dir else ROOT / os.environ.get("CREDITRISK_MODEL_DIR", "models")
        self.model = joblib.load(d / "credit_model.joblib")
        self.meta = json.loads((d / "model_metadata.json").read_text())
        self.threshold = float(self.meta["decision_threshold"])

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = set(S.MODEL_INPUTS) - set(df.columns)
        if missing:
            raise ValueError(f"Input is missing required columns: {sorted(missing)}")
        pd_hat = self.model.predict_proba(df[S.MODEL_INPUTS])[:, 1]
        out = df.copy()
        out["probability_of_default"] = pd_hat.round(5)
        out["decision"] = ["REJECT" if p >= self.threshold else "APPROVE" for p in pd_hat]
        out["risk_band"] = pd.cut(
            pd_hat, [-1, 0.05, 0.10, 0.20, 1.01], labels=["low", "moderate", "elevated", "high"]
        ).astype(str)
        return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--model-dir", default=None)
    a = ap.parse_args()
    scored = Scorer(a.model_dir).score(pd.read_csv(a.input))
    scored.to_csv(a.output, index=False)
    print(f"Scored {len(scored)} applications -> {a.output}")
    print(scored["decision"].value_counts().to_string())


if __name__ == "__main__":
    main()
