"""Load the production model and score applicants. The only place in the project that predicts PD."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features.engineering import build_features, clean_inputs
from src.features.schema import MODEL_FEATURES, MODEL_INPUTS
from src.utils.config import ARTIFACTS, sha256


class ArtifactsUnavailable(RuntimeError):
    """Trained artifacts are missing or do not match their manifest. Prediction must stay off."""


@dataclass
class Predictor:
    model: object
    preprocessor: object
    calibrator: object
    meta: dict

    @classmethod
    def load(cls, artifacts: Path = ARTIFACTS) -> "Predictor":
        meta_path = Path(artifacts) / "metadata" / "model_metadata.json"
        if not meta_path.exists():
            raise ArtifactsUnavailable("No trained model found. Run scripts/train_models.py first.")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["features"] != MODEL_FEATURES or meta["inputs"] != MODEL_INPUTS:
            raise ArtifactsUnavailable("The saved model was trained with a different feature schema. Retrain it.")
        loaded = {}
        for key, f in meta["files"].items():
            path = Path(artifacts).parent / f["path"]
            if not path.exists():
                raise ArtifactsUnavailable(f"Missing model file: {f['path']}")
            if sha256(path) != f["sha256"]:
                raise ArtifactsUnavailable(f"{f['path']} does not match its recorded checksum")
            loaded[key] = joblib.load(path)
        return cls(loaded["model"], loaded["preprocessor"], loaded["calibrator"], meta)

    @property
    def version(self) -> str:
        return self.meta["model_version"]

    @property
    def name(self) -> str:
        return self.meta["model_name"]

    def features(self, inputs: pd.DataFrame) -> pd.DataFrame:
        return build_features(clean_inputs(inputs))

    def encode(self, inputs: pd.DataFrame) -> np.ndarray:
        return self.preprocessor.transform(self.features(inputs))

    def predict_raw(self, inputs: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.encode(inputs))[:, 1].astype(float)

    def predict_pd(self, inputs: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of charge-off over the contract term."""
        if len(inputs) == 0:
            return np.array([], dtype=float)
        return np.clip(self.calibrator.predict(self.predict_raw(inputs)), 1e-6, 1 - 1e-6)
