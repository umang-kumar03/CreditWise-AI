from __future__ import annotations

import json

from fastapi import APIRouter

from api import service
from src.features.schema import INPUT_FIELDS, SUPPORTED_TERMS
from src.inference.predictor import ArtifactsUnavailable
from src.utils.config import ARTIFACTS

router = APIRouter(tags=["model"])


@router.get("/health")
def health() -> dict:
    """Always answers. `model_ready` says whether predictions are available."""
    try:
        return {"status": "ok", "model_ready": True, "version": service._load().version}
    except ArtifactsUnavailable as e:
        return {"status": "degraded", "model_ready": False, "detail": str(e)}


@router.get("/model-info")
def model_info() -> dict:
    p = service.predictor()
    m = json.loads((ARTIFACTS / "metrics" / "model_comparison.json").read_text(encoding="utf-8"))[p.name]
    keep = ("model_version", "model_name", "trained_at", "calibration_method", "hyperparameters", "features", "records", "thresholds", "outcome_definition", "cohort_fingerprint")
    return {**{k: p.meta[k] for k in keep}, "test_metrics": m["test"], "later_window_metrics": m["oot36"], "disclaimer": service.DISCLAIMER}


@router.get("/schema")
def schema() -> dict:
    return {"fields": [{"name": f.name, "label": f.label, "type": f.kind, "unit": f.unit, "minimum": f.lo, "maximum": f.hi, "required": f.critical,
                        "categories": list(f.categories), "description": f.description} for f in INPUT_FIELDS], "supported_terms": list(SUPPORTED_TERMS)}
