from __future__ import annotations

from fastapi import APIRouter, HTTPException

from api import service
from api.schemas import BatchRequest, BatchResponse, Driver, PredictRequest, PredictResponse, WhatIfRequest
from src.explainability import shap_engine
from src.inference.assessment import what_if

router = APIRouter(tags=["prediction"])


@router.post("/predict")
def predict(r: PredictRequest) -> PredictResponse:
    out, v = service.run([r.customer], r.assumptions, r.policy)
    if len(v.invalid):
        raise HTTPException(422, v.invalid["problem"].iloc[0])
    resp = PredictResponse(assessment=service.to_assessments(out)[0], disclaimer=service.DISCLAIMER)
    if r.explain:
        p = service.predictor()
        d = shap_engine.drivers(p, out)[0]
        resp.increasing, resp.reducing = ([Driver(**x) for x in d[k]] for k in ("increasing", "reducing"))
        resp.explanation = shap_engine.plain_language(d, out["predicted_pd"].iloc[0], p.meta["thresholds"]["validation_default_rate"])
    return resp


@router.post("/predict-batch")
def predict_batch(r: BatchRequest) -> BatchResponse:
    out, v = service.run(r.customers, r.assumptions, r.policy)
    return BatchResponse(results=service.to_assessments(out), invalid=service.records(v.invalid[["row_number", "problem"]]), summary=v.summary)


@router.post("/what-if")
def scenario(r: WhatIfRequest) -> dict:
    try:
        out = what_if(service.predictor(), r.customer.model_dump(), r.changes, service.assumptions(r.assumptions), service.policy(r.policy), r.new_interest_rate_pct)
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    o, s = service.to_assessments(out.reset_index())
    return {"original": o, "scenario": s, "change": {k: getattr(s, k) - getattr(o, k) for k in ("predicted_pd", "expected_credit_loss", "expected_profit", "installment")
                                                     if getattr(s, k) is not None and getattr(o, k) is not None},
            "note": "Shows how the model responds to different inputs. Not a causal effect."}
