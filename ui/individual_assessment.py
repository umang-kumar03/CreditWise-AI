"""Single applicant form."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.features.schema import FIELDS, INPUT_FIELDS, PRIMARY_FORM_FIELDS, SUPPORTED_TERMS
from src.inference.assessment import add_finance, add_policy, score
from src.inference.predictor import Predictor
from src.inference.validation import validate
from ui import prediction_results, state
from ui.components import card_title

GRID = ["annual_inc", "loan_amnt", "term", "int_rate", "fico_score", "dti", "delinq_2yrs", "emp_length"]
assert set(GRID) - {"int_rate"} == set(PRIMARY_FORM_FIELDS)


def _pretty(v: str) -> str:
    return v.replace("_", " ").capitalize()


def _field(name: str, where) -> object:
    key = f"k_ind_{name}"
    if name == "int_rate":
        return where.number_input("Interest Rate (%)", 0.0, 100.0, 11.5, 0.25, key=key, persist_state="session",
                                  help="Used for installment and profit only. The risk model does not use it.")
    f = FIELDS[name]
    if name == "term":
        return where.selectbox(f.label, SUPPORTED_TERMS, key=key, persist_state="session", help=f.description)
    if f.kind == "category":
        return where.selectbox(f.label, f.categories, index=f.categories.index(f.default), format_func=_pretty, key=key, persist_state="session", help=f.description)
    if f.kind == "integer":
        return where.number_input(f.label, int(f.lo), int(f.hi), int(f.default), int(f.step), key=key, persist_state="session", help=f.description)
    return where.number_input(f.label, float(f.lo), float(f.hi), float(f.default), float(f.step), key=key, persist_state="session", help=f.description,
                              format="%.1f" if f.unit == "%" else "%.0f")


def render(predictor: Predictor | None, unavailable: str | None) -> None:
    with st.container(key="card_form"):
        card_title("card", "Check Credit Risk", "Enter applicant details to generate an AI-powered credit risk assessment.")
        values: dict = {}
        for i in range(0, len(GRID), 4):
            for c, name in zip(st.columns(4, gap="medium"), GRID[i:i + 4]):
                values[name] = _field(name, c)
        with st.expander("Additional Credit Information"):
            rest = [f.name for f in INPUT_FIELDS if f.name not in GRID]
            cols = st.columns(4, gap="medium")
            values["customer_id"] = cols[0].text_input("Customer ID", "CUST-001", key="k_ind_customer_id", persist_state="session", max_chars=40)
            for i, name in enumerate(rest, start=1):
                if i % 4 == 0:
                    cols = st.columns(4, gap="medium")
                values[name] = _field(name, cols[i % 4])
        with st.expander("Financial Assumptions and Lending Policy"):
            assumptions, policy = state.finance_panel("ind", _thresholds(predictor), show_rate=False)
        _, mid, side = st.columns([1.15, 1.4, 1.15], gap="medium", vertical_alignment="center")
        with mid, st.container(key="primary_predict"):
            go = st.button("Predict Credit Risk", icon=":material/auto_awesome:", type="primary", width="stretch", disabled=predictor is None,
                           key="btn_predict")
        if go or "ind_scored" in st.session_state:
            side.button("Reset", on_click=state.reset_individual, key="btn_reset_ind", type="tertiary", icon=":material/restart_alt:")
    if predictor is None:
        st.error(f"Prediction is switched off. {unavailable}")
        return

    model_inputs = {k: v for k, v in values.items() if k != "int_rate"}
    if go:
        v = validate(pd.DataFrame([values]), predictor.meta["domain"])
        state.clear("ind_scored", "ind_inputs", *[k for k in st.session_state if isinstance(k, str) and k.startswith(("k_wi_", "k_rate_"))])
        if len(v.invalid):
            st.error(f"Please correct this before predicting: {v.invalid['problem'].iloc[0]}.")
            return
        st.session_state["ind_scored"] = score(predictor, v.valid)
        st.session_state["ind_inputs"] = model_inputs
    if "ind_scored" not in st.session_state:
        return
    if st.session_state["ind_inputs"] != model_inputs:
        st.info("The applicant details have changed since the last prediction. Select Predict Credit Risk to update the result.")
        return
    # The PD is stored; dollars and policy are recomputed from the current assumptions on every run.
    scored = st.session_state["ind_scored"].assign(int_rate=float(values["int_rate"]))
    row = add_policy(add_finance(scored, assumptions), policy)
    prediction_results.render(predictor, row, assumptions, policy)


def _thresholds(predictor):
    return predictor.meta["thresholds"] if predictor else {"policy_max_pd": {"conservative": .12, "balanced": .18, "aggressive": .28}}
