"""CreditWise AI: single-page Streamlit application. Run with `streamlit run app.py`."""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="CreditWise AI", page_icon="assets/logo.svg", layout="wide", initial_sidebar_state="collapsed")

from src.inference.predictor import ArtifactsUnavailable, Predictor  # noqa: E402
from ui import batch_assessment, header, individual_assessment, methodology, theme  # noqa: E402


@st.cache_resource(show_spinner="Loading the model")
def load_predictor() -> Predictor:
    return Predictor.load()


theme.inject()
header.render()
mode = header.mode()
try:
    predictor, unavailable = load_predictor(), None
except ArtifactsUnavailable as e:
    predictor, unavailable = None, str(e)

if mode == header.MODES[0]:
    individual_assessment.render(predictor, unavailable)
else:
    batch_assessment.render(predictor, unavailable)
methodology.render(predictor)
st.html('<div class="cw-foot">Educational prototype trained on historical US loans. Do not upload real or confidential customer data. '
        "Estimates support a decision. They do not make it.</div>")
