from __future__ import annotations

import streamlit as st

from src.utils.config import ROOT
from ui.components import svg_image

MODES = ["Individual Customer Assessment", "Multiple Customer Assessment (CSV)"]


def render() -> None:
    logo = svg_image((ROOT / "assets" / "logo.svg").read_text(encoding="utf-8"), 62, 56)
    st.html(f"""<div class="cw-head"><div class="t">{logo}<h1>CreditWise AI</h1></div>
    <div class="s">AI-Powered Credit Risk Assessment</div>
    <div class="d">Predict loan default risk, understand financial exposure, and make data-driven lending decisions.</div></div>""")


def mode() -> str:
    with st.container(key="mode_wrap", horizontal_alignment="center"):
        return st.segmented_control("Assessment mode", MODES, default=MODES[0], required=True, key="mode", label_visibility="collapsed")
