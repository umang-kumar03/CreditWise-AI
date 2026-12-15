"""Look and feel. Styles attach to container keys (`st-key-*`), which Streamlit supports, rather than internal class names."""
from __future__ import annotations

import base64

import streamlit as st

from src.utils.config import ROOT

BLUE, DEEP, NAVY, LIGHT = "#0969DA", "#0754B8", "#071D49", "#E8F3FF"
GREEN, AMBER, RED, GREY = "#16803C", "#D97706", "#DC2626", "#64748B"
AMBER_TEXT = "#9A4F00"     # readable amber for text on white
RISK_COLOR = {"Low": GREEN, "Medium": AMBER, "High": RED, "Not scored": GREY}

CSS = """
.stApp{background:#F5F9FD url("data:image/svg+xml;base64,%BG%") top center/100% 1024px no-repeat}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"]{display:none}
.block-container,[data-testid="stMainBlockContainer"]{max-width:1304px;padding:1.1rem 1rem 3rem}
.cw-head{text-align:center;margin:0 auto .2rem}
.cw-head .t{display:inline-flex;align-items:center;gap:24px;font-size:58px;line-height:1.05;font-weight:700;color:#03114A;letter-spacing:-1.2px}
.cw-head h1{font:inherit;letter-spacing:inherit;margin:0;padding:0;color:inherit}
.cw-head .s{font-size:27px;font-weight:700;color:#03114A;margin-top:14px;line-height:1.25}
.cw-head .d{font-size:17.5px;color:#1B2C5C;margin-top:8px}
.st-key-mode_wrap{margin:.2rem 0 .1rem}.st-key-mode_wrap button{background:#fff;min-height:40px;padding:6px 20px}.st-key-mode_wrap button p{font-size:15.5px}.st-key-mode_wrap button[aria-checked="true"]{background:#0969DA!important;border-color:#0969DA}.st-key-mode_wrap button[aria-checked="true"] p{color:#fff;font-weight:600}
[class*="st-key-card_"]{background:rgba(255,255,255,.975);border:1px solid #CFE0F3;border-radius:20px;padding:22px 28px 26px;box-shadow:0 6px 22px rgba(31,90,160,.09)}
.cw-title{display:flex;align-items:center;gap:20px;margin-bottom:4px}
.cw-ic{flex:none;width:64px;height:64px;border-radius:50%;background:#DDEBFC;display:grid;place-items:center;color:#0B4DA8}
.cw-title b{display:block;font-size:24px;color:#03114A;line-height:1.25}
.cw-title span{font-size:16.5px;color:#1B2C5C}
[class*="st-key-card_"] label p{font-size:15.5px;color:#13235A}
[data-testid="stNumberInputContainer"] button{display:none}
[data-testid="stNumberInputContainer"],[data-testid="stSelectbox"] [data-baseweb="select"]>div,[data-testid="stSelectbox"] [role="group"],[data-testid="stTextInputRootElement"],[data-testid="stMultiSelect"] [role="group"],[data-testid="stMultiSelect"] [data-baseweb="select"]>div{background:#fff}
.st-key-card_form [data-testid="stSelectbox"] [role="group"],.st-key-card_form [data-baseweb="select"]>div,.st-key-card_form [data-testid="stNumberInputContainer"],.st-key-card_form [data-testid="stNumberInputContainer"] input{min-height:44px;font-size:16.5px}
[class*="st-key-primary_"] button{background:linear-gradient(90deg,#0F7AEC,#0754B8);border:0;color:#fff;min-height:54px;border-radius:13px;box-shadow:0 5px 14px rgba(7,84,184,.28)}
[class*="st-key-primary_"] button p{font-size:19.5px;font-weight:600;color:#fff}
[class*="st-key-primary_"] button:hover{background:linear-gradient(90deg,#0969DA,#06459A);color:#fff}
[class*="st-key-primary_"] button:disabled{background:#9DB4CF;box-shadow:none}
[class*="st-key-primary_"] button:focus-visible{outline:3px solid #7DB7F5;outline-offset:2px}
.cw-res{display:grid;grid-template-columns:1.22fr 1px 1fr;gap:50px;align-items:center;background:linear-gradient(100deg,#DDEDFD,#EDF5FE);border:1px solid #D3E5F9;border-radius:14px;padding:16px 52px 22px 46px}
.cw-res .bar{background:#A9C0DC;height:94px}
.cw-res h3{font-size:23px;margin:0 0 6px;padding:0;color:#03114A;font-weight:700}
.cw-pill{display:inline-flex;align-items:center;gap:20px;border-radius:28px;padding:5px 18px 5px 10px;font-size:29px;font-weight:700;line-height:1.35}
.cw-res p{margin:8px 0 0;font-size:17.5px;color:#13235A}
.cw-res .lab{font-size:17.5px;color:#03114A}
.cw-res .big{font-size:39px;font-weight:700;line-height:1.3}
.cw-track{height:14px;border-radius:8px;background:#C6D4E8;overflow:hidden;margin-top:6px}
.cw-track i{display:block;height:100%;border-radius:8px}
.cw-grid{display:grid;gap:22px;margin-top:22px}
.cw-grid.c3{grid-template-columns:repeat(3,1fr)}.cw-grid.c4{grid-template-columns:repeat(4,1fr);gap:16px;margin-top:16px}
.cw-kpi{display:flex;align-items:center;gap:22px;background:#fff;border:1px solid #D7E3F1;border-radius:14px;padding:11px 18px}
.cw-kpi .cw-ic{width:68px;height:68px;background:#E6F1FE;color:#0969DA}
.cw-kpi small{display:block;font-size:16.5px;color:#13235A}.cw-kpi b{font-size:20px;color:#03114A;line-height:1.35}
.cw-tile{background:#fff;border:1px solid #D7E3F1;border-radius:14px;padding:13px 18px}
.cw-tile small{display:block;font-size:14.5px;color:#3B4C75}.cw-tile b{font-size:21px;color:#03114A}.cw-tile em{display:block;font-style:normal;font-size:13px;color:#4A5A80;margin-top:2px}
.cw-status{margin-top:0;border-radius:14px;padding:13px 20px;font-size:16.5px;color:#13235A;border:1px solid;background:#fff}
.cw-status b{font-size:17.5px}
.cw-why{display:flex;gap:30px;background:linear-gradient(100deg,#E1EFFE,#EEF6FF);border:1px solid #BFDcFB;border-radius:14px;padding:16px 34px;margin-top:4px;color:#0969DA}
.cw-why>img{flex:none;margin-top:4px}
.cw-why h3{margin:0;padding:0;font-size:20.5px;font-weight:700;color:#03114A}.cw-why p{margin:4px 0 0;font-size:16.5px;color:#13235A}
.cw-drv{display:grid;grid-template-columns:1fr 1fr;gap:26px;margin-top:10px}
.cw-drv div{font-size:15.5px;color:#13235A}.cw-drv b{display:block;margin-bottom:3px}
.cw-drv ul{margin:0;padding-left:18px}.cw-drv li{margin:1px 0;font-size:15.5px}
.cw-sec{font-size:21px;font-weight:700;color:#03114A;margin:10px 0 0}
.cw-note{font-size:14px;color:#4A5A80}
[data-testid="stExpander"] details{background:rgba(255,255,255,.94);border-radius:14px;border-color:#CFE0F3}
[data-testid="stExpander"] summary p{font-size:16.5px;font-weight:600;color:#0B2760}
[data-testid="stMetric"]{background:#fff;border:1px solid #D7E3F1;border-radius:12px;padding:10px 14px}
.cw-foot{text-align:center;font-size:13.5px;color:#4A5A80;margin-top:18px}
@media(max-width:820px){
.cw-head .t{font-size:38px;gap:14px}.cw-head .t img{width:42px;height:38px}.cw-head .s{font-size:20px}.cw-head .d{font-size:15.5px}
[class*="st-key-card_"]{padding:16px 14px 18px;border-radius:16px}
.cw-ic{width:48px;height:48px}.cw-title{gap:12px}.cw-title b{font-size:20px}.cw-title span{font-size:15px}
.cw-res{grid-template-columns:1fr;gap:14px;padding:16px}.cw-res .bar{display:none}.cw-pill{font-size:24px;gap:12px}
.cw-grid.c3,.cw-drv{grid-template-columns:1fr;gap:12px}.cw-grid.c4{grid-template-columns:1fr 1fr;gap:10px}
.cw-kpi .cw-ic{width:50px;height:50px}.cw-why{padding:14px;gap:12px}}
"""


@st.cache_resource(show_spinner=False)
def _css() -> str:
    bg = base64.b64encode((ROOT / "assets" / "background.svg").read_bytes()).decode()
    return f"<style>{CSS.replace('%BG%', bg)}</style>"


def inject() -> None:
    st.html(_css())
