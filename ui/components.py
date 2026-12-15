"""Shared display helpers."""
from __future__ import annotations

import base64
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ui.theme import BLUE, GREEN, NAVY, RED

_P = {  # 24 x 24 line icons
    "card": '<rect x="2.5" y="5" width="19" height="14" rx="2.5"/><path d="M2.5 9.5h19M6 15h3M14.5 15h3.5"/>',
    "upload": '<path d="M12 15.5V4.5M7.5 8.5 12 4l4.5 4.5M4 15v3a2.5 2.5 0 0 0 2.5 2.5h11A2.5 2.5 0 0 0 20 18v-3"/>',
    "check": '<circle cx="12" cy="12" r="9.5"/><path d="m8 12.3 2.8 2.7L16 9.6"/>',
    "alert": '<path d="M12 3.2 21.5 20h-19zM12 9.5v5M12 17.2v.1"/>',
    "cross": '<circle cx="12" cy="12" r="9.5"/><path d="M12 7v6M12 16.4v.1"/>',
    "shield": '<path d="M12 2.8 20 5.6v6c0 4.7-3.3 8-8 9.8-4.7-1.8-8-5.1-8-9.8v-6z"/><path d="m8.5 11.9 2.5 2.4 4.5-4.7"/>',
    "bars": '<path d="M3.5 20.5h17"/><rect x="4.5" y="14.5" width="2.8" height="6"/><rect x="8.7" y="11.5" width="2.8" height="9"/><rect x="12.9" y="8" width="2.8" height="12.5"/><rect x="17.1" y="4" width="2.8" height="16.5"/>',
    "chip": '<rect x="6" y="6" width="12" height="12" rx="1.8"/><rect x="10" y="10" width="4" height="4" rx=".6"/><path d="M9 6V3M12 6V3M15 6V3M9 21v-3M12 21v-3M15 21v-3M6 9H3M6 12H3M6 15H3M21 9h-3M21 12h-3M21 15h-3"/>',
    "bulb": '<path d="M9 17.5h6M10 20.5h4M8.8 15.5c-1.6-1-2.6-2.7-2.6-4.7a5.8 5.8 0 0 1 11.6 0c0 2-1 3.7-2.6 4.7zM12 1.5v1.5M3.5 4.5l1 1M20.5 4.5l-1 1M1.5 11.5H3M21 11.5h1.5"/>',
}


def svg_image(svg: str, width: int, height: int) -> str:
    """Streamlit strips inline SVG from HTML, so drawings are embedded as images."""
    return f'<img src="data:image/svg+xml;base64,{base64.b64encode(svg.encode()).decode()}" width="{width}" height="{height}" alt="">'


def icon(name: str, size: int = 36, color: str = BLUE) -> str:
    return svg_image(f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" stroke="{color}" '
                     f'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">{_P[name]}</svg>', size, size)


def usd(v, digits: int = 0) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    return f"{'-' if v < 0 else ''}${abs(v):,.{digits}f}"


def usd_short(v) -> str:
    a, s = abs(v), "-" if v < 0 else ""
    return f"{s}${a / 1e6:,.2f}M" if a >= 1e6 else f"{s}${a / 1e3:,.1f}K" if a >= 1e4 else usd(v)


def pct(v, digits: int = 1) -> str:
    return "n/a" if v is None or pd.isna(v) else f"{v:.{digits}%}"


def card_title(ic: str, title: str, subtitle: str) -> None:
    st.html(f'<div class="cw-title"><div class="cw-ic">{icon(ic, color="#0B4DA8")}</div><div><b>{escape(title)}</b><span>{escape(subtitle)}</span></div></div>')


def section(text: str) -> None:
    st.html(f'<div class="cw-sec">{escape(text)}</div>')


def note(text: str) -> None:
    st.html(f'<div class="cw-note">{escape(text)}</div>')


def tiles(items: list[tuple], cols: int = 4) -> None:
    """(label, value, optional small line) tiles."""
    cells = "".join(f'<div class="cw-tile"><small>{escape(str(i[0]))}</small><b>{escape(str(i[1]))}</b>'
                    + (f"<em>{escape(str(i[2]))}</em>" if len(i) > 2 and i[2] else "") + "</div>" for i in items)
    st.html(f'<div class="cw-grid c{cols}" style="margin-top:4px">{cells}</div>')


def lazy(label: str, key: str):
    """An expander whose content only runs while it is open. Use: `if (e := lazy(...)).open: with e: ...`"""
    return st.expander(label, key=f"x_{key}", on_change="rerun")


def figure(fig: go.Figure, key: str, height: int = 330, legend: bool = True) -> None:
    fig.update_layout(height=height, margin=dict(l=10, r=14, t=44 if fig.layout.title.text else 14, b=62 if legend else 10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(family="NotoSans, sans-serif", size=13, color="#334155"), showlegend=legend,
                      title_font=dict(size=15.5, color=NAVY), title_x=0, title_xanchor="left", legend=dict(orientation="h", yref="container", y=0, yanchor="bottom", x=0), hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(gridcolor="#E6EDF6", zerolinecolor="#94A3B8", automargin=True, title_font_size=13)
    fig.update_yaxes(gridcolor="#E6EDF6", zerolinecolor="#94A3B8", automargin=True, title_font_size=13)
    st.plotly_chart(fig, key=key, theme=None, config={"displayModeBar": False, "responsive": True})


def bars(x, y, title: str, key: str, color=BLUE, fmt: str = "", horizontal: bool = False, height: int = 330, hover=None) -> None:
    y = list(y)
    text = [f"{v:{fmt}}" if fmt else str(v) for v in y]
    kw = dict(marker_color=color, text=text, textposition="outside", cliponaxis=False, hovertext=hover, hoverinfo="text" if hover else "x+y")
    fig = go.Figure(go.Bar(x=y, y=list(x), orientation="h", **kw) if horizontal else go.Bar(x=list(x), y=y, **kw))
    fig.update_layout(title=title, bargap=.35)
    lo, hi = min([0, *y]), max([0, *y])
    pad = (hi - lo) * .16 or 1
    rng = [lo - (pad if lo < 0 else 0), hi + pad]
    tick = dict(tickformat=fmt.replace(",.0f", ",.0f"))
    (fig.update_xaxes if horizontal else fig.update_yaxes)(range=rng, **tick)
    (fig.update_yaxes if horizontal else fig.update_xaxes)(type="category")
    if horizontal:
        fig.update_yaxes(autorange="reversed")
    figure(fig, key, height, legend=False)


def sign_color(v) -> str:
    return GREEN if v >= 0 else RED
