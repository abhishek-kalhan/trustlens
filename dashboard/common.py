"""Shared chrome, data loaders, themes and HTML helpers for the replay app.

The app reads ONLY the extract under dashboard/replay/ (built once by
build_replay.py). No database, no model, no network at runtime.

Two complete themes (light "paper" is the default, dark "terminal" via the
sidebar toggle). Every color in the app, including the Plotly template,
comes from the active palette; nothing is hard-coded outside it.
"""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

HERE = Path(__file__).resolve().parent
REPLAY = HERE / "replay"

PALETTES = {
    # cool paper: white panels on a light neutral gray, ink text, navy accent
    "Light": dict(
        bg="#F4F5F8", surface="#FFFFFF", surface2="#ECEEF3",
        rule="#D8DCE4", rule_soft="#E6E9EF",
        text="#24272E", ice="#1E2761", dim="#676D79", faint="#8B919E",
        amber="#B45309", amber_dim="#D8A56E",
        up="#0E7C4A", down="#C03A2B",
        trusted="#0D7680", untrusted="#C86A28", crowd="#24272E",
    ),
    # near-black neutral terminal (TradingView / Simply Wall St inspired)
    "Dark": dict(
        bg="#0D0F14", surface="#16181E", surface2="#1E212A",
        rule="#2A2E38", rule_soft="#20242D",
        text="#E8EAF0", ice="#E8EAF0", dim="#9AA1B2", faint="#6C7383",
        amber="#E8A33D", amber_dim="#9A6E2E",
        up="#089981", down="#F23645",
        trusted="#45B8AC", untrusted="#E8A33D", crowd="#E8EAF0",
    ),
}

# the lens mark: fixed colors, works on light and dark
LOGO = (
    '<svg class="tl-logo" width="30" height="30" viewBox="0 0 28 28" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<rect width="28" height="28" rx="7" fill="#1E2761"/>'
    '<circle cx="12.4" cy="12.4" r="6.3" fill="none" stroke="#CADCFC" stroke-width="2"/>'
    '<path d="M17.1 17.1 L21.6 21.6" stroke="#CADCFC" stroke-width="2.4" '
    'stroke-linecap="round"/>'
    '<polyline points="9.2,14.6 11.4,11.6 13.2,13.1 15.7,9.6" fill="none" '
    'stroke="#E8A33D" stroke-width="1.8" stroke-linecap="round" '
    'stroke-linejoin="round"/>'
    '</svg>')

C = dict(PALETTES["Light"])   # active palette; swapped in page_setup()

QUARTERS = {"2022 Q1": "2022-01-01", "2022 Q2": "2022-04-01",
            "2022 Q3": "2022-07-01", "2022 Q4": "2022-10-01"}

# the two replayed models; the selector switches whole pages between them
MODELS = {
    "Logistic regression": dict(
        prefix="lg_", nt_prefix="lg_nt_",
        band_arm="lg_everything", nt_band_arm="lg_everything_no_trust",
        label="logistic regression, the thesis trust model"),
    "Random forest": dict(
        prefix="", nt_prefix="nt_",
        band_arm="everything", nt_band_arm="everything_no_trust",
        label="random forest, the system's best-accuracy configuration"),
    "Linear SVM": dict(
        prefix="svm_", nt_prefix="svm_nt_",
        band_arm="svm_everything", nt_band_arm="svm_everything_no_trust",
        label="linear SVM"),
    "LightGBM": dict(
        prefix="gbm_", nt_prefix="gbm_nt_",
        band_arm="gbm_everything", nt_band_arm="gbm_everything_no_trust",
        label="LightGBM"),
}


def model_picker():
    """Sidebar model selector; logistic regression is the default. Returns
    (display name, config dict)."""
    name = st.radio("Model (drives every number on this page)", list(MODELS),
                    key="model")
    return name, MODELS[name]

ACTIVE_DAY_DEF = ("Active day: a stock-day where both a trusted and an untrusted "
                  "author (10+ past resolved calls each) posted. Trust-tier numbers "
                  "exist only on active days: 68% of Busy 300 days, 27% of Quiet 554 days.")

MONO = "TL Mono, IBM Plex Mono, Consolas, monospace"
SANS = "TL Sans, Libre Franklin, Segoe UI, sans-serif"


# ---------------------------------------------------------------- theme ----

def _template() -> go.layout.Template:
    t = go.layout.Template()
    t.layout = go.Layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=SANS, size=14, color=C["dim"]),
        margin=dict(l=56, r=16, t=30, b=56),
        xaxis=dict(gridcolor="rgba(0,0,0,0)", zeroline=False,
                   linecolor=C["rule"], tickcolor=C["rule"], ticks="outside",
                   ticklen=3, showline=True,
                   tickfont=dict(family=MONO, size=12.5)),
        yaxis=dict(gridcolor=C["rule_soft"], griddash="dot", zeroline=False,
                   linecolor="rgba(0,0,0,0)", tickcolor=C["rule"],
                   tickfont=dict(family=MONO, size=12.5)),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0,
                    font=dict(family=SANS, size=13, color=C["dim"]),
                    bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=C["surface2"], bordercolor=C["rule"],
                        namelength=-1,
                        font=dict(family=MONO, size=12.5, color=C["text"])),
        colorway=[C["crowd"], C["trusted"], C["untrusted"], C["dim"]],
    )
    return t


def theme_name() -> str:
    return st.session_state.get("theme", "Light")


def page_setup(page: str, context: str = ""):
    """Apply the active theme, inject CSS and the fixed banner. Call first
    on every page, after the sidebar theme toggle exists."""
    C.clear()
    C.update(PALETTES[theme_name()])
    pio.templates["trustlens"] = _template()
    pio.templates.default = "trustlens"

    root = ":root{" + "".join(f"--{k.replace('_','-')}:{v};" for k, v in C.items()) + "}"
    css = (HERE / "style.css").read_text()
    st.markdown(f"<style>{root}\n{css}</style>", unsafe_allow_html=True)

    right = f"{context} &middot; " if context else ""
    st.markdown(
        f'<div class="tl-statusbar">'
        f'{LOGO}<span class="tl-brand">TrustLens</span>'
        f'<span class="tl-chip">Replay of 2022</span>'
        f'<span class="tl-page">{page}</span>'
        f'<span class="tl-right">{right}walk-forward evaluation</span>'
        f'</div>', unsafe_allow_html=True)


def footline(extra: str = ""):
    if extra:
        st.markdown(f'<div class="tl-footline">{extra}</div>',
                    unsafe_allow_html=True)


# ------------------------------------------------------------- data ----------

def _check_extract():
    if not (REPLAY / "meta.json").exists():
        st.markdown('<div class="tl-warn">No replay extract found. Run '
                    '<b>python dashboard/build_replay.py</b> once before starting '
                    'the app.</div>', unsafe_allow_html=True)
        st.stop()


@st.cache_data(show_spinner=False)
def meta() -> dict:
    return json.loads((REPLAY / "meta.json").read_text())


@st.cache_data(show_spinner=False)
def stockdays() -> pd.DataFrame:
    return pd.read_parquet(REPLAY / "stockdays.parquet")


@st.cache_data(show_spinner=False)
def series() -> pd.DataFrame:
    return pd.read_parquet(REPLAY / "series.parquet")


@st.cache_data(show_spinner=False)
def prices() -> pd.DataFrame:
    return pd.read_parquet(REPLAY / "prices.parquet")


@st.cache_data(show_spinner=False)
def bands() -> pd.DataFrame:
    return pd.read_parquet(REPLAY / "bands.parquet")


@st.cache_data(show_spinner=False)
def authors() -> pd.DataFrame:
    return pd.read_parquet(REPLAY / "authors.parquet")


@st.cache_data(show_spinner=False)
def author_history() -> pd.DataFrame:
    return pd.read_parquet(REPLAY / "author_history.parquet")


@st.cache_data(show_spinner=False)
def evidence(name: str) -> pd.DataFrame:
    return pd.read_csv(REPLAY / "evidence" / name)


def require_extract():
    _check_extract()


# ------------------------------------------------------------ plotly ---------

PLOTLY_CONF = {"displayModeBar": False, "scrollZoom": False}


def show(fig, height=None):
    if height:
        fig.update_layout(height=height)
    # explicit, so no host theme can repaint the chart behind our back
    fig.update_layout(paper_bgcolor=C["surface"], plot_bgcolor=C["surface"],
                      font=dict(family=SANS, size=14, color=C["dim"]))
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CONF, theme=None)


# --------------------------------------------------------- html helpers ------

def esc(x) -> str:
    return (str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def head(text: str):
    """Section title, sentence case."""
    st.markdown(f'<div class="tl-h">{esc(text)}</div>', unsafe_allow_html=True)


def title(text: str):
    st.markdown(f'<div class="tl-title">{esc(text)}</div>', unsafe_allow_html=True)


def note(html: str):
    st.markdown(f'<div class="tl-note">{html}</div>', unsafe_allow_html=True)


def warn(html: str):
    st.markdown(f'<div class="tl-warn">{html}</div>', unsafe_allow_html=True)


def definition(text: str):
    st.markdown(f'<div class="tl-def">{esc(text)}</div>', unsafe_allow_html=True)


def stat(value: str, label: str, caption: str = "", tone: str = "") -> str:
    """One stat tile; join several with stat_row(). The label is the only
    place uppercase is allowed."""
    cap = f'<div class="c">{caption}</div>' if caption else ""
    return (f'<div class="tl-stat"><div class="l">{label}</div>'
            f'<div class="v {tone}">{value}</div>{cap}</div>')


def stat_row(blocks: list[str]):
    st.markdown('<div class="tl-statrow">' + "".join(blocks) + "</div>",
                unsafe_allow_html=True)


def table(headers: list[str], rows: list[list], aligns=None):
    """Dense hairline table. Cells may be (text, css_class) tuples."""
    th = "".join(f"<th>{h}</th>" for h in headers)
    body = []
    for r in rows:
        tds = []
        for cell in r:
            if isinstance(cell, tuple):
                tds.append(f'<td class="{cell[1]}">{cell[0]}</td>')
            else:
                tds.append(f"<td>{cell}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    st.markdown(f'<table class="tl-table"><thead><tr>{th}</tr></thead>'
                f'<tbody>{"".join(body)}</tbody></table>', unsafe_allow_html=True)


def fmt_pct(x, digits=1):
    return "n/a" if pd.isna(x) else f"{100 * x:.{digits}f}%"


def fmt_ret(x):
    if pd.isna(x):
        return "n/a"
    return f"{'+' if x >= 0 else ''}{100 * x:.1f}%"
