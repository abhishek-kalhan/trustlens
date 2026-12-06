"""TrustLens replay dashboard.

    streamlit run dashboard/app.py

Replays the four quarters of 2022 exactly as the walk-forward evaluation saw
them. Reads only the extract under dashboard/replay/ (see build_replay.py).
There is no live tab and no current-day prediction anywhere, by design
(agreed with the advisor on 23 September).
"""

import os

import streamlit as st

st.set_page_config(page_title="TrustLens Replay 2022", layout="wide",
                   initial_sidebar_state="expanded")

import common
from views import ticker

common.require_extract()

# Ticker view always ships; the other pages are registered only when their
# module exists (they stay local, gitignored, until reviewed).
PAGES = {"Ticker view": ticker.render}
# Call cards and Author explorer are hidden for now, pending the advisor's
# verdict on those pages; re-enable by uncommenting these imports.
# try:
#     from views import calls
#     PAGES["Call cards"] = calls.render
# except ImportError:
#     pass
# try:
#     from views import authors
#     PAGES["Author explorer"] = authors.render
# except ImportError:
#     pass
try:
    from views import evidence
    PAGES["Evidence"] = evidence.render
except ImportError:
    pass

# Deployment gating: set TRUSTLENS_PAGES to a comma list of first words
# ("ticker", "call", "author", "evidence") to show only those pages.
# Unset = all pages (local use unchanged).
_only = os.environ.get("TRUSTLENS_PAGES", "").strip().lower()
if _only:
    _keep = {w.strip() for w in _only.split(",") if w.strip()}
    PAGES = {name: fn for name, fn in PAGES.items()
             if name.split()[0].lower() in _keep} or PAGES

with st.sidebar:
    st.markdown(f'<div class="tl-side-brand">{common.LOGO}'
                '<span class="w">TrustLens</span></div>', unsafe_allow_html=True)
    if len(PAGES) > 1:
        page = st.radio("page", list(PAGES), key="nav", label_visibility="collapsed")
    else:
        page = next(iter(PAGES))
    st.markdown('<div class="tl-def">Every number is computed only from data '
                'available before the chosen date. Walk-forward evaluation, '
                'quarterly rounds.</div>', unsafe_allow_html=True)

# theme toggle; style.css pins it to the top right, over the status bar
st.radio("Theme", ["Light", "Dark"], key="theme", horizontal=True,
         label_visibility="collapsed")

PAGES[page]()
