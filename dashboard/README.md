# TrustLens demo dashboard (SCRUM-107)

Replays the four quarters of 2022 exactly as the walk-forward evaluation saw
them. Not a product, not a prediction tool: there is no live tab and no
current-day prediction anywhere (agreed with the advisor, 23 September).

## Run

```
python dashboard/build_replay.py     # once, before the demo (~10 min)
streamlit run dashboard/app.py
```

`build_replay.py` imports the training routine from `scripts/expansion_grid.py`
(never reimplements it), opens the databases read-only, and refuses to write
the extract unless two checks pass:

1. the raw trust-spread 1-day mean AUC on the Busy 300 reproduces the recorded
   0.5138 to four decimal places — it prints `control check passed: 0.5138`;
2. the regenerated per-round confident-call accuracies match the recorded
   `artifacts/selective_sweep.csv` rounds (they match to 4 decimals).

The app reads only `dashboard/replay/` — no database, no model, and no network
at runtime (fonts are served locally), so it works offline in the meeting.

## Pages

1. **Ticker view** — four tiles, two titled charts (sentiment on model input;
   price with the replay date marked, the revealed future shaded, and the
   confident 20-day calls as green/red triangles), one model box with a
   box-only horizon toggle, one base-rate sentence, and a "what happened
   next" panel labeled *Revealed by the replay*.
2. **Call cards** — running (cumulative) accuracy across the 2022 replay with
   always-down and the no-trust twin beside it, then the cards and tally.
   Direction, not money: the project's claims are about direction.
3. **Author explorer** — score distribution, tercile boundaries, strictly
   point-in-time author lookup, with the skill-vs-luck caveat on screen.
4. **Evidence** — the recorded case: AUC gaps, same-days logistic table,
   system accuracy beside every baseline at 1/3/20 days, and the
   control-check line.

## Themes

Two complete palettes behind one set of CSS variables, toggled in the
sidebar: light "paper" (default, FT-inspired) and dark "terminal"
(TradingView-inspired). Plotly templates rebuild per theme. Type is Libre
Franklin for words and IBM Plex Mono for numbers, both served locally.

## Deployment (Streamlit Community Cloud)

The committed `dashboard/replay/` extract is all the app needs; no database,
no model, no network at runtime. Deploy at share.streamlit.io: main file
`dashboard/app.py`, repo root `requirements.txt`.

Set the environment variable `TRUSTLENS_PAGES=ticker` in the app settings to
show only the Ticker View (the other pages are hidden while being finished).
Unset locally, all pages show. Accepts a comma list: ticker,call,author,evidence.
