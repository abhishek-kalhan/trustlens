"""Regression test for the walk forward boundary at any horizon.

Milestone 8. Runs on synthetic data, so it needs no database and no sqlite,
which also means it runs on a machine that cannot open trustlens.db.

What it protects. A round trains on rows whose label resolved before the
cutoff, res < cutoff, not on rows dated before the cutoff. With a three day
target the last two days before each cutoff resolve inside the test quarter,
so they have to fall out of training. They do, because res carries the
horizon. This test pins that down: it checks res really is h trading days
ahead, that an unknown label can never end a window, and that the number of
windows held back at the boundary is exactly one per ticker per day of
horizon. If someone hardcodes the horizon back to one day, the last check
fails loudly.

Usage:
    python verification/test_horizon_boundary.py
"""
import sys, pathlib
import numpy as np, pandas as pd
REPO = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO/"scripts"))
import build_sequences as bs

tickers = pd.read_csv(REPO/"selected_tickers.csv")["ticker"].tolist()[:3]
NDAYS = 120
cal = [f"2019-{1 + d//28:02d}-{1 + d%28:02d}" for d in range(NDAYS)]

rows = []
rng = np.random.default_rng(0)
for tk in tickers:
    close = 100 + np.cumsum(rng.normal(0, 1, NDAYS))
    for i, d in enumerate(cal):
        r = {"ticker": tk, "date": d, "min_calls": 10}
        for c in bs.ALL_COLS:
            r[c] = float(rng.normal())
        r["target"] = int(close[i+1] > close[i]) if i+1 < NDAYS else np.nan
        r["target_3d"] = int(close[i+3] > close[i]) if i+3 < NDAYS else np.nan
        rows.append(r)
df = pd.DataFrame(rows).sort_values(["ticker", "date"]).reset_index(drop=True)

fails = []
def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond: fails.append(msg)

for h in (1, 3):
    print(f"\n--- horizon {h} ---")
    f = bs._assemble(df.copy(), cal, 10, horizon=h)
    check(f["horizon"] == h and f["target_col"] == bs.TARGET_COL[h],
          f"frame reports horizon {h} on {f['target_col']}")

    # res must sit exactly h trading days after date, or be the sentinel
    pos = {d: i for i, d in enumerate(cal)}
    ok = True
    for d, r in zip(f["date"], f["res"]):
        want = cal[pos[d] + h] if pos[d] + h < len(cal) else bs.FAR_FUTURE
        if r != want: ok = False; break
    check(ok, f"res is exactly {h} trading day(s) after each row")

    # the last h rows of every ticker have no known label, so cannot be ends
    tail = pd.DataFrame({"ticker": f["ticker"], "date": f["date"],
                         "valid": f["valid"]})
    bad = 0
    for tk, g in tail.groupby("ticker"):
        g = g.sort_values("date")
        if g["valid"].to_numpy()[-h:].any(): bad += 1
    check(bad == 0, f"no window ends on the last {h} unlabelled row(s) of a ticker")

    # the boundary: nothing in training may resolve on or after the cutoff
    cutoff = cal[80]
    span_end = cal[NDAYS - 1]
    r = bs.build_round(f, cutoff, span_end=span_end)
    tr, te = r["idx_train"], r["idx_test"]
    check((f["res"][tr] < cutoff).all(),
          "no training label resolves on or after the cutoff")
    check((f["date"][tr] < cutoff).all(), "no training window ends past the cutoff")
    check(len(set(tr) & set(te)) == 0, "train and test do not overlap")

    # the held-back count is the whole point: it must scale with the horizon
    n_tick = len(np.unique(f["tid"][tr]))
    held = r["held_at_boundary"]
    check(held == n_tick * h,
          f"held back {held} = {n_tick} tickers x {h} day(s) of horizon")

    # the days immediately before the cutoff are exactly what got held back
    idx_before = np.flatnonzero(f["valid"] & (f["date"] < cutoff) & (f["res"] >= cutoff))
    dropped_dates = sorted(set(f["date"][idx_before]))
    check(len(dropped_dates) == h,
          f"the held back rows are the last {h} day(s) before the cutoff: {dropped_dates}")

print("\n" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: {fails}"))
sys.exit(1 if fails else 0)
