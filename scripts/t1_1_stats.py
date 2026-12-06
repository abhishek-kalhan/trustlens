"""
t1_1_stats.py

T1.1, step 3. Does scoring author trust on the three day outcome beat scoring it
on the next day outcome, when the thing being predicted is three days out?

Two arms, identical in every respect except which trust table produced them:

    control    trust scored on the next trading day   (the registered method)
    h3         trust scored three trading days ahead  (the T1.1 change)

Two configurations, both already defined before this test:

    registered              raw daily signal, every ticker-day
    smooth 20 + 100 posts   the configuration found in the Milestone 9 sweep

The metric is the difference in AUC between the trust spread and the unweighted
crowd share, bootstrapped by resampling whole tickers. AUC, not accuracy: 0.5 is
no discrimination, and a gap of +0.04 means the trust weighted signal separates
up days from down days four AUC points better than the plain crowd average. It
is not a return and it is not four percent of anything.

Two integrity checks run before any result is printed, and both are fatal:

  1. The unweighted arm does not depend on trust, so it must be identical in
     both dumps. If it is not, the two runs are not comparable.
  2. The control arm must reproduce the number already on record from the
     Milestone 9 sweep. If it does not, this frame is not the frame that
     produced the registered result and nothing below it can be trusted.

Usage:
    python t1_1_stats.py
    python t1_1_stats.py --boot 200        # faster while iterating
"""

import argparse
import gc
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_test import paired_boot  # noqa: E402
from tune import SPLIT, smoothed  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
ART = REPO_ROOT / "artifacts"

ARMS = ["control", "h3"]
# what the control arm must reproduce, from the Milestone 9 sweep already on
# record. Tolerance is loose because the bootstrap seed path differs, but the
# point estimate is deterministic given the frame, so it should land close.
ON_RECORD = {("up_3", "smooth 20 + 100 posts", "test"): +0.0456,
             ("up_1", "smooth 20 + 100 posts", "test"): +0.0285}
RECORD_TOL = 0.004

CONFIGS = [("registered: raw daily, all days", 1, 0),
           ("smooth 20 + 100 posts", 20, 100)]


def prices(conn):
    px = pd.read_sql_query(
        "SELECT ticker, date, close FROM technical_features", conn,
        dtype={"date": str})
    return px


def frame(arm, px):
    path = ART / f"t1_1_signal_{arm}.csv.gz"
    if not path.exists():
        sys.exit(f"{path.name} not found. run t1_1_signals.py first.")
    d = pd.read_csv(path, dtype={"date": str})
    d = d.merge(px, on=["ticker", "date"], how="left")
    missing = int(d["close"].isna().sum())
    if missing:
        sys.exit(f"{arm}: {missing:,} ticker-days have no close price")
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = d.groupby("ticker", sort=False)

    d["posts"] = d["post_count"].astype(float)
    d["ret_1"] = g["close"].shift(-1) / d["close"] - 1.0
    d["ret_3"] = g["close"].shift(-3) / d["close"] - 1.0
    d["up_1"] = np.where(d["ret_1"].isna(), np.nan, (d["ret_1"] > 0).astype(float))
    d["up_3"] = np.where(d["ret_3"].isna(), np.nan, (d["ret_3"] > 0).astype(float))

    d["spread"] = d["signal_top"] - d["signal_bot"]
    d["unweighted"] = d["signal_unweighted"]
    return d


def integrity(frames):
    a, b = frames["control"], frames["h3"]
    assert len(a) == len(b), f"arms differ in length, {len(a)} vs {len(b)}"
    same_keys = (a["ticker"].to_numpy() == b["ticker"].to_numpy()).all() and \
                (a["date"].to_numpy() == b["date"].to_numpy()).all()
    assert same_keys, "arms are not row aligned on ticker and date"
    d = np.abs(a["unweighted"].to_numpy() - b["unweighted"].to_numpy())
    assert np.nanmax(d) < 1e-12, (
        f"the unweighted arm differs between the two runs by up to "
        f"{np.nanmax(d):.2e}. It does not depend on trust, so it cannot. "
        f"The two runs are not comparable.")
    dp = np.abs(a["posts"].to_numpy() - b["posts"].to_numpy())
    assert dp.max() == 0, "post counts differ between the two runs"
    print("integrity: arms are row aligned, the unweighted arm and the post "
          "counts are identical in both, as they must be")


def evaluate(d, n_boot):
    """One arm. Returns {(target, config, window): (gap, lo, hi, p, k, n)}."""
    out = {}
    for lab, smooth, floor in CONFIGS:
        sp = smoothed(d, "spread", smooth) if smooth > 1 else d["spread"]
        un = smoothed(d, "unweighted", smooth) if smooth > 1 else d["unweighted"]
        w = d.assign(_sp=sp, _un=un)
        for tgt in ("up_3", "up_1"):
            for win, mask in (("training", d["date"] < SPLIT),
                              ("test", d["date"] >= SPLIT)):
                s = w[(w["posts"] >= floor) & mask].dropna(
                    subset=["_sp", "_un", tgt]).copy()
                if len(s) < 800:
                    continue
                s["_y"] = s[tgt]
                gap, lo, hi, p, k = paired_boot(
                    s, "_sp", "_un", "x", n_boot=n_boot, target_col="_y")
                out[(tgt, lab, win)] = (gap, lo, hi, p, k, len(s))
    return out


def verdict(lo, hi):
    return "SIGNIFICANT" if not (lo <= 0 <= hi) else "not proven"


def check_record(res):
    print("\nchecking the control arm against what is already on record")
    ok = True
    for key, expect in ON_RECORD.items():
        got = res.get(key)
        if got is None:
            print(f"  {key}: MISSING from this run")
            ok = False
            continue
        diff = abs(got[0] - expect)
        flag = "matches" if diff <= RECORD_TOL else "DOES NOT MATCH"
        print(f"  {key[0]} {key[2]:<9} rebuilt {got[0]:+.4f}  on record "
              f"{expect:+.4f}  difference {diff:.4f}  {flag}")
        ok &= diff <= RECORD_TOL
    if not ok:
        sys.exit("\nthe rebuilt control arm does not reproduce the registered "
                 "result. This frame is not the frame that produced it, so the "
                 "h3 comparison below would be meaningless. Stopping.")
    print("  control arm reproduces the registered result, the comparison is valid")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=600)
    ap.add_argument("--db-path", default=str(DB_PATH))
    a = ap.parse_args()

    conn = sqlite3.connect(a.db_path)
    px = prices(conn)
    frames = {arm: frame(arm, px) for arm in ARMS}
    integrity(frames)

    # one arm at a time, freeing each frame after use. Holding both plus the
    # bootstrap working set is enough to get this killed on a small machine.
    res = {}
    for arm in ARMS:
        res[arm] = evaluate(frames[arm], a.boot)
        frames[arm] = None
        gc.collect()
    check_record(res["control"])

    print("\n" + "=" * 96)
    print("T1.1  HORIZON-MATCHED TRUST")
    print("Trust spread against the unweighted crowd. AUC difference, "
          f"clustered bootstrap over tickers, {a.boot} resamples.")
    print("control = trust scored on the next trading day (registered)")
    print("h3      = trust scored three trading days ahead (the change)")
    print("=" * 96)

    rows = []
    for tgt in ("up_3", "up_1"):
        print(f"\n--- predicting {tgt.replace('up_', '')} day direction ---")
        print(f"{'config':<32}{'window':<10}{'arm':<9}{'n':>7}{'tk':>4}"
              f"{'gap':>9}{'95% interval':>22}{'p':>8}  verdict")
        for lab, _, _ in CONFIGS:
            for win in ("training", "test"):
                for arm in ARMS:
                    r = res[arm].get((tgt, lab, win))
                    if r is None:
                        continue
                    gap, lo, hi, p, k, n = r
                    print(f"{lab:<32}{win:<10}{arm:<9}{n:>7,}{k:>4}{gap:>+9.4f}"
                          f"   [{lo:>+7.4f}, {hi:>+7.4f}]{p:>8.3f}  "
                          f"{verdict(lo, hi)}")
                    rows.append(dict(item="T1.1", target=tgt, config=lab,
                                     window=win, arm=arm, n=n, tickers=k,
                                     gap=gap, lo=lo, hi=hi, p=p,
                                     verdict=verdict(lo, hi)))
                c = res["control"].get((tgt, lab, win))
                h = res["h3"].get((tgt, lab, win))
                if c and h:
                    print(f"{'':<32}{'':<10}{'change':<9}{'':>7}{'':>4}"
                          f"{h[0]-c[0]:>+9.4f}   {'h3 minus control':>22}")

    out = ART / "t1_1_results.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nevery comparison run is in {out.name}, none omitted")
    print("\nNote on coverage: scoring on a three day outcome means a call "
          "resolves two trading days later,")
    print("so h3 scores fewer authors. Scored share 0.736 against 0.754, and "
          "top-tier fallback 11.8% against 9.8%.")
    print("That cost is part of the change, not separate from it.")


if __name__ == "__main__":
    main()
