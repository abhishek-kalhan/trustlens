"""
t2_stats.py

T2.1 and T2.2, step 3.

THE CRITERION HAS CHANGED. Do not judge these by the gap against the unweighted
crowd. The gap widens whenever the baseline gets worse, and the decomposition on
07 Sep showed that is most of what the registered +0.0456 was. The question now
is:

    does the trust spread, on its own, beat AUC 0.500 out of sample?

0.500 means the signal carries no information. The registered configuration sits
at 0.5224 with a 95% interval of [0.4941, 0.5433], which contains 0.500. It has
to clear that convincingly for trust weighting to be a real effect.

Three arms, differing only in how authors are scored:

    control     raw hit rate, all authors           (registered)
    twosided    raw hit rate, two-sided authors     (T2.2 alone)
    skill       Peirce skill score, two-sided       (T2.2 + T2.1)

Both the standalone AUC and the gap are reported, the standalone first, because
that is the one that decides the question.

Usage:
    python t2_stats.py
    python t2_stats.py --boot 200
"""

import argparse
import gc
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from h2_test import rank_auc, paired_boot  # noqa: E402
from tune import SPLIT, smoothed  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
ART = REPO_ROOT / "artifacts"

ARMS = ["control", "twosided", "skill"]
LABEL = {"control": "raw rate, all authors",
         "twosided": "raw rate, two-sided",
         "skill": "PEIRCE skill, two-sided"}
SMOOTH, FLOOR = 20, 100
# what the control arm must reproduce, from the 07 Sep decomposition
ON_RECORD = {("up_3", "test"): 0.5224, ("up_1", "test"): 0.5163}
TOL = 0.004


def frame(arm, px):
    path = ART / f"t2_signal_{arm}.csv.gz"
    if not path.exists():
        sys.exit(f"{path.name} not found. run t2_signals.py first.")
    d = pd.read_csv(path, dtype={"date": str}).merge(
        px, on=["ticker", "date"], how="left")
    if d["close"].isna().any():
        sys.exit(f"{arm}: {int(d['close'].isna().sum()):,} rows have no close")
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = d.groupby("ticker", sort=False)
    d["posts"] = d["post_count"].astype(float)
    for h in (1, 3):
        r = g["close"].shift(-h) / d["close"] - 1.0
        d[f"up_{h}"] = np.where(r.isna(), np.nan, (r > 0).astype(float))
    d["_sp"] = d["signal_top"] - d["signal_bot"]
    d["sp"] = smoothed(d, "_sp", SMOOTH)
    d["un"] = smoothed(d, "signal_unweighted", SMOOTH)
    return d


def boot_auc(s, col, tgt, n_boot, seed=11):
    """AUC of one signal against the 0.500 null, resampling whole tickers."""
    groups = [g for _, g in s.groupby("ticker", sort=True)
              if g[tgt].notna().sum() > 25]
    if len(groups) < 6:
        return None
    rng = np.random.default_rng(seed)
    k = len(groups)

    def auc(sample):
        x = np.concatenate([g[col].to_numpy() for g in sample])
        y = np.concatenate([g[tgt].to_numpy() for g in sample])
        ok = np.isfinite(y)
        return rank_auc(x[ok], y[ok].astype(int))

    obs = auc(groups)
    dr = np.array([auc([groups[i] for i in rng.integers(0, k, k)])
                   for _ in range(n_boot)])
    lo, hi = np.percentile(dr, [2.5, 97.5])
    p = 2 * min((dr <= 0.5).mean(), (dr >= 0.5).mean())
    return obs, lo, hi, min(p, 1.0), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=800)
    ap.add_argument("--db-path", default=str(DB_PATH))
    a = ap.parse_args()

    conn = sqlite3.connect(a.db_path)
    px = pd.read_sql_query("SELECT ticker,date,close FROM technical_features",
                           conn, dtype={"date": str})

    res, gaps, cover = {}, {}, {}
    for arm in ARMS:
        d = frame(arm, px)
        cover[arm] = (d["scored_share"].mean(), d["flag_top_fallback"].mean())
        for tgt in ("up_3", "up_1"):
            for win, m in (("training", d["date"] < SPLIT),
                           ("test", d["date"] >= SPLIT)):
                s = d[(d["posts"] >= FLOOR) & m].dropna(
                    subset=["sp", "un", tgt]).copy()
                if len(s) < 800:
                    continue
                r = boot_auc(s, "sp", tgt, a.boot)
                if r:
                    res[(arm, tgt, win)] = r + (len(s),)
                c = boot_auc(s, "un", tgt, a.boot)
                if c:
                    res[(arm + "|crowd", tgt, win)] = c + (len(s),)
                s["_y"] = s[tgt]
                gaps[(arm, tgt, win)] = paired_boot(
                    s, "sp", "un", "x", n_boot=a.boot, target_col="_y")
        del d
        gc.collect()

    # integrity: does the control arm reproduce the number already on record?
    print("checking the control arm against the 07 Sep decomposition")
    ok = True
    for (tgt, win), expect in ON_RECORD.items():
        got = res.get(("control", tgt, win))
        d_ = abs(got[0] - expect) if got else 99
        print(f"  {tgt} {win:<9} rebuilt {got[0]:.4f}  on record {expect:.4f}  "
              f"diff {d_:.4f}  {'matches' if d_ <= TOL else 'DOES NOT MATCH'}")
        ok &= d_ <= TOL
    if not ok:
        sys.exit("\ncontrol arm does not reproduce the recorded result. "
                 "The comparison below would be meaningless. Stopping.")

    print(f"\nAuthor coverage, the cost of each change:")
    print(f"{'arm':<26}{'scored share':>14}{'top-tier fallback':>20}")
    for arm in ARMS:
        sh, fb = cover[arm]
        print(f"{LABEL[arm]:<26}{sh:>14.4f}{fb:>19.2%}")

    print("\n" + "=" * 94)
    print("T2.1 + T2.2   SKILL CORRECTION AND TWO-SIDED AUTHORS")
    print(f"Config: {SMOOTH} day smoothing, {FLOOR}+ posts. "
          f"Clustered bootstrap over tickers, {a.boot} resamples.")
    print("=" * 94)

    print("\nTHE QUESTION: does the trust spread beat 0.500 on its own, "
          "out of sample?\n")
    rows = []
    for tgt in ("up_3", "up_1"):
        print(f"--- predicting {tgt.replace('up_','')} day direction ---")
        print(f"{'window':<10}{'arm':<26}{'n':>7}{'tk':>4}{'AUC':>9}"
              f"{'95% interval':>21}{'p vs .5':>9}  verdict")
        for win in ("training", "test"):
            for arm in ARMS:
                r = res.get((arm, tgt, win))
                if not r:
                    continue
                o, lo, hi, p, k, n = r
                v = "REAL" if not (lo <= 0.5 <= hi) else "not distinguishable"
                print(f"{win:<10}{LABEL[arm]:<26}{n:>7,}{k:>4}{o:>9.4f}"
                      f"   [{lo:>6.4f}, {hi:>6.4f}]{p:>9.3f}  {v}")
                g = gaps.get((arm, tgt, win))
                rows.append(dict(item="T2.1+T2.2", target=tgt, window=win,
                                 arm=arm, n=n, tickers=k, auc=o, lo=lo, hi=hi,
                                 p=p, verdict=v,
                                 gap=g[0] if g else None,
                                 gap_lo=g[1] if g else None,
                                 gap_hi=g[2] if g else None,
                                 gap_p=g[3] if g else None))
            c = res.get(("control|crowd", tgt, win))
            if c:
                print(f"{'':<10}{'(plain crowd, unchanged)':<26}{c[5]:>7,}"
                      f"{c[4]:>4}{c[0]:>9.4f}   [{c[1]:>6.4f}, {c[2]:>6.4f}]"
                      f"{c[3]:>9.3f}")
        print()

    print("For reference only, the gap against the crowd. Do not judge by this:")
    print(f"{'target':<7}{'window':<10}{'arm':<26}{'gap':>9}{'95% interval':>21}{'p':>8}")
    for tgt in ("up_3", "up_1"):
        for win in ("training", "test"):
            for arm in ARMS:
                g = gaps.get((arm, tgt, win))
                if not g:
                    continue
                print(f"{tgt:<7}{win:<10}{LABEL[arm]:<26}{g[0]:>+9.4f}"
                      f"   [{g[1]:>+7.4f}, {g[2]:>+7.4f}]{g[3]:>8.3f}")

    out = ART / "t2_results.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nevery comparison is in {out.name}, none omitted")


if __name__ == "__main__":
    main()
