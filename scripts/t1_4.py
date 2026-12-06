"""
t1_4.py

T1.4: continuous trust weighting, no tiers.

Why this is the last one worth running
--------------------------------------
Every failure so far points at coverage, not at score quality:

    T1.1 horizon matching   cost 2 points of scored share      -> worse
    T2.2 two-sided only     halved scored share 0.754 -> 0.410 -> worse
    T2.1 skill correction   same halved coverage              -> worse
    the 100 post floor, which is the one change that DID help, is itself a
    coverage fix

The registered signal throws away the middle third of authors by construction:
signal_top minus signal_bot uses only the outer two terciles. This is the one
remaining change that INCREASES the information used rather than reducing it.

The four signals compared
-------------------------
    spread    signal_top - signal_bot          registered, outer two thirds only
    cov       cov(trust, bullish) across posts every post, weighted by trust
    covrank   same, trust replaced by its daily percentile rank
    expdiff   signal_exp - signal_unweighted   every post, exponential weights

cov is the tier-free analogue of spread. It asks the same question, whether the
more trusted voices leaned more bullish than the less trusted ones, but answers
it using all the posts instead of the outer two terciles. covrank does the same
without depending on how the raw trust scores happen to be distributed.

The criterion, unchanged since 07 Sep: does the signal beat AUC 0.500 on its own,
out of sample? Not does it beat the crowd. The crowd sits reliably at 0.477, so
anything near 0.500 beats it, which the T2 run demonstrated with a signal that
was itself indistinguishable from noise.

Usage:
    python t1_4.py --build     # aggregate once, dump to artifacts
    python t1_4.py             # statistics on the dump
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate_pit  # noqa: E402
from h2_test import rank_auc  # noqa: E402
from tune import SPLIT, smoothed  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
ART = REPO_ROOT / "artifacts"
DUMP = ART / "t1_4_signal.csv.gz"

BASE = ["ticker", "date", "min_calls", "post_count", "scored_count",
        "scored_share", "signal_unweighted", "signal_exp", "signal_top",
        "signal_bot", "n_top", "n_bot", "flag_empty_day",
        "flag_top_fallback", "flag_bot_fallback"]
EXTRA = ["signal_cov", "signal_covrank", "signal_expdiff"]

SMOOTH, FLOOR, MIN_CALLS = 20, 100, 10
SIGNALS = [("spread (registered)", "spread"),
           ("cov(trust, bullish)", "signal_cov"),
           ("cov, rank version", "signal_covrank"),
           ("exp weighted - crowd", "signal_expdiff")]
ON_RECORD = {("up_3", "test"): 0.5224, ("up_1", "test"): 0.5163}
TOL = 0.004


def build(db_path):
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("PRAGMA cache_size=-60000")
    rows = aggregate_pit.run(conn, MIN_CALLS, write=False, extra_signals=True)
    df = pd.DataFrame(rows, columns=BASE + EXTRA)
    ART.mkdir(exist_ok=True)
    df.to_csv(DUMP, index=False)
    print(f"{len(df):,} ticker-days -> {DUMP.name}")
    for c in EXTRA:
        print(f"  {c:<18} mean {df[c].mean():+.5f}  sd {df[c].std():.5f}")


def frame(conn):
    if not DUMP.exists():
        sys.exit(f"{DUMP.name} not found. run with --build first.")
    px = pd.read_sql_query("SELECT ticker,date,close FROM technical_features",
                           conn, dtype={"date": str})
    d = pd.read_csv(DUMP, dtype={"date": str}).merge(
        px, on=["ticker", "date"], how="left")
    if d["close"].isna().any():
        sys.exit("rows without a close price")
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = d.groupby("ticker", sort=False)
    d["posts"] = d["post_count"].astype(float)
    for h in (1, 3):
        r = g["close"].shift(-h) / d["close"] - 1.0
        d[f"up_{h}"] = np.where(r.isna(), np.nan, (r > 0).astype(float))
    d["spread"] = d["signal_top"] - d["signal_bot"]
    for _, col in SIGNALS:
        d[col + "_s"] = smoothed(d, col, SMOOTH)
    d["crowd_s"] = smoothed(d, "signal_unweighted", SMOOTH)
    return d


def boot_auc(s, col, tgt, n_boot, seed=11):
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


def stats(db_path, n_boot):
    conn = sqlite3.connect(db_path)
    d = frame(conn)

    print("=" * 92)
    print("T1.4   CONTINUOUS TRUST WEIGHTING, NO TIERS")
    print(f"Config: {SMOOTH} day smoothing, {FLOOR}+ posts. "
          f"Clustered bootstrap over tickers, {n_boot} resamples.")
    print("THE QUESTION: does the signal beat AUC 0.500 on its own, "
          "out of sample?")
    print("=" * 92)

    rows, check = [], {}
    for tgt in ("up_3", "up_1"):
        print(f"\n--- predicting {tgt.replace('up_','')} day direction ---")
        print(f"{'window':<10}{'signal':<24}{'n':>7}{'tk':>4}{'AUC':>9}"
              f"{'95% interval':>21}{'p vs .5':>9}  verdict")
        for win, m in (("training", d["date"] < SPLIT),
                       ("test", d["date"] >= SPLIT)):
            cols = [c + "_s" for _, c in SIGNALS] + ["crowd_s"]
            s = d[(d["posts"] >= FLOOR) & m].dropna(subset=cols + [tgt])
            if len(s) < 800:
                continue
            for name, col in SIGNALS:
                r = boot_auc(s, col + "_s", tgt, n_boot)
                if not r:
                    continue
                o, lo, hi, p, k = r
                v = "REAL" if not (lo <= 0.5 <= hi) else "not distinguishable"
                print(f"{win:<10}{name:<24}{len(s):>7,}{k:>4}{o:>9.4f}"
                      f"   [{lo:>6.4f}, {hi:>6.4f}]{p:>9.3f}  {v}")
                rows.append(dict(item="T1.4", target=tgt, window=win,
                                 signal=name, n=len(s), tickers=k, auc=o,
                                 lo=lo, hi=hi, p=p, verdict=v))
                if col == "spread":
                    check[(tgt, win)] = o
            c = boot_auc(s, "crowd_s", tgt, n_boot)
            if c:
                print(f"{'':<10}{'(plain crowd)':<24}{len(s):>7,}{c[4]:>4}"
                      f"{c[0]:>9.4f}   [{c[1]:>6.4f}, {c[2]:>6.4f}]{c[3]:>9.3f}")

    print("\nintegrity check against the 07 Sep decomposition")
    ok = True
    for key, expect in ON_RECORD.items():
        got = check.get(key)
        dd = abs(got - expect) if got is not None else 99
        print(f"  {key[0]} {key[1]:<9} rebuilt {got:.4f}  on record {expect:.4f}"
              f"  diff {dd:.4f}  {'matches' if dd <= TOL else 'DOES NOT MATCH'}")
        ok &= dd <= TOL
    if not ok:
        print("  WARNING: the registered arm did not reproduce. Treat the "
              "comparison above with suspicion.")

    out = ART / "t1_4_results.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nevery comparison is in {out.name}, none omitted")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--boot", type=int, default=600)
    ap.add_argument("--db-path", default=str(DB_PATH))
    a = ap.parse_args()
    if a.build:
        build(a.db_path)
        return
    stats(a.db_path, a.boot)


if __name__ == "__main__":
    main()
