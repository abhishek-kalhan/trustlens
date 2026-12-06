"""
tier_sweep.py

The tier count robustness sweep, declared 6 September 2026. Milestone 8.

What this answers
-----------------
The trust signal is the bullish share among the most trusted authors minus the
bullish share among the least trusted. "Most" and "least" only mean something
once you decide how many tiers to cut authors into. The registered split is
three. This asks whether the result survives other counts.

More tiers means purer ends and a wider gap, but fewer posts in each end, so on
a thin day a tier is empty and its value is filled in with the day's plain
crowd share. That fill-in is why the substitution rate is reported next to
every score. A tier count that looks good while filling in a large share of
days is measuring the fallback, not trust.

The reporting rule, fixed before the numbers existed
----------------------------------------------------
Every tier count that is run is reported, in one table, whatever it shows.
None is selected as the headline. Three tiers stays the registered primary
regardless of what scores higher. Reporting only the best count would turn a
robustness check into tuning, which is the criticism that ended TrustLens v1.

This script cannot select a winner. It has no flag to report one count, and
the table it writes always holds every count it ran.

What it does not touch
----------------------
Nothing. It writes no signal to the database. `aggregate_pit.run` is called
with write=False and refuses to write any tier count other than three anyway,
so the stored signal feeding the registered result cannot be disturbed by a
sweep. The only output is a table.

Measured on training period data only, before 2020-01-01, which sits inside the
training window of every round. The test quarters are not touched.

Usage:
    python tier_sweep.py
    python tier_sweep.py --horizons 1,3
    python tier_sweep.py --self-test        # synthetic, needs no database
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate_pit                                          # noqa: E402
from aggregate import DEFAULT_MIN_CALLS, DB_PATH              # noqa: E402
from h2_test import paired_boot, N_BOOT                       # noqa: E402
from signal_check import rank_auc                             # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "artifacts" / "tier_sweep.csv"

# declared 6 September, before any of it was run
TIER_COUNTS = [2, 3, 4, 5, 10]
REGISTERED = 3
WINDOW_END = "2020-01-01"
DEFAULT_HORIZONS = [1, 3]

SIGNAL_COLS = ["ticker", "date", "min_calls", "post_count", "scored_count",
               "scored_share", "signal_unweighted", "signal_exp", "signal_top",
               "signal_bot", "n_top", "n_bot", "flag_empty_day",
               "flag_top_fallback", "flag_bot_fallback"]


def targets(conn, horizons):
    """Direction of the close h trading days ahead, per ticker, from the price
    table. Computed here rather than read from model_features, because
    model_features carries the three tier signal and this has to stay
    independent of whichever tier count is being measured."""
    px = pd.read_sql_query(
        "SELECT ticker, date, close FROM technical_features "
        "ORDER BY ticker, date", conn)
    if px.empty:
        sys.exit("technical_features is empty")
    g = px.groupby("ticker", sort=False)["close"]
    for h in horizons:
        ahead = g.shift(-h)
        # ties count as down, the same convention as build_labels.py
        px[f"up_{h}"] = (ahead > px["close"]).astype(float)
        px.loc[ahead.isna(), f"up_{h}"] = np.nan
    return px[["ticker", "date"] + [f"up_{h}" for h in horizons]]


def signal_for(conn, n_tiers, min_calls):
    """Recompute the daily signal at this tier count, in memory only."""
    rows = aggregate_pit.run(conn, min_calls, write=False, n_tiers=n_tiers)
    df = pd.DataFrame(rows, columns=SIGNAL_COLS)
    df["spread_top_bot"] = df["signal_top"] - df["signal_bot"]
    # a day where either end had to be filled in is a day the spread is not
    # really measuring a difference between two groups
    df["substituted"] = ((df["flag_top_fallback"] == 1) |
                         (df["flag_bot_fallback"] == 1)).astype(int)
    return df


def measure(df, horizons, n_boot):
    """One record per horizon for one tier count."""
    out = []
    for h in horizons:
        col = f"up_{h}"
        ok = df[col].notna()
        d = df.loc[ok]
        gap, lo, hi, p, k = paired_boot(d, "spread_top_bot",
                                        "signal_unweighted", None,
                                        n_boot=n_boot, target_col=col)
        out.append(dict(
            horizon=h,
            auc_spread=rank_auc(d["spread_top_bot"], d[col]),
            auc_unweighted=rank_auc(d["signal_unweighted"], d[col]),
            gap=gap, lo=lo, hi=hi, p=p,
            tickers=k, rows=len(d),
            substitution_rate=float(d["substituted"].mean()),
            significant=not (lo <= 0 <= hi)))
    return out


def sweep(conn, horizons, min_calls, n_boot):
    print(f"tier count sweep, clustered bootstrap, {n_boot:,} resamples of "
          f"whole tickers,\ntraining period only, data before {WINDOW_END}\n")

    tg = targets(conn, horizons)
    records = []
    for n in TIER_COUNTS:
        df = signal_for(conn, n, min_calls)
        df = df[df["date"] < WINDOW_END].merge(tg, on=["ticker", "date"],
                                               how="inner")
        if df.empty:
            sys.exit(f"no rows before {WINDOW_END} at {n} tiers")
        for rec in measure(df, horizons, n_boot):
            records.append(dict(n_tiers=n, **rec))

    res = pd.DataFrame(records)

    for h in horizons:
        print(f"--- {h} day horizon " + "-" * 52)
        print(f"{'tiers':<7}{'unweighted':>12}{'spread':>9}{'gap':>9}"
              f"{'95% interval':>22}{'p':>8}{'filled in':>11}   verdict")
        for _, r in res[res["horizon"] == h].iterrows():
            tag = " (registered)" if r["n_tiers"] == REGISTERED else ""
            v = "SIGNIFICANT" if r["significant"] else "not proven"
            print(f"{int(r['n_tiers']):<7}{r['auc_unweighted']:>12.4f}"
                  f"{r['auc_spread']:>9.4f}{r['gap']:>+9.4f}   "
                  f"[{r['lo']:>+7.4f}, {r['hi']:>+7.4f}]{r['p']:>8.3f}"
                  f"{100*r['substitution_rate']:>10.1f}%   {v}{tag}")
        print()

    print("Read the filled-in column with the gap. It is the share of ticker "
          "days where a\ntier was empty and took the day's plain crowd share "
          "instead. A tier count that\nscores well while filling in a large "
          "share of days is measuring the fallback.")

    print(f"\nRegistered split is {REGISTERED} tiers and stays the headline "
          f"whatever this table says.")
    # reported per horizon. A count that works at three days and not at one is
    # the expected pattern, not a failure, so the two must not be conflated
    # into a single "holds everywhere" number.
    for h in horizons:
        sub = res[res["horizon"] == h]
        n_sig = int(sub["significant"].sum())
        reg_ok = bool(sub[sub["n_tiers"] == REGISTERED]["significant"].iloc[0])
        print(f"  {h} day: holds at {n_sig} of {len(TIER_COUNTS)} tier "
              f"counts; at the registered {REGISTERED} tiers it "
              f"{'holds' if reg_ok else 'does not hold'}.")

    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, index=False)
    print(f"\nevery tier count written to {OUT.relative_to(REPO_ROOT)} "
          f"({len(res)} rows, none omitted)")
    return res


def self_test():
    """The measurement and reporting logic, on synthetic signal rows.

    Needs no database. Proves the table cannot quietly drop a tier count and
    that a planted effect is found where it was planted and nowhere else.
    """
    rng = np.random.default_rng(5)
    horizons = [1, 3]
    frames = {}
    for n in TIER_COUNTS:
        rows = []
        for t in [f"TK{i:02d}" for i in range(14)]:
            for d in range(70):
                y1, y3 = int(rng.integers(0, 2)), int(rng.integers(0, 2))
                # the planted effect exists only at 5 tiers, so the sweep must
                # find it there and must not find it anywhere else
                lean = 0.30 if n == 5 else 0.0
                rows.append(dict(
                    ticker=t, date=f"2019-{1 + d // 28:02d}-{1 + d % 28:02d}",
                    spread_top_bot=(0.5 + (lean if y1 else -lean)
                                    + rng.normal(0, 0.2)),
                    signal_unweighted=rng.random(),
                    substituted=int(rng.random() < n / 40),
                    up_1=float(y1), up_3=float(y3)))
        frames[n] = pd.DataFrame(rows)

    recs = []
    for n in TIER_COUNTS:
        for rec in measure(frames[n], horizons, n_boot=200):
            recs.append(dict(n_tiers=n, **rec))
    res = pd.DataFrame(recs)

    assert len(res) == len(TIER_COUNTS) * len(horizons), \
        "the table lost a tier count or a horizon"
    assert set(res["n_tiers"]) == set(TIER_COUNTS), \
        "the table does not carry every tier count that was run"

    hit = res[(res["n_tiers"] == 5) & (res["horizon"] == 1)].iloc[0]
    assert hit["significant"] and hit["gap"] > 0.1, \
        f"the planted effect at 5 tiers was not found ({hit['gap']:.4f})"

    others = res[(res["n_tiers"] != 5) & (res["horizon"] == 1)]
    assert not others["significant"].any(), \
        "an effect was reported where none was planted"

    # substitution rate must rise with the tier count, as thinner tiers empty
    sub = res.groupby("n_tiers")["substitution_rate"].first()
    assert sub.loc[10] > sub.loc[2], \
        "the substitution rate does not rise as tiers get thinner"

    assert REGISTERED in TIER_COUNTS, "the registered split is not swept"
    print(f"self-test passed: {len(res)} rows covering all "
          f"{len(TIER_COUNTS)} tier counts at {len(horizons)} horizons, "
          f"planted effect found at 5 tiers ({hit['gap']:+.3f}) and nowhere "
          f"else, substitution rate rises {100*sub.loc[2]:.1f}% to "
          f"{100*sub.loc[10]:.1f}% as tiers thin")


def main():
    ap = argparse.ArgumentParser(description="tier count robustness sweep")
    ap.add_argument("--horizons", default=",".join(map(str, DEFAULT_HORIZONS)),
                    help="comma separated, default 1,3")
    ap.add_argument("--min-calls", type=int, default=DEFAULT_MIN_CALLS)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--db-path", default=str(DB_PATH))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    horizons = [int(x) for x in args.horizons.split(",")]
    conn = sqlite3.connect(args.db_path)
    sweep(conn, horizons, args.min_calls, args.boot)


if __name__ == "__main__":
    main()
