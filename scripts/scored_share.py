"""
scored_share.py

Scored-author coverage per ticker per round, post weighted.

For each test quarter, the share of that ticker's posts made by authors who have
a real trust score at the cutoff, meaning at least min_calls prior calls. Posts
from unscored authors sit at the neutral 0.5 and contribute nothing distinctive,
so this figure bounds how far a trust-weighted signal can differ from an
unweighted one.

Post weighted, not author weighted. The two differ a lot, because authors with
short or stale histories are also the ones who post least. The author weighted
figure is not the one to report.

Writes scored_share.csv, one row per ticker, round and min_calls.

Usage:
    python scored_share.py
    python scored_share.py --min-calls 5 10
"""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"

CUTOFFS = ["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01",
           "2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01",
           "2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01",
           "2023-01-01"]


def load(conn):
    df = pd.read_sql_query(
        "select ticker, user_id, post_date from message_labels", conn)
    df["post_date"] = pd.to_datetime(df["post_date"])
    return df


def run(df, min_calls_values):
    rows = []
    for i in range(len(CUTOFFS) - 1):
        cutoff = pd.Timestamp(CUTOFFS[i])
        nxt = pd.Timestamp(CUTOFFS[i + 1])

        prior = df[df["post_date"] < cutoff]
        test = df[(df["post_date"] >= cutoff) & (df["post_date"] < nxt)]
        if prior.empty or test.empty:
            continue

        n_calls = prior.groupby("user_id").size()
        for mc in min_calls_values:
            scored = set(n_calls[n_calls >= mc].index)
            t = test.assign(is_scored=test["user_id"].isin(scored))
            g = t.groupby("ticker")["is_scored"].agg(["size", "sum"])
            for ticker, r in g.iterrows():
                rows.append({
                    "cutoff": cutoff.date(),
                    "ticker": ticker,
                    "min_calls": mc,
                    "n_posts": int(r["size"]),
                    "n_scored_posts": int(r["sum"]),
                    "scored_share": round(r["sum"] / r["size"], 4),
                })
        print(f"{cutoff.date()}: {len(test):,} test posts across "
              f"{test['ticker'].nunique()} tickers")
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-calls", type=int, nargs="*", default=[5, 10])
    parser.add_argument("--db-path", default=str(DB_PATH))
    args = parser.parse_args()

    conn = sqlite3.connect(args.db_path, timeout=60)
    try:
        df = load(conn)
    finally:
        conn.close()

    out = run(df, args.min_calls)
    out.to_csv("scored_share.csv", index=False)
    pd.set_option("display.width", 220)

    for mc in args.min_calls:
        sub = out[out["min_calls"] == mc]
        print()
        print(f"min_calls={mc}, pooled by round")
        pooled = sub.groupby("cutoff").apply(
            lambda g: g["n_scored_posts"].sum() / g["n_posts"].sum(),
            include_groups=False).round(4)
        print(pooled.to_string())

        print()
        print(f"min_calls={mc}, by ticker, mean across rounds")
        per = sub.groupby("ticker").agg(
            mean_share=("scored_share", "mean"),
            min_share=("scored_share", "min"),
            max_share=("scored_share", "max"),
            total_posts=("n_posts", "sum"),
        ).round(4).sort_values("mean_share")
        print(per.to_string())

        print()
        print(f"min_calls={mc}: pooled {sub['n_scored_posts'].sum()/sub['n_posts'].sum()*100:.1f}%, "
              f"ticker means from {per['mean_share'].min()*100:.1f}% "
              f"to {per['mean_share'].max()*100:.1f}%")

    print()
    print("written to scored_share.csv")


if __name__ == "__main__":
    main()