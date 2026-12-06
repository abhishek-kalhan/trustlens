"""
show_trust.py

Prints actual per-author trust scores from the trust_scores table, for inspection
and for the milestone screencast.

Three views at one cutoff:
  most active   the authors with the longest track records, which is where the
                score is most trustworthy
  highest       the top of the distribution
  lowest        the bottom, where inverse experts would sit

Usage:
    python show_trust.py
    python show_trust.py --as-of 2021-07-01 --min-calls 10
"""

import argparse
import sqlite3
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"


def load(conn, cutoff, min_calls):
    q = """select user_id, n_calls, accuracy_raw, trust_score, last_post_date,
                  dormant_days
           from trust_scores
           where cutoff_date = ? and min_calls = ? and lam_pct = 0"""
    return pd.read_sql_query(q, conn, params=(cutoff, min_calls))


def show(df, title, n=10):
    out = df.head(n).copy()
    out["trust_score"] = (out["trust_score"] * 100).round(2)
    out["accuracy_raw"] = (out["accuracy_raw"] * 100).round(2)
    print()
    print(title)
    print(out[["user_id", "n_calls", "trust_score", "last_post_date",
               "dormant_days"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", default="2022-10-01")
    parser.add_argument("--min-calls", type=int, default=5)
    parser.add_argument("--db-path", default=str(DB_PATH))
    args = parser.parse_args()

    conn = sqlite3.connect(args.db_path)
    try:
        df = load(conn, args.as_of, args.min_calls)
    finally:
        conn.close()

    if df.empty:
        raise SystemExit(f"no rows for cutoff {args.as_of} min_calls {args.min_calls}")

    print(f"cutoff {args.as_of}, min_calls {args.min_calls}")
    print(f"{len(df):,} scored authors")
    print(f"mean trust {df['trust_score'].mean()*100:.2f}%, "
          f"median {df['trust_score'].median()*100:.2f}%")
    print(f"above 50%: {(df['trust_score'] > 0.5).sum():,}, "
          f"below: {(df['trust_score'] < 0.5).sum():,}")

    show(df.sort_values("n_calls", ascending=False),
         "most active authors")
    show(df.sort_values("trust_score", ascending=False),
         "highest trust scores")
    show(df.sort_values("trust_score"),
         "lowest trust scores")

    top = df[df["trust_score"] == df["trust_score"].max()]
    print()
    print(f"{len(top):,} authors sit at the maximum score, "
          f"median call count {top['n_calls'].median():.0f}")
    heavy = df[df["n_calls"] >= 500]
    if len(heavy):
        print(f"authors with 500+ calls: {len(heavy):,}, "
              f"trust range {heavy['trust_score'].min()*100:.2f}% "
              f"to {heavy['trust_score'].max()*100:.2f}%")


if __name__ == "__main__":
    main()