"""
t2_signals.py

T2.1 and T2.2, step 2. Rebuild the daily signal three times so the two changes
can be separated.

    control     trust_pit,       raw hit rate, all authors    (registered)
    twosided    trust_pit_skill, raw hit rate, two-sided only (T2.2 alone)
    skill       trust_pit_skill, Peirce skill, two-sided only (T2.2 + T2.1)

Comparing control to twosided isolates the coverage restriction.
Comparing twosided to skill isolates the skill correction.
Without both comparisons a change in the final number tells you nothing about
which lever moved it.

All three go through aggregate_pit.run with write=False, so the tercile rule,
the point-in-time updates and the fallback handling are the same code in every
arm. daily_signal_pit is never written.

Usage:
    python t2_signals.py
    python t2_signals.py --only skill
"""

import argparse
import gc
import sqlite3
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aggregate_pit  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
OUT_DIR = REPO_ROOT / "artifacts"

COLS = ["ticker", "date", "min_calls", "post_count", "scored_count",
        "scored_share", "signal_unweighted", "signal_exp", "signal_top",
        "signal_bot", "n_top", "n_bot", "flag_empty_day",
        "flag_top_fallback", "flag_bot_fallback"]

# arm -> (trust table, stored score column or None for the hit rate)
ARMS = {
    "control":  ("trust_pit",       None),
    "twosided": ("trust_pit_skill", "trust_raw"),
    "skill":    ("trust_pit_skill", "trust_pss"),
}
MIN_CALLS = 10


def dump(conn, arm, table, score_col):
    out = OUT_DIR / f"t2_signal_{arm}.csv.gz"
    what = score_col or "n_hits / n_calls"
    print(f"\n=== {arm}: {table}, score = {what} ===", flush=True)
    rows = aggregate_pit.run(conn, MIN_CALLS, write=False,
                             trust_table=table, score_col=score_col)
    df = pd.DataFrame(rows, columns=COLS)
    OUT_DIR.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{arm}: {len(df):,} ticker-days -> {out.name}", flush=True)
    print(f"  scored share mean {df['scored_share'].mean():.4f}   "
          f"top-tier fallback {df['flag_top_fallback'].mean():.4%}   "
          f"empty days {int(df['flag_empty_day'].sum()):,}", flush=True)
    del rows, df
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=sorted(ARMS))
    ap.add_argument("--db-path", default=str(DB_PATH))
    a = ap.parse_args()

    conn = sqlite3.connect(a.db_path)
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("PRAGMA cache_size=-60000")

    for arm, (table, score_col) in ARMS.items():
        if a.only and arm != a.only:
            continue
        have = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if not have:
            sys.exit(f"{table} is empty")
        dump(conn, arm, table, score_col)


if __name__ == "__main__":
    main()
