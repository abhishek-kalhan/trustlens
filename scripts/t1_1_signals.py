"""
t1_1_signals.py

T1.1, step 2. Rebuild the daily signal twice, once from each trust table, and
dump both so the statistics step can run without holding the aggregation in
memory.

    control    trust_pit      author accuracy scored on the NEXT TRADING DAY
    treatment  trust_pit_h3   author accuracy scored THREE TRADING DAYS ahead

Both go through aggregate_pit.run with write=False, so the tercile rule, the
point-in-time trust updates, the fallback handling and the usable-day rule are
byte for byte the same code. The only difference between the two runs is which
trust table is read. daily_signal_pit, the registered signal, is never written.

The unweighted arm does not depend on trust at all, so it must come out
identical in both dumps. That is asserted in the statistics step rather than
assumed, because if it ever differed it would mean the two runs were not
comparable and every number after it would be meaningless.

Usage:
    python t1_1_signals.py                # both
    python t1_1_signals.py --only control
    python t1_1_signals.py --only h3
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

ARMS = {"control": "trust_pit", "h3": "trust_pit_h3"}
MIN_CALLS = 10


def dump(conn, arm, table):
    out = OUT_DIR / f"t1_1_signal_{arm}.csv.gz"
    print(f"\n=== {arm}: aggregating from {table} ===", flush=True)
    rows = aggregate_pit.run(conn, MIN_CALLS, write=False, trust_table=table)
    df = pd.DataFrame(rows, columns=COLS)
    OUT_DIR.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{arm}: {len(df):,} ticker-days -> {out.name}", flush=True)
    print(f"  scored share mean {df['scored_share'].mean():.4f}   "
          f"top-tier fallback {df['flag_top_fallback'].mean():.4%}   "
          f"date range {df['date'].min()} to {df['date'].max()}", flush=True)
    del rows, df
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=sorted(ARMS))
    ap.add_argument("--db-path", default=str(DB_PATH))
    a = ap.parse_args()

    conn = sqlite3.connect(a.db_path)
    # FILE, not MEMORY: the posts read needs a sort temp for seven million rows
    # and this machine has under four gigabytes with no swap
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("PRAGMA cache_size=-60000")

    for arm, table in ARMS.items():
        if a.only and arm != a.only:
            continue
        have = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if not have:
            sys.exit(f"{table} is empty")
        dump(conn, arm, table)


if __name__ == "__main__":
    main()
