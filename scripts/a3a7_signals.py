"""
a3a7_signals.py

A3 and A7, step 2. Rebuild the daily signal four times so the two changes can be
separated, following the same shape as t2_signals.py.

    control    trust_pit,        raw hit rate, all calls          (registered)
    deadband   trust_pit_db,     raw hit rate, A7 calls only      (A7 alone)
    shrunk     trust_pit_eb,     empirical Bayes, all calls       (A3 alone)
    both       trust_pit_ebdb,   empirical Bayes, A7 calls only   (A3 + A7)

Comparing control to deadband isolates the dead band.
Comparing control to shrunk isolates the shrinkage.
Comparing shrunk to both, and deadband to both, says whether they interact.
Running only the combined arm would leave every one of those unanswerable,
which is why all four are built.

All four go through aggregate_pit.run with write=False, so the tercile rule, the
point-in-time updates and the fallback handling are the same code in every arm.
daily_signal_pit is never written.

Coverage is printed for every arm because both changes trade coverage for score
quality. A7 removes 15.5 percent of calls outright, so fewer authors reach
min_calls and the trusted tier gets thinner. That is the cost side of the
tradeoff and it has to be visible next to any benefit.

Usage:
    python a3a7_signals.py
    python a3a7_signals.py --only shrunk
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
# The variant trust tables live in their own small database, built by
# build_trust_variants.py. It is ATTACHed here and each table is exposed as a
# TEMP VIEW under its plain name, so aggregate_pit.run finds it by name with no
# change to that script and nothing is added to trustlens.db.
VAR_DB = Path.home() / "a3a7_variants.db"

COLS = ["ticker", "date", "min_calls", "post_count", "scored_count",
        "scored_share", "signal_unweighted", "signal_exp", "signal_top",
        "signal_bot", "n_top", "n_bot", "flag_empty_day",
        "flag_top_fallback", "flag_bot_fallback"]

# arm -> (trust table, stored score column or None for the plain hit rate)
ARMS = {
    "control":  ("trust_pit",      None),
    "deadband": ("trust_pit_db",   None),
    "shrunk":   ("trust_pit_eb",   "score_eb"),
    "both":     ("trust_pit_ebdb", "score_eb"),
}
MIN_CALLS = 10


def dump(conn, arm, table, score_col):
    out = OUT_DIR / f"a3a7_signal_{arm}.csv.gz"
    what = score_col or "n_hits / n_calls"
    print(f"\n=== {arm}: {table}, score = {what} ===", flush=True)
    rows = aggregate_pit.run(conn, MIN_CALLS, write=False,
                             trust_table=table, score_col=score_col)
    df = pd.DataFrame(rows, columns=COLS)
    OUT_DIR.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    hi = df[df["post_count"] >= 100]
    print(f"{arm}: {len(df):,} ticker-days -> {out.name}", flush=True)
    print(f"  scored share mean {df['scored_share'].mean():.4f}   "
          f"top-tier fallback {df['flag_top_fallback'].mean():.4%}   "
          f"empty days {int(df['flag_empty_day'].sum()):,}", flush=True)
    print(f"  on the registered slice (100+ posts): {len(hi):,} rows, "
          f"median n_top {hi['n_top'].median():.0f}, "
          f"scored share {hi['scored_share'].mean():.4f}", flush=True)
    del rows, df, hi
    gc.collect()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=sorted(ARMS))
    ap.add_argument("--db-path", default=str(DB_PATH))
    ap.add_argument("--var-db", default=str(VAR_DB))
    a = ap.parse_args()

    conn = sqlite3.connect(a.db_path)
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("PRAGMA cache_size=-60000")

    if not Path(a.var_db).exists():
        sys.exit(f"{a.var_db} not found. run build_trust_variants.py --build")
    conn.execute("ATTACH DATABASE ? AS var", (str(a.var_db),))
    for (name,) in conn.execute(
            "SELECT name FROM var.sqlite_master WHERE type='table'"):
        conn.execute(f"CREATE TEMP VIEW {name} AS SELECT * FROM var.{name}")
    # the control must still resolve to the REAL trust_pit in trustlens.db,
    # never to a view, or every arm would silently be the same signal
    src = conn.execute("SELECT COUNT(*) FROM trust_pit").fetchone()[0]
    assert src == 2_569_761, f"trust_pit resolved to something unexpected ({src:,})"

    for arm, (table, score_col) in ARMS.items():
        if a.only and arm != a.only:
            continue
        have = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        if not have:
            sys.exit(f"{table} is empty. run build_trust_variants.py --build")
        dump(conn, arm, table, score_col)


if __name__ == "__main__":
    main()
