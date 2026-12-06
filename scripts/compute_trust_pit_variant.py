"""
compute_trust_pit_variant.py

C3 (items 4, 7 and C8 together): rebuild the point-in-time trust table under
a different scoring rule, one table per rule, same shape as trust_pit so
aggregate_pit.run(trust_table=...) consumes it unchanged.

The rules
---------
    skip1_h1    outcome is close(d+1) -> close(d+2). Day d's own move is
                skipped. Tier A has dates but no times, so a post made after
                the close on day d is credited against a move it already saw.
                That rewards reaction, not prediction, and it pollutes the
                score specifically (item 4).
    skip1_h3    close(d+1) -> close(d+4). Skip day plus the registered horizon.
    h20         close(d) -> close(d+20). Trust scored at the horizon where the
                crowd effect peaks (item 7). Not skip-day, so it is the like
                for like partner of trust_pit and trust_pit_h3.
    skip1_h20   close(d+1) -> close(d+21). Both fixes at once.
    advisors    the Expert Systems with Applications 2024 rule (C8): a call is
                a hit if the direction happens within 15 trading days with at
                least a 3 percent move from the reference close. Bullish:
                max close over d+1..d+15 >= 1.03 x ref. Bearish: min close
                <= 0.97 x ref. Otherwise a miss. Resolves at d+15.

d is reference_date, the first trading day on or after the post, exactly as
build_labels.py defines it. "close(d+k)" is k trading days later in that
ticker's own calendar. Ties count as down, matching build_labels.py.

The point-in-time guarantee is unchanged: a score in force on day D counts only
calls whose outcome was known before D. Longer rules resolve later, so their
scores come into force later. This delay is the correct cost of the rule.

Everything else is copied from compute_trust_pit_h3.py: the join runs in
SQLite and returns integers only, running totals are taken in resolution
order, one row per author per resolution day.

Output tables: trust_pit_skip1_h1, trust_pit_skip1_h3, trust_pit_h20,
trust_pit_skip1_h20, trust_pit_advisors. trust_pit itself is never touched.

Usage
-----
    python compute_trust_pit_variant.py --self-test
    python compute_trust_pit_variant.py --rule skip1_h3
    python compute_trust_pit_variant.py --rule all
"""

import argparse
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"

RULES = {
    #             skip  horizon  advisors
    "skip1_h1":   (1,   1,       False),
    "skip1_h3":   (1,   3,       False),
    "h20":        (0,   20,      False),
    "skip1_h20":  (1,   20,      False),
    "advisors":   (0,   15,      True),
}
ADV_MOVE = 0.03
SHIFT_TABLE = "_px_variant"


def table_name(rule):
    return f"trust_pit_{rule}"


def init_db(conn, rule):
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {table_name(rule)} (
            user_id        INTEGER NOT NULL,
            effective_from TEXT    NOT NULL,
            n_calls        INTEGER NOT NULL,
            n_hits         INTEGER NOT NULL,
            trust_score    REAL    NOT NULL,
            PRIMARY KEY (user_id, effective_from)
        )
    """)
    conn.commit()


def price_shift(px, rule):
    """Per (ticker, date): base close, outcome close (or hi/lo), resolution
    index in the global calendar. px must be sorted by ticker then date."""
    skip, h, adv = RULES[rule]
    calendar = np.sort(px["date"].unique())
    cal_idx = {d: i for i, d in enumerate(calendar)}
    g = px.groupby("ticker", sort=False)
    out = px[["ticker", "date"]].copy()
    if adv:
        # forward max and min over d+1..d+h, per ticker
        rev = px.iloc[::-1]
        rg = rev.groupby("ticker", sort=False)["close"]
        fmax = rg.rolling(h, min_periods=h).max().reset_index(level=0, drop=True)
        fmin = rg.rolling(h, min_periods=h).min().reset_index(level=0, drop=True)
        # rolling over the reversed frame at row d covers d..d+h-1; shift by
        # one to cover d+1..d+h
        out["hi"] = fmax.reindex(px.index).groupby(px["ticker"]).shift(-1)
        out["lo"] = fmin.reindex(px.index).groupby(px["ticker"]).shift(-1)
        out["base"] = px["close"]
        out["date_h"] = g["date"].shift(-h)
        out = out.dropna(subset=["hi", "lo", "date_h"])
    else:
        out["base"] = g["close"].shift(-skip) if skip else px["close"]
        out["close_h"] = g["close"].shift(-(skip + h))
        out["date_h"] = g["date"].shift(-(skip + h))
        out = out.dropna(subset=["base", "close_h", "date_h"])
    out["res_idx"] = out["date_h"].map(cal_idx).astype(np.int32)
    return out, calendar


def load_shift(conn, shift, rule):
    adv = RULES[rule][2]
    conn.execute(f"DROP TABLE IF EXISTS {SHIFT_TABLE}")
    if adv:
        conn.execute(f"""CREATE TABLE {SHIFT_TABLE} (
            ticker TEXT NOT NULL, date TEXT NOT NULL, res_idx INTEGER NOT NULL,
            base REAL NOT NULL, hi REAL NOT NULL, lo REAL NOT NULL,
            PRIMARY KEY (ticker, date))""")
        conn.executemany(f"INSERT INTO {SHIFT_TABLE} VALUES (?,?,?,?,?,?)",
                         shift[["ticker", "date", "res_idx", "base", "hi", "lo"]]
                         .itertuples(index=False, name=None))
    else:
        conn.execute(f"""CREATE TABLE {SHIFT_TABLE} (
            ticker TEXT NOT NULL, date TEXT NOT NULL, res_idx INTEGER NOT NULL,
            base REAL NOT NULL, close_h REAL NOT NULL,
            PRIMARY KEY (ticker, date))""")
        conn.executemany(f"INSERT INTO {SHIFT_TABLE} VALUES (?,?,?,?,?)",
                         shift[["ticker", "date", "res_idx", "base", "close_h"]]
                         .itertuples(index=False, name=None))
    conn.commit()


def hit_sql(rule):
    if RULES[rule][2]:
        return f"""CASE WHEN m.sentiment = 'Bullish'
                        THEN (p.hi >= p.base * {1 + ADV_MOVE})
                        ELSE (p.lo <= p.base * {1 - ADV_MOVE}) END"""
    return "((m.sentiment = 'Bullish') = (p.close_h > p.base))"


def calls(conn, rule):
    t = time.time()
    df = pd.read_sql_query(f"""
        SELECT m.user_id AS user_id, p.res_idx AS res_idx,
               CASE WHEN {hit_sql(rule)} THEN 1 ELSE 0 END AS hit
        FROM message_labels m
        JOIN {SHIFT_TABLE} p ON p.ticker = m.ticker AND p.date = m.reference_date
    """, conn)
    if df.empty:
        sys.exit("the join returned nothing")
    df["user_id"] = df["user_id"].astype(np.int64)
    df["res_idx"] = df["res_idx"].astype(np.int32)
    df["hit"] = df["hit"].astype(np.int8)
    print(f"  {rule}: re-scored calls {len(df):,}  hit rate {df['hit'].mean():.4f}"
          f"  ({time.time() - t:.0f}s)", flush=True)
    return df


def build(conn, calendar, rule):
    df = calls(conn, rule)
    df = df.sort_values("res_idx", kind="mergesort").reset_index(drop=True)
    df["n_calls"] = df.groupby("user_id").cumcount() + 1
    df["n_hits"] = df.groupby("user_id")["hit"].cumsum()
    df = df.drop_duplicates(subset=["user_id", "res_idx"], keep="last")
    eff = df["res_idx"].to_numpy() + 1
    keep = eff < len(calendar)
    df = df[keep].assign(effective_from=calendar[eff[keep]])
    df["trust_score"] = df["n_hits"] / df["n_calls"]
    out = df[["user_id", "effective_from", "n_calls", "n_hits", "trust_score"]]
    print(f"  {rule}: authors {df['user_id'].nunique():,}  rows {len(out):,}",
          flush=True)
    return out.sort_values(["user_id", "effective_from"])


def save(conn, rows, rule, chunk=200_000):
    tbl = table_name(rule)
    conn.commit()
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("PRAGMA journal_mode = MEMORY")
    conn.execute(f"DROP INDEX IF EXISTS idx_{tbl}_date")
    conn.execute(f"DELETE FROM {tbl}")
    conn.commit()
    tup = list(rows.itertuples(index=False, name=None))
    for i in range(0, len(tup), chunk):
        conn.executemany(
            f"INSERT INTO {tbl} (user_id, effective_from, n_calls, n_hits, "
            f"trust_score) VALUES (?,?,?,?,?)", tup[i:i + chunk])
        conn.commit()
    conn.execute(f"CREATE INDEX idx_{tbl}_date ON {tbl}(effective_from)")
    conn.commit()
    conn.execute("PRAGMA synchronous = FULL")
    print(f"  wrote {len(tup):,} rows to {tbl}", flush=True)


def self_test():
    """Synthetic prices where every rule's answer is known by hand."""
    dates = [f"2020-01-{d:02d}" for d in range(1, 31)]
    close = np.array([100 + i for i in range(30)], float)       # rising 1/day
    close[5] = 90.0                                              # one dip on day 6
    px = pd.DataFrame({"ticker": "T", "date": dates, "close": close})

    s, cal = price_shift(px, "skip1_h1")
    r = s[s.date == "2020-01-01"].iloc[0]
    assert r.base == 101 and r.close_h == 102 and cal[r.res_idx] == "2020-01-03"
    s, _ = price_shift(px, "h20")
    r = s[s.date == "2020-01-01"].iloc[0]
    assert r.base == 100 and r.close_h == 120 and cal[r.res_idx] == "2020-01-21"
    assert (s.date <= "2020-01-10").all(), "rows without a 20 day outcome must drop"
    s, _ = price_shift(px, "skip1_h20")
    r = s[s.date == "2020-01-01"].iloc[0]
    assert r.base == 101 and r.close_h == 121
    s, _ = price_shift(px, "advisors")
    r = s[s.date == "2020-01-01"].iloc[0]
    # window d+1..d+15 is days 2..16: closes 101..115 with the dip 90 on day 6
    assert r.base == 100 and r.hi == 115 and r.lo == 90, (r.hi, r.lo)
    assert cal[r.res_idx] == "2020-01-16"
    r = s[s.date == "2020-01-06"].iloc[0]          # base is the dip itself
    assert r.base == 90 and r.lo == 106            # window days 7..21, all above
    # the hit rule on that row: bullish hits (121 >= 92.7), bearish misses
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--rule", choices=list(RULES) + ["all"])
    ap.add_argument("--db-path", default=str(DB_PATH))
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.rule:
        ap.error("pass --rule NAME or --rule all")
    rules = list(RULES) if a.rule == "all" else [a.rule]
    conn = sqlite3.connect(a.db_path)
    px = pd.read_sql_query("SELECT ticker, date, close FROM technical_features "
                           "ORDER BY ticker, date", conn)
    for rule in rules:
        print(f"\n== {rule} ==", flush=True)
        init_db(conn, rule)
        shift, calendar = price_shift(px, rule)
        load_shift(conn, shift, rule)
        rows = build(conn, calendar, rule)
        save(conn, rows, rule)
        conn.execute(f"DROP TABLE IF EXISTS {SHIFT_TABLE}")
        conn.commit()


if __name__ == "__main__":
    sys.exit(main())
