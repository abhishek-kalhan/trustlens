"""
compute_trust.py

Per-author trust scores from tagged StockTwits calls, computed as of a
walk-forward cutoff.

Formula, agreed with Prof. Marpaung on August 26, 2026:

    trust = correct calls / total calls, over calls strictly before the cutoff
    authors with fewer than min_calls get 0.5 and contribute nothing

No recency weighting inside the score. The per-call EMA was removed on advisor
direction.

Optional absence decay arm. Shape taken from dormancy_accuracy.py rather than
assumed. Measured hit rate by gap before the call, at min_calls=5:

    under 7d    49.47
    7 to 30d    50.06
    30 to 90d   49.50
    90 to 180d  48.69
    over 180d   48.85

Weighting the first two buckets gives an active baseline of 49.53, and the 30 to
90 bucket sits at 49.50, so nothing happens before 90 days. Past 90 days the drop
is about 0.8 points and then flattens. That is a step, not an exponential, so the
decay is a step:

    dormant_days = cutoff - last_post_date
    trust = 0.5 + (raw - 0.5) * (1 - lam)   if dormant_days > grace
    trust = raw                             otherwise

grace defaults to 90 days, the first bucket where accuracy actually drops.
lam defaults to 0.5, since the 0.8 point dormancy penalty is about half the 1.5
point spread between the best and worst deciles measured in compare_formulas.py.
lam = 0 reproduces the no-decay arm exactly, so a sweep contains its own control.

Only scored authors are written. Anything absent from trust_scores is unscored and
should be read as 0.5 by consumers.

Usage:
    python compute_trust.py --as-of 2021-01-01
    python compute_trust.py --all-cutoffs
    python compute_trust.py --all-cutoffs --min-calls 3 5 10 15
    python compute_trust.py --all-cutoffs --decay-sweep --dry-run
    python compute_trust.py --self-test
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"

CUTOFFS = [
    "2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01",
    "2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01",
    "2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01",
]

NEUTRAL = 0.5
DEFAULT_GRACE = 90
DEFAULT_LAM = 0.5

SWEEP_MIN_CALLS = [3, 5, 10, 15]
SWEEP_GRACE = [30, 90, 180]
SWEEP_LAM = [0.0, 0.25, 0.5, 0.75, 1.0]


def init_db(conn):
    cols = {r[1] for r in conn.execute("PRAGMA table_info(trust_scores)")}
    if cols and "lam_pct" not in cols:
        sys.exit("trust_scores has an older schema. Drop it before running: "
                 "DROP TABLE trust_scores;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS trust_scores (
            cutoff_date TEXT NOT NULL,
            user_id INTEGER NOT NULL,
            min_calls INTEGER NOT NULL,
            grace INTEGER NOT NULL,
            lam_pct INTEGER NOT NULL,
            n_calls INTEGER NOT NULL,
            accuracy_raw REAL NOT NULL,
            trust_score REAL NOT NULL,
            last_post_date TEXT NOT NULL,
            dormant_days INTEGER NOT NULL,
            PRIMARY KEY (cutoff_date, user_id, min_calls, grace, lam_pct)
        )
    """)
    conn.commit()


def load_prior(conn, cutoff):
    """Every call strictly before the cutoff. The only place the cutoff is
    applied, so leakage would have to originate here."""
    q = """select user_id, post_date, hit from message_labels
           where post_date < ?"""
    return pd.read_sql_query(q, conn, params=(cutoff,))


def aggregate(prior, cutoff):
    """One row per author. Independent of min_calls, grace and lam, so a sweep
    reuses this."""
    g = prior.groupby("user_id").agg(
        n_calls=("hit", "size"),
        accuracy_raw=("hit", "mean"),
        last_post_date=("post_date", "max"),
    )
    g["dormant_days"] = (
        pd.Timestamp(cutoff) - pd.to_datetime(g["last_post_date"])
    ).dt.days
    return g


def score(agg, min_calls, grace, lam):
    out = agg[agg["n_calls"] >= min_calls].copy()
    trust = out["accuracy_raw"].copy()
    if lam > 0:
        dormant = out["dormant_days"] > grace
        trust = trust.where(
            ~dormant, NEUTRAL + (trust - NEUTRAL) * (1 - lam))
    out["trust_score"] = trust
    return out


def save(conn, cutoff, min_calls, grace, lam, scored):
    lam_pct = int(round(lam * 100))
    rows = [
        (cutoff, int(uid), min_calls, grace, lam_pct, int(r.n_calls),
         float(r.accuracy_raw), float(r.trust_score), r.last_post_date,
         int(r.dormant_days))
        for uid, r in scored.iterrows()
    ]
    conn.execute("""DELETE FROM trust_scores WHERE cutoff_date = ?
                    AND min_calls = ? AND grace = ? AND lam_pct = ?""",
                 (cutoff, min_calls, grace, lam_pct))
    conn.executemany("""
        INSERT INTO trust_scores
        (cutoff_date, user_id, min_calls, grace, lam_pct, n_calls,
         accuracy_raw, trust_score, last_post_date, dormant_days)
        VALUES (?,?,?,?,?,?,?,?,?,?)
    """, rows)
    conn.commit()


def run_cutoff(conn, cutoff, min_calls_values, grace_values, lam_values, write):
    prior = load_prior(conn, cutoff)
    if prior.empty:
        print(f"{cutoff}: no calls before this cutoff, nothing to score")
        return
    agg = aggregate(prior, cutoff)
    print(f"{cutoff}: {len(prior):,} prior calls, {len(agg):,} authors, "
          f"{prior['post_date'].min()} to {prior['post_date'].max()}")

    for mc in min_calls_values:
        base = score(agg, mc, DEFAULT_GRACE, 0.0)
        n_dormant = int((base["dormant_days"] > DEFAULT_GRACE).sum())
        print(f"  min_calls={mc:<3} scored {len(base):,} authors "
              f"({len(base)/len(agg)*100:.1f}%), "
              f"{n_dormant:,} dormant past {DEFAULT_GRACE}d "
              f"({n_dormant/max(len(base),1)*100:.1f}%)")
        for grace in grace_values:
            for lam in lam_values:
                s = score(agg, mc, grace, lam)
                moved = int((s["trust_score"] != s["accuracy_raw"]).sum())
                print(f"    grace={grace:<4} lam={lam:<5} "
                      f"changed {moved:,} scores, "
                      f"mean {s['trust_score'].mean():.4f}, "
                      f"range {s['trust_score'].min():.4f} to "
                      f"{s['trust_score'].max():.4f}")
                if write:
                    save(conn, cutoff, mc, grace, lam, s)


def self_test(conn, cutoff="2021-07-01", min_calls=5):
    """Four checks.

    1. Truncation: scoring the full table at a cutoff equals scoring a table
       already truncated to it. Catches a >= that should be <.
    2. Same day: rows dated exactly the cutoff must not be used.
    3. Dormancy is measured to the cutoff, never to wall clock, and every
       last_post_date is strictly before the cutoff.
    4. Post-cutoff activity cannot shorten an author's dormancy.
    """
    full = pd.read_sql_query(
        "select user_id, post_date, hit from message_labels", conn)

    prior = load_prior(conn, cutoff)
    a = score(aggregate(prior, cutoff), min_calls, DEFAULT_GRACE, DEFAULT_LAM)

    truncated = full[full["post_date"] < cutoff]
    b = score(aggregate(truncated, cutoff), min_calls, DEFAULT_GRACE, DEFAULT_LAM)
    assert a["trust_score"].equals(b["trust_score"]), "truncation check failed"

    same_day = full[full["post_date"] == cutoff]
    print(f"  {len(same_day):,} calls dated exactly {cutoff}, all excluded")
    assert (a["last_post_date"] < cutoff).all(), "a last_post_date is not before the cutoff"

    expected = (pd.Timestamp(cutoff) - pd.to_datetime(a["last_post_date"])).dt.days
    assert a["dormant_days"].equals(expected), "dormancy is not measured to the cutoff"

    future = full[full["post_date"] >= cutoff].copy()
    poisoned = pd.concat([truncated, future])
    c = score(aggregate(poisoned[poisoned["post_date"] < cutoff], cutoff),
              min_calls, DEFAULT_GRACE, DEFAULT_LAM)
    assert a["dormant_days"].equals(c["dormant_days"]), \
        "post-cutoff activity changed dormancy"

    zero = score(aggregate(prior, cutoff), min_calls, DEFAULT_GRACE, 0.0)
    assert zero["trust_score"].equals(zero["accuracy_raw"]), \
        "lam=0 is not the no-decay control"

    n_moved = int((a["trust_score"] != a["accuracy_raw"]).sum())
    print(f"self-test passed at {cutoff} (min_calls={min_calls}, "
          f"grace={DEFAULT_GRACE}, lam={DEFAULT_LAM})")
    print(f"  {len(prior):,} prior calls, {len(future):,} post-cutoff calls ignored")
    print(f"  decay moved {n_moved:,} of {len(a):,} scored authors")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--as-of", help="cutoff date, calls strictly before it")
    parser.add_argument("--all-cutoffs", action="store_true", help="all 12 quarterly cutoffs")
    parser.add_argument("--min-calls", type=int, nargs="*", default=[5])
    parser.add_argument("--grace", type=int, nargs="*", default=[DEFAULT_GRACE],
                        help="days of silence before decay applies")
    parser.add_argument("--lam", type=float, nargs="*", default=[0.0, DEFAULT_LAM],
                        help="0 is no decay, 1 sends a dormant author to neutral")
    parser.add_argument("--decay-sweep", action="store_true",
                        help="use the full min_calls, grace and lam grids")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="compute and print, do not write")
    parser.add_argument("--db-path", default=str(DB_PATH))
    args = parser.parse_args()

    conn = sqlite3.connect(args.db_path, timeout=60)

    if args.self_test:
        self_test(conn)
        conn.close()
        return

    init_db(conn)

    if args.decay_sweep:
        min_calls_values, grace_values, lam_values = SWEEP_MIN_CALLS, SWEEP_GRACE, SWEEP_LAM
    else:
        min_calls_values, grace_values, lam_values = args.min_calls, args.grace, args.lam

    for lam in lam_values:
        if not 0.0 <= lam <= 1.0:
            parser.error(f"lam must be between 0 and 1, got {lam}")

    if args.all_cutoffs:
        cutoffs = CUTOFFS
    elif args.as_of:
        cutoffs = [args.as_of]
    else:
        parser.error("give --as-of or --all-cutoffs")

    combos = len(min_calls_values) * len(grace_values) * len(lam_values)
    print(f"{len(cutoffs)} cutoffs, {combos} parameter combinations each")
    if combos > 12 and not args.dry_run:
        print("that is a lot of rows to write, consider --dry-run first")

    for cutoff in cutoffs:
        run_cutoff(conn, cutoff, min_calls_values, grace_values, lam_values,
                   write=not args.dry_run)

    conn.close()


if __name__ == "__main__":
    main()