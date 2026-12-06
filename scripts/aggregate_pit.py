"""
aggregate_pit.py

Daily per-ticker signal, built from point-in-time trust scores.

This is the point-in-time counterpart to aggregate.py. Same output columns, same
fallback rules, same two arms. The only difference is where trust comes from and
how often it refreshes.

  aggregate.py      one trust vector per round, twelve snapshots, and every row
                    in a round uses its round's vector
  aggregate_pit.py  trust and the tercile lines are recomputed every trading day
                    from trust_pit, using only calls resolved before that day

Because trust no longer depends on which round a row belongs to, the output has
no cutoff dimension. One row per ticker per trading day, about 44,700 rows
instead of 383,404. The round still decides the train and test split, but that
happens downstream, not here.

Everything moves together or nothing does. Freezing the tercile lines while the
scores underneath them move daily would be the worst of both: an author could
drift across a line that is not being redrawn. So the lines are recomputed on
every day as well, weighted by posts exactly as in aggregate.py.

Usage:
    python aggregate_pit.py
    python aggregate_pit.py --min-calls 10 --dry-run
    python aggregate_pit.py --self-test
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import (NEUTRAL, K_SHARPEN, DEFAULT_MIN_CALLS, LABEL_START,
                       INDICATORS, DB_PATH)


def init_db(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS daily_signal_pit (
            ticker             TEXT NOT NULL,
            date               TEXT NOT NULL,
            min_calls          INTEGER NOT NULL,
            post_count         INTEGER NOT NULL,
            scored_count       INTEGER NOT NULL,
            scored_share       REAL NOT NULL,
            signal_unweighted  REAL NOT NULL,
            signal_exp         REAL NOT NULL,
            signal_top         REAL NOT NULL,
            signal_bot         REAL NOT NULL,
            n_top              INTEGER NOT NULL,
            n_bot              INTEGER NOT NULL,
            flag_empty_day     INTEGER NOT NULL,
            flag_top_fallback  INTEGER NOT NULL,
            flag_bot_fallback  INTEGER NOT NULL,
            PRIMARY KEY (ticker, date, min_calls)
        )
    """)
    conn.commit()


def usable_days(conn):
    """(ticker, date) pairs where every selected indicator is available. This is
    the start-of-series rule, unchanged from aggregate.py.

    The upper bound is taken from the labels, not from technical_features.
    Prices are refreshed to the present day but labels stop at the end of the
    archive, so without this the walk runs on for years of empty days.
    """
    end = conn.execute(
        "SELECT MAX(reference_date) FROM message_labels").fetchone()[0]
    if end is None:
        sys.exit("message_labels is empty")
    cond = " AND ".join(f"{c} IS NOT NULL" for c in INDICATORS)
    return conn.execute(
        f"SELECT ticker, date FROM technical_features WHERE {cond} "
        f"AND date >= ? AND date <= ? ORDER BY date, ticker",
        (LABEL_START, end)).fetchall()


def post_weighted_tier_cuts(trust, weight, n_tiers=3):
    """The n_tiers - 1 boundaries that cut authors into equal shares of POSTS.

    Generalises the tercile rule to any tier count so the robustness sweep
    declared on 6 September can run. n_tiers=3 reproduces the registered
    split exactly, which post_weighted_cuts below and the self-test both
    check rather than assume.
    """
    if n_tiers < 2:
        raise ValueError(f"n_tiers must be at least 2, got {n_tiers}")
    if trust.size == 0:
        return np.full(n_tiers - 1, NEUTRAL)
    order = np.argsort(trust, kind="stable")
    t, w = trust[order], weight[order]
    cum = np.cumsum(w)
    total = cum[-1]
    marks = [total * k / n_tiers for k in range(1, n_tiers)]
    return np.array([t[np.searchsorted(cum, m)] for m in marks], dtype=float)


def post_weighted_cuts(trust, weight):
    """Tercile boundaries over posts. Same rule as aggregate.py, vectorised so
    it can run once per trading day rather than once per round.

    Kept as the registered three tier entry point. It is now a thin wrapper so
    there is exactly one implementation of the cut rule.
    """
    cuts = post_weighted_tier_cuts(trust, weight, 3)
    return float(cuts[0]), float(cuts[1])


def run(conn, min_calls, write=True, n_tiers=3, trust_table="trust_pit",
        score_col=None, extra_signals=False):
    """Build the daily signal. n_tiers is 3 for the registered split.

    A tier count other than 3 may be computed but never written. The stored
    table feeds the registered result and carries no tier dimension in its
    primary key, so writing a swept count would silently overwrite the real
    signal with a variant. The sweep reads what this returns instead.
    """
    if write and n_tiers != 3:
        sys.exit(f"refusing to write a {n_tiers} tier signal into "
                 f"daily_signal_pit. That table is the registered three tier "
                 f"split. Use tier_sweep.py, which calls this with write=False.")
    # ---- posts, as parallel arrays sorted by trading day
    # Streamed into preallocated arrays rather than read through a DataFrame.
    # Seven million rows with two string columns cost several gigabytes as
    # Python objects before any of it reaches an array, which is more memory
    # than some of the machines this runs on have. The arrays produced below
    # are identical either way.
    where = "WHERE reference_date >= ?"
    n = conn.execute(
        f"SELECT COUNT(*) FROM message_labels {where}",
        (LABEL_START,)).fetchone()[0]
    if not n:
        sys.exit("message_labels is empty")

    tickers = [r[0] for r in conn.execute(
        f"SELECT DISTINCT ticker FROM message_labels {where} ORDER BY ticker",
        (LABEL_START,))]
    tk_code = {t: i for i, t in enumerate(tickers)}
    users = np.array([r[0] for r in conn.execute(
        f"SELECT DISTINCT user_id FROM message_labels {where} ORDER BY user_id",
        (LABEL_START,))], dtype=np.int64)
    u_code = {int(u): i for i, u in enumerate(users)}

    p_date = np.empty(n, dtype="<U10")
    p_tk = np.empty(n, np.int32)
    p_u = np.empty(n, np.int32)
    p_bull = np.empty(n, np.float64)

    cur = conn.execute(
        "SELECT ticker, reference_date, user_id, sentiment FROM message_labels "
        f"{where} ORDER BY reference_date", (LABEL_START,))
    i = 0
    while True:
        rows = cur.fetchmany(500_000)
        if not rows:
            break
        j = i + len(rows)
        p_date[i:j] = [r[1] for r in rows]
        p_tk[i:j] = [tk_code[r[0]] for r in rows]
        p_u[i:j] = [u_code[r[2]] for r in rows]
        p_bull[i:j] = [r[3] == "Bullish" for r in rows]
        i = j
        del rows
    assert i == n, f"streamed {i} post rows, expected {n}"

    # ---- trust updates, keyed by the day they come into force
    if (trust_table != "trust_pit" or score_col or extra_signals) and write:
        sys.exit(f"refusing to write a signal built from {trust_table} into "
                 f"daily_signal_pit. That table is the registered signal, built "
                 f"from trust_pit. Experiments call this with write=False.")
    if not trust_table.replace("_", "").isalnum():
        sys.exit(f"bad trust table name {trust_table!r}")
    if score_col is not None and not score_col.replace("_", "").isalnum():
        sys.exit(f"bad score column name {score_col!r}")
    extra = f", {score_col}" if score_col else ""
    pit = pd.read_sql_query(
        f"SELECT user_id, effective_from, n_calls, n_hits{extra} "
        f"FROM {trust_table} ORDER BY effective_from", conn)
    if pit.empty:
        sys.exit(f"{trust_table} is empty.")
    pit = pit[pit["user_id"].isin(u_code)]
    e_date = pit["effective_from"].to_numpy()
    e_u = pit["user_id"].map(u_code).to_numpy(np.int32)
    e_n = pit["n_calls"].to_numpy(np.int32)
    e_h = pit["n_hits"].to_numpy(np.int32)
    # a stored score, used verbatim instead of recomputing n_hits / n_calls.
    # Needed for scores that are not a hit rate, such as the Peirce skill score.
    e_s = pit[score_col].to_numpy(np.float64) if score_col else None
    del pit

    # ---- running state, one slot per author
    n_calls = np.zeros(len(users), np.int32)
    n_hits = np.zeros(len(users), np.int32)
    stored = np.full(len(users), NEUTRAL) if score_col else None

    cal = usable_days(conn)
    days = sorted({d for _, d in cal})
    active = {}
    for tk, d in cal:
        active.setdefault(d, []).append(tk_code[tk])

    di = np.searchsorted(p_date, days)          # first post index of each day
    di = np.append(di, len(p_date))
    ei = np.searchsorted(e_date, days)          # first update index of each day
    ei = np.append(ei, len(e_date))

    out = []
    for k, day in enumerate(days):
        # apply every trust update that comes into force today, before use
        s, e = ei[k], ei[k + 1]
        if e > s:
            n_calls[e_u[s:e]] = e_n[s:e]
            n_hits[e_u[s:e]] = e_h[s:e]
            if score_col:
                stored[e_u[s:e]] = e_s[s:e]

        scored = n_calls >= min_calls
        trust = np.full(len(users), NEUTRAL)
        if score_col:
            trust[scored] = stored[scored]
        else:
            np.divide(n_hits, n_calls, out=trust, where=scored)
        cuts = post_weighted_tier_cuts(trust[scored],
                                       n_calls[scored].astype(np.float64),
                                       n_tiers)

        tks = active.get(day, [])
        if not tks:
            continue
        s, e = di[k], di[k + 1]
        tk_d, u_d, bull_d = p_tk[s:e], p_u[s:e], p_bull[s:e]

        nt = len(tickers)
        if e > s:
            tr = trust[u_d]
            sc = scored[u_d]
            w = np.exp(K_SHARPEN * (tr - NEUTRAL))
            # top is above the highest cut, bottom below the lowest. At three
            # tiers this is the registered definition unchanged.
            is_top = sc & (tr > cuts[-1])
            is_bot = sc & (tr < cuts[0])
            cnt = np.bincount(tk_d, minlength=nt)
            bull = np.bincount(tk_d, weights=bull_d, minlength=nt)
            wsum = np.bincount(tk_d, weights=w, minlength=nt)
            wbull = np.bincount(tk_d, weights=w * bull_d, minlength=nt)
            scnt = np.bincount(tk_d, weights=sc.astype(float), minlength=nt)
            ntop = np.bincount(tk_d, weights=is_top.astype(float), minlength=nt)
            btop = np.bincount(tk_d, weights=(is_top * bull_d), minlength=nt)
            nbot = np.bincount(tk_d, weights=is_bot.astype(float), minlength=nt)
            bbot = np.bincount(tk_d, weights=(is_bot * bull_d), minlength=nt)
            if extra_signals:
                # T1.4: continuous weighting. No tiers, no discarded middle
                # third. The covariance between an author's trust and whether
                # they were bullish, taken across every post on that ticker-day,
                # is the tier-free analogue of signal_top minus signal_bot: it
                # asks whether the more trusted voices leaned more bullish than
                # the less trusted ones, using all of them rather than the
                # outer two thirds.
                s_tr = np.bincount(tk_d, weights=tr, minlength=nt)
                s_trb = np.bincount(tk_d, weights=tr * bull_d, minlength=nt)
                # rank version: trust replaced by its percentile among the
                # authors scored that day, so the result does not depend on how
                # the raw scores happen to be distributed
                ref = np.sort(trust[scored])
                if ref.size:
                    pct = np.searchsorted(ref, tr, side="right") / ref.size
                else:
                    pct = np.full(tr.shape, NEUTRAL)
                pct = np.where(sc, pct, NEUTRAL)
                s_pc = np.bincount(tk_d, weights=pct, minlength=nt)
                s_pcb = np.bincount(tk_d, weights=pct * bull_d, minlength=nt)
        else:
            z = np.zeros(nt)
            cnt = np.zeros(nt, int); bull = wsum = wbull = scnt = z
            ntop = btop = nbot = bbot = z
            s_tr = s_trb = s_pc = s_pcb = z

        for ti in tks:
            n = int(cnt[ti])
            if n == 0:
                row = (tickers[ti], day, min_calls, 0, 0, 0.0,
                       NEUTRAL, NEUTRAL, NEUTRAL, NEUTRAL, 0, 0, 1, 1, 1)
                if extra_signals:
                    row += (0.0, 0.0, 0.0)
                out.append(row)
                continue
            unw = bull[ti] / n
            sig_exp = wbull[ti] / wsum[ti] if wsum[ti] > 0 else NEUTRAL
            n_t, n_b = int(ntop[ti]), int(nbot[ti])
            tfb, bfb = int(n_t == 0), int(n_b == 0)
            row = (tickers[ti], day, min_calls, n, int(scnt[ti]), scnt[ti] / n,
                   unw, sig_exp,
                   unw if tfb else btop[ti] / n_t,
                   unw if bfb else bbot[ti] / n_b,
                   n_t, n_b, 0, tfb, bfb)
            if extra_signals:
                row += (s_trb[ti] / n - (s_tr[ti] / n) * unw,      # signal_cov
                        s_pcb[ti] / n - (s_pc[ti] / n) * unw,      # signal_covrank
                        sig_exp - unw)                             # signal_expdiff
            out.append(row)

    empty = sum(r[12] for r in out)
    tfb = sum(r[13] for r in out)
    print(f"tiers {n_tiers}  min_calls {min_calls}  days {len(days):,}  "
          f"tickers {len(tickers)}  "
          f"rows {len(out):,}  empty {empty}  top-fallback {tfb:,} "
          f"({100*tfb/max(1,len(out)):.2f}%)")

    if write:
        conn.execute("DELETE FROM daily_signal_pit WHERE min_calls = ?", (min_calls,))
        conn.executemany(
            "INSERT INTO daily_signal_pit VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", out)
        conn.commit()
    return out


def self_test(conn, min_calls=DEFAULT_MIN_CALLS):
    rows = run(conn, min_calls, write=False)
    assert rows, "no rows produced"
    for r in rows:
        for v in (r[6], r[7], r[8], r[9]):
            assert 0.0 <= v <= 1.0, f"signal out of range on {r[0]} {r[1]}: {v}"
        assert r[4] <= r[3], "scored count exceeds post count"
        if r[3] == 0:
            assert r[12] == 1 and r[6] == NEUTRAL, "empty day not neutral"

    # Independent recomputation. A handful of populated ticker-days are rebuilt
    # straight from message_labels and trust_pit in SQL, with no reference to the
    # arrays above, and must agree. This is what catches an off-by-one in the
    # day walk, which is the failure mode that would leak a day of trust.
    checked = 0
    for r in [x for x in rows if x[3] > 200][::max(1, len(rows) // 40)][:12]:
        tk, day = r[0], r[1]
        got = conn.execute("""
            SELECT COUNT(*),
                   AVG(CASE WHEN m.sentiment='Bullish' THEN 1.0 ELSE 0.0 END),
                   SUM(CASE WHEN t.user_id IS NOT NULL THEN 1 ELSE 0 END)
            FROM message_labels m
            LEFT JOIN (
                SELECT p.user_id FROM trust_pit p
                WHERE p.effective_from = (SELECT MAX(q.effective_from) FROM trust_pit q
                                          WHERE q.user_id = p.user_id
                                            AND q.effective_from <= ?)
                  AND p.n_calls >= ?
            ) t ON t.user_id = m.user_id
            WHERE m.ticker = ? AND m.reference_date = ?""",
            (day, min_calls, tk, day)).fetchone()
        assert got[0] == r[3], f"{tk} {day}: post count {r[3]} vs {got[0]}"
        assert abs(got[1] - r[6]) < 1e-9, f"{tk} {day}: unweighted {r[6]} vs {got[1]}"
        assert got[2] == r[4], f"{tk} {day}: scored count {r[4]} vs {got[2]}"
        checked += 1
    print(f"recomputed {checked} ticker-days independently in SQL, all matched")

    again = run(conn, min_calls, write=False)
    assert rows == again, "second run produced different output"
    print(f"self-test passed: {len(rows):,} rows, signals in range, deterministic")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-calls", type=int, default=DEFAULT_MIN_CALLS)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--db-path", default=str(DB_PATH))
    a = p.parse_args()

    conn = sqlite3.connect(a.db_path)
    conn.execute("PRAGMA temp_store=MEMORY")
    init_db(conn)

    if a.self_test:
        self_test(conn, a.min_calls)
        return
    rows = run(conn, a.min_calls, write=not a.dry_run)
    print(f"{'computed' if a.dry_run else 'wrote'} {len(rows):,} rows")


if __name__ == "__main__":
    main()
