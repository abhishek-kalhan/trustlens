"""
c6_topk_select.py

C6: the select crowd. Top-K and bottom-K authors by trust, per ticker-day,
aggregated by mean share and by majority vote.

Why
---
Every trust construction in this project so far keeps a third of the scored
authors. Mannes, Soll and Larrick (2014) average the top 5. The Good Judgment
Project kept the top 1 to 3 percent and combined them with the median. Our
tercile is effectively the whole crowd measured on fewer people, which is the
mechanism the results log gives for why trust does not beat the crowd. A
select crowd of 5 to 100 is the one selection method from the 10 September
list that was never run.

Carry-forward rule from 16 September: the bottom K is swept too. The project's
one stable trust direction is that the untrusted authors are the stronger fade
signal, so a "worst 10" arm is as much the point as a "best 10" arm.

What it builds
--------------
For every usable ticker-day, among authors who posted on that ticker that day
AND had at least min_calls resolved calls before that day (the same point in
time trust as daily_signal_pit):

    1. collapse each author's posts on that ticker-day to one bullish share,
       so a prolific author counts once (the D1 person-weighted convention)
    2. rank those authors by point in time trust, ties broken by n_calls then
       user id, so the ranking is deterministic
    3. for each K in (5, 10, 25, 50, 100):
         top{K}_mean   mean of the K highest-trust authors' bullish shares
         top{K}_vote   majority vote among them: 1, 0, or 0.5 on a tie
         bot{K}_mean   same for the K lowest-trust authors
         bot{K}_vote
         n_ranked      how many scored authors were available
       When fewer than K scored authors posted, every author is used and
       flag_short{K} is set. When none posted, the arm falls back to the
       unweighted share and flag_fallback is set, matching aggregate_pit.

    signal_unweighted is rebuilt here from the same posts and is the CONTROL:
    it must equal daily_signal_pit.signal_unweighted on every row.

Output: artifacts/c6_topk_signal.csv.gz, one row per ticker-day.
Scoring is c6_topk_score.py, which puts every arm through the same clustered
bootstrap the thin-bin diagnostic used, at 1, 3 and 20 days, and into the
walk-forward logistic via fade_arms.py if any arm clears chance.

Usage
-----
    python c6_topk_select.py --self-test
    python c6_topk_select.py                  # reads trustlens.db, writes the signal

Memory: the post stream is the same preallocated-array read aggregate_pit uses,
and the per-day work is a pandas groupby over that day's posts only, so it
fits the repo machine.
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import NEUTRAL, DEFAULT_MIN_CALLS, LABEL_START, DB_PATH  # noqa: E402
import aggregate_pit as ap                                              # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
OUT = ART / "c6_topk_signal.csv.gz"
KS = [5, 10, 25, 50, 100]


# ------------------------------------------------------------ the core
def select_day(tk_d, u_d, bull_d, trust, scored, n_calls, nt, ks=KS):
    """One day's posts -> per ticker arrays of every arm.

    tk_d, u_d, bull_d   the day's posts: ticker code, author code, 1 if bullish
    trust, scored, n_calls   per author state as of this morning
    Returns a dict of arrays indexed by ticker code, plus post counts.
    """
    out = {"post_count": np.bincount(tk_d, minlength=nt).astype(int),
           "n_ranked": np.zeros(nt, int)}
    bull = np.bincount(tk_d, weights=bull_d, minlength=nt)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["signal_unweighted"] = np.where(out["post_count"] > 0,
                                            bull / out["post_count"], NEUTRAL)
    for k in ks:
        for side in ("top", "bot"):
            out[f"{side}{k}_mean"] = np.full(nt, np.nan)
            out[f"{side}{k}_vote"] = np.full(nt, np.nan)
            out[f"{side}{k}_n"] = np.zeros(nt, int)
    if len(tk_d) == 0:
        return out

    # one row per (ticker, author): that author's bullish share on the day
    df = pd.DataFrame({"tk": tk_d, "u": u_d, "b": bull_d})
    df = df[scored[df["u"].to_numpy()]]
    if df.empty:
        return out
    per = df.groupby(["tk", "u"], sort=False)["b"].mean().reset_index()
    per["trust"] = trust[per["u"].to_numpy()]
    per["nc"] = n_calls[per["u"].to_numpy()]
    # deterministic order: trust desc, n_calls desc, user asc
    per = per.sort_values(["tk", "trust", "nc", "u"],
                          ascending=[True, False, False, True])
    for tk, g in per.groupby("tk", sort=False):
        b = g["b"].to_numpy()
        out["n_ranked"][tk] = len(b)
        for k in ks:
            for side, sel in (("top", b[:k]), ("bot", b[-k:])):
                m = float(sel.mean())
                out[f"{side}{k}_mean"][tk] = m
                out[f"{side}{k}_vote"][tk] = (1.0 if m > 0.5 else
                                              0.0 if m < 0.5 else 0.5)
                out[f"{side}{k}_n"][tk] = len(sel)
    return out


# -------------------------------------------------------------- the run
def run(conn, min_calls):
    where = "WHERE reference_date >= ?"
    n = conn.execute(f"SELECT COUNT(*) FROM message_labels {where}",
                     (LABEL_START,)).fetchone()[0]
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
    assert i == n

    pit = pd.read_sql_query(
        "SELECT user_id, effective_from, n_calls, n_hits FROM trust_pit "
        "ORDER BY effective_from", conn)
    pit = pit[pit["user_id"].isin(u_code)]
    e_date = pit["effective_from"].to_numpy()
    e_u = pit["user_id"].map(u_code).to_numpy(np.int32)
    e_n = pit["n_calls"].to_numpy(np.int32)
    e_h = pit["n_hits"].to_numpy(np.int32)
    del pit

    n_calls = np.zeros(len(users), np.int32)
    n_hits = np.zeros(len(users), np.int32)
    cal = ap.usable_days(conn)
    days = sorted({d for _, d in cal})
    active = {}
    for tk, d in cal:
        active.setdefault(d, []).append(tk_code[tk])
    di = np.append(np.searchsorted(p_date, days), len(p_date))
    ei = np.append(np.searchsorted(e_date, days), len(e_date))

    nt = len(tickers)
    out = []
    for k, day in enumerate(days):
        s, e = ei[k], ei[k + 1]
        if e > s:
            n_calls[e_u[s:e]] = e_n[s:e]
            n_hits[e_u[s:e]] = e_h[s:e]
        scored = n_calls >= min_calls
        trust = np.full(len(users), NEUTRAL)
        np.divide(n_hits, n_calls, out=trust, where=scored)

        tks = active.get(day, [])
        if not tks:
            continue
        s, e = di[k], di[k + 1]
        day_out = select_day(p_tk[s:e], p_u[s:e], p_bull[s:e],
                             trust, scored, n_calls, nt)
        for ti in tks:
            row = {"ticker": tickers[ti], "date": day, "min_calls": min_calls,
                   "post_count": int(day_out["post_count"][ti]),
                   "n_ranked": int(day_out["n_ranked"][ti]),
                   "signal_unweighted": float(day_out["signal_unweighted"][ti]),
                   "flag_empty_day": int(day_out["post_count"][ti] == 0),
                   "flag_fallback": int(day_out["n_ranked"][ti] == 0)}
            unw = row["signal_unweighted"]
            for kk in KS:
                for side in ("top", "bot"):
                    m = day_out[f"{side}{kk}_mean"][ti]
                    v = day_out[f"{side}{kk}_vote"][ti]
                    nn = int(day_out[f"{side}{kk}_n"][ti])
                    row[f"{side}{kk}_mean"] = unw if np.isnan(m) else float(m)
                    row[f"{side}{kk}_vote"] = (NEUTRAL if np.isnan(v)
                                               else float(v))
                    row[f"{side}{kk}_n"] = nn
                row[f"flag_short{kk}"] = int(0 < row["n_ranked"] < kk)
            out.append(row)
        if k % 100 == 0:
            print(f"  {day}  {len(out):,} rows", flush=True)
    df = pd.DataFrame(out)

    # CONTROL: the unweighted share must equal the registered signal
    reg = pd.read_sql_query(
        "SELECT ticker, date, signal_unweighted AS reg FROM daily_signal_pit "
        "WHERE min_calls = ?", conn, params=(min_calls,))
    m = df.merge(reg, on=["ticker", "date"], how="inner")
    diff = float((m["signal_unweighted"] - m["reg"]).abs().max())
    print(f"control: {len(m):,} rows shared with daily_signal_pit, max abs "
          f"difference in signal_unweighted {diff:.2e}")
    if diff > 1e-9 or len(m) < 0.99 * len(reg):
        sys.exit("control failed: the rebuilt crowd share does not match "
                 "daily_signal_pit, so the post stream or the day rule differs")
    return df


def self_test():
    """Six authors on one ticker, trust 0.9 down to 0.4, one post each except
    author 0 who posts three times (all bullish). Top 2 must be authors 0 and
    1, bottom 2 must be authors 4 and 5, and author 0 must count once."""
    tk = np.array([0, 0, 0, 0, 0, 0, 0, 0], np.int32)
    u = np.array([0, 0, 0, 1, 2, 3, 4, 5], np.int32)
    b = np.array([1, 1, 1, 0, 1, 0, 0, 1], float)
    trust = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
    scored = np.ones(6, bool)
    nc = np.full(6, 20, np.int32)
    o = select_day(tk, u, b, trust, scored, nc, nt=1, ks=[2, 10])
    assert o["post_count"][0] == 8 and o["n_ranked"][0] == 6
    assert abs(o["signal_unweighted"][0] - 5 / 8) < 1e-12
    assert abs(o["top2_mean"][0] - 0.5) < 1e-12, "top 2 = authors 0 (1.0) and 1 (0.0)"
    assert o["top2_vote"][0] == 0.5
    assert abs(o["bot2_mean"][0] - 0.5) < 1e-12, "bottom 2 = authors 4 (0) and 5 (1)"
    assert o["top10_n"][0] == 6 and abs(o["top10_mean"][0] - 3 / 6) < 1e-12, \
        "K larger than the pool uses everyone, author 0 counted once"
    # an unscored author must not be ranked
    scored[0] = False
    o = select_day(tk, u, b, trust, scored, nc, nt=1, ks=[2])
    assert o["n_ranked"][0] == 5 and abs(o["top2_mean"][0] - 0.5) < 1e-12, \
        "top 2 without author 0 = authors 1 (0.0) and 2 (1.0)"
    # empty day
    o = select_day(tk[:0], u[:0], b[:0], trust, scored, nc, nt=1, ks=[2])
    assert o["post_count"][0] == 0 and np.isnan(o["top2_mean"][0])
    print("self-test passed")


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--self-test", action="store_true")
    ap_.add_argument("--min-calls", type=int, default=DEFAULT_MIN_CALLS)
    ap_.add_argument("--db-path", default=str(DB_PATH))
    a = ap_.parse_args()
    if a.self_test:
        return self_test()
    conn = sqlite3.connect(a.db_path)
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("PRAGMA cache_size=-60000")
    df = run(conn, a.min_calls)
    ART.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    short = {k: df[f"flag_short{k}"].mean() for k in KS}
    print(f"wrote {OUT.name}: {len(df):,} rows. share of days with fewer than "
          f"K scored authors: " + ", ".join(f"K={k} {v:.1%}" for k, v in short.items()))


if __name__ == "__main__":
    sys.exit(main())
