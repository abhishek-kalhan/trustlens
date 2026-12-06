"""
compute_trust_pit_skill.py

T2.1 and T2.2 from the Trust Weighting Improvement Queue.

The problem
-----------
The registered trust score is a raw hit rate, n_hits / n_calls. For an author who
only ever says "Bullish" that number is not a measure of judgement. It is a
measure of which stocks and which days they happened to post on.

That is most of the population:

    73.4% of all 7,216,458 calls are bullish
    the median scored author is 91.1% bullish
    51.5% of scored authors are more than 90% bullish
    a permabull scores 0.492 with zero skill, a permabear 0.508

So half the "trusted" authors are ranked by an accident of timing.

The two changes
---------------
T2.2  Only score authors who make calls in BOTH directions, at least MIN_SIDE
      of each. Costs coverage, but every surviving score means something.

T2.1  Replace the raw hit rate with the Peirce skill score, which is insensitive
      to how often the author says bullish and to how often the market goes up.

      Contingency table per author, over their resolved calls:

                      went up    went down
          said up        a           b
          said down      c           d

      PSS = a/(a+c) - b/(b+d)

      That is the true positive rate minus the false positive rate. It is 0 for
      any strategy that ignores the outcome, including always saying bullish,
      always saying bearish, and guessing at random. It is +1 for a perfect
      forecaster and -1 for a perfectly inverted one.

Both scores are stored so the two changes can be separated at aggregation time:

    trust_raw   the registered hit rate, on two-sided authors only   (T2.2 alone)
    trust_pss   the skill score, rescaled to [0,1]                   (T2.1 + T2.2)

PSS is rescaled as (PSS + 1) / 2 so that zero skill maps to 0.5, which is exactly
the NEUTRAL value the downstream aggregation already uses for an unscored author.
A no-skill author and an unscored author therefore land in the same place, which
is the correct behaviour and is not true of the raw hit rate.

Horizon is the registered one day target. T1.1 already showed that scoring on
the three day outcome does not help, so only one thing changes here.

Output
------
trust_pit_skill(user_id, effective_from, n_calls, n_hits, trust_score,
                trust_raw, trust_pss). trust_score duplicates trust_raw so the
table is drop-in compatible with anything reading the registered schema.
trust_pit is never touched.

Usage:
    python compute_trust_pit_skill.py
    python compute_trust_pit_skill.py --self-test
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

TABLE = "trust_pit_skill"
MIN_SIDE = 5      # minimum calls in each direction before an author is scored


def init_db(conn):
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS {TABLE} (
            user_id        INTEGER NOT NULL,
            effective_from TEXT    NOT NULL,
            n_calls        INTEGER NOT NULL,
            n_hits         INTEGER NOT NULL,
            trust_score    REAL    NOT NULL,
            trust_raw      REAL    NOT NULL,
            trust_pss      REAL    NOT NULL,
            PRIMARY KEY (user_id, effective_from)
        )
    """)
    conn.commit()


def calendar(conn):
    days = np.sort(np.array([r[0] for r in conn.execute(
        "SELECT DISTINCT date FROM technical_features")], dtype=object))
    if not len(days):
        sys.exit("technical_features is empty.")
    return days


def calls(conn, cal_idx, chunk=500_000):
    """Every labelled call as integers only, streamed.

    Returns user_id, resolution-day index, said_up, hit. The machine this runs
    on has under 4 GB and no swap, so nothing goes through a DataFrame.
    """
    t = time.time()
    n = conn.execute("SELECT COUNT(*) FROM message_labels").fetchone()[0]
    if not n:
        sys.exit("message_labels is empty.")

    uid = np.empty(n, np.int64)
    res = np.empty(n, np.int32)
    up = np.empty(n, np.int8)     # the author said bullish
    hit = np.empty(n, np.int8)    # the author was right

    cur = conn.execute(
        "SELECT user_id, target_date, sentiment = 'Bullish', hit "
        "FROM message_labels")
    i = 0
    unknown = 0
    while True:
        rows = cur.fetchmany(chunk)
        if not rows:
            break
        idx = [cal_idx.get(r[1], -1) for r in rows]
        a = np.array([(r[0], j, r[2], r[3]) for r, j in zip(rows, idx)],
                     dtype=np.int64)
        j = i + len(rows)
        uid[i:j], res[i:j], up[i:j], hit[i:j] = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        unknown += int((a[:, 1] < 0).sum())
        i = j
        del a, rows, idx
    assert i == n, f"streamed {i} rows, expected {n}"

    if unknown:
        keep = res >= 0
        print(f"  dropped {unknown:,} calls resolving on a date not in the "
              f"trading calendar", flush=True)
        uid, res, up, hit = uid[keep], res[keep], up[keep], hit[keep]

    print(f"calls {len(uid):,}  bullish share {up.mean():.4f}  "
          f"hit rate {hit.mean():.4f}  ({time.time()-t:.0f}s)", flush=True)
    return uid, res, up, hit


def running_contingency(code, res, up, hit):
    """Per author running a, b, c, d in resolution order, one row per author per
    resolution day.

                      went up    went down
          said up        a           b
          said down      c           d

    went_up is recovered as (said_up == hit), because hit was defined as
    (said_up == went_up) when the labels were built.

    Pure and array-only so the index arithmetic can be checked against a
    hand-computed case in the self-test.
    """
    a_i = (up == 1) & (hit == 1)          # said up, went up
    b_i = (up == 1) & (hit == 0)          # said up, went down
    d_i = (up == 0) & (hit == 1)          # said down, went down
    c_i = (up == 0) & (hit == 0)          # said down, went up

    order = np.argsort(res, kind="stable")
    code, res = code[order], res[order]
    cnt = np.stack([a_i[order], b_i[order], c_i[order], d_i[order]]).astype(np.int64)
    order = np.argsort(code, kind="stable")
    code, res, cnt = code[order], res[order], cnt[:, order]
    del order, a_i, b_i, c_i, d_i

    n = len(code)
    starts = np.flatnonzero(np.r_[True, code[1:] != code[:-1]])
    sizes = np.diff(np.r_[starts, n])

    out = np.empty((4, n), np.int32)
    for k in range(4):
        cum = np.cumsum(cnt[k])
        carry = (np.r_[0, cum[starts[1:] - 1]] if len(starts) > 1
                 else np.zeros(1, np.int64))
        out[k] = (cum - np.repeat(carry, sizes)).astype(np.int32)
    del cnt

    # keep the last row of each (author, resolution day) run: the running total
    # at the end of that day
    keep = np.r_[(code[1:] != code[:-1]) | (res[1:] != res[:-1]), True]
    return code[keep], res[keep], out[:, keep]


def peirce(a, b, c, d):
    """a/(a+c) - b/(b+d), with both rates left at 0 where undefined.

    Undefined only happens when the market never went up, or never went down,
    across every one of that author's resolved calls. With MIN_SIDE calls in
    each direction that is vanishingly rare, but it is guarded rather than
    assumed.
    """
    up_tot = (a + c).astype(np.float64)
    dn_tot = (b + d).astype(np.float64)
    tpr = np.divide(a, up_tot, out=np.zeros_like(up_tot), where=up_tot > 0)
    fpr = np.divide(b, dn_tot, out=np.zeros_like(dn_tot), where=dn_tot > 0)
    return tpr - fpr


def build(conn):
    cal = calendar(conn)
    cal_idx = {d: i for i, d in enumerate(cal)}
    uid, res, up, hit = calls(conn, cal_idx)

    users, code = np.unique(uid, return_inverse=True)
    del uid
    code, res, cnt = running_contingency(code.astype(np.int32), res, up, hit)
    a, b, c, d = cnt

    said_up = a + b            # bullish calls so far
    said_dn = c + d            # bearish calls so far
    n_calls = said_up + said_dn
    n_hits = a + d

    # T2.2: two-sided only. An author enters the table on the day they first
    # satisfy this and stays in afterwards.
    two_sided = (said_up >= MIN_SIDE) & (said_dn >= MIN_SIDE)

    # a score including a call resolved on day i is in force from i+1
    eff = res.astype(np.int64) + 1
    keep = two_sided & (eff < len(cal))
    dropped_late = int((two_sided & (eff >= len(cal))).sum())

    pss = peirce(a[keep], b[keep], c[keep], d[keep])
    raw = n_hits[keep] / n_calls[keep]

    out = pd.DataFrame({
        "user_id": users[code[keep]],
        "effective_from": cal[eff[keep]],
        "n_calls": n_calls[keep],
        "n_hits": n_hits[keep],
        "trust_score": raw,
        "trust_raw": raw,
        "trust_pss": np.clip((pss + 1.0) / 2.0, 0.0, 1.0),
    })

    kept_authors = out["user_id"].nunique()
    print(f"authors two-sided (>= {MIN_SIDE} each way): {kept_authors:,} "
          f"of {len(users):,} ({kept_authors/len(users):.1%})", flush=True)
    print(f"rows {len(out):,}"
          + (f"  (dropped {dropped_late:,} resolving past the calendar end)"
             if dropped_late else ""), flush=True)
    print(f"trust_raw  mean {out.trust_raw.mean():.4f}  sd {out.trust_raw.std():.4f}")
    print(f"trust_pss  mean {out.trust_pss.mean():.4f}  sd {out.trust_pss.std():.4f}"
          f"   (0.5 = no skill)")
    print(f"correlation raw vs pss: {out.trust_raw.corr(out.trust_pss):+.3f}",
          flush=True)
    return out.sort_values(["user_id", "effective_from"])


def save(conn, rows, chunk=200_000):
    conn.commit()
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute(f"DROP INDEX IF EXISTS idx_pit_skill_date")
    conn.execute(f"DELETE FROM {TABLE}")
    conn.commit()
    tup = list(rows.itertuples(index=False, name=None))
    for i in range(0, len(tup), chunk):
        conn.executemany(
            f"INSERT INTO {TABLE} (user_id, effective_from, n_calls, n_hits, "
            f"trust_score, trust_raw, trust_pss) VALUES (?,?,?,?,?,?,?)",
            tup[i:i + chunk])
        conn.commit()
        print(f"  {min(i+chunk, len(tup)):,} / {len(tup):,}", flush=True)
    conn.execute("PRAGMA synchronous = FULL")
    print(f"wrote {len(tup):,} rows to {TABLE}", flush=True)


def math_test():
    """running_contingency and peirce against a case small enough to do by hand.

    Author 4 makes three calls, resolving on days 1, 1, 3:
        day 1: said up, right      -> a
        day 1: said down, right    -> d
        day 3: said up, wrong      -> b
    Running totals at the end of day 1 are a=1,b=0,c=0,d=1, and at the end of
    day 3 they are a=1,b=1,c=0,d=1.

    Author 9 makes one call on day 2: said down, wrong -> c.

    Rows are fed scrambled to prove the function does its own sorting.
    """
    code = np.array([4, 9, 4, 4], np.int32)
    res = np.array([3, 2, 1, 1], np.int32)
    up = np.array([1, 0, 1, 0], np.int8)
    hit = np.array([0, 0, 1, 1], np.int8)
    c_, r_, cnt = running_contingency(code, res, up, hit)
    got = [(int(x), int(y), tuple(int(v) for v in cnt[:, i]))
           for i, (x, y) in enumerate(zip(c_, r_))]
    want = [(4, 1, (1, 0, 0, 1)), (4, 3, (1, 1, 0, 1)), (9, 2, (0, 0, 1, 0))]
    assert got == want, f"running_contingency wrong\n got  {got}\n want {want}"

    # a permabull who is right exactly as often as the market rises must score
    # zero skill, whatever that rate is. 6 up days, 4 down days, always says up.
    p = peirce(np.array([6]), np.array([4]), np.array([0]), np.array([0]))
    assert abs(p[0]) < 1e-12, f"permabull scored {p[0]:+.4f}, must be 0"
    # and their raw hit rate is 0.6, which is exactly the problem being fixed
    assert abs(6 / 10 - 0.6) < 1e-12

    # a permabear must also score zero
    p = peirce(np.array([0]), np.array([0]), np.array([6]), np.array([4]))
    assert abs(p[0]) < 1e-12, f"permabear scored {p[0]:+.4f}, must be 0"

    # a perfect forecaster scores +1, a perfectly inverted one -1
    assert abs(peirce(np.array([5]), np.array([0]), np.array([0]),
                      np.array([5]))[0] - 1.0) < 1e-12
    assert abs(peirce(np.array([0]), np.array([5]), np.array([5]),
                      np.array([0]))[0] + 1.0) < 1e-12

    # undefined rates are guarded, not NaN
    assert np.isfinite(peirce(np.array([0]), np.array([3]), np.array([0]),
                              np.array([2]))[0])
    print("math test passed: contingency matches a hand-computed case, "
          "permabull and permabear both score exactly zero skill, "
          "perfect and inverted forecasters score +1 and -1")


def self_test(conn):
    math_test()
    n = conn.execute(f"SELECT COUNT(*) FROM {TABLE}").fetchone()[0]
    assert n > 0, f"{TABLE} is empty, run without --self-test first"

    cal = [r[0] for r in conn.execute(
        "SELECT DISTINCT date FROM technical_features ORDER BY date")]
    cal_idx = {d: i for i, d in enumerate(cal)}

    sample = conn.execute(f"""
        SELECT user_id, effective_from, n_calls, n_hits, trust_raw, trust_pss
        FROM {TABLE} WHERE user_id % 997 = 0
        ORDER BY effective_from LIMIT 250""").fetchall()
    assert sample, "sample query returned nothing"

    for uid, eff, n_calls, n_hits, raw, pss in sample:
        # recompute the whole contingency straight from message_labels
        got = conn.execute("""
            SELECT
              SUM(sentiment='Bullish' AND hit=1),
              SUM(sentiment='Bullish' AND hit=0),
              SUM(sentiment<>'Bullish' AND hit=0),
              SUM(sentiment<>'Bullish' AND hit=1),
              COUNT(*), SUM(hit)
            FROM message_labels m
            JOIN (SELECT date, ROW_NUMBER() OVER (ORDER BY date) - 1 i
                  FROM (SELECT DISTINCT date FROM technical_features)) k
              ON k.date = m.target_date
            WHERE m.user_id = ? AND k.i < ?""", (uid, cal_idx[eff])).fetchone()
        a, b, c, d, tot, hits = [int(x or 0) for x in got]
        assert tot == n_calls, (
            f"author {uid} on {eff}: stored {n_calls} calls, recomputed {tot}")
        assert hits == n_hits, (
            f"author {uid} on {eff}: stored {n_hits} hits, recomputed {hits}")
        assert abs(raw - hits / tot) < 1e-9, f"author {uid}: raw score wrong"
        want = (peirce(np.array([a]), np.array([b]), np.array([c]),
                       np.array([d]))[0] + 1) / 2
        assert abs(pss - want) < 1e-9, (
            f"author {uid} on {eff}: stored pss {pss:.6f}, recomputed {want:.6f}")
        assert a + b >= MIN_SIDE and c + d >= MIN_SIDE, (
            f"author {uid} scored with {a+b} bullish and {c+d} bearish calls, "
            f"below the two-sided minimum of {MIN_SIDE}")
    print(f"recomputed {len(sample)} rows independently from message_labels, "
          f"all matched, all two-sided")

    drops = conn.execute(f"""
        SELECT COUNT(*) FROM (
          SELECT n_calls, LAG(n_calls) OVER (PARTITION BY user_id
                 ORDER BY effective_from) prev FROM {TABLE})
        WHERE prev IS NOT NULL AND n_calls <= prev""").fetchone()[0]
    assert drops == 0, f"{drops} rows where an author's call count did not increase"

    oob = conn.execute(f"""SELECT COUNT(*) FROM {TABLE}
        WHERE trust_raw < 0 OR trust_raw > 1 OR trust_pss < 0 OR trust_pss > 1
           OR n_hits > n_calls OR n_calls < ?""", (2 * MIN_SIDE,)).fetchone()[0]
    assert oob == 0, f"{oob} rows with an impossible score or too few calls"

    print(f"self-test passed: {n:,} rows, counts monotonic, scores in range, "
          f"no call counted before it resolved, every scored author two-sided")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--db-path", default=str(DB_PATH))
    a = p.parse_args()

    conn = sqlite3.connect(a.db_path)
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("PRAGMA cache_size=-80000")
    init_db(conn)

    if a.self_test:
        self_test(conn)
        return

    rows = build(conn)
    save(conn, rows)
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_pit_skill_date "
                 f"ON {TABLE}(effective_from)")
    conn.commit()
    print("index built")


if __name__ == "__main__":
    main()
