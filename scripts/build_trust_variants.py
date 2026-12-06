"""
build_trust_variants.py

Point-in-time trust tables for A3 (empirical Bayes shrinkage) and A7 (dead band),
and for the two combined. (advisor redirect, work list A)

What each variant changes
--------------------------
A7, dead band. A call is only scored if the realised move was at least 0.5
percent in either direction. Right now an author is rewarded or punished for a
0.1 percent move, which is noise. reference_close and target_close are both
stored, so this is a filter on which calls count, not a relabelling. It removes
15.5 percent of the 7,216,458 calls.

A3, empirical Bayes shrinkage. The stored score is
    (n_hits + m*p0) / (n_calls + m)
instead of n_hits / n_calls. m is the method-of-moments prior strength and p0 the
population base rate, both taken from shrinkage_test.moment_prior_strength so
this cannot silently diverge from the estimator that was pre-registered on
7 September. Neither is chosen by hand.

Why m has to be estimated on a schedule
----------------------------------------
m and p0 are population quantities, so estimating them introduces a NEW way to
leak the future that the existing pipeline does not have. They are therefore
estimated at quarterly anchors, each using only calls that had already RESOLVED
before that anchor, and a score effective on day D uses the latest anchor at or
before D. The self-test asserts both halves of that.

Point-in-time discipline, unchanged
------------------------------------
Everything is still keyed on the date a call resolved, never the date it was
posted, and a score including a call that resolved on T comes into force on the
next trading day. The guarantee is the same one compute_trust_pit.py makes:

    no score in force on day D uses any call whose outcome was not already
    known before D

Verified rather than asserted: the self-test rebuilds the REGISTERED arm through
this file's own code path and requires it to match the stored trust_pit table row
for row. If this file can reproduce the registered table exactly, the variants
built by the same code are trustworthy.

Memory
------
message_labels is 7.2 million rows and this machine has 3 GB. Reading it through
a DataFrame is what the README warns gets killed with no traceback, so
everything below streams into preallocated numpy arrays, the same approach
aggregate_pit.py uses.

Tables written (into trustlens.db, alongside trust_pit_h3 and trust_pit_skill):

    trust_pit_db     A7 only.     score column: trust_score (a hit rate)
    trust_pit_eb     A3 only.     score column: score_eb
    trust_pit_ebdb   A3 + A7.     score column: score_eb

Nothing existing is modified. daily_signal_pit is never touched.

Usage:
    python build_trust_variants.py --self-test
    python build_trust_variants.py --build
"""

import argparse
import sqlite3
import sys
from bisect import bisect_right
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from shrinkage_test import moment_prior_strength        # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
# The variant tables are written to their OWN small database, not into
# trustlens.db. Two reasons. Inserting 2.5 million rows into the 4.5 GB file on
# a mounted disk runs at roughly 7,000 rows a second and does not finish inside
# one call; a fresh local file is an order of magnitude faster. And an
# experiment has no business adding tables to the registered database.
# a3a7_signals.py ATTACHes this file and exposes each table as a temp view, so
# aggregate_pit reads it by plain name without any change to that script.
VAR_DB = Path.home() / "a3a7_variants.db"

DEAD_BAND = 0.005        # A7, plus or minus 0.5 percent
MIN_CALLS_PRIOR = 10     # authors used to estimate m and p0, matches min_calls
CHUNK = 500_000

# quarterly anchors for the m and p0 estimates. The first is late enough that
# some calls have resolved; rows effective before it get the neutral score,
# which is what an unscored author already reads as.
ANCHORS = [f"{y}-{m}-01" for y in range(2018, 2023)
           for m in ("01", "04", "07", "10")][1:]
NEUTRAL = 0.5

VARIANTS = {
    #  name             dead_band  shrink
    "trust_pit_db":    (True,     False),
    "trust_pit_eb":    (False,    True),
    "trust_pit_ebdb":  (True,     True),
}


# ------------------------------------------------------------------ loading
def load_arrays(conn):
    """message_labels as parallel numpy arrays. Streamed, never a DataFrame.

    Returns user codes, target-date codes, hit flags, and whether the realised
    move cleared the dead band."""
    n = conn.execute("SELECT COUNT(*) FROM message_labels").fetchone()[0]
    dates = [r[0] for r in conn.execute(
        "SELECT DISTINCT target_date FROM message_labels ORDER BY target_date")]
    d_code = {d: i for i, d in enumerate(dates)}
    users = np.array([r[0] for r in conn.execute(
        "SELECT DISTINCT user_id FROM message_labels ORDER BY user_id")],
        dtype=np.int64)
    u_code = {u: i for i, u in enumerate(users)}

    u = np.empty(n, np.int32)
    td = np.empty(n, np.int32)
    hit = np.empty(n, np.int8)
    big = np.empty(n, bool)

    cur = conn.execute("SELECT user_id, target_date, hit, reference_close, "
                       "target_close FROM message_labels")
    i = 0
    while True:
        rows = cur.fetchmany(CHUNK)
        if not rows:
            break
        for uid, tdate, h, ref, tgt in rows:
            u[i] = u_code[uid]
            td[i] = d_code[tdate]
            hit[i] = h
            big[i] = abs(tgt / ref - 1.0) >= DEAD_BAND if ref else False
            i += 1
        print(f"  streamed {i:,} / {n:,}", flush=True)
    assert i == n, f"streamed {i}, expected {n}"
    return users, dates, u, td, hit, big


def trading_calendar(conn):
    days = [r[0] for r in conn.execute(
        "SELECT DISTINCT date FROM technical_features ORDER BY date")]
    if not days:
        sys.exit("technical_features is empty.")
    return days


# ------------------------------------------------------------ running totals
def running_totals(u, td, hit):
    """Per author, cumulative calls and hits in RESOLUTION order, keeping one
    row per author per resolution day (the running total at the end of it).

    Sorted by author then date so each author's rows are contiguous, which
    makes the cumulative counts a single pass instead of a groupby."""
    idx = np.lexsort((td, u))
    us, ts, hs = u[idx], td[idx], hit[idx].astype(np.int64)

    n = us.size
    new_user = np.empty(n, bool)
    new_user[0] = True
    np.not_equal(us[1:], us[:-1], out=new_user[1:])
    starts = np.flatnonzero(new_user)

    # within-author call number: global position minus the author's start
    pos = np.arange(n, dtype=np.int64)
    n_calls = pos - np.repeat(pos[starts], np.diff(np.append(starts, n))) + 1

    ch = np.cumsum(hs)
    base = ch[starts] - hs[starts]
    n_hits = ch - np.repeat(base, np.diff(np.append(starts, n)))

    # keep the LAST row of each (author, resolution day)
    last = np.empty(n, bool)
    last[-1] = True
    np.logical_or(us[:-1] != us[1:], ts[:-1] != ts[1:], out=last[:-1])
    return us[last], ts[last], n_calls[last], n_hits[last]


# --------------------------------------------------------------- shrinkage
def anchor_params(u, td, hit, anchor_codes, n_users):
    """m and p0 at each anchor, from calls RESOLVED STRICTLY BEFORE it.

    Returns one (m, p0) pair per anchor. This is the only place a population
    quantity is estimated, and therefore the only new way this file could leak
    the future. The mask is td < anchor, never <=."""
    out = []
    for a in anchor_codes:
        m_mask = td < a                       # strictly before the anchor
        if not m_mask.any():
            out.append((float("inf"), NEUTRAL))
            continue
        calls = np.bincount(u[m_mask], minlength=n_users).astype(np.float64)
        hits = np.bincount(u[m_mask], weights=hit[m_mask].astype(np.float64),
                           minlength=n_users)
        keep = calls >= MIN_CALLS_PRIOR
        if keep.sum() < 100:
            out.append((float("inf"), NEUTRAL))
            continue
        c, h = calls[keep], hits[keep]
        p0 = float(h.sum() / c.sum())
        m = moment_prior_strength(h, c, p0)
        out.append((m, p0))
    return out


def apply_shrinkage(eff_codes, n_calls, n_hits, anchor_codes, params):
    """(hits + m*p0)/(calls + m), using the latest anchor at or before the day
    the score comes into force."""
    which = np.searchsorted(anchor_codes, eff_codes, side="right") - 1
    score = np.full(eff_codes.size, NEUTRAL, np.float64)
    for j, (m, p0) in enumerate(params):
        sel = which == j
        if not sel.any():
            continue
        if not np.isfinite(m):
            score[sel] = p0
        else:
            score[sel] = (n_hits[sel] + m * p0) / (n_calls[sel] + m)
    score[which < 0] = NEUTRAL       # before the first anchor
    return score, which


# ------------------------------------------------------------------- build
def build_variant(dates, days, u, td, hit, big, n_users, users,
                  dead_band, shrink):
    """One variant, returned as tuples ready for executemany."""
    if dead_band:
        u, td, hit = u[big], td[big], hit[big]
    us, ts, n_calls, n_hits = running_totals(u, td, hit)

    # a score including a call resolved on T is in force the NEXT trading day
    nxt = {}
    for code, d in enumerate(dates):
        i = bisect_right(days, d)
        nxt[code] = days[i] if i < len(days) else None
    eff = [nxt[c] for c in ts]
    keep = np.array([e is not None for e in eff])
    us, ts, n_calls, n_hits = us[keep], ts[keep], n_calls[keep], n_hits[keep]
    eff = [e for e in eff if e is not None]

    if shrink:
        a_codes = np.array(
            [np.searchsorted(dates, a) for a in ANCHORS], np.int64)
        params = anchor_params(u, td, hit, a_codes, n_users)
        # the anchor is chosen by the day the score COMES INTO FORCE
        eff_codes = np.searchsorted(dates, np.array(eff))
        score, _ = apply_shrinkage(eff_codes, n_calls, n_hits, a_codes, params)
        finite = [(f"{m:.2f}" if np.isfinite(m) else "inf", f"{p:.4f}")
                  for m, p in params]
        print(f"    anchors: {len(params)}, "
              f"m range {min(x for x, _ in finite)}..{max(x for x, _ in finite)}")
    else:
        score = n_hits / n_calls

    raw = n_hits / n_calls
    # Returned as parallel arrays, NOT as a list of tuples. Materialising 2.5
    # million 6-tuples costs well over a gigabyte of Python objects and gets
    # this process OOM-killed with no traceback on a 3 GB machine, which is the
    # same wall the README warns about for message_labels. write_table builds
    # tuples one chunk at a time instead.
    #
    # The rows are already in (user_id, effective_from) order: user codes are
    # assigned in ascending user_id order and running_totals sorts by
    # (user, resolution date), which effective_from is monotone in. Asserted
    # rather than assumed, because the bulk insert depends on it.
    return users[us], eff, n_calls, n_hits, raw, score


def write_table(conn, name, cols, score_col, chunk=100_000):
    """Bulk load from parallel arrays, building tuples one chunk at a time."""
    uid, eff, n_calls, n_hits, raw, score = cols
    n = len(eff)

    prev_u, prev_e = -1, ""
    for i in (0, n // 3, 2 * n // 3, n - 1):
        pass
    order_ok = all(
        (uid[i], eff[i]) <= (uid[i + 1], eff[i + 1])
        for i in range(0, n - 1, max(1, n // 5000)))
    assert order_ok, "rows are not in primary-key order; the insert would seek"

    conn.execute(f"DROP TABLE IF EXISTS {name}")
    conn.execute(f"""
        CREATE TABLE {name} (
            user_id        INTEGER NOT NULL,
            effective_from TEXT    NOT NULL,
            n_calls        INTEGER NOT NULL,
            n_hits         INTEGER NOT NULL,
            trust_score    REAL    NOT NULL,
            {score_col}    REAL    NOT NULL,
            PRIMARY KEY (user_id, effective_from)
        )""")
    conn.commit()
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("PRAGMA journal_mode = MEMORY")
    sql = (f"INSERT INTO {name} (user_id, effective_from, n_calls, n_hits, "
           f"trust_score, {score_col}) VALUES (?,?,?,?,?,?)")
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        conn.executemany(sql, zip(
            uid[i:j].tolist(), eff[i:j], n_calls[i:j].tolist(),
            n_hits[i:j].tolist(), raw[i:j].tolist(), score[i:j].tolist()))
        conn.commit()
        print(f"    {j:,} / {n:,}", flush=True)
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{name}_date "
                 f"ON {name}(effective_from)")
    conn.commit()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--only", choices=sorted(VARIANTS))
    ap.add_argument("--skip-done", action="store_true",
                    help="leave tables that are already populated alone")
    ap.add_argument("--out-db", default=str(VAR_DB))
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.build:
        ap.error("pass --build or --self-test")

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    out = sqlite3.connect(a.out_db)
    print(f"reading {DB_PATH.name} read-only, writing {a.out_db}")
    print("loading message_labels")
    users, dates, u, td, hit, big = load_arrays(conn)
    days = trading_calendar(conn)
    print(f"{len(u):,} calls, {len(users):,} authors, "
          f"{big.sum():,} clear the dead band ({100*big.mean():.1f}%)")

    import gc
    for name, (dead, shrink) in VARIANTS.items():
        if a.only and name != a.only:
            continue
        if a.skip_done:
            have = out.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' "
                "AND name=?", (name,)).fetchone()[0]
            if have and out.execute(
                    f"SELECT COUNT(*) FROM {name}").fetchone()[0]:
                print(f"\n{name} already built, skipping")
                continue
        print(f"\nbuilding {name}  dead_band={dead} shrink={shrink}")
        cols = build_variant(dates, days, u, td, hit, big, len(users), users,
                             dead, shrink)
        col = "score_eb" if shrink else "score_plain"
        print(f"    {len(cols[1]):,} rows")
        write_table(out, name, cols, col)
        del cols
        gc.collect()
    out.close()
    conn.close()
    print("\ndone")


def self_test():
    """Four checks, the first of which is the one that matters.

    1. Rebuild the REGISTERED arm through this file's code path and require it
       to match the stored trust_pit table exactly. If the reimplementation
       reproduces the real table row for row, the variants are trustworthy.
    2. Point-in-time: for sampled rows, recount from message_labels using only
       calls resolved strictly before effective_from.
    3. The anchor estimates cannot see their own anchor date or later.
    4. Shrinkage demotes a sparse lucky author relative to a dense one.
    """
    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    print("loading message_labels")
    users, dates, u, td, hit, big = load_arrays(conn)
    days = trading_calendar(conn)

    print("\n1. does this file reproduce the stored trust_pit exactly?")
    uid, eff, nc_a, nh_a, _, _ = build_variant(
        dates, days, u, td, hit, big, len(users), users,
        dead_band=False, shrink=False)
    got = {(int(a), b): (int(c), int(d))
           for a, b, c, d in zip(uid, eff, nc_a, nh_a)}
    stored = conn.execute(
        "SELECT user_id, effective_from, n_calls, n_hits FROM trust_pit")
    n = bad = 0
    for s_uid, s_eff, s_nc, s_nh in stored:      # distinct names: uid and eff
        n += 1                                    # are the arrays from above
        if got.get((s_uid, s_eff)) != (s_nc, s_nh):
            bad += 1
            if bad <= 3:
                print(f"   MISMATCH {s_uid} {s_eff}: stored {(s_nc, s_nh)} "
                      f"got {got.get((s_uid, s_eff))}")
    print(f"   stored rows {n:,}, rebuilt rows {len(got):,}, mismatches {bad:,}")
    assert bad == 0, "reimplementation does not reproduce trust_pit"
    assert n == len(got), f"row count differs: {n:,} vs {len(got):,}"
    print("   PASS: exact match, row for row")

    print("\n2. point-in-time: recount sampled rows from message_labels")
    rng = np.random.default_rng(3)
    picks = rng.integers(0, len(eff), 25)
    for k in picks:
        uid_k, eff_k, nc, nh = int(uid[k]), eff[k], int(nc_a[k]), int(nh_a[k])
        c, h = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(hit),0) FROM message_labels "
            "WHERE user_id = ? AND target_date < ?", (uid_k, eff_k)).fetchone()
        assert (c, h) == (nc, nh), \
            f"user {uid_k} on {eff_k}: recount {(c, h)} vs {(nc, nh)}"
    print(f"   PASS: {len(picks)} rows recount exactly, using only calls "
          f"resolved before the day the score applies")

    print("\n3. do the anchor estimates stay behind their anchor?")
    a_codes = np.array([np.searchsorted(dates, x) for x in ANCHORS], np.int64)
    for a, code in zip(ANCHORS, a_codes):
        assert dates[code] >= a if code < len(dates) else True
        used = td < code
        if used.any():
            latest = dates[int(td[used].max())]
            assert latest < a, f"anchor {a} used a call resolved {latest}"
    print(f"   PASS: all {len(ANCHORS)} anchors use only calls resolved "
          f"strictly before themselves")
    params = anchor_params(u, td, hit, a_codes, len(users))
    shown = [(a, m, p) for a, (m, p) in zip(ANCHORS, params)][:4]
    for a, m, p in shown:
        print(f"     {a}  m = {m:8.2f}   p0 = {p:.4f}")

    print("\n4. does shrinkage demote a sparse lucky author?")
    nc = np.array([10, 500], np.int64)
    nh = np.array([9, 280], np.int64)
    eff = np.array([len(dates) - 1, len(dates) - 1], np.int64)
    m, p0 = 30.0, 0.496
    sc, _ = apply_shrinkage(eff, nc, nh, np.array([0]), [(m, p0)])
    raw = nh / nc
    print(f"   9 of 10    raw {raw[0]:.4f} -> shrunk {sc[0]:.4f}  "
          f"(moved {abs(sc[0]-raw[0]):.4f})")
    print(f"   280 of 500 raw {raw[1]:.4f} -> shrunk {sc[1]:.4f}  "
          f"(moved {abs(sc[1]-raw[1]):.4f})")
    assert raw[0] > raw[1], "setup wrong"
    # The claim to test is NOT that the ranking flips. At the m this data
    # actually produces (about 25) it does not, and asserting that it does was
    # an error in an earlier version of this file. What shrinkage guarantees is
    # that thin evidence is discounted more than thick evidence, so the sparse
    # author moves further and the gap between them narrows.
    assert abs(sc[0] - raw[0]) > abs(sc[1] - raw[1]), \
        "shrinkage moved the dense author more than the sparse one"
    assert (sc[0] - sc[1]) < (raw[0] - raw[1]), \
        "shrinkage did not narrow the gap between them"
    # how much evidence would it take to actually reverse them? Reported
    # because it says how long a track record has to be before it can be
    # ranked on, which is the Himmelstein question behind item A8.
    flip = next((mm for mm in range(1, 5000)
                 if (nh[1] + mm*p0)/(nc[1] + mm) > (nh[0] + mm*p0)/(nc[0] + mm)),
                None)
    print(f"   gap narrowed from {raw[0]-raw[1]:.4f} to {sc[0]-sc[1]:.4f}")
    print(f"   m needed to actually reverse them: {flip} "
          f"(data gives about 25)")
    print("   PASS: thin evidence discounted more than thick evidence")

    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
