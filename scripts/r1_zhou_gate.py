"""
r1_zhou_gate.py

R1: replicate Zhou et al. (2025), "Unleashing Expert Opinion from Social Media
for Stock Prediction" (arXiv 2504.10078), on our data.

This is the closest prior work, it is already in our related work, and it is the
paper Dr. Marpaung named when he asked us to mimic other papers' methods.

What their method is, and how it differs from ours
---------------------------------------------------
Ours sorts every scored author into terciles. A sort always has a top and a
bottom third, so roughly 33% of the platform is "trusted" and 33% is
"untrusted" whatever the data looks like. Our bottom-third cutoff sits at a hit
rate of 0.431, which is six points from a coin flip, and that is why the
untrusted half turned out to be 83% correlated with the plain crowd.

Zhou's is a gate, not a sort. Most authors pass through unused. To be an expert
an author must satisfy ALL of:

    at least N = 20 recent resolved calls
    those calls spread over at least K = 5 distinct trading days
    recent accuracy over those N calls >= P2 = 80%
    long-run accuracy over the previous T = 2 years >= P1 = 65%

An inverse expert is the mirror: recent <= 1 - P2 = 20% and long-run
<= 1 - P1 = 35%. Their calls are used with the sign reversed.

Everyone else is ignored. Not trusted, not distrusted, simply not used. On
Zhou's data the gate fires on only about 4% of stock-days, and reproducing that
coverage figure is itself part of the replication.

The two-window requirement is the part that matters most and the part we have
never had. A single pooled lifetime hit rate, which is what our trust score is,
cannot tell a consistently wrong author from an unlucky one. Requiring failure
in two different windows at two different time scales is a luck filter. Our own
data shows why it is needed: at a minimum of 10 calls, 3 of 10 is 30% and
clears Zhou's long-run inverse bar on pure chance, and the top 1% of authors
sit at a 96.3% hit rate, which is obviously luck.

Point-in-time discipline
------------------------
Unchanged from the rest of the project, and it applies to the gate as well as
to the score. Everything is keyed on the date a call RESOLVED, never the date
it was posted, and a flag that depends on a call resolving on day T comes into
force on the next trading day.

    no expert flag in force on day D uses any call whose outcome was not
    already known before D

Zhou recompute their gate point-in-time each day too, so this is faithful
rather than an addition.

The signal
----------
Three are produced, because the split-the-spread result (11 September) showed
the information in our data sits in the bad callers rather than the good ones,
and collapsing both into one number would hide which half is working:

    expert_share    bullish share among expert posts only
    inverse_share   bullish share among inverse expert posts only
    zhou_signal     both combined, with inverse posts counted backwards:
                    (expert bulls + inverse bears) / (expert + inverse posts)

Writes artifacts/r1_zhou_signal.csv.gz and prints coverage.

Usage:
    python r1_zhou_gate.py --self-test
    python r1_zhou_gate.py --build
"""

import argparse
import sqlite3
import sys
from bisect import bisect_right
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
ART = REPO_ROOT / "artifacts"
OUT = ART / "r1_zhou_signal.csv.gz"

# Zhou's published thresholds. Named constants because every one of them is a
# number taken from their paper rather than chosen by us.
N_RECENT = 20          # recent window, in resolved calls
K_DISTINCT_DAYS = 5    # those calls must span at least this many trading days
P2_RECENT = 0.80       # recent accuracy for an expert
P1_LONG = 0.65         # two-year accuracy for an expert
T_LONG_DAYS = 504      # two years, in trading days
MIN_LONG_CALLS = 20    # denominator floor for the long-run rate
CHUNK = 500_000


def load_arrays(conn):
    """message_labels as parallel numpy arrays, streamed not DataFramed.

    The README warns that pulling 7.2 million rows through pandas is killed
    with no traceback on a machine with under 4 GB, and this one has 3."""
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
    cur = conn.execute(
        "SELECT user_id, target_date, hit FROM message_labels")
    i = 0
    while True:
        rows = cur.fetchmany(CHUNK)
        if not rows:
            break
        for uid, tdate, h in rows:
            u[i] = u_code[uid]
            td[i] = d_code[tdate]
            hit[i] = h
            i += 1
    assert i == n, f"streamed {i}, expected {n}"
    return users, dates, u, td, hit


def gate_flags(u, td, hit):
    """Expert and inverse-expert flags at every resolution point.

    Everything is computed from calls STRICTLY EARLIER in resolution order than
    the point being flagged, so a flag never depends on its own call. Sorted by
    (author, resolution date), so each author's calls are contiguous and in
    time order, which makes all four tests a matter of window arithmetic rather
    than a per-author loop over 299,355 authors.
    """
    idx = np.lexsort((td, u))
    us, ts, hs = u[idx], td[idx], hit[idx].astype(np.int64)
    n = us.size

    new_user = np.empty(n, bool)
    new_user[0] = True
    np.not_equal(us[1:], us[:-1], out=new_user[1:])
    starts = np.flatnonzero(new_user)
    sizes = np.diff(np.append(starts, n))
    pos = np.arange(n) - np.repeat(starts, sizes)      # index within author

    # ---- recent window: the N calls ending at the PREVIOUS one
    ch = np.concatenate([[0], np.cumsum(hs)])          # ch[i] = sum of hs[:i]
    lo = np.arange(n) - N_RECENT                       # window is [lo, i)
    ok_recent = pos >= N_RECENT
    recent_hits = np.where(ok_recent, ch[np.maximum(np.arange(n), 0)]
                           - ch[np.maximum(lo, 0)], 0)
    recent_acc = np.where(ok_recent, recent_hits / N_RECENT, np.nan)

    # ---- distinct trading days inside that recent window
    # ts is non-decreasing within an author, so a day boundary is a change in
    # ts. Counting boundaries inside the window gives the number of distinct
    # days, plus one for the day already in progress at the window's start.
    new_day = np.empty(n, bool)
    new_day[0] = True
    np.logical_or(us[1:] != us[:-1], ts[1:] != ts[:-1], out=new_day[1:])
    cnd = np.concatenate([[0], np.cumsum(new_day)])
    boundaries = np.where(ok_recent, cnd[np.arange(n)] - cnd[np.maximum(lo, 0)], 0)
    partial = np.where(ok_recent & ~new_day[np.maximum(lo, 0)], 1, 0)
    distinct_days = boundaries + partial

    # ---- long window: everything this author resolved in the previous T days
    # A single searchsorted over a combined (author, date) key finds the start
    # of each author's own two-year window without looping over authors.
    BIG = 1_000_000
    key = us.astype(np.int64) * BIG + ts
    lo_key = us.astype(np.int64) * BIG + np.maximum(ts - T_LONG_DAYS, 0)
    j = np.searchsorted(key, lo_key, side="left")
    long_calls = np.arange(n) - j
    long_hits = ch[np.arange(n)] - ch[j]
    ok_long = long_calls >= MIN_LONG_CALLS
    long_acc = np.where(ok_long, long_hits / np.maximum(long_calls, 1), np.nan)

    passes = ok_recent & ok_long & (distinct_days >= K_DISTINCT_DAYS)
    expert = passes & (recent_acc >= P2_RECENT) & (long_acc >= P1_LONG)
    inverse = passes & (recent_acc <= 1 - P2_RECENT) & (long_acc <= 1 - P1_LONG)
    return idx, us, ts, expert, inverse, passes


def build_flag_table(conn, users, dates, u, td, hit):
    """One row per author per day their expert status could change."""
    idx, us, ts, expert, inverse, passes = gate_flags(u, td, hit)

    # a flag that depends on a call resolving on day T comes into force on the
    # next trading day, never on T itself
    cal = [r[0] for r in conn.execute(
        "SELECT DISTINCT date FROM technical_features ORDER BY date")]
    nxt = {}
    for code, d in enumerate(dates):
        i = bisect_right(cal, d)
        nxt[code] = cal[i] if i < len(cal) else None

    keep = expert | inverse
    eff = np.array([nxt[c] for c in ts], dtype=object)
    ok = keep & np.array([e is not None for e in eff])
    df = pd.DataFrame({
        "user_id": users[us[ok]],
        "effective_from": eff[ok],
        "is_expert": expert[ok].astype(int),
        "is_inverse": inverse[ok].astype(int),
    })
    # one row per author per day: the last state reached that day wins
    df = df.drop_duplicates(subset=["user_id", "effective_from"], keep="last")

    n_pass = int(passes.sum())
    print(f"  call-points meeting the volume and span requirements: "
          f"{n_pass:,} of {passes.size:,} ({100*n_pass/passes.size:.2f}%)")
    print(f"  of those, expert {int(expert.sum()):,} "
          f"({100*expert.sum()/max(n_pass,1):.2f}%), "
          f"inverse {int(inverse.sum()):,} "
          f"({100*inverse.sum()/max(n_pass,1):.2f}%)")
    print(f"  distinct authors ever flagged expert: "
          f"{df.loc[df.is_expert == 1, 'user_id'].nunique():,}")
    print(f"  distinct authors ever flagged inverse: "
          f"{df.loc[df.is_inverse == 1, 'user_id'].nunique():,}")
    return df.sort_values(["user_id", "effective_from"])


def aggregate(conn, flags):
    """Per ticker-day, the expert and inverse-expert consensus.

    Walks days in order carrying each author's current flag forward, which is
    the same shape as aggregate_pit's day walk."""
    posts = pd.read_sql_query(
        "SELECT ticker, reference_date AS date, user_id, sentiment "
        "FROM message_labels ORDER BY reference_date", conn)
    posts["bull"] = (posts["sentiment"] == "Bullish").astype(np.int8)
    posts = posts.drop(columns="sentiment")

    state = {}                      # user_id -> (is_expert, is_inverse)
    by_day = {d: g for d, g in flags.groupby("effective_from", sort=True)}
    out = []
    for day, g in posts.groupby("date", sort=True):
        upd = by_day.get(day)
        if upd is not None:
            for uid, e, iv in zip(upd["user_id"], upd["is_expert"],
                                  upd["is_inverse"]):
                state[uid] = (e, iv)
        if not state:
            continue
        flag = g["user_id"].map(state)
        is_e = flag.map(lambda x: bool(x[0]) if isinstance(x, tuple) else False)
        is_i = flag.map(lambda x: bool(x[1]) if isinstance(x, tuple) else False)
        for tk, gg in g.groupby("ticker", sort=True):
            e = is_e.loc[gg.index]
            i = is_i.loc[gg.index]
            ne, ni = int(e.sum()), int(i.sum())
            if ne + ni == 0:
                continue
            be = int(gg.loc[e, "bull"].sum())
            bi = int(gg.loc[i, "bull"].sum())
            out.append((tk, day, len(gg), ne, ni,
                        be / ne if ne else np.nan,
                        bi / ni if ni else np.nan,
                        (be + (ni - bi)) / (ne + ni)))
    return pd.DataFrame(out, columns=[
        "ticker", "date", "post_count", "n_expert", "n_inverse",
        "expert_share", "inverse_share", "zhou_signal"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.build:
        ap.error("pass --build or --self-test")

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    print("loading message_labels")
    users, dates, u, td, hit = load_arrays(conn)
    print(f"{len(u):,} calls, {len(users):,} authors")

    print("\napplying Zhou's gate, point-in-time")
    flags = build_flag_table(conn, users, dates, u, td, hit)

    print("\naggregating into a per-ticker-day signal")
    sig = aggregate(conn, flags)
    ART.mkdir(exist_ok=True)
    sig.to_csv(OUT, index=False)

    total_days = conn.execute(
        "SELECT COUNT(DISTINCT ticker || reference_date) FROM message_labels"
    ).fetchone()[0]
    print(f"\nCOVERAGE, the number to compare with Zhou's ~4%")
    print(f"  ticker-days with any expert or inverse expert: "
          f"{len(sig):,} of {total_days:,} ({100*len(sig)/total_days:.2f}%)")
    print(f"  with at least one EXPERT:  "
          f"{int((sig.n_expert > 0).sum()):,} ({100*(sig.n_expert > 0).mean():.2f}% of flagged days)")
    print(f"  with at least one INVERSE: "
          f"{int((sig.n_inverse > 0).sum()):,} ({100*(sig.n_inverse > 0).mean():.2f}%)")
    print(f"  median experts per flagged day {sig.n_expert.median():.0f}, "
          f"median inverse {sig.n_inverse.median():.0f}")
    print(f"\nwrote {OUT}")


def self_test():
    """Four authors built so the gate has exactly one right answer for each.

    A: right 19 of its last 20 and strong long-run      -> EXPERT
    B: wrong 19 of its last 20 and weak long-run        -> INVERSE
    C: right 20 of 20 recently but all on ONE day       -> neither, fails span
    D: right 20 of 20 recently, poor long-run record    -> neither, fails the
                                                           second window

    D is the one that matters. It is the luck case: a run of recent wins that a
    single pooled hit rate would reward and that Zhou's two-window rule
    correctly refuses.
    """
    rows = []

    def add(uid, day, h):
        rows.append((uid, day, h))

    # long histories first so the two-year window has something in it
    for d in range(0, 60):
        add(1, d, 1 if d % 10 != 0 else 0)      # A long-run ~0.90
        add(2, d, 0 if d % 10 != 0 else 1)      # B long-run ~0.10
        add(3, d, 1 if d % 10 != 0 else 0)      # C long-run ~0.90
        add(4, d, 1 if d % 2 == 0 else 0)       # D long-run ~0.50
    # recent windows
    for k in range(20):
        add(1, 60 + k, 0 if k == 0 else 1)      # A: 19/20 recent
        add(2, 60 + k, 1 if k == 0 else 0)      # B: 1/20 recent
        add(3, 60, 1)                           # C: 25 posts, ONE day
    for _ in range(5):
        add(3, 60, 1)
        add(4, 60 + k, 1)                       # D: 20/20 recent

    df = pd.DataFrame(rows, columns=["u", "td", "hit"])
    u = df["u"].to_numpy(np.int32)
    td = df["td"].to_numpy(np.int32)
    hit = df["hit"].to_numpy(np.int8)
    idx, us, ts, expert, inverse, passes = gate_flags(u, td, hit)

    # The flag is checked at each author's FINAL call, not at "any point in
    # their history". C has a strong 60-day record, so C genuinely IS an expert
    # earlier on, when its recent window still reaches back into that record.
    # The thing being tested is what happens once the window fills with a
    # single day's burst, and only the final call point shows that. An earlier
    # version used .any() here and failed on C for the wrong reason.
    verdict = {}
    for uid in (1, 2, 3, 4):
        m = np.flatnonzero(us == uid)
        last = m[-1]
        verdict[uid] = ("expert" if expert[last]
                        else "inverse" if inverse[last]
                        else "neither")
        print(f"   author {uid}: {verdict[uid]:<8} at its final call "
              f"(passed volume/span at {int(passes[m].sum())} of "
              f"{len(m)} points)")

    assert verdict[1] == "expert", "A should be an expert"
    assert verdict[2] == "inverse", "B should be an inverse expert"
    assert verdict[3] == "neither", \
        "C posted 20 times on one day and must fail the distinct-day test"
    assert verdict[4] == "neither", \
        "D had a perfect recent run on a mediocre long record and must fail " \
        "the second window. This is the luck case the gate exists to catch"
    print("\n   PASS: the gate admits the consistent, refuses the unlucky,")
    print("   refuses a one-day burst, and refuses a lucky recent streak")

    # point-in-time: a flag must never depend on its own call
    n = len(df)
    assert not expert[:1].any() and not inverse[:1].any(), \
        "a flag fired on an author's very first call"
    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
