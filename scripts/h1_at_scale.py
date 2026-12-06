"""H1 on the 854 stocks: does past accuracy predict future accuracy?

At each quarter boundary, authors with at least 10 prior calls are ranked by
hit rate into tenths (and thirds). The gap is top minus bottom accuracy, in
points, on the calls they post in the next quarter. Gaps are averaged over
quarters, with a bootstrap over quarters (2,000 draws) for the interval and p.

Totals are aggregated per author per quarter in SQL, so the 48.7M calls are
never loaded into memory.

Check: on trustlens.db the same code must reproduce the pilot's +1.3633,
positive in 10 of 12 quarters.

Output: artifacts/h1_at_scale.csv and artifacts/h1_at_scale_summary.csv
Usage:  python scripts/h1_at_scale.py
"""
import sqlite3
import sys
import time
from pathlib import Path

from math import comb

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "artifacts"
MIN_CALLS = 10
N_BOOT = 2000
SEED = 20260911
RECORDED_H1 = 1.3633
TOL = 0.02

CONTROL_CUTOFFS = ["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01",
                   "2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01",
                   "2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01",
                   "2023-01-01"]
SCALE_CUTOFFS = ["2019-01-01", "2019-04-01", "2019-07-01", "2019-10-01"] + CONTROL_CUTOFFS


def qkey(date_str):
    y, m = int(date_str[:4]), int(date_str[5:7])
    return y * 4 + (m - 1) // 3


def quarter_totals(db, busy=None):
    """One pass: hits and calls per author per quarter (per group if busy given)."""
    conn = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    q = ("CAST(substr(post_date,1,4) AS INTEGER)*4 + "
         "(CAST(substr(post_date,6,2) AS INTEGER)-1)/3")
    if busy is not None:
        conn.execute("CREATE TEMP TABLE busy(t TEXT PRIMARY KEY)")
        conn.executemany("INSERT INTO busy VALUES (?)", [(t,) for t in busy])
        grp = "CASE WHEN ticker IN (SELECT t FROM busy) THEN 1 ELSE 2 END"
    else:
        grp = "0"
    sql = (f"SELECT user_id, {q} AS q, {grp} AS g, SUM(hit) AS h, COUNT(*) AS n "
           f"FROM message_labels GROUP BY user_id, q, g")
    t0 = time.time()
    df = pd.read_sql_query(sql, conn)
    conn.close()
    print(f"  {db.name}: {len(df):,} author-quarter-group rows, "
          f"{int(df.n.sum()):,} calls, {time.time() - t0:.0f}s", flush=True)
    return df


def gaps(tot, cutoffs, n_bins, group=None):
    """Per test quarter: top-bin accuracy minus bottom-bin accuracy (points)."""
    out = []
    by_user_q = tot.groupby(["user_id", "q"], as_index=False)[["h", "n"]].sum()
    for i in range(len(cutoffs) - 1):
        cq = qkey(cutoffs[i])
        prior = by_user_q[by_user_q.q < cq].groupby("user_id")[["h", "n"]].sum()
        prior = prior[prior.n >= MIN_CALLS]
        if len(prior) < 100:
            continue
        prior = prior.assign(score=prior.h / prior.n).reset_index()
        prior = prior.sort_values(["score", "user_id"], kind="mergesort")
        prior["bin"] = (np.arange(len(prior)) * n_bins) // len(prior)
        test = tot[tot.q == cq]
        if group is not None:
            test = test[test.g == group]
        test = test.groupby("user_id")[["h", "n"]].sum()
        m = test.join(prior.set_index("user_id")["bin"], how="inner")
        if m.n.sum() < 100:
            continue
        acc = m.groupby("bin")[["h", "n"]].sum()
        top = acc.loc[n_bins - 1, "h"] / acc.loc[n_bins - 1, "n"]
        bot = acc.loc[0, "h"] / acc.loc[0, "n"]
        out.append(dict(cutoff=cutoffs[i], scored_authors=len(prior),
                        test_calls=int(m.n.sum()), top=top, bot=bot,
                        gap=(top - bot) * 100))
    return out


def sign_p(pos, n):
    """Exact one-sided sign test: chance of at least `pos` positive quarters of
    `n` if trust carried no information (the test used across the deck)."""
    return sum(comb(n, k) for k in range(pos, n + 1)) / 2 ** n


def boot(g):
    g = np.asarray(g, float)
    g = g[np.isfinite(g)]
    rng = np.random.default_rng(SEED)
    bs = np.array([rng.choice(g, len(g), replace=True).mean() for _ in range(N_BOOT)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return g.mean(), lo, hi, p, int((g > 0).sum()), len(g)


def main():
    print("CONTROL: trustlens.db (38 stocks), recorded cutoffs", flush=True)
    ctot = quarter_totals(REPO / "trustlens.db")
    ctrl = gaps(ctot, CONTROL_CUTOFFS, 10)
    m, lo, hi, p, pos, nq = boot([r["gap"] for r in ctrl])
    ok = abs(m - RECORDED_H1) <= TOL
    print(f"  H1 deciles {m:+.4f} pts [{lo:+.4f}, {hi:+.4f}] p={p:.3f} "
          f"positive {pos}/{nq} (sign test p={sign_p(pos, nq):.4f}); recorded {RECORDED_H1:+.4f} -> {'OK' if ok else 'FAILED'}",
          flush=True)
    if not ok:
        sys.exit("Control did not reproduce the recorded H1. Nothing at scale is believed.")

    busy = [t.strip() for t in open(ART / "expansion_power300.txt") if t.strip()]
    print("\nAT SCALE: trustlens_expansion.db (854 stocks)", flush=True)
    etot = quarter_totals(REPO / "trustlens_expansion.db", busy=busy)

    rows, summary = [], []
    for scope, grp in (("all 854", None), ("Busy 300", 1), ("Quiet 554", 2)):
        for label, nb in (("deciles", 10), ("thirds", 3)):
            res = gaps(etot, SCALE_CUTOFFS, nb, group=grp)
            for r in res:
                rows.append(dict(scope=scope, bins=label, **r))
            m, lo, hi, p, pos, nq = boot([r["gap"] for r in res])
            summary.append(dict(scope=scope, bins=label, gap_pts=round(m, 4),
                                ci_lo=round(lo, 4), ci_hi=round(hi, 4), p=round(p, 4),
                                quarters_positive=pos, quarters=nq,
                                sign_test_p=round(sign_p(pos, nq), 4),
                                mean_scored_authors=int(np.mean([r["scored_authors"] for r in res]))))
            print(f"  {scope:<10} {label:<8} gap {m:+.4f} pts [{lo:+.4f}, {hi:+.4f}] "
                  f"bootstrap p={p:.3f}, positive {pos}/{nq}, sign test p={sign_p(pos, nq):.4f}", flush=True)

    cm, clo, chi, cp, cpos, cnq = boot([r["gap"] for r in ctrl])
    summary.insert(0, dict(scope="CONTROL 38 stocks", bins="deciles", gap_pts=round(cm, 4),
                           ci_lo=round(clo, 4), ci_hi=round(chi, 4), p=round(cp, 4),
                           quarters_positive=cpos, quarters=cnq,
                           sign_test_p=round(sign_p(cpos, cnq), 4),
                           mean_scored_authors=int(np.mean([r["scored_authors"] for r in ctrl]))))
    pd.DataFrame(rows).to_csv(ART / "h1_at_scale.csv", index=False)
    pd.DataFrame(summary).to_csv(ART / "h1_at_scale_summary.csv", index=False)
    print(f"\nwrote {ART / 'h1_at_scale.csv'} and {ART / 'h1_at_scale_summary.csv'}")
    print("DONE")


if __name__ == "__main__":
    main()
