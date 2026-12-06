"""Exploratory: how strict can the trusted tier be?

Replaces only the trusted leg of the raw spread with stricter definitions:
top third (control), top 25/10/5/1 percent, and Zhou's gate (over 80% on the
last 20 resolved calls and over 65% over the trailing two years). Same
16-round raw-signal evaluation as verify_expansion_spread.py. Reports AUC at
1, 3 and 20 days and the share of posting days with a qualifying trusted
author.
"""

import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "artifacts"
DB = REPO / "trustlens_expansion.db"
CUTOFFS = [str(d.date()) for d in pd.date_range("2019-01-01", "2022-10-01", freq="QS")]
END = {c: n for c, n in zip(CUTOFFS, CUTOFFS[1:] + ["2023-01-01"])}
MIN_CALLS = 10
MIN_DAYS = 30
RECORDED_CONTROL = 0.5138
HORIZONS = (1, 3, 20)
QUANT_DEFS = [("top_third", 2 / 3), ("top_25", 0.75), ("top_10", 0.90),
              ("top_5", 0.95), ("top_1", 0.99)]
DEFS = [d for d, _ in QUANT_DEFS] + ["zhou_gate"]


def prices(conn):
    px = pd.read_sql_query(
        "SELECT ticker, date, close FROM technical_features WHERE date >= '2018-06-01'",
        conn, parse_dates=["date"]).sort_values(["ticker", "date"])
    g = px.groupby("ticker", sort=False)
    for h in HORIZONS:
        fut = g.close.shift(-h)
        px[f"up_{h}"] = (fut > px.close).astype(float).where(fut.notna())
    return px.drop(columns=["close"])


def load_calls(conn):
    """All resolved calls as flat arrays sorted by (user, target day), with a
    hit prefix-sum, so every cutoff's scores, last-20 and 2-year records come
    from vector arithmetic instead of 16 more full scans."""
    t0 = time.time()
    uids, days, hits = [], [], []
    for ch in pd.read_sql_query(
            "SELECT user_id, target_date, hit FROM message_labels",
            conn, chunksize=2_000_000):
        uids.append(ch.user_id.to_numpy(np.int64))
        d = pd.to_datetime(ch.target_date, format="%Y-%m-%d")
        days.append((d - pd.Timestamp("1970-01-01")).dt.days.to_numpy(np.int32))
        hits.append(ch.hit.to_numpy(np.int8))
    uid = np.concatenate(uids); day = np.concatenate(days); hit = np.concatenate(hits)
    order = np.lexsort((day, uid))
    uid, day, hit = uid[order], day[order], hit[order]
    users, starts = np.unique(uid, return_index=True)
    code = np.zeros(len(uid), dtype=np.int64)
    code[starts[1:]] = 1
    code = np.cumsum(code)
    cs = np.concatenate([[0], np.cumsum(hit, dtype=np.int64)])
    print(f"loaded {len(uid):,} resolved calls, {len(users):,} authors "
          f"({time.time()-t0:.0f}s)", flush=True)
    return dict(users=users, starts=starts, code=code, day=day, cs=cs)


def author_state(calls, cutoff):
    """Per-author totals strictly before the cutoff: score, n, last-20
    accuracy, trailing-2-year accuracy."""
    D = (pd.Timestamp(cutoff) - pd.Timestamp("1970-01-01")).days
    D2 = (pd.Timestamp(cutoff) - pd.DateOffset(years=2)
          - pd.Timestamp("1970-01-01")).days
    U = len(calls["users"])
    cnt = np.bincount(calls["code"][calls["day"] < D], minlength=U)
    cnt_lo = np.bincount(calls["code"][calls["day"] < D2], minlength=U)
    starts, cs = calls["starts"], calls["cs"]
    end = starts + cnt
    n_hits = cs[end] - cs[starts]
    with np.errstate(invalid="ignore", divide="ignore"):
        score = np.where(cnt > 0, n_hits / np.maximum(cnt, 1), np.nan)
        k20 = np.minimum(cnt, 20)
        acc20 = np.where(k20 > 0, (cs[end] - cs[end - k20]) / np.maximum(k20, 1), np.nan)
        cnt2 = cnt - cnt_lo
        acc2 = np.where(cnt2 > 0,
                        (cs[end] - cs[starts + cnt_lo]) / np.maximum(cnt2, 1), np.nan)
    return pd.DataFrame(dict(user_id=calls["users"], n=cnt, score=score,
                             acc20=acc20, acc2=acc2, n2=cnt2))


def main():
    t0 = time.time()
    conn = sqlite3.connect(f"file:{DB}?mode=ro&immutable=1", uri=True)
    cells = {"power300": {t.strip() for t in open(ART / "expansion_power300.txt")},
             "thin": {t.strip() for t in open(ART / "expansion_thin_band.txt")}}
    px = prices(conn)
    calls = load_calls(conn)

    rows, cov_rows = [], []
    for ci, cutoff in enumerate(CUTOFFS):
        t1 = time.time()
        st = author_state(calls, cutoff)
        scored = st[st.n >= MIN_CALLS]
        lo = scored.score.quantile(1 / 3)
        thr = {name: scored.score.quantile(q) for name, q in QUANT_DEFS}

        q = pd.read_sql_query(
            "SELECT ticker, reference_date d, user_id, sentiment FROM message_labels "
            "WHERE reference_date >= ? AND reference_date < ?",
            conn, params=[cutoff, END[cutoff]])
        q["bull"] = (q.sentiment == "Bullish").astype(np.int8)
        smap = scored.set_index("user_id").score
        q["sc"] = q.user_id.map(smap)
        zh = scored[(scored.acc20 > 0.80) & (scored.acc2 > 0.65)].user_id
        q["zhou"] = q.user_id.isin(set(zh))

        bs = q[q.sc <= lo].groupby(["ticker", "d"]).bull.mean().rename("bot_share")
        post_days = q[["ticker", "d"]].drop_duplicates()
        post_n = {cell: int(post_days.ticker.isin(tk).sum())
                  for cell, tk in cells.items()}

        for name in DEFS:
            top_mask = q.zhou if name == "zhou_gate" else (q.sc > thr[name])
            tq = q[top_mask]
            ts = tq.groupby(["ticker", "d"]).bull.mean().rename("top_share")
            qual_days = tq[["ticker", "d"]].drop_duplicates()
            sp = pd.concat([ts, bs], axis=1, join="inner").reset_index()
            sp["spread"] = sp.top_share - sp.bot_share
            sp["d"] = pd.to_datetime(sp.d)
            m = sp.merge(px.rename(columns={"date": "d"}), on=["ticker", "d"],
                         how="inner")
            for cell, tk in cells.items():
                cov_rows.append(dict(definition=name, cell=cell, round=cutoff,
                                     qual_days=int(qual_days.ticker.isin(tk).sum()),
                                     post_days=post_n[cell]))
                g = m[m.ticker.isin(tk)]
                for h in HORIZONS:
                    gg = g.dropna(subset=[f"up_{h}"])
                    if len(gg) < MIN_DAYS or gg[f"up_{h}"].nunique() < 2:
                        continue
                    rows.append(dict(definition=name, cell=cell, horizon=h,
                                     round=cutoff,
                                     auc=roc_auc_score(gg[f"up_{h}"], gg.spread),
                                     n_days=len(gg)))
        print(f"  {cutoff} done ({ci+1}/16, {time.time()-t1:.0f}s)", flush=True)

    per = pd.DataFrame(rows)
    cov = pd.DataFrame(cov_rows)

    # ---- control before anything is written --------------------------------
    ctl = per[(per.definition == "top_third") & (per.cell == "power300")
              & (per.horizon == 1)]
    m0 = float(ctl.auc.mean())
    print(f"control: top-third spread, Busy 300, 1 day, mean AUC over "
          f"{len(ctl)} rounds = {m0:.4f} (recorded {RECORDED_CONTROL})")
    if round(m0, 4) != RECORDED_CONTROL:
        sys.exit("control FAILED; no output written")

    cov_sum = (cov.groupby(["definition", "cell"])
               .agg(qual=("qual_days", "sum"), post=("post_days", "sum")))
    cov_sum["coverage"] = cov_sum.qual / cov_sum.post
    summ = (per.groupby(["definition", "cell", "horizon"])
            .agg(mean_auc=("auc", "mean"), rounds=("auc", "size"),
                 rounds_above=("auc", lambda s: int((s > 0.5).sum())),
                 n_days=("n_days", "sum")).reset_index())
    summ = summ.merge(cov_sum.coverage.reset_index(), on=["definition", "cell"])
    per = per.merge(cov, on=["definition", "cell", "round"])
    per.to_csv(ART / "t3_strictness.csv", index=False)
    summ.round(4).to_csv(ART / "t3_strictness_summary.csv", index=False)

    # ---- the curve ----------------------------------------------------------
    cellname = {"power300": "Busy 300", "thin": "Quiet 554"}
    print(f"\nT3 strictness curve (raw spread AUC, mean over rounds; coverage = "
          f"share of posting stock-days with a qualifying trusted post):")
    for cell in ("power300", "thin"):
        print(f"\n  {cellname[cell]}")
        print(f"  {'definition':<10} {'coverage':>9} "
              + "".join(f"{f'{h}d AUC':>10}{'won':>8}" for h in HORIZONS))
        for name in DEFS:
            c = cov_sum.loc[(name, cell), "coverage"]
            parts = []
            for h in HORIZONS:
                r = summ[(summ.definition == name) & (summ.cell == cell)
                         & (summ.horizon == h)]
                if len(r):
                    r = r.iloc[0]
                    parts.append(f"{r.mean_auc:>10.4f}{f'{int(r.rounds_above)}/{int(r.rounds)}':>8}")
                else:
                    parts.append(f"{'n/a':>10}{'':>8}")
            print(f"  {name:<10} {c:>8.1%} " + "".join(parts))
    print(f"\nwrote artifacts/t3_strictness.csv and t3_strictness_summary.csv "
          f"({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
