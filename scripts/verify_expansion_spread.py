"""Raw-signal test: trust spread against the plain crowd, with intervals.

1. Rebuilds trust scores and the spread with fresh SQL for three sampled
   cutoffs; the round AUCs must match the signal file within 0.002.
2. Clustered bootstrap over whole tickers (1000 draws, power300) on the
   per-round spread-minus-crowd AUC gap at 1, 3 and 20 days.
Also prints each leg on its own (trusted tier, reversed untrusted tier).
"""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "artifacts"
DB = REPO / "trustlens_expansion.db"
CHECK_CUTOFFS = ["2020-04-01", "2021-07-01", "2022-07-01"]
END = {"2020-04-01": "2020-07-01", "2021-07-01": "2021-10-01", "2022-07-01": "2022-10-01"}
TOL = 0.002
BOOT = 1000


def prices(conn):
    px = pd.read_sql_query(
        "SELECT ticker, date, close FROM technical_features WHERE date >= '2018-06-01'",
        conn, parse_dates=["date"]).sort_values(["ticker", "date"])
    g = px.groupby("ticker", sort=False)
    for h in (1, 3, 20):
        fut = g.close.shift(-h)
        px[f"up_{h}"] = (fut > px.close).astype(float).where(fut.notna())
    return px


def fresh_round(conn, cutoff, power, px):
    tr = pd.read_sql_query(
        "SELECT user_id, SUM(hit)*1.0/COUNT(*) s, COUNT(*) n FROM message_labels "
        "WHERE target_date < ? GROUP BY user_id HAVING n >= 10", conn, params=[cutoff])
    lo, hi = tr.s.quantile([1 / 3, 2 / 3])
    top, bot = set(tr[tr.s > hi].user_id), set(tr[tr.s <= lo].user_id)
    q = pd.read_sql_query(
        "SELECT ticker, reference_date d, user_id, sentiment FROM message_labels "
        "WHERE reference_date >= ? AND reference_date < ?", conn,
        params=[cutoff, END[cutoff]])
    q = q[q.ticker.isin(power)]
    q["bull"] = (q.sentiment == "Bullish").astype(int)
    ts = q[q.user_id.isin(top)].groupby(["ticker", "d"]).bull.mean()
    bs = q[q.user_id.isin(bot)].groupby(["ticker", "d"]).bull.mean()
    sp = (ts - bs).dropna().rename("spread").reset_index()
    sp["d"] = pd.to_datetime(sp.d)
    m = sp.merge(px.rename(columns={"date": "d"}), on=["ticker", "d"]).dropna(subset=["up_1"])
    return roc_auc_score(m.up_1, m.spread)


def main():
    conn = sqlite3.connect(DB)
    power = {t.strip() for t in open(ART / "expansion_power300.txt")}
    px = prices(conn)
    sig = pd.read_csv(ART / "expansion_signals.csv.gz", parse_dates=["d", "cutoff"])
    sig = sig[sig.ticker.isin(power)].copy()
    sig["spread"] = sig.top_share - sig.bot_share
    sig["fade"] = 1 - sig.bot_share
    m = sig.merge(px.rename(columns={"date": "d"}), on=["ticker", "d"])

    print("independent recompute, fresh SQL, no extract:")
    ok = True
    for c in CHECK_CUTOFFS:
        a = fresh_round(conn, c, power, px)
        grp = m[(m.cutoff == c)].dropna(subset=["spread", "up_1"])
        b = roc_auc_score(grp.up_1, grp.spread)
        flag = "ok" if abs(a - b) < TOL else "MISMATCH"
        ok &= abs(a - b) < TOL
        print(f"  {c}: fresh {a:.4f}, extract {b:.4f}  {flag}")
    if not ok:
        sys.exit("verification FAILED: extract does not reproduce independently")

    print()
    print("arm decomposition, mean per-round AUC on the power 300:")
    for h in (1, 3, 20):
        for arm in ("top_share", "fade", "spread", "bull_share"):
            aucs = [roc_auc_score(g[f"up_{h}"], g[arm])
                    for _, g in m.dropna(subset=[arm, f"up_{h}"]).groupby("cutoff")
                    if g[f"up_{h}"].nunique() == 2]
            s = pd.Series(aucs)
            print(f"  {h:>2}d {arm:<11} {s.mean():.4f}  above 0.5 in {(s>0.5).sum()} of {len(s)}")

    print()
    print(f"clustered bootstrap, spread minus crowd, {BOOT} draws over whole tickers:")
    rng = np.random.default_rng(0)
    tickers = sorted(m.ticker.unique())
    rows = []
    for h in (1, 3, 20):
        mm = m.dropna(subset=["spread", "bull_share", f"up_{h}"])
        point = np.mean([roc_auc_score(g[f"up_{h}"], g.spread)
                         - roc_auc_score(g[f"up_{h}"], g.bull_share)
                         for _, g in mm.groupby("cutoff") if g[f"up_{h}"].nunique() == 2])
        by_t = {t: g for t, g in mm.groupby("ticker")}
        draws = []
        for _ in range(BOOT):
            pick = rng.choice(tickers, len(tickers), replace=True)
            boot = pd.concat([by_t[t] for t in pick], ignore_index=True)
            vals = []
            for _, g in boot.groupby("cutoff"):
                if g[f"up_{h}"].nunique() == 2 and len(g) > 100:
                    vals.append(roc_auc_score(g[f"up_{h}"], g.spread)
                                - roc_auc_score(g[f"up_{h}"], g.bull_share))
            draws.append(np.mean(vals))
        lo_ci, hi_ci = np.percentile(draws, [2.5, 97.5])
        p = max(2 * min((np.array(draws) <= 0).mean(), (np.array(draws) >= 0).mean()),
                1 / BOOT)
        print(f"  {h:>2}d: difference {point:+.4f}, 95% CI [{lo_ci:+.4f}, {hi_ci:+.4f}], p {p:.3f}")
        rows.append(dict(horizon=h, gap=point, ci_lo=lo_ci, ci_hi=hi_ci, p=p,
                         draws=BOOT, cell="power300",
                         method="clustered bootstrap over whole tickers"))

    # save only if the recorded figures reproduce
    recorded = {1: 0.027, 3: 0.034, 20: 0.057}
    for r in rows:
        if round(r["gap"], 3) != recorded[r["horizon"]] or r["p"] != 1 / BOOT:
            sys.exit(f"recorded figures NOT reproduced at {r['horizon']}d "
                     f"(gap {r['gap']:+.4f} vs recorded +{recorded[r['horizon']]:.3f}, "
                     f"p {r['p']:.3f} vs recorded 0.001); CSV not written")
    out = ART / "expansion_spread_ci.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"recorded gaps and p = 0.001 reproduced; wrote {out}")


if __name__ == "__main__":
    main()
