"""
spread_followups.py (21 September 2026)

Two follow-ups on the T1 spread finding, both from the signal extract.

1. The P2b decision format: buy above the band, sell below it, no call
   inside it. The band is the previous round's quantiles of the spread
   (the walkforward band, the quotable one; round 1 dropped). Reported as
   accuracy on the days it speaks, beside always-up on those same days.
2. The spread inside attention bins (the thin-bin edges), to see where
   the signal lives by post volume.

Power-300 cell, horizons 1 and 3 (the confirming ones). Exploratory.
"""

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "artifacts"
COVER = [1.0, 0.5, 0.3, 0.2]
BINS = [(1, 9, "under 10"), (10, 29, "10-30"), (30, 99, "30-100"),
        (100, 249, "100-250"), (250, 10 ** 9, "250+")]


def main():
    sig = pd.read_csv(ART / "expansion_signals.csv.gz", parse_dates=["d", "cutoff"])
    power = {t.strip() for t in open(ART / "expansion_power300.txt")}
    sig = sig[sig.ticker.isin(power)].copy()
    sig["spread"] = sig.top_share - sig.bot_share
    conn = sqlite3.connect(f"file:{REPO / 'trustlens_expansion.db'}?mode=ro&immutable=1", uri=True)
    px = pd.read_sql_query(
        "SELECT ticker, date, close FROM technical_features WHERE date >= '2018-06-01'",
        conn, parse_dates=["date"]).sort_values(["ticker", "date"])
    g = px.groupby("ticker", sort=False)
    for h in (1, 3):
        fut = g.close.shift(-h)
        px[f"up_{h}"] = (fut > px.close).astype(float).where(fut.notna())
    m = sig.merge(px.rename(columns={"date": "d"}), on=["ticker", "d"]).dropna(subset=["spread"])
    rounds = sorted(m.cutoff.unique())

    print("P2b decision format, spread, walkforward band (previous round quantiles)")
    for h in (1, 3):
        print(f"  horizon {h}d")
        for cov in COVER:
            rows = []
            for i, r in enumerate(rounds):
                if i == 0:
                    continue
                prev = m[m.cutoff == rounds[i - 1]].spread
                cur = m[(m.cutoff == r)].dropna(subset=[f"up_{h}"])
                if cov == 1.0:
                    hi = lo = prev.median()
                    keep = np.ones(len(cur), bool)
                    call = (cur.spread > prev.median()).astype(float)
                else:
                    hi, lo = prev.quantile(1 - cov / 2), prev.quantile(cov / 2)
                    keep = (cur.spread > hi) | (cur.spread < lo)
                    call = (cur.spread > hi).astype(float)
                k, ck = cur[keep], call[keep]
                if len(k) < 50:
                    continue
                rows.append(dict(acc=(ck == k[f"up_{h}"]).mean(),
                                 up=(k[f"up_{h}"] == 1).mean(),
                                 buy_prec=(k[ck == 1][f"up_{h}"] == 1).mean() if (ck == 1).any() else np.nan,
                                 n=len(k), covr=keep.mean()))
            t = pd.DataFrame(rows)
            wins = int((t.acc > np.maximum(t.up, 1 - t.up)).sum())
            print(f"    coverage {cov:>4}: called acc {100*t.acc.mean():.1f}% vs best-constant "
                  f"{100*np.maximum(t.up, 1-t.up).mean():.1f}%, buys right {100*t.buy_prec.mean():.1f}% "
                  f"vs up-rate {100*t.up.mean():.1f}%, rounds beating constant {wins} of {len(t)}, "
                  f"days/round {int(t.n.mean())}")

    print()
    print("spread AUC by attention bin (posts that day)")
    for h in (1, 3):
        for lo, hi, name in BINS:
            sub = m[(m.post_count >= lo) & (m.post_count <= hi)].dropna(subset=[f"up_{h}"])
            aucs = [roc_auc_score(x[f"up_{h}"], x.spread)
                    for _, x in sub.groupby("cutoff")
                    if x[f"up_{h}"].nunique() == 2 and len(x) > 100]
            if not aucs:
                continue
            s = pd.Series(aucs)
            print(f"  {h}d {name:>8}: AUC {s.mean():.4f}, above 0.5 in {(s>0.5).sum()} of {len(s)}")


if __name__ == "__main__":
    main()
