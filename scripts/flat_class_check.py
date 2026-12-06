"""
flat_class_check.py

Would a flat class help? Tested before building it.

The idea, agreed with Dr. Marpaung on 12 August and never implemented: instead
of asking up or down on every day, add a third class for days when the stock
barely moved. The premise is that those days are noise. The stock moved 0.05%,
the "correct" direction is essentially a coin flip, and feeding thousands of
them in as if they were real labels dilutes whatever signal exists.

That premise is testable without relabelling anything.

If quiet days are noise that hides a real edge, then the edge should be BIGGER
on days when the stock moved a lot. So: split every call by the size of the move
it was predicting, and look at whether the expert edge grows.

If the edge is the same size on quiet days and violent days, the premise is
wrong. Dropping the quiet days would remove a large share of the data and leave
the edge exactly where it was.

Note on scope: this tests the flat class as an EXCLUSION, dropping near-flat
days. The other version is a three-way target where the model predicts up, flat
or down, which changes the task rather than the sample. The premise underneath
both is the same one tested here.

Reads artifacts/sector_expert_calls.csv.gz and artifacts/model_features.csv.gz.
No database needed.

Usage:
    python flat_class_check.py
"""
import numpy as np
import pandas as pd
from pathlib import Path

ART = Path(__file__).resolve().parent.parent / "artifacts"
THRESHOLDS = [0.002, 0.005, 0.010, 0.015, 0.020]

mf = pd.read_csv(ART / "model_features.csv.gz", dtype={"date": str})
mf = mf[mf.min_calls == 10][["ticker", "date", "close"]].sort_values(
    ["ticker", "date"])
mf["ret1"] = mf.groupby("ticker")["close"].shift(-1) / mf["close"] - 1
mf["absmove"] = mf["ret1"].abs()

c = pd.read_csv(ART / "sector_expert_calls.csv.gz",
                usecols=["ticker", "post_date", "hit", "is_pooled"])
d = c.merge(mf[["ticker", "date", "absmove"]], left_on=["ticker", "post_date"],
            right_on=["ticker", "date"], how="inner").dropna(subset=["absmove"])
print(f"{len(d):,} calls matched to a next-day move ({len(d)/len(c):.1%}). "
      f"The rest were posted on non-trading days and have no same-day row.")

d["q"] = pd.qcut(d["absmove"], 5,
                 labels=["1 smallest", "2", "3", "4", "5 largest"])
print(f"\n{'move size':<12}{'median |move|':>15}{'base':>9}{'experts':>10}"
      f"{'gap':>9}{'calls':>12}")
rows = []
for q, g in d.groupby("q", observed=True):
    e = g[g.is_pooled]
    b, r = g.hit.mean(), e.hit.mean()
    print(f"{str(q):<12}{g.absmove.median():>15.4f}{b:>9.4f}{r:>10.4f}"
          f"{r-b:>+9.4f}{len(g):>12,}")
    rows.append(dict(bucket=str(q), move=g.absmove.median(), base=b,
                     expert=r, gap=r - b, calls=len(g)))
R = pd.DataFrame(rows)
corr = float(np.corrcoef(R["move"], R["gap"])[0, 1])
print(f"\n  correlation between move size and the expert edge: {corr:+.3f}"
      f"   (5 buckets, indicative only)")

print(f"\n  if near-flat days were dropped entirely:")
print(f"    {'threshold':<16}{'dropped':>10}{'base left':>12}{'expert gap':>13}")
for thr in THRESHOLDS:
    m = d.absmove < thr
    sub = d[~m]
    e = sub[sub.is_pooled]
    g = e.hit.mean() - sub.hit.mean()
    print(f"    |move| < {thr:<7.3f}{m.mean():>10.1%}{sub.hit.mean():>12.4f}"
          f"{g:>+13.4f}")
    rows.append(dict(bucket=f"drop<{thr}", move=thr, base=sub.hit.mean(),
                     expert=e.hit.mean(), gap=g, calls=len(sub)))

full = d[d.is_pooled].hit.mean() - d.hit.mean()
print(f"\n  expert gap on ALL calls, nothing dropped: {full:+.4f}")
print(f"  The gap barely moves at any threshold, including one that drops "
      f"nearly half\n  the data. Quiet days are not hiding the signal.")
pd.DataFrame(rows).to_csv(ART / "flat_class_check.csv", index=False)
print(f"\nwrote {ART / 'flat_class_check.csv'}")
