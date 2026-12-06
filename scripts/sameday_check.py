"""Compare each model with and without trust on the same days.

The trust arms only have rows on days when both tiers posted. This reruns
the no-trust arms (crowd_market, everything_no_trust) on exactly those days.
Training, metrics and the confidence band come from expansion_grid.py and
selective_sweep.py.

Checks: the raw spread's 1-day AUC on power300 must match 0.5138, and the
trust arms must reproduce their recorded result (thin, everything, rf,
20 days, 10%: 0.6449).

Usage:  python scripts/sameday_check.py --models logistic
Output: artifacts/sameday_check_<models>.csv and _summary.csv
"""
import argparse, importlib.util, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("eg", REPO / "scripts" / "expansion_grid.py")
eg = importlib.util.module_from_spec(spec); spec.loader.exec_module(eg)
eg.ARMS["everything_no_trust"] = sorted(set(eg.ARMS["crowd_market"] + eg.ARMS["technical"]))
TRUST = eg.ARMS["trust_spread"]
ARMS = ["crowd_market", "crowd_market_spread", "everything_no_trust", "everything"]
COVS = (0.5, 0.2, 0.1)

ap = argparse.ArgumentParser(); ap.add_argument("--models", default="logistic")
ap.add_argument("--horizons", default="1,3,20")
ap.add_argument("--arms", default=",".join(ARMS))
ap.add_argument("--cells", default="power300,thin")
ap.add_argument("--gate", default="trust", help="trust = days where both trust tiers exist; posts = same number of days, chosen as the busiest by post_count (no trust information)")
a = ap.parse_args()
ARMS = a.arms.split(",")
models = a.models.split(","); hs = [int(x) for x in a.horizons.split(",")]
t0 = time.time()
p = eg.build_panel()
print(f"panel {len(p)} rows {time.time()-t0:.0f}s", flush=True)
power = {t.strip() for t in open(eg.ART / "expansion_power300.txt")}
thin = {t.strip() for t in open(eg.ART / "expansion_thin_band.txt")}
ctl = p[p.ticker.isin(power)].dropna(subset=["spread", "up_1"])
m = float(np.mean([roc_auc_score(g.up_1, g.spread) for _, g in ctl.groupby("cutoff") if g.up_1.nunique() == 2]))
print(f"control 1: raw spread 1d power300 {m:.4f} (recorded 0.5138)", flush=True)
if abs(m - 0.5138) > 0.002: sys.exit("control failed")

full, sel = [], []
for cell, tk in [(k, v) for k, v in {"power300": power, "thin": thin}.items() if k in a.cells.split(",")]:
    full_df = p[p.ticker.isin(tk)]
    df = full_df.dropna(subset=TRUST)          # the trust arms' days
    if a.gate == "posts":                      # control: same number of days, picked by post volume only
        thr = full_df.post_count.sort_values(ascending=False).iloc[len(df) - 1]
        df = full_df[full_df.post_count >= thr]
        ov = len(df.index.intersection(full_df.dropna(subset=TRUST).index)) / len(df)
        print(f"{cell}: posts gate keeps {len(df)} rows (trust gate {len(full_df.dropna(subset=TRUST))}), threshold {thr} posts, overlap with trust days {ov:.2f}", flush=True)
    for h in hs:
        y = f"up_{h}"
        for arm in ARMS:
            cols = eg.ARMS[arm]
            base = df.dropna(subset=cols + [y])
            for mn in models:
                prev = None; t1 = time.time()
                for c in eg.CUTOFFS:
                    e = c + pd.offsets.QuarterBegin(startingMonth=1)
                    tr = base[(base.date < c) & (base[f"rescal_{h}"] < c)]
                    te = base[(base.date >= c) & (base.date < e)]
                    if len(te) < 200 or len(tr) < 2000 or te[y].nunique() < 2: continue
                    sc = StandardScaler().fit(tr[cols].to_numpy(float))
                    mdl = eg.make(mn); mdl.fit(sc.transform(tr[cols].to_numpy(float)), tr[y].astype(int))
                    prob = eg.prob_of(mdl, sc.transform(te[cols].to_numpy(float)))
                    yt = te[y].to_numpy()
                    r = eg.metrics(yt, prob, 0.5)
                    r.update(cell=cell, horizon=h, arm=arm, model=mn, round=str(c.date()), n_test=len(te))
                    full.append(r)
                    if prev is not None:
                        for cov in COVS:
                            hi = np.quantile(prev, 1 - cov / 2); lo = np.quantile(prev, cov / 2)
                            keep = (prob > hi) | (prob < lo)
                            if keep.sum() < 40: continue
                            yk = yt[keep]; call = (prob[keep] > hi).astype(float)
                            s_, b_ = call == 0, call == 1
                            sel.append(dict(cell=cell, arm=arm, model=mn, horizon=h, coverage=cov,
                                round=str(c.date()), acc=(call == yk).mean(), up=yk.mean(),
                                best_const=max(yk.mean(), 1 - yk.mean()),
                                sell_prec=(yk[s_] == 0).mean() if s_.any() else np.nan,
                                buy_prec=(yk[b_] == 1).mean() if b_.any() else np.nan, n=int(keep.sum())))
                    prev = prob
                print(f"{cell} {h}d {arm} {mn} {time.time()-t1:.0f}s", flush=True)
tag = ("postsgate_" if a.gate == "posts" else "") + "_".join(models) + "_h" + "-".join(map(str, hs)) + ("" if len(ARMS) == 4 else "_" + "-".join(ARMS)) + ("" if a.cells == "power300,thin" else "_" + a.cells.replace(",", "-"))
F = pd.DataFrame(full); S = pd.DataFrame(sel)
F.to_csv(eg.ART / f"sameday_check_{tag}_full.csv", index=False)
S.to_csv(eg.ART / f"sameday_check_{tag}_selective.csv", index=False)
k = ["cell", "horizon", "arm", "model"]
fs = F.groupby(k)[["acc", "precision", "recall", "f1", "mcc", "auc", "always_up", "best_const", "n_test"]].mean().round(4)
fs["rounds_auc_above"] = F[F.auc > 0.5].groupby(k).size()
fs.reset_index().to_csv(eg.ART / f"sameday_check_{tag}_full_summary.csv", index=False)
ss = S.groupby(k + ["coverage"]).agg(acc=("acc", "mean"), up=("up", "mean"), best_const=("best_const", "mean"),
    sell_prec=("sell_prec", "mean"), buy_prec=("buy_prec", "mean"), n=("n", "mean"), rounds=("acc", "size"),
    ahead=("acc", lambda s: int((s.values > S.loc[s.index, "best_const"].values).sum()))).round(4).reset_index()
ss.to_csv(eg.ART / f"sameday_check_{tag}_selective_summary.csv", index=False)
print(fs.to_string()); print(ss[ss.coverage == 0.1].to_string(index=False))
print(f"done {time.time()-t0:.0f}s")
