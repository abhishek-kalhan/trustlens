"""
c6_topk_score.py

Score the select-crowd arms from c6_topk_select.py the way every raw signal
in this project is scored: AUC against forward direction, clustered bootstrap
over whole tickers, test window 2020 onward, 20 day smoothing, 100+ post days
(the registered slice) and all days.

Arms: crowd (CONTROL), then for K in 5, 10, 25, 50, 100: top{K}_mean,
top{K}_vote, bot{K}_mean, bot{K}_vote. Twenty-one arms, three horizons, two
slices. Every cell is reported.

Each arm gets its own AUC against 0.500 and a paired gap against the crowd,
measured as distance from chance so an anti-predictive arm is credited for
being anti-predictive (the bottom-K arms are expected to sit below 0.5).

CONTROL: the crowd arm at 100+ posts, 3 days, must reproduce 0.4770 from
artifacts/comparable_metrics.csv. If it does not, the run stops.

Reading rule, decided before running: a K is interesting only if the same
side (top or bottom) moves the same way across neighbouring K values and
across at least two horizons. A single K at one horizon is noise.

Usage:
    python c6_topk_score.py
    python c6_topk_score.py --boot 400
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thin_bin_diagnostic import (cluster_boot_auc, cluster_boot_gap,  # noqa: E402
                                 SMOOTH_K, SPLIT)

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
SIG = ART / "c6_topk_signal.csv.gz"
PX = ART / "model_features.csv.gz"
OUT = ART / "c6_topk_score.csv"
KS = [5, 10, 25, 50, 100]
HORIZONS = [1, 3, 20]
SLICES = {"100+ posts": 100, "all days": 0}
CONTROL_RECORDED = 0.4770
CONTROL_TOL = 0.003


def arms():
    a = [("crowd", "signal_unweighted")]
    for k in KS:
        for side in ("top", "bot"):
            for agg in ("mean", "vote"):
                a.append((f"{side}{k}_{agg}", f"{side}{k}_{agg}"))
    return a


def load():
    s = pd.read_csv(SIG, dtype={"date": str})
    px = pd.read_csv(PX, dtype={"date": str}, usecols=["ticker", "date", "close"])
    d = s.merge(px, on=["ticker", "date"], how="inner")
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = d.groupby("ticker", sort=False)
    for h in HORIZONS:
        ret = g["close"].shift(-h) / d["close"] - 1.0
        d[f"up_{h}"] = np.where(ret.isna(), np.nan, (ret > 0).astype(float))
    for _, col in arms():
        d[f"sm_{col}"] = g[col].transform(
            lambda x: x.rolling(SMOOTH_K, min_periods=max(2, SMOOTH_K // 2)).mean())
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    d = load()
    te = d[d["date"] >= SPLIT]

    # control first
    sub = te[(te.post_count >= 100) & te["up_3"].notna()
             & te["sm_signal_unweighted"].notna()]
    c = cluster_boot_auc(sub, "sm_signal_unweighted", "up_3", n_boot=a.boot)
    diff = abs(c["auc"] - CONTROL_RECORDED)
    print(f"CONTROL crowd 100+ h3: recorded {CONTROL_RECORDED:.4f}, here "
          f"{c['auc']:.4f}, diff {diff:.4f}  "
          f"{'ok' if diff <= CONTROL_TOL else 'FAIL'}")
    if diff > CONTROL_TOL:
        sys.exit("control failed")

    rows = []
    for sname, mp in SLICES.items():
        for h in HORIZONS:
            up = f"up_{h}"
            base = te[(te.post_count >= mp) & te[up].notna()]
            for label, col in arms():
                sub = base[base[f"sm_{col}"].notna()
                           & base["sm_signal_unweighted"].notna()]
                if len(sub) < 200:
                    continue
                r = cluster_boot_auc(sub, f"sm_{col}", up, n_boot=a.boot)
                row = dict(slice=sname, horizon=h, arm=label, n=len(sub),
                           auc=r["auc"], lo=r["lo"], hi=r["hi"], p=r["p"])
                if label != "crowd":
                    gp = cluster_boot_gap(sub, f"sm_{col}",
                                          "sm_signal_unweighted", up,
                                          n_boot=a.boot)
                    row.update(gap_abs=gp["gap_abs"], gap_p=gp["gap_abs_p"])
                rows.append(row)
            print(f"  {sname:>10} h{h:<2} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)

    for sname in SLICES:
        print(f"\n{'=' * 100}\n{sname}, smoothed, test window {SPLIT} onward. "
              f"AUC (p)  |  gap vs crowd as distance from chance (p)\n{'=' * 100}")
        print(f"  {'arm':<14}" + "".join(f"{'h' + str(h):>28}" for h in HORIZONS))
        for label, _ in arms():
            cells = []
            for h in HORIZONS:
                q = df[(df.slice == sname) & (df.horizon == h) & (df.arm == label)]
                if q.empty:
                    cells.append(f"{'':>28}")
                    continue
                r = q.iloc[0]
                if label == "crowd":
                    cells.append(f"{r.auc:>8.4f} ({r.p:.3f}){'':>13}")
                else:
                    cells.append(f"{r.auc:>8.4f} ({r.p:.3f}) "
                                 f"{r.gap_abs:>+7.4f} ({r.gap_p:.2f})")
            print(f"  {label:<14}" + "".join(cells))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    sys.exit(main())
