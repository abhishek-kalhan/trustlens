"""
r1_zhou_metrics.py

R1, step 2. Measure the Zhou gate signal with the full metric set.

Three signals, kept separate deliberately. The split-the-spread result of
11 September found the information in our data sits in the bad callers rather
than the good ones, so collapsing experts and inverse experts into one number
would hide which half is doing the work.

    zhou_expert     bullish share among expert posts only
    zhou_inverse    bullish share among inverse expert posts only
    zhou_combined   both, with inverse posts counted backwards

Two configurations, because faithfulness and comparability pull apart here:

    faithful     no smoothing, no post-count filter. Zhou recompute their gate
                 daily and do not smooth, and they do not condition on
                 attention. This is the replication.
    comparable   20-day trailing mean, 250+ posts. Our own registered path as
                 revised by the attention sweep. This is the one that can be
                 put beside our other arms without an apples-to-oranges
                 objection.

Both are reported. Neither is the headline on its own.

Zhou's own primary metrics are accuracy, IC, Rank IC, ICIR, annualized return
and Sharpe, so those are what the verdict rests on, not AUC.

Usage:
    python r1_zhou_metrics.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comparable_metrics as cm                                  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
SIG = ART / "r1_zhou_signal.csv.gz"
OUT = ART / "r1_zhou_metrics.csv"

SIGNALS = {
    "zhou_expert": "expert_share",
    "zhou_inverse": "inverse_share",
    "zhou_combined": "zhou_signal",
}
CONFIGS = {
    "faithful": dict(smooth=1, min_posts=0),
    "comparable": dict(smooth=cm.SMOOTH_K, min_posts=250),
}


def load(px, col, smooth, min_posts):
    s = pd.read_csv(SIG, dtype={"date": str})
    s = s[["ticker", "date", "post_count", "n_expert", "n_inverse", col]]
    d = s.merge(px, on=["ticker", "date"], how="inner")
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    if smooth > 1:
        d["sig"] = d.groupby("ticker", sort=False)[col].transform(
            lambda x: x.rolling(smooth, min_periods=max(2, smooth // 2)).mean())
    else:
        d["sig"] = d[col]
    d = d[d["post_count"] >= min_posts]
    return d[d["sig"].notna()].reset_index(drop=True)


def main():
    px = cm.add_targets(cm.load_prices())
    rows = []
    for cfg_name, cfg in CONFIGS.items():
        print(f"\n{'#' * 100}\nCONFIG: {cfg_name}  "
              f"(smooth={cfg['smooth']}, min_posts={cfg['min_posts']})\n{'#' * 100}")
        for label, col in SIGNALS.items():
            d = load(px, col, **cfg)
            if len(d) < 500:
                print(f"  {label}: only {len(d)} rows, skipped")
                continue
            got = cm.evaluate(d, "sig", label, n_boot=800)
            for r in got:
                r["config"] = cfg_name
            rows += got
            print(f"\n  {label}: {len(d):,} ticker-days, "
                  f"{d['ticker'].nunique()} tickers, "
                  f"median experts/day {d['n_expert'].median():.0f}, "
                  f"median inverse/day {d['n_inverse'].median():.0f}")
            print(f"  {'h':>3} {'':1} {'AUC':>8}{'p':>7} {'acc':>8}{'maj':>8} "
                  f"{'IC':>9}{'ICIR':>7} {'RankIC':>9} {'LSann':>8}{'Sharpe':>8}")
            for r in got:
                star = "*" if r["registered"] else " "
                print(f"  {r['horizon']:>3} {star} {r['auc']:>8.4f}{r['auc_p']:>7.3f} "
                      f"{r['accuracy']:>8.4f}{r['majority_baseline']:>8.4f} "
                      f"{r['ic']:>9.4f}{r['icir']:>7.3f} {r['rank_ic']:>9.4f} "
                      f"{r['ls_ann_return']:>8.3f}{r['ls_sharpe']:>8.3f}")

    ART.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")
    print("\nZhou reports: accuracy 77.26% at T+1 on ~4% of stock-days, "
          "IC 7.98%, Sharpe 2.92, with no confidence interval of any kind.")


if __name__ == "__main__":
    sys.exit(main())
