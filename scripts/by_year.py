"""
by_year.py

Every headline signal, broken down year by year.

Why this exists
---------------
All reported results come from one test window, 2020 to 2022. That window
contains the COVID crash and the meme-stock era, which are not ordinary market
conditions. A result that only appears in extreme episodes is a much weaker
claim than one that holds generally, and the difference is invisible in a
pooled number.

The first run of this check, on 11 September, found that the headline
contrarian result loses significance once the COVID crash (Feb to Apr 2020) and
the meme peak (Jan to Feb 2021) are removed: AUC 0.4464 at p < 0.001 becomes
0.4650 at p = 0.203, on 15% fewer rows. That is not a reason to abandon the
finding, but it is a reason to describe it as period-dependent, and it has to
appear in the limitations chapter rather than be discovered by a committee.

None of the comparable papers report a year-by-year breakdown. Zhou evaluates
on a single fixed split. Bouadjenek and MANA-Net report pooled figures only.
So this is one of the places where our method is stronger than theirs rather
than weaker.

What it reports
---------------
For each signal, at the registered horizon (3 days) and the one where the
effect lives (20 days):

    each year separately, 2018 through 2022
    the full test window, 2020 to 2022
    the test window excluding the two shock stretches

Caution on reading it: single years hold roughly 800 to 1,600 rows against the
test window's 4,200, so intervals are much wider and one year clearing 0.05 on
its own means little. What matters is whether the sign is consistent across
years, not whether any single year is significant.

Usage:
    python by_year.py
    python by_year.py --min-posts 100
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import comparable_metrics as cm                                  # noqa: E402
from a2_level_vs_spread import cluster_boot_auc                  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
OUT = ART / "by_year.csv"

YEARS = ["2018", "2019", "2020", "2021", "2022"]
HORIZONS = [3, 20]
# the two stretches that are not ordinary market conditions
SHOCKS = [("2020-02-01", "2020-04-30", "COVID crash"),
          ("2021-01-01", "2021-02-28", "meme peak")]

SIGNALS = {
    "crowd":            ("a3a7_signal_control.csv.gz", "unweighted"),
    "trust_spread":     ("a3a7_signal_control.csv.gz", "spread"),
    "trusted_level":    ("a3a7_signal_control.csv.gz", "top"),
    "untrusted_level":  ("a3a7_signal_control.csv.gz", "bot"),
}


def zhou_frame(px, min_posts):
    s = pd.read_csv(ART / "r1_zhou_signal.csv.gz", dtype={"date": str})
    out = {}
    for col, lab in (("expert_share", "zhou_expert"),
                     ("zhou_signal", "zhou_combined")):
        d = s[["ticker", "date", "post_count", col]].merge(
            px, on=["ticker", "date"], how="inner")
        d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
        d["sig"] = d.groupby("ticker", sort=False)[col].transform(
            lambda x: x.rolling(cm.SMOOTH_K,
                                min_periods=max(2, cm.SMOOTH_K // 2)).mean())
        out[lab] = d[(d.post_count >= min_posts) & d.sig.notna()].reset_index(drop=True)
    return out


def row(d, tgt, label, period, n_boot):
    s = d[d[tgt].notna()]
    if len(s) < 200 or s["ticker"].nunique() < 5:
        return None
    r = cluster_boot_auc(s, "sig", tgt, n_boot=n_boot)
    return dict(signal=label, period=period, horizon=int(tgt.split("_")[1]),
                n=len(s), tickers=s["ticker"].nunique(), **r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-posts", type=int, default=250)
    ap.add_argument("--boot", type=int, default=800)
    a = ap.parse_args()

    px = cm.add_targets(cm.load_prices())
    frames = {lab: cm.load_arm(f, c, px)
              for lab, (f, c) in SIGNALS.items()}
    for lab, d in zhou_frame(px, a.min_posts).items():
        frames[lab] = d
    for lab in SIGNALS:
        frames[lab] = frames[lab][frames[lab].post_count >= a.min_posts]

    rows = []
    for lab, d in frames.items():
        for h in HORIZONS:
            tgt = f"up_{h}"
            for y in YEARS:
                r = row(d[d.date.str[:4] == y], tgt, lab, y, a.boot)
                if r:
                    rows.append(r)
            r = row(d[d.date >= cm.SPLIT], tgt, lab, "2020-2022 (test)", a.boot)
            if r:
                rows.append(r)
            keep = d.date >= cm.SPLIT
            for lo, hi, _ in SHOCKS:
                keep &= ~((d.date >= lo) & (d.date <= hi))
            r = row(d[keep], tgt, lab, "test, ex-shocks", a.boot)
            if r:
                rows.append(r)

    df = pd.DataFrame(rows)
    ART.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)

    for h in HORIZONS:
        print(f"\n{'=' * 96}")
        print(f"HORIZON {h} DAYS   (min_posts = {a.min_posts})")
        print(f"{'=' * 96}")
        print(f"{'signal':<17}{'period':<19}{'n':>7}{'tk':>5}{'AUC':>9}"
              f"{'95% interval':>21}{'p':>8}   sign")
        for lab in frames:
            sub = df[(df.signal == lab) & (df.horizon == h)]
            if sub.empty:
                continue
            for _, r in sub.iterrows():
                sign = ("below" if r.auc < 0.5 else "above")
                mark = "  <<<" if (r.p < 0.05) else ""
                print(f"{lab:<17}{r.period:<19}{int(r.n):>7,}{int(r.tickers):>5}"
                      f"{r.auc:>9.4f}   [{r.lo:.4f}, {r.hi:.4f}]{r.p:>8.3f}"
                      f"   {sign}{mark}")
            print()

    print("Single years hold far fewer rows than the pooled window, so their")
    print("intervals are wide and one significant year means little on its own.")
    print("Read the SIGN column down a signal: consistency across years is the")
    print("evidence, not any individual p-value.")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    sys.exit(main())
