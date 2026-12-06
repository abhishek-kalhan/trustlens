"""
c1_attention_grid.py

C1: the attention x horizon grid. Same machinery as thin_bin_diagnostic.py
(same bins, same bootstrap, same control check) with two changes: six
horizons instead of three, and the untrusted tier level beside the crowd so
the "who to fade" signal and the crowd can be compared cell by cell.

Original header follows.


Agenda item 1, step 1: does trust weighting help where the crowd is thin?

The question
------------
Every trust construction in this project loses to the plain crowd. One
candidate reason is that all 38 tickers were picked for high posting volume.
Trust weighting is a precision trade: you keep a smaller, slightly better group
of authors. That trade can only pay when the crowd is thin. If the crowd is
already hundreds of people, dropping two thirds of them costs more precision
than the better group gives back.

If that is right, the trust-minus-crowd gap should be positive on thin days and
shrink or go negative on busy days. If it is wrong, the gap is flat or negative
everywhere and widening the universe will not help.

This runs on data we already have. The 38-ticker signal file contains, in the
2020 onward test window, about 2,200 ticker-days with under 10 posts and 7,400
with 10 to 30. Those are the thin days.

What is measured
----------------
Five bins by that day's post count: under 10, 10 to 30, 30 to 100, 100 to 250,
250 and over. Inside each bin, at 1, 3 and 20 day horizons:

    crowd     signal_unweighted, the plain bullish share
    spread    signal_top minus signal_bot, the registered trust signal
    trusted   signal_top, the trusted tier's level on its own

Each gets an AUC against the forward direction with a clustered bootstrap over
whole tickers, the same statistic the rest of the project uses.

Then the gap. AUC below 0.500 is information too (the crowd is anti-predictive
at 20 days, and a model flips it), so "trust beats crowd" is measured as
distance from chance:

    gap = |AUC_trust - 0.5| - |AUC_crowd - 0.5|

Positive means trust carries more information than the crowd in that bin,
whichever direction each points. The plain signed AUC difference is reported
too, so nothing is hidden behind the absolute value.

Pipeline choices, kept identical to the registered path
--------------------------------------------------------
- min_calls 10 rows only
- 20 day trailing mean per ticker, min_periods 10 (comparable_metrics.SMOOTH_K)
- test window is dates from 2020-01-01 (comparable_metrics.SPLIT)
- bin membership uses the day's own post_count, the same field the attention
  threshold uses, so the 250+ bin here is exactly the >=250 slice on record
- close prices from artifacts/model_features.csv.gz, which has the same 45,092
  rows as the signal file. comparable_metrics reads technical_features from the
  database instead so 20 day forward returns exist for the last 20 days of the
  window. That is why the control check below has a tolerance instead of
  demanding an exact match.

CONTROL CHECK, run before anything else is printed
--------------------------------------------------
Two crowd figures already on record in artifacts/attention_sweep.csv:
    crowd, >=100 posts, 3 days:   AUC 0.4770, n 8,682
    crowd, >=250 posts, 20 days:  AUC 0.4464, n 4,233
If this script cannot reproduce those to within 0.005 the run stops. Standing
rule since 15 September: no new metric script is believed until it reproduces
a recorded number.

Smoothing note
--------------
The 20 day trailing mean mixes a thin day with the 19 days before it, and those
may be busy. So a thin-bin row is "the smoothed signal, on a day that was
thin". An unsmoothed version is run as well and reported separately, because
on the thinnest days that is the one that asks the question most directly.

Usage:
    python thin_bin_diagnostic.py
    python thin_bin_diagnostic.py --boot 300      # quicker
    python thin_bin_diagnostic.py --self-test
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
SIGNAL_FILE = ART / "a3a7_signal_control.csv.gz"
PRICE_FILE = ART / "model_features.csv.gz"
SWEEP_FILE = ART / "attention_sweep.csv"
OUT = ART / "c1_attention_grid.csv"

SMOOTH_K = 20
SPLIT = "2020-01-01"
HORIZONS = [1, 3, 5, 10, 20, 30]
BINS = [0, 10, 30, 100, 250, np.inf]
BIN_LABELS = ["<10", "10-30", "30-100", "100-250", "250+"]
SIGNALS = {"crowd": "unweighted", "untrusted": "bot", "trusted": "top", "spread": "spread"}
N_BOOT = 1000
SEED = 20260915
MIN_ROWS = 200
CONTROL_TOL = 0.005

CONTROLS = [  # (min_posts, horizon) -> looked up in attention_sweep.csv
    (100, 3),
    (250, 20),
]


# --------------------------------------------------------------- statistics
def rank_auc(x, y):
    """Mann-Whitney AUC by ranks, ties averaged. Same quantity tune.rank_auc
    returns; written out here so this file has no database dependency."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(x).rank(method="average").to_numpy()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def _groups(df, tgt):
    return [g for _, g in df.groupby("ticker", sort=True)
            if g[tgt].notna().sum() > 30]


def cluster_boot_auc(df, col, tgt, n_boot=N_BOOT, seed=SEED):
    """AUC with an interval from resampling whole tickers. Matches
    a2_level_vs_spread.cluster_boot_auc."""
    groups = _groups(df, tgt)
    if len(groups) < 3:
        return dict(auc=np.nan, lo=np.nan, hi=np.nan, p=np.nan, k=len(groups))
    rng = np.random.default_rng(seed)
    k = len(groups)

    def auc_of(sample):
        x = np.concatenate([g[col].to_numpy() for g in sample])
        y = np.concatenate([g[tgt].to_numpy() for g in sample])
        return rank_auc(x, y)

    point = auc_of(groups)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        draws[i] = auc_of([groups[j] for j in rng.integers(0, k, k)])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    p = 2 * min(np.nanmean(draws <= 0.5), np.nanmean(draws >= 0.5))
    return dict(auc=point, lo=lo, hi=hi, p=min(p, 1.0), k=k)


def cluster_boot_gap(df, a, b, tgt, n_boot=N_BOOT, seed=SEED):
    """Paired difference between two signals under the same resampling.
    Returns both the signed AUC gap and the distance-from-chance gap."""
    groups = _groups(df, tgt)
    if len(groups) < 3:
        return dict(gap_abs=np.nan, gap_abs_lo=np.nan, gap_abs_hi=np.nan,
                    gap_abs_p=np.nan, gap_signed=np.nan)
    rng = np.random.default_rng(seed)
    k = len(groups)

    def both(sample):
        y = np.concatenate([g[tgt].to_numpy() for g in sample])
        xa = np.concatenate([g[a].to_numpy() for g in sample])
        xb = np.concatenate([g[b].to_numpy() for g in sample])
        aa, ab = rank_auc(xa, y), rank_auc(xb, y)
        return (abs(aa - 0.5) - abs(ab - 0.5)), (aa - ab)

    p_abs, p_signed = both(groups)
    draws = np.empty(n_boot)
    for i in range(n_boot):
        draws[i] = both([groups[j] for j in rng.integers(0, k, k)])[0]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    p = 2 * min(np.nanmean(draws <= 0), np.nanmean(draws >= 0))
    return dict(gap_abs=p_abs, gap_abs_lo=lo, gap_abs_hi=hi,
                gap_abs_p=min(p, 1.0), gap_signed=p_signed)


# --------------------------------------------------------------------- data
def load():
    s = pd.read_csv(SIGNAL_FILE, dtype={"date": str})
    s = s[s["min_calls"] == 10].copy()
    s["spread"] = s["signal_top"] - s["signal_bot"]
    s["unweighted"] = s["signal_unweighted"]
    s["top"] = s["signal_top"]
    s["bot"] = s["signal_bot"]
    s = s[["ticker", "date", "post_count", "unweighted", "spread", "top", "bot"]]

    px = pd.read_csv(PRICE_FILE, dtype={"date": str},
                     usecols=["ticker", "date", "close"])
    d = s.merge(px, on=["ticker", "date"], how="inner")
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = d.groupby("ticker", sort=False)
    for h in HORIZONS:
        fwd = g["close"].shift(-h)
        ret = fwd / d["close"] - 1.0
        d[f"up_{h}"] = np.where(ret.isna(), np.nan, (ret > 0).astype(float))
    for col in SIGNALS.values():
        d[f"sm_{col}"] = g[col].transform(
            lambda x: x.rolling(SMOOTH_K, min_periods=max(2, SMOOTH_K // 2)).mean())
    d["bin"] = pd.cut(d["post_count"], BINS, labels=BIN_LABELS, right=False)
    return d


def control_check(d, n_boot):
    """Reproduce two recorded crowd figures or stop."""
    if not SWEEP_FILE.exists():
        sys.exit(f"{SWEEP_FILE.name} not found, cannot run the control check")
    sw = pd.read_csv(SWEEP_FILE)
    te = d[d["date"] >= SPLIT]
    print("CONTROL CHECK against attention_sweep.csv")
    ok = True
    for mp, h in CONTROLS:
        rec = sw[(sw.signal == "crowd") & (sw.min_posts == mp) & (sw.horizon == h)]
        if rec.empty:
            sys.exit(f"no recorded crowd figure at >={mp}, h{h}")
        rec_auc, rec_n = float(rec.auc.iloc[0]), int(rec.n.iloc[0])
        sub = te[(te.post_count >= mp) & te[f"up_{h}"].notna()
                 & te["sm_unweighted"].notna()]
        got = cluster_boot_auc(sub, "sm_unweighted", f"up_{h}", n_boot=n_boot)
        diff = abs(got["auc"] - rec_auc)
        flag = "ok" if diff <= CONTROL_TOL else "FAIL"
        ok &= diff <= CONTROL_TOL
        print(f"  crowd >={mp:>3} h{h:<2}  recorded {rec_auc:.4f} (n {rec_n:,})"
              f"   here {got['auc']:.4f} (n {len(sub):,})   diff {diff:.4f}  {flag}")
    if not ok:
        sys.exit("control check failed, nothing below is trustworthy")
    print("  both controls reproduce within tolerance\n")


# ---------------------------------------------------------------- the test
def run(d, n_boot, smoothed=True, horizons=HORIZONS):
    pre = "sm_" if smoothed else ""
    te = d[d["date"] >= SPLIT]
    rows = []
    for b in BIN_LABELS:
        for h in horizons:
            up = f"up_{h}"
            cols = [f"{pre}{c}" for c in SIGNALS.values()]
            sub = te[(te["bin"] == b) & te[up].notna()]
            sub = sub.dropna(subset=cols)
            if len(sub) < MIN_ROWS:
                continue
            row = dict(smoothed=smoothed, bin=b, horizon=h, n=len(sub),
                       n_tickers=sub["ticker"].nunique(),
                       up_rate=float(sub[up].mean()))
            for label, col in SIGNALS.items():
                a = cluster_boot_auc(sub, f"{pre}{col}", up, n_boot=n_boot)
                row[f"{label}_auc"] = a["auc"]
                row[f"{label}_lo"] = a["lo"]
                row[f"{label}_hi"] = a["hi"]
                row[f"{label}_p"] = a["p"]
            for label in ("untrusted", "trusted", "spread"):
                gp = cluster_boot_gap(sub, f"{pre}{SIGNALS[label]}",
                                      f"{pre}unweighted", up, n_boot=n_boot)
                for k, v in gp.items():
                    row[f"{label}_{k}"] = v
            rows.append(row)
            print(f"  {'smoothed' if smoothed else 'raw     '} {b:>8} h{h:<2} "
                  f"n {len(sub):>6,}", flush=True)
    return rows


def show(df):
    """One grid per signal: bins down, horizons across, AUC with a marker."""
    for sm in (True, False):
        g = df[df.smoothed == sm]
        if g.empty:
            continue
        print(f"\n{'=' * 100}\n{'SMOOTHED 20 day' if sm else 'RAW, unsmoothed'} "
              f"signals, test window {SPLIT} onward. AUC, * p<0.05, ** p<0.01\n{'=' * 100}")
        for label in SIGNALS:
            print(f"\n  {label}")
            print(f"  {'bin':>8} " + "".join(f"{'h' + str(h):>12}" for h in HORIZONS))
            for b in BIN_LABELS:
                cells = []
                for h in HORIZONS:
                    q = g[(g.bin == b) & (g.horizon == h)]
                    if q.empty:
                        cells.append(f"{'':>12}")
                        continue
                    a, p = q[f"{label}_auc"].iloc[0], q[f"{label}_p"].iloc[0]
                    star = "**" if p < 0.01 else "*" if p < 0.05 else ""
                    cells.append(f"{a:>9.4f}{star:<3}")
                print(f"  {b:>8} " + "".join(cells))
        print("\n  untrusted minus crowd, distance from chance (|AUC-0.5|), "
              "smoothed only" if sm else "")
        if sm:
            print(f"  {'bin':>8} " + "".join(f"{'h' + str(h):>12}" for h in HORIZONS))
            for b in BIN_LABELS:
                cells = []
                for h in HORIZONS:
                    q = g[(g.bin == b) & (g.horizon == h)]
                    if q.empty:
                        cells.append(f"{'':>12}")
                        continue
                    cells.append(f"{q['untrusted_gap_abs'].iloc[0]:>+9.4f}   ")
                print(f"  {b:>8} " + "".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    d = load()
    control_check(d, a.boot)
    rows = run(d, a.boot, smoothed=True) + run(d, a.boot, smoothed=False)
    df = pd.DataFrame(rows)
    ART.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    show(df)
    print(f"\nwrote {OUT}")


def self_test():
    """Plant a trust signal that only works on thin days. The gap must come out
    positive in the thin bins and near zero in the busy ones. Then plant one
    that is the crowd plus noise everywhere, and the gap must be flat."""
    rng = np.random.default_rng(3)
    n_t, n_d = 38, 900
    tickers = [f"T{i:02d}" for i in range(n_t)]
    days = pd.bdate_range("2018-01-01", periods=n_d).strftime("%Y-%m-%d")
    shock = rng.normal(0, .02, (n_t, n_d))
    close = 100 * np.exp(np.cumsum(shock, axis=1))
    d = pd.DataFrame({"ticker": np.repeat(tickers, n_d),
                      "date": np.tile(days, n_t), "close": close.reshape(-1)})
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = d.groupby("ticker", sort=False)
    ret3 = g["close"].shift(-3) / d["close"] - 1
    d["up_3"] = np.where(ret3.isna(), np.nan, (ret3 > 0).astype(float))
    fwd = np.nan_to_num(ret3.to_numpy())
    d["post_count"] = rng.lognormal(3.6, 1.4, len(d))
    d["bin"] = pd.cut(d["post_count"], BINS, labels=BIN_LABELS, right=False)
    thin = (d["post_count"] < 30).to_numpy().astype(float)

    d["unweighted"] = rng.normal(0, 1, len(d))                    # crowd: noise
    d["top"] = fwd * 12 * thin + rng.normal(0, .6, len(d))         # thin-only edge
    d["spread"] = d["unweighted"] + rng.normal(0, .3, len(d))      # crowd + noise
    d["bot"] = d["unweighted"] + rng.normal(0, .3, len(d))
    for c in SIGNALS.values():
        d[f"sm_{c}"] = d[c]

    rows = run(d, n_boot=150, smoothed=False, horizons=[3])
    df = pd.DataFrame(rows).set_index("bin").reindex(BIN_LABELS)
    print(f"\n  {'bin':>8} {'trusted gap':>12} {'spread gap':>11}")
    for b, r in df.iterrows():
        print(f"  {b:>8} {r['trusted_gap_abs']:>+12.4f} {r['spread_gap_abs']:>+11.4f}")
    t_thin = df.loc[["<10", "10-30"], "trusted_gap_abs"].mean()
    t_busy = df.loc[["100-250", "250+"], "trusted_gap_abs"].mean()
    s_all = df["spread_gap_abs"].abs().max()
    assert t_thin > 0.05, "a thin-only trust edge was not detected in the thin bins"
    assert t_thin > t_busy + 0.05, "the thin-only edge did not fall in busy bins"
    assert s_all < 0.03, "a crowd-plus-noise signal produced a gap that is not flat"
    print("\n  PASS: a thin-only edge shows up only in the thin bins, and a "
          "signal that is just the crowd shows no gap anywhere")
    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
