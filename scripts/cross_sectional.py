"""
cross_sectional.py

Cross sectional ranking evaluation. Milestone 8, exploratory.

EXPLORATORY. This is not a registered analysis. It was written after the
2020 to 2022 test quarters had been scored and the registered H2 result was
known to be null. It cannot change that verdict and does not try to. Every run
appends itself to artifacts/attempt_log.csv so the count of attempts is a fact
on disk rather than something remembered at write up time.

Why this analysis exists
------------------------
The registered evaluation asks a per ticker time series question: will THIS
stock close up tomorrow. The closest prior work, "Unleashing the Power of
Expert Opinion from Social Media for Stock Prediction" (arXiv:2504.10078),
asks a different and easier one: on a given day, rank every stock and go long
the best and short the worst. Their headline metrics are IC, rank IC, ICIR,
annualised return and Sharpe, and their accuracy figures are pooled across the
whole universe.

Comparing our per ticker direction result to their cross sectional ranking
result is not like for like. A signal can rank stocks against each other well
while calling absolute direction badly, because ranking is unaffected by a
market wide move that ruins every direction call. The 2020 to 2022 window is
full of exactly those days.

So this measures our signal the way the prior work measures theirs. The point
is comparability with the literature, not a second chance at H2.

What is reported, always together
---------------------------------
Both windows, training and test, and both signals, the trust spread and the
plain unweighted crowd average. Nothing here selects a winner: every signal
and both windows print every time.

Significance is reported two ways on purpose.

  naive t     treats each day's IC as independent. This is roughly what the
              prior work's presentation implies, and it is optimistic, because
              daily ICs are autocorrelated.
  block boot  resamples whole calendar months with replacement, which keeps
              the autocorrelation inside a block instead of pretending it is
              not there.

Where those two disagree, the block bootstrap is the one to believe, and the
disagreement is itself worth reporting.

Known limitation, inherited not introduced
------------------------------------------
The archive carries post dates with no intraday timestamp, so a post dated
day t may have been written after that day's close. The registered pipeline
already has this property and this analysis keeps the same convention, signal
on day t against the close to close return from t to t+h, so the two remain
comparable. It is a caveat on both, and it belongs in the limitations section.

Usage:
    python cross_sectional.py
    python cross_sectional.py --horizons 1,3
    python cross_sectional.py --self-test
"""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
EXTRACT = REPO_ROOT / "artifacts" / "model_features.csv.gz"
ATTEMPT_LOG = REPO_ROOT / "artifacts" / "attempt_log.csv"
OUT = REPO_ROOT / "artifacts" / "cross_sectional.csv"

DEFAULT_MIN_CALLS = 10
WINDOWS = [("training (pre 2020)", "0000-00-00", "2020-01-01"),
           ("test quarters      ", "2020-01-01", "2023-01-01")]
SIGNALS = ["spread_top_bot", "signal_unweighted"]

# The momentum control, and why it is not optional.
#
# The archive carries post dates with no intraday timestamp, so a post dated
# day t may have been written after that day's close, once the day's move was
# already visible. If bullish posting simply follows the day's rise, then any
# cross sectional "signal" is short term momentum wearing a sentiment costume.
#
# Measured on the test window the cross sectional correlation between
# signal_unweighted and the same day return is +0.159, so the contamination is
# real but partial. Every signal is therefore ALSO reported after the same day
# move has been projected out of it, cross sectionally, day by day. The
# controlled row is printed next to the raw one so the raw number cannot be
# read on its own.
CONTROL = "ret_same"
DEFAULT_HORIZONS = [1, 3]
# 10 percent of 38 tickers is under 4 names a side, which is too thin to read.
# Both are reported, neither is selected.
PORTFOLIO_FRACTIONS = [0.20, 0.10]
N_BOOT = 2000
SEED = 20260906
MIN_NAMES = 20          # a day with fewer names is not a usable cross section


def load(min_calls=DEFAULT_MIN_CALLS, horizons=DEFAULT_HORIZONS):
    if not EXTRACT.exists():
        sys.exit(f"{EXTRACT} not found. Rebuild it with:\n"
                 f"    python scripts/build_sequences.py --export")
    cols = ["ticker", "date", "min_calls", "close"] + SIGNALS
    df = pd.read_csv(EXTRACT, usecols=cols, dtype={"date": str})
    df = df[df["min_calls"] == min_calls].sort_values(["ticker", "date"])
    g = df.groupby("ticker", sort=False)["close"]
    # the move ON the post day, the thing the signal might merely be echoing
    df[CONTROL] = df["close"] / g.shift(1) - 1.0
    for h in horizons:
        # close to close return, the target the prior work predicts. Direction
        # throws away magnitude; ranking needs the magnitude back.
        df[f"ret_{h}"] = g.shift(-h) / df["close"] - 1.0
    return df.reset_index(drop=True)


def _spearman(a, b):
    """Rank correlation, computed as Pearson on ranks so the script needs no
    scipy. Ties get average ranks, which is the standard convention and what
    pandas would have done."""
    ra = pd.Series(a).rank().to_numpy()
    rb = pd.Series(b).rank().to_numpy()
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def residualise(df, signal):
    """Project the same day move out of the signal, within each day's cross
    section. What survives is the part of the signal that is not simply an
    echo of the move that had already happened when the post was written."""
    out = []
    for _, x in df.groupby("date", sort=True):
        x = x.dropna(subset=[signal, CONTROL]).copy()
        if len(x) < MIN_NAMES:
            continue
        a, b = x[CONTROL].to_numpy(), x[signal].to_numpy()
        if a.std() == 0:
            x[signal + "_ctl"] = b
        else:
            x[signal + "_ctl"] = b - np.polyfit(a, b, 1)[0] * a
        out.append(x)
    return pd.concat(out) if out else df.assign(**{signal + "_ctl": np.nan})


def daily_stats(df, signal, h, fractions):
    """One row per trading day: the cross sectional IC and the long short
    return for that day."""
    out = []
    for day, g in df.groupby("date", sort=True):
        g = g.dropna(subset=[signal, f"ret_{h}"])
        if len(g) < MIN_NAMES or g[signal].nunique() < 3:
            continue
        s, r = g[signal].to_numpy(), g[f"ret_{h}"].to_numpy()
        rec = {"date": day, "n": len(g),
               "ic": float(np.corrcoef(s, r)[0, 1]),
               "rank_ic": _spearman(s, r)}
        order = np.argsort(s)
        for f in fractions:
            k = max(1, int(round(len(g) * f)))
            bot = r[order[:k]].mean()
            top = r[order[-k:]].mean()
            rec[f"ls_{int(f*100)}"] = float(top - bot)
            rec[f"k_{int(f*100)}"] = k
        out.append(rec)
    return pd.DataFrame(out)


def block_boot(series, dates, n_boot=N_BOOT, seed=SEED):
    """Resample whole calendar months with replacement. Daily values are
    autocorrelated, so months are the block, not days."""
    months = pd.Series(dates).str.slice(0, 7).to_numpy()
    blocks = [series[months == m] for m in np.unique(months)]
    blocks = [b for b in blocks if len(b)]
    if len(blocks) < 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    k = len(blocks)
    means = np.empty(n_boot)
    for i in range(n_boot):
        pick = [blocks[j] for j in rng.integers(0, k, k)]
        means[i] = np.concatenate(pick).mean()
    return tuple(np.percentile(means, [2.5, 97.5]))


def summarise(daily, fractions, n_boot):
    ic = daily["ic"].to_numpy()
    ric = daily["rank_ic"].to_numpy()
    dates = daily["date"].to_numpy()
    n = len(daily)
    rec = {
        "days": n,
        "mean_ic": ic.mean(),
        "mean_rank_ic": ric.mean(),
        # ICIR is the prior work's headline stability metric: mean IC over its
        # own volatility
        "icir": ic.mean() / ic.std(ddof=1) if ic.std(ddof=1) > 0 else np.nan,
        "t_naive": ic.mean() / (ic.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan,
    }
    lo, hi = block_boot(ic, dates, n_boot)
    rec["ic_lo"], rec["ic_hi"] = lo, hi
    rec["ic_significant"] = bool(not (lo <= 0 <= hi)) if np.isfinite(lo) else False
    for f in fractions:
        tag = int(f * 100)
        ls = daily[f"ls_{tag}"].to_numpy()
        rec[f"ls{tag}_daily_bps"] = ls.mean() * 1e4
        rec[f"ls{tag}_sharpe"] = (ls.mean() / ls.std(ddof=1) * np.sqrt(252)
                                  if ls.std(ddof=1) > 0 else np.nan)
        llo, lhi = block_boot(ls, dates, n_boot)
        rec[f"ls{tag}_lo_bps"], rec[f"ls{tag}_hi_bps"] = llo * 1e4, lhi * 1e4
        rec[f"ls{tag}_significant"] = bool(not (llo <= 0 <= lhi))
        rec[f"ls{tag}_names"] = int(daily[f"k_{tag}"].median())
    return rec


def log_attempt(rows):
    """Append this run to the attempt register. Item 0 of the Milestone 8
    exploration list: the number of things tried is a fact on disk, not
    something reconstructed later."""
    ATTEMPT_LOG.parent.mkdir(exist_ok=True)
    entry = pd.DataFrame([{
        "run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "script": "cross_sectional.py",
        "status": "EXPLORATORY",
        "question": "does the trust spread rank stocks cross sectionally, "
                    "the way arXiv:2504.10078 evaluates",
        "windows": "training and test, both always reported",
        "signals": ", ".join(SIGNALS),
        "n_results": len(rows),
        "any_significant_block_boot": bool(
            any(r.get("ic_significant") for r in rows)),
    }])
    entry.to_csv(ATTEMPT_LOG, mode="a", index=False,
                 header=not ATTEMPT_LOG.exists())
    print(f"\nattempt appended to {ATTEMPT_LOG.relative_to(REPO_ROOT)}")


def run(horizons, min_calls, n_boot, fractions):
    print("=" * 78)
    print("EXPLORATORY ANALYSIS, NOT A REGISTERED RESULT")
    print("=" * 78)
    print("Written after the test quarters were scored and the registered H2")
    print("result was known to be null. It does not change that verdict. It")
    print("measures our signal the way the closest prior work measures theirs,")
    print("so the comparison to the literature is like for like.")
    print()
    print("Prior work (arXiv:2504.10078) predicts the next day return ratio and")
    print("evaluates a cross sectional long short book, pooled, with no")
    print("significance test reported. Ranking survives market wide moves that")
    print("ruin an absolute direction call, so it is a genuinely easier task.\n")

    df = load(min_calls, horizons)
    rows = []
    for h in horizons:
        for label, start, end in WINDOWS:
            w = df[(df["date"] >= start) & (df["date"] < end)]
            for sig in SIGNALS:
                daily = daily_stats(w, sig, h, fractions)
                if daily.empty:
                    continue
                rows.append(dict(horizon=h, window=label.strip(), signal=sig,
                                 **summarise(daily, fractions, n_boot)))
                # and the same signal with the same day move removed, always,
                # so the uncontrolled number never stands alone
                ctl = residualise(w, sig)
                dctl = daily_stats(ctl, sig + "_ctl", h, fractions)
                if not dctl.empty:
                    rows.append(dict(horizon=h, window=label.strip(),
                                     signal=sig + " [momentum removed]",
                                     **summarise(dctl, fractions, n_boot)))
            # momentum on its own, as the yardstick both must beat
            dmom = daily_stats(w, CONTROL, h, fractions)
            if not dmom.empty:
                rows.append(dict(horizon=h, window=label.strip(),
                                 signal="same-day move only",
                                 **summarise(dmom, fractions, n_boot)))

    res = pd.DataFrame(rows)

    for h in horizons:
        print(f"--- {h} day horizon, information coefficient " + "-" * 30)
        print(f"{'window':<20}{'signal':<32}{'mean IC':>9}{'rank IC':>9}"
              f"{'ICIR':>8}{'naive t':>9}{'month-block 95%':>22}   verdict")
        for _, r in res[res["horizon"] == h].iterrows():
            v = "SIGNIFICANT" if r["ic_significant"] else "not proven"
            print(f"{r['window']:<20}{r['signal']:<32}{r['mean_ic']:>+9.4f}"
                  f"{r['mean_rank_ic']:>+9.4f}{r['icir']:>8.3f}"
                  f"{r['t_naive']:>+9.2f}   "
                  f"[{r['ic_lo']:>+8.5f}, {r['ic_hi']:>+8.5f}]   {v}")
        print()

        for f in fractions:
            tag = int(f * 100)
            names = int(res[f"ls{tag}_names"].iloc[0])
            print(f"--- {h} day horizon, long short top/bottom {tag}% "
                  f"({names} names a side), GROSS " + "-" * 8)
            print(f"{'window':<20}{'signal':<32}{'bps/day':>9}{'Sharpe':>9}"
                  f"{'month-block 95% bps':>24}   verdict")
            for _, r in res[res["horizon"] == h].iterrows():
                v = "SIGNIFICANT" if r[f"ls{tag}_significant"] else "not proven"
                print(f"{r['window']:<20}{r['signal']:<32}"
                      f"{r[f'ls{tag}_daily_bps']:>+9.2f}"
                      f"{r[f'ls{tag}_sharpe']:>+9.2f}   "
                      f"[{r[f'ls{tag}_lo_bps']:>+9.2f}, "
                      f"{r[f'ls{tag}_hi_bps']:>+8.2f}]   {v}")
            print()

    print("Returns are GROSS. A daily rebalanced long short book turns over")
    print("most of itself every day, so costs are material and any figure here")
    print("is an upper bound. No cost assumption is invented for you.")
    print()
    print("Any signal must beat the 'same-day move only' row to be sentiment")
    print("rather than momentum, and its [momentum removed] row is the honest")
    print("version. A 3 day Sharpe is NOT comparable to a 1 day Sharpe here:")
    print("consecutive 3 day returns overlap by two days, which understates")
    print("their volatility and inflates the ratio.")
    print()
    print("Read naive t against the month-block interval. Where they disagree,")
    print("believe the block bootstrap: daily ICs are autocorrelated and the")
    print("naive t pretends they are not. That disagreement is itself a")
    print("reportable finding about how this literature evaluates.")

    OUT.parent.mkdir(exist_ok=True)
    res.to_csv(OUT, index=False)
    print(f"\nevery window and signal written to {OUT.relative_to(REPO_ROOT)} "
          f"({len(res)} rows, none omitted)")
    log_attempt(rows)
    return res


def self_test():
    """Synthetic. A planted ranking signal must be found, noise must not."""
    rng = np.random.default_rng(0)
    tickers = [f"TK{i:02d}" for i in range(30)]
    rows = []
    for d in range(300):
        date = f"2019-{1 + d // 25:02d}-{1 + d % 25:02d}"
        for t in tickers:
            r = rng.normal(0, 0.02)
            rows.append(dict(ticker=t, date=date, close=100.0,
                             # informative: signal tracks the return
                             spread_top_bot=r * 40 + rng.normal(0, 0.4),
                             signal_unweighted=rng.random(),
                             ret_1=r, ret_3=r))
    df = pd.DataFrame(rows)

    good = daily_stats(df, "spread_top_bot", 1, [0.20])
    noise = daily_stats(df, "signal_unweighted", 1, [0.20])
    assert len(good) == 300, f"lost days: {len(good)}"

    g = summarise(good, [0.20], n_boot=300)
    n = summarise(noise, [0.20], n_boot=300)
    assert g["mean_ic"] > 0.3, f"planted ranking signal not found ({g['mean_ic']})"
    assert g["ic_significant"], "planted signal not significant"
    assert abs(n["mean_ic"]) < 0.1, f"noise looks informative ({n['mean_ic']})"
    assert not n["ic_significant"], "noise came out significant"
    assert g["ls20_daily_bps"] > 0, "planted signal has no long short return"
    assert g["ls20_names"] == 6, f"20% of 30 names should be 6, got {g['ls20_names']}"

    # a day with too few names must be dropped, not scored on 3 stocks
    thin = df[df["ticker"].isin(tickers[:5])]
    assert daily_stats(thin, "spread_top_bot", 1, [0.20]).empty, \
        "a cross section below MIN_NAMES was scored anyway"

    print(f"self-test passed: planted ranking signal found "
          f"(IC {g['mean_ic']:+.3f}, significant), noise not "
          f"(IC {n['mean_ic']:+.3f}), thin cross sections dropped, "
          f"{g['ls20_names']} names a side at 20%")


def main():
    ap = argparse.ArgumentParser(description="cross sectional ranking evaluation")
    ap.add_argument("--horizons", default=",".join(map(str, DEFAULT_HORIZONS)))
    ap.add_argument("--min-calls", type=int, default=DEFAULT_MIN_CALLS)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    run([int(x) for x in a.horizons.split(",")], a.min_calls, a.boot,
        PORTFOLIO_FRACTIONS)


if __name__ == "__main__":
    main()
