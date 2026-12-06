"""
comparable_metrics.py

Every metric the comparable literature reports, computed on our signals, at the
horizons they use. (advisor redirect: "mimic other papers in the same space")

Why this exists
---------------
Eleven papers in this area were surveyed on 10 September. Not one of them uses
AUC as the headline metric for a trust or expert claim, and TrustLens has so far
reported nothing else. That makes our results incomparable to every paper we
cite, and a committee could reasonably object to that.

The three camps, and what this file computes for each:

    finance/ML     Zhou, MANA-Net, Chaithra
                   accuracy, Information Coefficient, Rank IC, ICIR,
                   annualized return, Sharpe ratio.  None of them run a
                   significance test of any kind.

    econometrics   Kakhbod, Cookson
                   abnormal returns with t-statistics and bootstrapped or
                   double-clustered standard errors.

    forecasting    Himmelstein, Mellers, Budescu, Satopaa
                   Brier score.

    ranking        Bar-Haim, Bouadjenek
                   Precision@k.

Horizons
--------
1, 3, 5, 10 and 20 trading days. We have only ever measured 1 and 3. Kakhbod's
primary specification is 20 days and Bouadjenek find self-labelled sentiment
predictive out to roughly 40. Our horizon, not our weighting, is the thing that
differs most from the literature.

DISCIPLINE, and it matters more here than anywhere else in this project
------------------------------------------------------------------------
This file computes roughly a dozen metrics at five horizons for every arm. That
is a very large surface, and something in it will clear 0.05 on noise alone.

  - The REGISTERED cell is the three day horizon. Every other horizon is
    exploratory and is labelled that way in the output, because the
    pre-registration forbids chasing horizons after a three day failure.
  - Every cell is reported. There is no flag to select a winner, the same rule
    tune.py follows.
  - Rank by whether a change moves the same way across neighbouring horizons,
    never by the single best cell.

Metric notes, so nothing here is a black box
---------------------------------------------
accuracy / balanced accuracy / MCC
    Need a threshold, and a threshold is a free parameter. It is taken as the
    median of the signal on the TRAINING window and applied unchanged to the
    test window, so it cannot be fitted to the answer.

majority baseline
    The accuracy of always predicting "up". Up days are 53 to 59 percent of the
    sample here, so a model can clear a 50 percent null and a 55 percent target
    having learned nothing. Reported beside accuracy every time.

Brier score
    A raw signal is not a probability, so scoring it directly would be
    meaningless. The signal is mapped to a probability by a logistic regression
    fitted on the TRAINING window only, then scored on the test window. That is
    what makes Brier comparable across signals that live on different scales,
    such as a bullish share in [0,1] and a spread centred on zero. Lower is
    better. The reference value is the Brier score of always predicting the
    training base rate, which is also reported.

Information Coefficient
    Zhou's usage, which is the standard quant one: for each date, the
    correlation ACROSS TICKERS between the signal and the forward return. Then
    IC is the mean of those daily numbers and ICIR is that mean divided by its
    standard deviation. It measures whether the signal sorts tickers on a given
    day, which is a different question from whether it sorts days, and the
    literature asks the first one.

Precision@k
    Bar-Haim and Bouadjenek's metric. Each date, rank tickers by the signal and
    measure the fraction of the top k that went up. Reported for k = 1, 3, 5,
    10. The BOTTOM k is reported too, which the source papers do not do, because
    our one solid result is an anti-predictive signal and the bottom of the
    ranking is where that would show.

Long-short return and Sharpe
    Each date, go long the top tercile of tickers by signal and short the bottom
    tercile, equal weighted. For a horizon of h days the position is held h
    days, so h portfolios are open at once and the daily return is their
    average. This is the overlapping-portfolio construction from Jegadeesh and
    Titman. I use it instead of overlapping h-day returns, because those
    would inflate the Sharpe ratio by counting each day's move h times.
    NO TRANSACTION COSTS are applied. A daily-rebalanced long-short book across
    38 tickers would pay a lot of them, so these numbers are an upper bound and
    must be described that way.

Intervals
    Signal metrics use the clustered bootstrap over whole tickers that the rest
    of this project uses, imported from a2_level_vs_spread so the statistics are
    identical everywhere. Portfolio metrics are a time series, where resampling
    tickers makes no sense, so they use a moving-block bootstrap over 20-day
    blocks, which preserves the autocorrelation that would otherwise make the
    Sharpe interval far too narrow.

Usage:
    python comparable_metrics.py --self-test
    python comparable_metrics.py --arm control
    python comparable_metrics.py --all
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a2_level_vs_spread import cluster_boot_auc, auc_only      # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
ART = REPO_ROOT / "artifacts"
OUT = ART / "comparable_metrics.csv"

HORIZONS = [1, 3, 5, 10, 20]
REGISTERED_H = 3
SPLIT = "2020-01-01"
SMOOTH_K = 20
MIN_POSTS = 100
N_BOOT = 1000
BLOCK = 20                 # trading days per bootstrap block
TOP_K = [1, 3, 5, 10]
SEED = 20260911
TRADING_DAYS = 252


# ----------------------------------------------------------------- prices
def load_prices(db=DB_PATH):
    """Close prices for every ticker, from technical_features rather than
    model_features, so forward returns near the end of the signal window are
    still available at a 20 day horizon."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    px = pd.read_sql_query(
        "SELECT ticker, date, close FROM technical_features "
        "ORDER BY ticker, date", con)
    con.close()
    return px


def add_targets(px, horizons=HORIZONS):
    """Forward return and forward direction at each horizon, per ticker."""
    px = px.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = px.groupby("ticker", sort=False)["close"]
    for h in horizons:
        fwd = g.shift(-h)
        px[f"ret_{h}"] = fwd / px["close"] - 1.0
        px[f"up_{h}"] = np.where(px[f"ret_{h}"].isna(), np.nan,
                                 (px[f"ret_{h}"] > 0).astype(float))
    return px


# --------------------------------------------------------------- metrics
def threshold_metrics(sig, y, thr, base_rate):
    """Accuracy, balanced accuracy, MCC at a threshold fixed on training."""
    pred = (sig > thr).astype(int)
    y = y.astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    acc = (tp + tn) / max(1, len(y))
    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    bal = (tpr + tnr) / 2
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = ((tp * tn - fp * fn) / den) if den > 0 else 0.0
    # always predicting the majority class of the TRAINING window
    maj = base_rate if base_rate >= 0.5 else 1 - base_rate
    majority = (y.mean() if base_rate >= 0.5 else 1 - y.mean())
    return dict(accuracy=acc, balanced_acc=bal, mcc=mcc,
                majority_baseline=float(majority))


def fit_calibration(sig_tr, y_tr):
    """Logistic map from signal to probability, fitted on training only.

    Plain Newton steps on a two parameter model. No sklearn dependency, in
    keeping with the rest of this repository."""
    x = np.asarray(sig_tr, float)
    y = np.asarray(y_tr, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 50 or x.std() == 0:
        return 0.0, float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
    mu, sd = x.mean(), x.std()
    z = (x - mu) / sd
    b = np.zeros(2)
    X = np.column_stack([np.ones_like(z), z])
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ b))
        w = np.clip(p * (1 - p), 1e-9, None)
        step = np.linalg.solve((X * w[:, None]).T @ X + 1e-8 * np.eye(2),
                               X.T @ (y - p))
        b = b + step
        if np.max(np.abs(step)) < 1e-9:
            break
    return (mu, sd, b)


def apply_calibration(cal, sig):
    if len(cal) == 2:
        return np.full(len(sig), cal[1])
    mu, sd, b = cal
    z = (np.asarray(sig, float) - mu) / sd
    return 1 / (1 + np.exp(-(b[0] + b[1] * z)))


def brier(p, y):
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def daily_ic(d, sig_col, ret_col, method="pearson"):
    """Cross-sectional correlation per date, Zhou's construction.

    Needs several tickers on a date to mean anything, so dates with fewer than
    five are dropped rather than contributing a noisy or undefined value."""
    out = []
    for day, g in d.groupby("date", sort=True):
        s = g[sig_col]
        r = g[ret_col]
        ok = s.notna() & r.notna()
        if ok.sum() < 5:
            continue
        if s[ok].nunique() < 2 or r[ok].nunique() < 2:
            continue
        a, b = s[ok], r[ok]
        if method == "spearman":
            # Pearson on ranks. pandas routes method="spearman" through scipy,
            # and this repository deliberately carries no scipy dependency
            # (see wilcoxon_test.py, which enumerates its null for the same
            # reason). Ranks with ties averaged give the identical answer.
            a, b = a.rank(method="average"), b.rank(method="average")
        out.append(a.corr(b))
    return np.array(out, float)


def tercile_returns(d, sig_col, ret_col):
    """Mean forward return of the top and bottom tercile, per date.

    Reported because direction metrics and money metrics can disagree, and on
    this data they do: the top tercile goes UP more often while earning LESS,
    because the bottom tercile carries the larger moves. Without these two
    columns a positive AUC beside a negative Sharpe looks like a bug rather
    than the finding it is."""
    top, bot = [], []
    for day, g in d.groupby("date", sort=True):
        g = g[g[sig_col].notna() & g[ret_col].notna()]
        if len(g) < 9:
            continue
        o = g.sort_values(sig_col, ascending=False)
        n = len(o) // 3
        top.append(o[ret_col].iloc[:n].mean())
        bot.append(o[ret_col].iloc[-n:].mean())
    if not top:
        return dict(ret_top_tercile=np.nan, ret_bot_tercile=np.nan,
                    ret_tercile_spread=np.nan)
    t, b = float(np.mean(top)), float(np.mean(bot))
    return dict(ret_top_tercile=t, ret_bot_tercile=b,
                ret_tercile_spread=t - b)


def precision_at_k(d, sig_col, up_col, ks=TOP_K):
    """Per date, rank tickers by signal; the hit rate in the top k and bottom k."""
    top = {k: [] for k in ks}
    bot = {k: [] for k in ks}
    for day, g in d.groupby("date", sort=True):
        g = g[g[sig_col].notna() & g[up_col].notna()]
        if len(g) < max(ks) + 1:
            continue
        o = g.sort_values(sig_col, ascending=False)
        for k in ks:
            top[k].append(o[up_col].iloc[:k].mean())
            bot[k].append(o[up_col].iloc[-k:].mean())
    res = {}
    for k in ks:
        res[f"prec_top{k}"] = float(np.mean(top[k])) if top[k] else np.nan
        res[f"prec_bot{k}"] = float(np.mean(bot[k])) if bot[k] else np.nan
    return res


def long_short_daily(d, sig_col, h):
    """Daily return series of an equal-weight long-short book held h days.

    Overlapping portfolios: a new book is formed at the close of each day and
    held h days, so up to h books are open at once and today's return is their
    average. This is the Jegadeesh and Titman construction. Using overlapping
    h-day returns directly would count each day's move h times and inflate the
    Sharpe ratio.

    TIMING, which is the thing that is easy to get wrong here. ret_1 on date t
    is close(t+1) / close(t) - 1, so a book formed at the close of day t earns
    ret_1[t] over its first day. An earlier version of this function formed the
    book and then started earning from ret_1[t+1], which shifted every book one
    day late and flipped the sign of the result on real data. The h = 1 branch
    of the self-test now pins this down exactly: a one day book must equal the
    plain top-minus-bottom tercile spread computed from ret_1, with no
    tolerance.
    """
    d = d[d[sig_col].notna() & d["ret_1"].notna()]
    days = sorted(d["date"].unique())
    r1 = {(t, dt): r for t, dt, r in zip(d["ticker"], d["date"], d["ret_1"])}
    legs = {}
    for day, g in d.groupby("date", sort=True):
        if len(g) < 9:
            continue
        o = g.sort_values(sig_col, ascending=False)
        n = len(o) // 3
        legs[day] = (list(o["ticker"].iloc[:n]), list(o["ticker"].iloc[-n:]))

    out = []
    for i, day in enumerate(days):
        # books formed on this day and on the previous h-1 days are open, and
        # each of them earns ret_1 of THIS day
        rets = []
        for j in range(max(0, i - h + 1), i + 1):
            lg_sh = legs.get(days[j])
            if lg_sh is None:
                continue
            lg, sh = lg_sh
            lr = [r1[(t, day)] for t in lg if (t, day) in r1]
            sr = [r1[(t, day)] for t in sh if (t, day) in r1]
            if lr and sr:
                rets.append(np.mean(lr) - np.mean(sr))
        if rets:
            out.append((day, float(np.mean(rets))))
    if not out:
        return np.array([]), np.array([])
    dates, rr = zip(*out)
    return np.array(dates), np.array(rr, float)


def sharpe(r):
    if r.size < 20 or r.std(ddof=1) == 0:
        return np.nan
    return float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS))


def ann_return(r):
    if r.size == 0:
        return np.nan
    return float(r.mean() * TRADING_DAYS)


def block_boot(r, stat, n_boot=N_BOOT, block=BLOCK, seed=SEED):
    """Moving-block bootstrap interval for a time series statistic.

    Resampling individual days would destroy the autocorrelation in a
    long-short return series and produce an interval that is far too narrow.
    Blocks of 20 trading days keep it."""
    n = r.size
    if n < block * 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    draws = np.empty(n_boot)
    starts_max = n - block
    for i in range(n_boot):
        st = rng.integers(0, starts_max + 1, nb)
        samp = np.concatenate([r[s:s + block] for s in st])[:n]
        draws[i] = stat(samp)
    return tuple(np.nanpercentile(draws, [2.5, 97.5]))


# ------------------------------------------------------------- evaluation
def evaluate(d, sig_col, label, horizons=HORIZONS, n_boot=N_BOOT):
    """Every metric, every horizon, on one signal. Training fits, test scores."""
    rows = []
    tr = d["date"] < SPLIT
    te = ~tr
    for h in horizons:
        up, ret = f"up_{h}", f"ret_{h}"
        sub_tr = d.loc[tr & d[up].notna() & d[sig_col].notna()]
        sub = d.loc[te & d[up].notna() & d[sig_col].notna()].copy()
        if len(sub) < 200 or len(sub_tr) < 200:
            continue

        thr = float(sub_tr[sig_col].median())
        base = float(sub_tr[up].mean())
        m = threshold_metrics(sub[sig_col].to_numpy(), sub[up].to_numpy(),
                              thr, base)

        a = cluster_boot_auc(sub, sig_col, up, n_boot=n_boot)

        cal = fit_calibration(sub_tr[sig_col], sub_tr[up])
        p = apply_calibration(cal, sub[sig_col])
        b = brier(p, sub[up].to_numpy())
        b_ref = brier(np.full(len(sub), base), sub[up].to_numpy())

        ic = daily_ic(sub, sig_col, ret, "pearson")
        ric = daily_ic(sub, sig_col, ret, "spearman")

        pk = precision_at_k(sub, sig_col, up)
        tc = tercile_returns(sub, sig_col, ret)

        _, lsr = long_short_daily(sub, sig_col, h)
        sh = sharpe(lsr)
        ar = ann_return(lsr)
        sh_lo, sh_hi = block_boot(lsr, sharpe, n_boot=min(n_boot, 500))

        rows.append(dict(
            signal=label, horizon=h,
            registered=(h == REGISTERED_H),
            n=len(sub), n_tickers=sub["ticker"].nunique(),
            auc=a["auc"], auc_lo=a["lo"], auc_hi=a["hi"], auc_p=a["p"],
            **m,
            brier=b, brier_base_rate=b_ref, brier_skill=1 - b / b_ref
            if b_ref else np.nan,
            ic=float(np.nanmean(ic)) if ic.size else np.nan,
            ic_sd=float(np.nanstd(ic, ddof=1)) if ic.size > 1 else np.nan,
            icir=(float(np.nanmean(ic) / np.nanstd(ic, ddof=1))
                  if ic.size > 1 and np.nanstd(ic, ddof=1) > 0 else np.nan),
            rank_ic=float(np.nanmean(ric)) if ric.size else np.nan,
            rank_icir=(float(np.nanmean(ric) / np.nanstd(ric, ddof=1))
                       if ric.size > 1 and np.nanstd(ric, ddof=1) > 0
                       else np.nan),
            n_ic_days=int(ic.size),
            **pk, **tc,
            ls_ann_return=ar, ls_sharpe=sh,
            ls_sharpe_lo=sh_lo, ls_sharpe_hi=sh_hi,
            ls_days=int(lsr.size),
        ))
    return rows


# ------------------------------------------------------------------ arms
ARMS = {
    "control_spread":  ("a3a7_signal_control.csv.gz",  "spread"),
    "crowd":           ("a3a7_signal_control.csv.gz",  "unweighted"),
    "trusted_level":   ("a3a7_signal_control.csv.gz",  "top"),
    # The registered signal is top tier MINUS bottom tier, and the two halves
    # were never tested separately. If the effect lives in the bottom half, the
    # useful move is betting against unreliable authors rather than following
    # reliable ones, which is a different thesis claim. Listed as an open item
    # in the README's "three remaining analyses".
    "untrusted_level": ("a3a7_signal_control.csv.gz",  "bot"),
    "deadband_spread": ("a3a7_signal_deadband.csv.gz", "spread"),
    "shrunk_spread":   ("a3a7_signal_shrunk.csv.gz",   "spread"),
    "both_spread":     ("a3a7_signal_both.csv.gz",     "spread"),
}


def load_arm(fname, which, px):
    p = ART / fname
    if not p.exists():
        sys.exit(f"{p.name} not found. run a3a7_signals.py first.")
    s = pd.read_csv(p, dtype={"date": str})
    s = s[s["min_calls"] == 10].copy()
    s["spread"] = s["signal_top"] - s["signal_bot"]
    s["unweighted"] = s["signal_unweighted"]
    s["top"] = s["signal_top"]
    s["bot"] = s["signal_bot"]
    s = s[["ticker", "date", "post_count", which]]
    d = s.merge(px, on=["ticker", "date"], how="inner")
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    d["sig"] = d.groupby("ticker", sort=False)[which].transform(
        lambda x: x.rolling(SMOOTH_K, min_periods=max(2, SMOOTH_K // 2)).mean())
    return d[d["post_count"] >= MIN_POSTS].reset_index(drop=True)


def show(rows):
    df = pd.DataFrame(rows)
    for lab, g in df.groupby("signal", sort=False):
        print(f"\n{'=' * 108}\n{lab}\n{'=' * 108}")
        print(f"{'h':>3} {'':1} {'AUC':>7}{'p':>7} {'acc':>7}{'maj':>7} "
              f"{'MCC':>7} {'Brier':>7}{'skill':>7} {'IC':>8}{'ICIR':>7} "
              f"{'RankIC':>8} {'P@5':>7}{'Pbot5':>7} "
              f"{'retTop':>8}{'retBot':>8} {'LS ann':>8}{'Sharpe':>7}")
        for _, r in g.iterrows():
            star = "*" if r["registered"] else " "
            print(f"{int(r['horizon']):>3} {star} {r['auc']:>7.4f}{r['auc_p']:>7.3f} "
                  f"{r['accuracy']:>7.4f}{r['majority_baseline']:>7.4f} "
                  f"{r['mcc']:>7.4f} {r['brier']:>7.4f}{r['brier_skill']:>7.4f} "
                  f"{r['ic']:>8.4f}{r['icir']:>7.3f} {r['rank_ic']:>8.4f} "
                  f"{r['prec_top5']:>7.4f}{r['prec_bot5']:>7.4f} "
                  f"{r['ret_top_tercile']:>8.4f}{r['ret_bot_tercile']:>8.4f} "
                  f"{r['ls_ann_return']:>8.3f}{r['ls_sharpe']:>7.3f}")
        print("  * = registered horizon. Every other row is exploratory.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--arm", choices=sorted(ARMS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not (a.arm or a.all):
        ap.error("pass --arm NAME, --all, or --self-test")

    px = add_targets(load_prices())
    todo = sorted(ARMS) if a.all else [a.arm]
    rows = []
    for name in todo:
        fname, which = ARMS[name]
        d = load_arm(fname, which, px)
        print(f"\n{name}: {len(d):,} ticker-days, "
              f"{d['ticker'].nunique()} tickers", flush=True)
        rows += evaluate(d, "sig", name, n_boot=a.boot)
    show(rows)

    ART.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    if a.all or not OUT.exists():
        df.to_csv(OUT, index=False)
    else:
        old = pd.read_csv(OUT)
        old = old[~old["signal"].isin(df["signal"])]
        pd.concat([old, df]).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")


def self_test():
    """Three planted signals with known answers.

    good      built to predict the forward return
    noise     independent of everything
    bad       built to predict it with the WRONG sign

    Every metric must agree on all three, and flipping the sign of `bad` must
    recover `good`-like numbers. The last check matters for this project
    specifically: our one solid result is an anti-predictive signal, so the
    metrics have to register that correctly rather than just reporting it as
    weak.
    """
    rng = np.random.default_rng(11)
    tickers = [f"T{i:02d}" for i in range(38)]
    days = pd.bdate_range("2018-01-01", periods=1400).strftime("%Y-%m-%d")
    n_t, n_d = len(tickers), len(days)

    shock = rng.normal(0, 0.02, (n_t, n_d))
    close = 100 * np.exp(np.cumsum(shock, axis=1))
    px = pd.DataFrame({
        "ticker": np.repeat(tickers, n_d),
        "date": np.tile(days, n_t),
        "close": close.reshape(-1)})
    px = add_targets(px, [1, 3])

    fwd = px["ret_3"].to_numpy()
    fwd_f = np.nan_to_num(fwd)
    px["good"] = fwd_f * 6 + rng.normal(0, 0.35, len(px))
    px["noise"] = rng.normal(0, 1, len(px))
    px["bad"] = -fwd_f * 6 + rng.normal(0, 0.35, len(px))
    px["flipped"] = -px["bad"]
    px["post_count"] = 200

    print(f"{'signal':<10}{'AUC':>9}{'IC':>9}{'RankIC':>9}"
          f"{'P@5':>9}{'Sharpe':>9}{'Brier skill':>13}")
    got = {}
    for s in ("good", "noise", "bad", "flipped"):
        r = evaluate(px.rename(columns={s: "sig"}), "sig", s,
                     horizons=[3], n_boot=200)[0]
        got[s] = r
        print(f"{s:<10}{r['auc']:>9.4f}{r['ic']:>9.4f}{r['rank_ic']:>9.4f}"
              f"{r['prec_top5']:>9.4f}{r['ls_sharpe']:>9.3f}"
              f"{r['brier_skill']:>13.4f}")

    g, n, b, f = got["good"], got["noise"], got["bad"], got["flipped"]
    assert g["auc"] > 0.6 and g["ic"] > 0.1 and g["ls_sharpe"] > 0.5, \
        "the good signal did not register as good"
    assert abs(n["auc"] - 0.5) < 0.03 and abs(n["ic"]) < 0.05, \
        "noise did not register as noise"
    assert b["auc"] < 0.4 and b["ic"] < -0.1 and b["ls_sharpe"] < -0.5, \
        "the anti-predictive signal did not register as anti-predictive"
    assert g["prec_top5"] > n["prec_top5"] > b["prec_top5"], \
        "precision@k is not ordered good > noise > bad"
    assert b["prec_bot5"] > b["prec_top5"], \
        "for an anti-predictive signal the BOTTOM of the ranking should do better"
    assert abs(f["auc"] - g["auc"]) < 0.05 and f["ls_sharpe"] > 0.5, \
        "flipping the sign of the bad signal did not recover performance"
    assert g["brier_skill"] > 0.02 > abs(n["brier_skill"]), \
        "Brier skill did not separate a real signal from noise"
    # The long-short book is the most intricate piece here, so it is pinned
    # against an independent computation. At h = 1 the two are the same
    # quantity and must agree EXACTLY; a loose tolerance here is what let a one
    # day timing error through on an earlier version.
    for s_name in ("good", "bad"):
        one = px.rename(columns={s_name: "sig"})
        one = one[one["ret_1"].notna() & one["sig"].notna()]
        tc1 = tercile_returns(one, "sig", "ret_1")
        _, ls1 = long_short_daily(one, "sig", 1)
        print(f"   {s_name} h=1: tercile spread {tc1['ret_tercile_spread']:+.6f}"
              f"   book {ls1.mean():+.6f}")
        assert abs(ls1.mean() - tc1["ret_tercile_spread"]) < 1e-9, \
            "a one day book is not the same as the one day tercile spread, " \
            "which means the holding period is mistimed"
        # and at h = 3 the sign must still match
        one3 = px.rename(columns={s_name: "sig"})
        one3 = one3[one3["ret_3"].notna() & one3["sig"].notna()]
        tc3 = tercile_returns(one3, "sig", "ret_3")
        _, ls3 = long_short_daily(one3, "sig", 3)
        assert np.sign(ls3.mean()) == np.sign(tc3["ret_tercile_spread"]), \
            "the h=3 book disagrees in sign with the h=3 tercile spread"
    assert not np.isnan(got["good"]["ls_sharpe"]), \
        "h=1 style holding produced no return series"

    print("\n   PASS: every metric agrees on all three planted signals,")
    print("   and flipping the anti-predictive one recovers its performance")
    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
