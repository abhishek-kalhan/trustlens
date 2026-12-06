"""
p3_grid.py  (item P3 of the 17 September plan)

Model x feature x horizon grid on the flat feature extract, walk-forward,
16 rounds (2019-01-01 to 2022-10-01, quarterly), every configuration reported.

Why flat. The trees do not need the 20 day window; they get the day's row plus
explicit lags. Logistic is run the same flat way so the three models see the
same inputs. The LSTM and transformer runs stay in train_lstm.py.

Rows used. A row can be a test or training row only if the same 19 prior
trading days for that ticker are in the extract (the window rule the recorded
runs use), so the test days here are exactly the recorded test days. CONTROL:
the share of up days per horizon must equal share_up in
artifacts/rescore_metrics.csv to four decimals at 1, 3 and 20 days.

Leakage rule. A training row's label must resolve before the cutoff: the row
h trading days later is dated before the cutoff. Lags look backward only. The
scaler (logistic) is fit on training rows only. Market return uses only rows
up to and including the day. The cut-off tuning uses the last 63 training
days of each round as validation (fit on the rest), picks the cut-off that
maximises balanced accuracy there, then the model is refit on all training
rows and the tuned cut-off applied to the test quarter.

Targets.
    up_h     close h trading days ahead strictly higher than today's (the
             recorded convention)
    rel_h    stock's h day return beats the equal-weight mean of the 38 that
             day (C16, market-relative)

Feature sets (arms), all built from columns already in the extract.
    technical        f_ma50 f_ma100 f_volume f_volatility f_rsi f_macd
    crowd_only       signal_unweighted scored_share flag_empty_day (the control)
    crowd_lags       crowd_only + lags 1..5 of signal_unweighted, change, and
                     disagreement (1 - |2 x share - 1|)
    crowd_attention  crowd_only + log_posts + f_volume
    market_only      equal-weight 38 trailing return over 1, 5, 20 days (C17)
    crowd_market     crowd_only + market_only
    untrusted        signal_bot log_n_bot flag_bot_fallback scored_share
                     flag_empty_day
    worst50          bot50_mean flag_short50 scored_share flag_empty_day
    trust_spread     spread_top_bot signal_top signal_bot signal_exp
                     log_n_top log_n_bot flag_top_fallback flag_bot_fallback
    all_trust        crowd_lags + untrusted + worst50 + trust_spread + zhou
    everything       all_trust + technical + market_only + attention + day of
                     week
    everything_lags  everything + lags 1..5 of signal_bot, bot50_mean,
                     spread_top_bot, log_posts

Models.  logistic (standardised, C=1), rf (200 trees, min_samples_leaf 50,
max_features sqrt), lgbm (300 rounds, 15 leaves, lr 0.03, min_child 50),
svm_linear (LinearSVC, standardised, C=0.01), svm_rbf (SVC, RBF kernel,
standardised, C=1, gamma scale), knn (50 neighbours, distance weighted,
standardised). Every model is class-weighted (balanced) except knn, which has
no such option and uses distance weighting instead. Nothing is tuned across
configurations; the grid is the report.

Why these six. Masterson and Marpaung (FLAIRS 2025) compare random forest, SVM,
KNN and a hybrid of the three on one train/test split of four months of news.
The same families are run here walk-forward over 16 quarters, so their table
and ours can be read side by side. The hybrid is not run: every family here
sits within about a point of always-up, and a vote of them cannot land outside
that band, so it would add a rule to pick and no information.

Two mechanical notes on the SVM and KNN arms, both declared rather than tuned.
The SVMs have no predict_proba, so their margin is squashed through a logistic
curve with margin 0 mapped to 0.5. AUC is rank based and cannot change under a
monotone squash, and accuracy at the 0.5 cut-off is then the model's own
decision. The RBF kernel costs about n squared, so its training rows are
subsampled to 8,000 with a fixed seed. This is the only place in the grid where
a model does not see every training row, and the run header says so.

Metrics per round, then averaged: accuracy at 0.5, balanced accuracy,
precision, recall, F1 (up = positive class), AUC, always-up, random coin (seed
0), accuracy and balanced accuracy at the validation-tuned cut-off, plus the
paired count of rounds where the arm's AUC beats crowd_only in the same model.

Usage
    python p3_grid.py --self-test
    python p3_grid.py --horizon 1 --models logistic,rf,lgbm --target up
    python p3_grid.py --horizon 1 --target rel
    python p3_grid.py --horizon 1 --period excovid       # 2020 rows dropped
                                                        # from training
    python p3_grid.py --report                            # tables from the csv
Rows are appended to artifacts/p3_grid.csv (one row per horizon x target x
period x model x arm x round) and predictions to artifacts/p3_pred_*.csv.gz.
"""

import sys
import time
from math import comb
from pathlib import Path

import warnings

import numpy as np
import pandas as pd

warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
EXTRACT = ART / "model_features_fade.csv.gz"
OUT = ART / "p3_grid.csv"
# --extract tierb reads artifacts/model_features_tierb.csv.gz (built by
# p4_tierb_extract.py), writes artifacts/p3_grid_tierb.csv and uses the Tier B
# rounds below. --extract tierb_preclose likewise. The market-only arm is then
# the equal-weight mean of the tickers in that extract.
TIERB_CUTOFFS = ["2024-01-01", "2024-04-01", "2024-07-01", "2024-10-01",
                 "2025-01-01", "2025-04-01", "2025-07-01", "2025-10-01",
                 "2026-01-01", "2026-04-01"]
TIERB_END = "2026-09-01"
WINDOW = 20
VAL_DAYS = 63
SEED = 0
# models whose inputs must be standardised (distance and margin based)
SCALED = {"logistic", "svm_linear", "svm_rbf", "knn"}
# models with no predict_proba: the margin is squashed so that the natural
# decision boundary (margin 0) lands on 0.5. AUC is rank based, so a monotone
# squash cannot change it, and accuracy at 0.5 is then the model's own call.
MARGIN = {"svm_linear", "svm_rbf"}
RBF_MAX = 8000      # training rows for the RBF kernel; see the docstring
KNN_K = 50

CUTOFFS = ["2019-01-01", "2019-04-01", "2019-07-01", "2019-10-01",
           "2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01",
           "2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01",
           "2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01"]
SPAN_END = {c: n for c, n in zip(CUTOFFS, CUTOFFS[1:] + ["2023-01-01"])}

TECH = ["f_ma50", "f_ma100", "f_volume", "f_volatility", "f_rsi", "f_macd"]
CROWD = ["signal_unweighted", "scored_share", "flag_empty_day"]
LAGCOLS = ["signal_unweighted"]
MORE_LAGCOLS = ["signal_bot", "bot50_mean", "spread_top_bot", "log_posts"]
MARKET = ["mkt_ret_1", "mkt_ret_5", "mkt_ret_20"]
UNTRUSTED = ["signal_bot", "log_n_bot", "flag_bot_fallback"]
WORST50 = ["bot50_mean", "flag_short50"]
SPREAD = ["spread_top_bot", "signal_top", "signal_bot", "signal_exp",
          "log_n_top", "log_n_bot", "flag_top_fallback", "flag_bot_fallback"]
ZHOU = ["expert_share", "zhou_signal", "flag_no_expert"]
EMA = ["signal_top_ema", "signal_bot_ema", "spread_ema"]
MOM = ["signal_top_mom", "signal_bot_mom", "spread_mom"]
DOW = ["dow_0", "dow_1", "dow_2", "dow_3", "dow_4"]


def lag_names(cols, k=5):
    return [f"{c}_lag{i}" for c in cols for i in range(1, k + 1)]


CROWD_LAGS = CROWD + lag_names(LAGCOLS) + ["crowd_change", "disagreement"]
ARMS = {
    "technical": TECH,
    "crowd_only": CROWD,
    "crowd_lags": CROWD_LAGS,
    "crowd_attention": CROWD + ["log_posts", "f_volume"],
    "market_only": MARKET,
    "crowd_market": CROWD + MARKET,
    "untrusted": UNTRUSTED + ["scored_share", "flag_empty_day"],
    "worst50": WORST50 + ["scored_share", "flag_empty_day"],
    "trust_spread": SPREAD + ["scored_share", "flag_empty_day"],
    "trust_ema": EMA + ["scored_share", "flag_empty_day"],
    "trust_mom": MOM + ["scored_share", "flag_empty_day"],
    "all_trust": sorted(set(CROWD_LAGS + UNTRUSTED + WORST50 + SPREAD + ZHOU)),
    "everything": sorted(set(CROWD_LAGS + UNTRUSTED + WORST50 + SPREAD + ZHOU
                             + TECH + MARKET + ["log_posts"] + DOW)),
    "everything_lags": sorted(set(CROWD_LAGS + UNTRUSTED + WORST50 + SPREAD
                                  + ZHOU + TECH + MARKET + ["log_posts"] + DOW
                                  + lag_names(MORE_LAGCOLS))),
}


def make_models(names):
    out = {}
    for n in names:
        if n == "logistic":
            out[n] = lambda: LogisticRegression(C=1.0, class_weight="balanced",
                                                max_iter=2000)
        elif n == "rf":
            out[n] = lambda: RandomForestClassifier(
                n_estimators=200, min_samples_leaf=50, max_features="sqrt",
                class_weight="balanced", n_jobs=2, random_state=SEED)
        elif n == "lgbm":
            import lightgbm as lgb
            out[n] = lambda: lgb.LGBMClassifier(
                n_estimators=300, num_leaves=15, learning_rate=0.03,
                min_child_samples=50, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.8, class_weight="balanced",
                random_state=SEED, n_jobs=2, verbose=-1)
        elif n == "svm_linear":
            out[n] = lambda: LinearSVC(C=0.01, class_weight="balanced",
                                       dual="auto", max_iter=5000,
                                       random_state=SEED)
        elif n == "svm_rbf":
            out[n] = lambda: SVC(C=1.0, gamma="scale", kernel="rbf",
                                 class_weight="balanced", cache_size=500,
                                 random_state=SEED)
        elif n == "knn":
            out[n] = lambda: KNeighborsClassifier(n_neighbors=KNN_K,
                                                  weights="distance", n_jobs=2)
        else:
            sys.exit(f"unknown model {n}")
    return out


# ----------------------------------------------------------------- features
def prune_arms(cols):
    """Drop arms that need a column the extract lacks (Zhou columns exist only
    on Tier A; EMA and momentum columns only on extracts from
    p4_tierb_extract.py), and add the author-level trust columns to the wide
    arms when they exist. Reported, never silent."""
    have = set(cols)
    for wide in ("all_trust", "everything", "everything_lags"):
        ARMS[wide] = sorted(set(ARMS[wide]) | ({*EMA, *MOM} & have))
        ARMS[wide] = [c for c in ARMS[wide] if c in have or c in lag_names(LAGCOLS + MORE_LAGCOLS)
                      or c in ("crowd_change", "disagreement") or c in MARKET or c in DOW]
    drop = [a for a, cs in ARMS.items()
            if any(c not in have and c not in lag_names(LAGCOLS + MORE_LAGCOLS)
                   and c not in ("crowd_change", "disagreement") and c not in MARKET
                   and c not in DOW for c in cs)]
    for a in drop:
        print(f"  arm {a} skipped: columns {[c for c in ARMS[a] if c not in have][:3]} "
              f"not in this extract")
        del ARMS[a]


def build_frame(horizons=(1, 3, 5, 10, 20)):
    f = pd.read_csv(EXTRACT, parse_dates=["date"])
    prune_arms(f.columns)
    f = f.sort_values(["ticker", "date"]).reset_index(drop=True)
    cal = np.sort(f.date.unique())
    pos = pd.Series(np.arange(len(cal)), index=cal)
    f["cal"] = pos.loc[f.date].to_numpy()
    tid = f.ticker.to_numpy()
    g = f.groupby("ticker", sort=False)

    # window validity: 19 prior rows, same ticker, consecutive trading days
    k = WINDOW - 1
    valid = np.zeros(len(f), bool)
    calv = f.cal.to_numpy()
    valid[k:] = (tid[k:] == tid[:-k]) & ((calv[k:] - calv[:-k]) == k)
    f["valid"] = valid

    # targets and resolution position
    close = f.close
    ret1 = g.close.pct_change()
    f["ret_1"] = ret1
    mkt1 = f.groupby("date").ret_1.transform("mean")      # equal-weight 38
    f["mkt_ret_1"] = mkt1
    # trailing market returns compounded over the ticker's own calendar rows;
    # every ticker shares the calendar, so this is the same series per date
    # one market series on the calendar, then trailing windows on it
    mser = f.groupby("date").ret_1.mean().reindex(cal).fillna(0.0)
    lg = np.log1p(mser)
    for w in (5, 20):
        f[f"mkt_ret_{w}"] = np.expm1(lg.rolling(w).sum()).reindex(f.date).to_numpy()
    for h in horizons:
        fut = g.close.shift(-h)
        f[f"up_{h}"] = np.where(fut.isna(), np.nan, (fut > close).astype(float))
        stock_r = fut / close - 1
        f[f"stock_r_{h}"] = stock_r
        mkt_r = f.groupby("date")[f"stock_r_{h}"].transform("mean")
        f[f"rel_{h}"] = np.where(stock_r.isna(), np.nan,
                                 (stock_r > mkt_r).astype(float))
        rescal = g.cal.shift(-h)
        f[f"rescal_{h}"] = rescal                      # NaN = never resolves
    # lags, backward only, within ticker
    for c in LAGCOLS + MORE_LAGCOLS:
        for i in range(1, 6):
            f[f"{c}_lag{i}"] = g[c].shift(i)
    f["crowd_change"] = f.signal_unweighted - f.signal_unweighted_lag1
    f["disagreement"] = 1 - (2 * f.signal_unweighted - 1).abs()
    dow = f.date.dt.dayofweek
    for d in range(5):
        f[f"dow_{d}"] = (dow == d).astype(float)
    return f.copy(), cal


# ------------------------------------------------------------------ metrics
def bal_acc(y, p):
    up, dn = y == 1, y == 0
    return 0.5 * ((p[up] == 1).mean() + (p[dn] == 0).mean())


def prf(y, p):
    tp = ((p == 1) & (y == 1)).sum()
    fp = ((p == 1) & (y == 0)).sum()
    fn = ((p == 0) & (y == 1)).sum()
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = (2 * prec * rec / (prec + rec)
          if prec == prec and rec == rec and prec + rec else np.nan)
    return prec, rec, f1


def best_cut(prob, y):
    cands = np.unique(np.quantile(prob, np.linspace(0.05, 0.95, 37)))
    best, bc = -1, 0.5
    for c in cands:
        b = bal_acc(y, (prob >= c).astype(int))
        if b > best:
            best, bc = b, c
    return bc


def score(y, prob, cut_tuned, rng):
    p = (prob >= 0.5).astype(int)
    pt = (prob >= cut_tuned).astype(int)
    prec, rec, f1 = prf(y, p)
    coin = rng.integers(0, 2, len(y))
    return dict(n=len(y), share_up=y.mean(), always_up=y.mean(),
                random=(coin == y).mean(),
                acc=(p == y).mean(), bal=bal_acc(y, p),
                precision=prec, recall=rec, f1=f1,
                auc=roc_auc_score(y, prob) if 0 < y.mean() < 1 else np.nan,
                cut_tuned=cut_tuned, acc_tuned=(pt == y).mean(),
                bal_tuned=bal_acc(y, pt), pred_up_share=p.mean())


def sign_p(k, n):
    lo = min(k, n - k)
    return min(sum(comb(n, i) for i in range(lo + 1)) / 2 ** n * 2, 1.0)


# --------------------------------------------------------------------- run
def fit_predict(model_name, make, Xtr, ytr, Xte):
    m = make()
    if model_name in SCALED:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if model_name == "svm_rbf" and len(Xtr) > RBF_MAX:
        # the RBF kernel costs about n^2; the training rows are subsampled to a
        # fixed cap with a fixed seed, and the cap is reported in the run line
        idx = np.random.default_rng(SEED).choice(len(Xtr), RBF_MAX, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    m.fit(Xtr, ytr)
    if model_name in MARGIN:
        d = m.decision_function(Xte)
        return 1.0 / (1.0 + np.exp(-np.clip(d, -30, 30)))
    return m.predict_proba(Xte)[:, 1]


def run(f, h, target, period, models, arms, tag=""):
    ycol = f"{target}_{h}"
    rows, preds = [], []
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    for ri, cutoff in enumerate(CUTOFFS, 1):
        c, e = pd.Timestamp(cutoff), pd.Timestamp(SPAN_END[cutoff])
        # resolution date position of each row, as a date
        train = (f.valid & (f.date < c) & f[f"rescal_{h}"].notna()
                 & (f[ycol].notna()))
        # training label must resolve before the cutoff
        cpos = np.searchsorted(CAL, np.datetime64(c))
        train &= f[f"rescal_{h}"] < cpos
        if period == "excovid":
            train &= ~((f.date >= "2020-01-01") & (f.date < "2021-01-01"))
        test = f.valid & (f.date >= c) & (f.date < e) & f[ycol].notna()
        itr, ite = np.flatnonzero(train), np.flatnonzero(test)
        if len(ite) == 0:
            continue
        ytr, yte = f[ycol].to_numpy()[itr].astype(int), f[ycol].to_numpy()[ite].astype(int)
        # validation split: last VAL_DAYS trading days of training
        val_start = CAL[max(cpos - VAL_DAYS, 0)]
        is_val = f.date.to_numpy()[itr] >= val_start
        for arm in arms:
            cols = ARMS[arm]
            X = f[cols].to_numpy(float)
            X = np.nan_to_num(X, nan=0.0)
            Xtr, Xte = X[itr], X[ite]
            for mn, make in models.items():
                # cut-off tuned on validation, model refit on all training
                if is_val.sum() > 50 and (~is_val).sum() > 200:
                    pv = fit_predict(mn, make, Xtr[~is_val], ytr[~is_val], Xtr[is_val])
                    cut = best_cut(pv, ytr[is_val])
                else:
                    cut = 0.5
                prob = fit_predict(mn, make, Xtr, ytr, Xte)
                s = score(yte, prob, cut, rng)
                s.update(horizon=h, target=target, period=period, model=mn,
                         arm=arm, round=ri, cutoff=cutoff, n_train=len(itr),
                         n_features=len(cols))
                rows.append(s)
                preds.append(pd.DataFrame(dict(
                    horizon=h, target=target, period=period, model=mn, arm=arm,
                    round=ri, ticker=f.ticker.to_numpy()[ite],
                    date=f.date.to_numpy()[ite], y_true=yte, prob=prob)))
        print(f"  round {ri:>2} {cutoff} train {len(itr):>6} test {len(ite):>5} "
              f"{time.time() - t0:6.0f}s", flush=True)
    res = pd.DataFrame(rows)
    return res, pd.concat(preds, ignore_index=True)


def control_check(res, h):
    rm = ART / "rescore_metrics.csv"
    if not rm.exists() or h not in (1, 3, 20):
        print(f"  control: no recorded share_up for {h} days, skipped")
        return
    rec = pd.read_csv(rm)
    rec = rec[(rec.horizon == h) & (rec.model == "logistic")
              & (rec.arm == "crowd_only")].share_up.iloc[0]
    q = res[(res.model == res.model.iloc[0]) & (res.arm == res.arm.iloc[0])]
    here = q.share_up.mean()
    ok = abs(here - rec) < 5e-4
    print(f"  CONTROL share of up days, {h} days: recorded {rec:.4f}, here "
          f"{here:.4f}  {'ok' if ok else 'FAIL'}")
    if not ok:
        sys.exit("control check failed: test rows differ from the recorded runs")


def summarise(res):
    """Per configuration: mean over rounds, plus paired wins against crowd_only."""
    keys = ["horizon", "target", "period", "model", "arm"]
    met = ["share_up", "always_up", "random", "acc", "bal", "precision",
           "recall", "f1", "auc", "acc_tuned", "bal_tuned", "pred_up_share"]
    m = res.groupby(keys)[met].mean().reset_index()
    m["rounds"] = res.groupby(keys).size().values
    m["acc_minus_always_up"] = m.acc - m.always_up
    m["acc_tuned_minus_always_up"] = m.acc_tuned - m.always_up
    m["rounds_auc_above_half"] = res.assign(a=res.auc > 0.5).groupby(keys).a.sum().values
    m["rounds_bal_above_half"] = res.assign(a=res.bal > 0.5).groupby(keys).a.sum().values
    wins, ps, gaps = [], [], []
    for _, r in m.iterrows():
        a = res[(res.horizon == r.horizon) & (res.target == r.target) & (res.period == r.period)
                & (res.model == r.model) & (res.arm == r.arm)].set_index("round").auc
        b = res[(res.horizon == r.horizon) & (res.target == r.target) & (res.period == r.period)
                & (res.model == r.model) & (res.arm == "crowd_only")].set_index("round").auc
        pair = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna()
        w = int((pair.a > pair.b).sum())
        wins.append(w); ps.append(sign_p(w, len(pair))); gaps.append(float((pair.a - pair.b).mean()))
    m["auc_gap_vs_crowd"], m["wins_vs_crowd"], m["sign_p_vs_crowd"] = gaps, wins, ps
    return m


def report(m):
    pd.set_option("display.width", 200)
    for (h, t, per), q in m.groupby(["horizon", "target", "period"]):
        print(f"\n{'=' * 118}\n{h} day{'s' if h > 1 else ''}, target {t}, period {per}, "
              f"{int(q.rounds.max())} rounds, always-up {q.always_up.iloc[0]:.1%}, "
              f"random {q.random.mean():.1%}\n{'=' * 118}")
        print(f"  {'model':<12}{'arm':<17}{'acc':>7}{'vs alw':>8}{'bal':>7}{'prec':>7}"
              f"{'rec':>7}{'F1':>7}{'AUC':>8}{'>0.5':>6}{'acc tun':>9}{'bal tun':>9}"
              f"{'vs crowd':>10}{'wins':>6}{'p':>7}")
        for _, r in q.sort_values(["model", "arm"]).iterrows():
            print(f"  {r.model:<12}{r.arm:<17}{r.acc:>7.1%}{r.acc_minus_always_up:>+8.1%}"
                  f"{r.bal:>7.1%}{r.precision:>7.1%}{r.recall:>7.1%}{r.f1:>7.3f}"
                  f"{r.auc:>8.4f}{int(r.rounds_auc_above_half):>3}/{int(r.rounds)}"
                  f"{r.acc_tuned:>9.1%}{r.bal_tuned:>9.1%}{r.auc_gap_vs_crowd:>+10.4f}"
                  f"{int(r.wins_vs_crowd):>3}/{int(r.rounds)}{r.sign_p_vs_crowd:>7.3f}")


# --------------------------------------------------------------- self test
def self_test(f, models):
    """Planted signal: a copy of the 1 day label with 20% of rows flipped must
    score AUC above 0.75 (0.8 is the ceiling with 20% flipped) in every model on one round; the same feature with the
    label shuffled must sit within 0.05 of 0.5. Checks the leak rule too: a
    training row dated before the cutoff whose label resolves after it must be
    excluded."""
    rng = np.random.default_rng(1)
    y = f["up_1"].to_numpy()
    flip = rng.random(len(y)) < 0.2
    f["planted"] = np.where(flip, 1 - y, y)
    f["planted"] = f.planted.fillna(0.5)
    ARMS["planted"] = ["planted"]
    global CUTOFFS
    saved = CUTOFFS
    CUTOFFS = ["2021-01-01"]
    res, _ = run(f, 1, "up", "all", models, ["planted"])
    for _, r in res.iterrows():
        assert r.auc > 0.75, f"planted signal not learned by {r.model}: {r.auc}"
    f["planted"] = rng.permutation(f.planted.to_numpy())
    res, _ = run(f, 1, "up", "all", models, ["planted"])
    for _, r in res.iterrows():
        assert abs(r.auc - 0.5) < 0.05, f"shuffled signal scored {r.auc} in {r.model}"
    # leak rule: no training row resolves at or after the cutoff
    c = pd.Timestamp("2021-01-01"); cpos = np.searchsorted(CAL, np.datetime64(c))
    for h in (1, 3, 5, 10, 20):
        tr = f.valid & (f.date < c) & f[f"rescal_{h}"].notna() & (f[f"rescal_{h}"] < cpos)
        assert (f.loc[tr, "date"].max() < c), "leak"
        assert (CAL[f.loc[tr, f"rescal_{h}"].astype(int).max()] < np.datetime64(c)), "leak"
        # up_h agrees with stock_r_h sign
        ok = f[f"up_{h}"].notna()
        assert ((f.loc[ok, f"stock_r_{h}"] > 0).astype(float) == f.loc[ok, f"up_{h}"]).all()
    # lags are backward: lag1 on row i equals the column on row i-1, same ticker
    g = f.groupby("ticker").signal_unweighted.shift(1)
    assert np.allclose(g.fillna(-9), f.signal_unweighted_lag1.fillna(-9))
    # market return is one value per date
    assert (f.groupby("date").mkt_ret_5.nunique(dropna=True) <= 1).all()
    CUTOFFS = saved
    del ARMS["planted"]
    print("self-test passed: planted signal learned, shuffled at chance, no "
          "training label resolves after its cutoff, lags backward, market "
          "return one value per day")


def main():
    global CAL, EXTRACT, OUT, CUTOFFS, SPAN_END
    args = sys.argv[1:]
    tag = ""
    for i, a in enumerate(args):
        if a == "--extract":
            tag = args[i + 1]
    if tag:
        EXTRACT = ART / f"model_features_{tag}.csv.gz"
        OUT = ART / f"p3_grid_{tag}.csv"
        CUTOFFS = TIERB_CUTOFFS
        SPAN_END = {c: n for c, n in zip(CUTOFFS, CUTOFFS[1:] + [TIERB_END])}
        print(f"extract {EXTRACT.name}, {len(CUTOFFS)} rounds {CUTOFFS[0]} to "
              f"{CUTOFFS[-1]}, output {OUT.name}")
    if "--report" in args:
        res = pd.read_csv(OUT)
        m = summarise(res)
        sp = OUT.with_name(OUT.stem + "_summary.csv")
        m.to_csv(sp, index=False)
        report(m)
        print(f"\nwrote {sp}")
        return
    f, CAL = build_frame()
    mods = "logistic,rf,lgbm"
    arms = list(ARMS)
    h, target, period = 1, "up", "all"
    for i, a in enumerate(args):
        if a == "--horizon": h = int(args[i + 1])
        if a == "--models": mods = args[i + 1]
        if a == "--arms": arms = args[i + 1].split(",")
        if a == "--target": target = args[i + 1]
        if a == "--period": period = args[i + 1]
    models = make_models(mods.split(","))
    if "--self-test" in args:
        self_test(f, models)
        return
    print(f"P3 grid: {h} days, target {target}, period {period}, models "
          f"{list(models)}, arms {arms}, {len(CUTOFFS)} rounds", flush=True)
    if "svm_rbf" in models:
        print(f"  note: svm_rbf trains on at most {RBF_MAX:,} rows per round "
              f"(fixed seed {SEED}); every other model sees all of them")
    res, preds = run(f, h, target, period, models, arms)
    if target == "up" and not tag:
        control_check(res, h)
    elif tag:
        print(f"  control: share_up check is for the Tier A extract; here the "
              f"always-up column is the check ({res.share_up.mean():.4f})")
    else:
        print("  control: share_up check applies to the up target only; the rel "
              "target's test rows are the same rows (same valid mask)")
    key = ["horizon", "target", "period", "model", "arm"]
    if OUT.exists():
        old = pd.read_csv(OUT)
        old = old.merge(res[key].drop_duplicates(), on=key, how="left", indicator=True)
        old = old[old._merge == "left_only"].drop(columns="_merge")
        res = pd.concat([old, res], ignore_index=True)
    res.to_csv(OUT, index=False)
    ptag = f"p3_pred_{tag + '_' if tag else ''}h{h}_{target}_{period}_{'-'.join(models)}.csv.gz"
    if (ART / ptag).exists():
        # arm chunks of the same run land in one file; a re-run of an arm
        # replaces its rows
        oldp = pd.read_csv(ART / ptag)
        oldp = oldp[~oldp.arm.isin(preds.arm.unique())]
        preds = pd.concat([oldp, preds], ignore_index=True)
    preds.to_csv(ART / ptag, index=False)
    report(summarise(res[(res.horizon == h) & (res.target == target) & (res.period == period)]))
    print(f"\nwrote {OUT} and {ART / ptag}")


if __name__ == "__main__":
    main()
