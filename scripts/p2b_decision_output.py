"""p2b_decision_output.py

P2b: the trading-signal output. Turns the existing walk-forward probabilities
into a buy / sell / no-call decision and reports how often the system calls and
how often it is right when it does, then what an equal-weight book of the
called days earns against the equal-weight benchmark after factors.

This is the output format Masterson and Marpaung (FLAIRS 2025) report, applied
to our data with walk-forward discipline instead of one split. No model is
retrained: everything runs on the prediction files p3_grid.py already wrote.

Two ways of setting the confidence band, both reported (standing rule 7):

  insample     within each round, rank the test rows by distance from the cut
               and keep the most confident share. Matches the P2 selective
               machinery from 17 September, so the numbers are comparable, but
               the threshold uses the test round's own distribution.
  walkforward  the threshold is the matching quantile of round r-1's distances,
               applied to round r. Round 1 is dropped. This is the version that
               could actually have been traded.

Every accuracy is reported beside always-up on the same called rows, and the
money side is measured against the equal-weight benchmark after Fama-French
five factors with Newey-West errors (standing rules 1, 3 and 8).

Usage:
  python p2b_decision_output.py --self-test
  python p2b_decision_output.py --control
  python p2b_decision_output.py --calls
  python p2b_decision_output.py --money
  python p2b_decision_output.py --report
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
DATA = ROOT / "data"
FF5 = DATA / "F-F_Research_Data_5_Factors_2x3_daily.csv"
PRICES = ART / "_p2b_prices_tierb.csv"

CUT = 0.5
COVERAGES = [1.00, 0.50, 0.30, 0.20, 0.10]
BANDS = ["insample", "walkforward"]
NW_LAGS = 5
TRADING_DAYS = 252
CONTROL_TOL = 1e-6

# the cells the money side runs on: the two surviving cells plus their controls
MONEY_ARMS = ["market_only", "crowd_market", "crowd_only", "trust_spread"]
MONEY_MODELS = ["logistic", "svm_linear"]

PRED = {
    ("tierb", 1): "p3_pred_tierb_h1_up_all_logistic-rf-lgbm-svm_linear-knn.csv.gz",
    ("tierb", 3): "p3_pred_tierb_h3_up_all_logistic-rf-lgbm-svm_linear-knn.csv.gz",
    ("tierb", 20): "p3_pred_tierb_h20_up_all_logistic-rf-lgbm-svm_linear-knn.csv.gz",
    ("tierb_preclose", 1): "p3_pred_tierb_preclose_h1_up_all_logistic-rf-lgbm-svm_linear-knn.csv.gz",
    ("tierb_preclose", 3): "p3_pred_tierb_preclose_h3_up_all_logistic-rf-lgbm-svm_linear-knn.csv.gz",
    ("tierb_preclose", 20): "p3_pred_tierb_preclose_h20_up_all_logistic-rf-lgbm-svm_linear-knn.csv.gz",
}
GRID = {"tierb": "p3_grid_tierb.csv", "tierb_preclose": "p3_grid_tierb_preclose.csv"}

HEADLINE = [
    ("tierb_preclose", 3, "logistic", "crowd_market", "A10, the 3-day social cell"),
    ("tierb_preclose", 3, "svm_linear", "crowd_market", "A10, linear SVM agrees"),
    ("tierb_preclose", 3, "logistic", "crowd_only", "A10 control, crowd alone"),
    ("tierb_preclose", 20, "logistic", "market_only", "A9, the market's own move"),
    ("tierb_preclose", 20, "svm_linear", "market_only", "A9, linear SVM agrees"),
    ("tierb_preclose", 20, "logistic", "crowd_only", "A9 control, crowd alone"),
    ("tierb_preclose", 1, "logistic", "crowd_market", "next day, the best 1-day cell"),
]


def load_pred(extract, horizon):
    path = ART / PRED[(extract, horizon)]
    if not path.exists():
        sys.exit(f"missing {path}")
    d = pd.read_csv(path)
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    return d


def auc_score(y, s):
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = pd.Series(s).rank(method="average").to_numpy()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def control_check():
    """Recompute per-round AUC and always-up from the prediction files and match
    them against the figures p3_grid.py recorded. Nothing else runs until this
    passes (standing rule 6)."""
    worst = 0.0
    checked = 0
    for extract in GRID:
        grid = pd.read_csv(ART / GRID[extract])
        for horizon in (1, 3, 20):
            if (extract, horizon) not in PRED:
                continue
            pred = load_pred(extract, horizon)
            g = grid[(grid.horizon == horizon) & (grid.target == "up") & (grid.period == "all")]
            keys = ["model", "arm", "round"]
            mine = (pred.groupby(keys)
                    .apply(lambda d: pd.Series({"auc": auc_score(d.y_true, d.prob),
                                                "always_up": d.y_true.mean(),
                                                "n": len(d)}), include_groups=False)
                    .reset_index())
            j = mine.merge(g[keys + ["auc", "always_up", "n"]], on=keys,
                           suffixes=("_mine", "_rec"))
            if j.empty:
                sys.exit(f"control FAIL: no rows matched for {extract} h{horizon}")
            for col in ("auc", "always_up", "n"):
                gap = (j[f"{col}_mine"] - j[f"{col}_rec"]).abs().max()
                worst = max(worst, float(gap) if col != "n" else 0.0)
                if col == "n" and gap > 0:
                    sys.exit(f"control FAIL: row counts differ for {extract} h{horizon}")
                if col != "n" and gap > CONTROL_TOL:
                    bad = j.loc[(j[f"{col}_mine"] - j[f"{col}_rec"]).abs().idxmax()]
                    sys.exit(f"control FAIL on {col}, {extract} h{horizon}: "
                             f"{bad.model} {bad.arm} round {bad['round']} "
                             f"mine {bad[f'{col}_mine']:.6f} recorded {bad[f'{col}_rec']:.6f}")
            checked += len(j)
    print(f"control passed: {checked} round-cells reproduce the recorded AUC and "
          f"always-up from the prediction files, worst gap {worst:.2e}")


def call_metrics(sub, thresh):
    """One round, one coverage. Rows within `thresh` of the cut get no call."""
    dist = (sub.prob - CUT).abs().to_numpy()
    keep = dist >= thresh
    n = len(sub)
    out = {"n_rows": n, "n_called": int(keep.sum()), "coverage": keep.mean()}
    if keep.sum() == 0:
        return out
    y = sub.y_true.to_numpy()[keep]
    up = sub.prob.to_numpy()[keep] > CUT
    out["always_up_called"] = float(y.mean())
    out["acc_called"] = float((up == (y == 1)).mean())
    out["n_up_calls"] = int(up.sum())
    out["n_down_calls"] = int((~up).sum())
    if up.sum() > 0:
        out["precision_up"] = float(y[up].mean())
        out["edge_up"] = out["precision_up"] - out["always_up_called"]
        out["recall_up"] = float(y[up].sum() / y.sum()) if y.sum() > 0 else np.nan
    if (~up).sum() > 0:
        out["precision_down"] = float(1.0 - y[~up].mean())
        out["edge_down"] = out["precision_down"] - (1.0 - out["always_up_called"])
    if "precision_up" in out and out.get("recall_up") not in (None, np.nan):
        p, r = out["precision_up"], out["recall_up"]
        out["f1_up"] = 2 * p * r / (p + r) if (p + r) > 0 else np.nan
    return out


def thresholds(sub_by_round, band, cov):
    """The distance threshold to apply in each round, under one band rule."""
    if cov >= 1.0:
        return {r: 0.0 for r in sub_by_round}
    q = 1.0 - cov
    if band == "insample":
        return {r: float(np.quantile((d.prob - CUT).abs(), q))
                for r, d in sub_by_round.items()}
    rounds = sorted(sub_by_round)
    out = {}
    for i, r in enumerate(rounds):
        if i == 0:
            continue
        prev = sub_by_round[rounds[i - 1]]
        out[r] = float(np.quantile((prev.prob - CUT).abs(), q))
    return out


def run_calls():
    control_check()
    rows = []
    for extract in GRID:
        for horizon in (1, 3, 20):
            pred = load_pred(extract, horizon)
            for (model, arm), cell in pred.groupby(["model", "arm"]):
                by_round = {r: d for r, d in cell.groupby("round")}
                for band in BANDS:
                    for cov in COVERAGES:
                        th = thresholds(by_round, band, cov)
                        per = [call_metrics(by_round[r], t) for r, t in th.items()]
                        per = [p for p in per if p.get("n_called", 0) > 0]
                        if not per:
                            continue
                        agg = {"extract": extract, "horizon": horizon, "model": model,
                               "arm": arm, "band": band, "coverage_target": cov,
                               "rounds": len(per)}
                        for k in ("coverage", "always_up_called", "acc_called",
                                  "precision_up", "edge_up", "recall_up", "f1_up",
                                  "precision_down", "edge_down"):
                            vals = [p[k] for p in per if k in p and not pd.isna(p[k])]
                            agg[k] = float(np.mean(vals)) if vals else np.nan
                            agg[f"{k}_rounds"] = len(vals)
                        for k, base in (("edge_up", 0.0), ("edge_down", 0.0)):
                            vals = [p[k] for p in per if k in p and not pd.isna(p[k])]
                            agg[f"{k}_won"] = int(sum(v > base for v in vals))
                        agg["n_called"] = int(np.sum([p["n_called"] for p in per]))
                        agg["n_up_calls"] = int(np.sum([p.get("n_up_calls", 0) for p in per]))
                        agg["n_down_calls"] = int(np.sum([p.get("n_down_calls", 0) for p in per]))
                        rows.append(agg)
    out = pd.DataFrame(rows)
    dest = ART / "p2b_calls.csv"
    out.to_csv(dest, index=False)
    print(f"wrote {dest}: {len(out)} configurations "
          f"({out.groupby(['extract','horizon']).ngroups} extract-horizons, "
          f"{out.arm.nunique()} arms, {out.model.nunique()} models, "
          f"{len(BANDS)} band rules, {len(COVERAGES)} coverage levels)")
    return out


def read_french(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            if re.match(r"^\d{8},", line):
                rows.append(line.strip().split(","))
    df = pd.DataFrame(rows)
    df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    df = df.set_index(0).apply(pd.to_numeric) / 100.0
    df.columns = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    return df


def nw_ols(y, X, lags=NW_LAGS):
    X = np.column_stack([np.ones(len(y)), X])
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    return b, b / np.sqrt(np.diag(V))


def load_returns():
    px = pd.read_csv(PRICES)
    px["date"] = pd.to_datetime(px["date"]).dt.strftime("%Y-%m-%d")
    px = px.sort_values(["ticker", "date"])
    # a book formed at the close of t earns close[t+1]/close[t] - 1, the c12 convention
    px["ret_1"] = px.groupby("ticker", sort=False)["close"].shift(-1) / px["close"] - 1
    return px[["ticker", "date", "ret_1"]].dropna()


def book_returns(calls, ret, horizon, window=None):
    """Overlapping equal-weight book, Jegadeesh and Titman: a position opened at
    the close of t is held for `horizon` days, so each day averages every
    position still open. calls carries ticker, date and side (+1 or -1).

    If `window` is given, the series covers every date in it, and days with no
    open position return NaN so the caller can fill them (cash for a long-only
    book, zero for a self-financing long-short one). Without the fill a
    long-only book is scored only on the days it chose to be invested, which
    silently conditions on the timing decision being right."""
    r = {(t, d): v for t, d, v in zip(ret.ticker, ret.date, ret.ret_1)}
    dates = sorted(ret.date.unique())
    idx = {d: i for i, d in enumerate(dates)}
    held = {}
    for t, d, side in zip(calls.ticker, calls.date, calls.side):
        i = idx.get(d)
        if i is None:
            continue
        for k in range(i, min(i + horizon, len(dates))):
            held.setdefault(dates[k], []).append((t, side))
    out = {}
    for d, pos in held.items():
        vals = [side * r[(t, d)] for t, side in pos if (t, d) in r]
        if vals:
            out[d] = float(np.mean(vals))
    s = pd.Series(out, dtype=float).sort_index()
    if window is not None:
        s = s.reindex(sorted(window))
    return s


def run_money():
    calls_tbl = pd.read_csv(ART / "p2b_calls.csv") if (ART / "p2b_calls.csv").exists() else None
    if calls_tbl is None:
        sys.exit("run --calls first")
    ret = load_returns()
    bench = ret.groupby("date")["ret_1"].mean().sort_index()
    ff = read_french(FF5)
    # ALIGNMENT: book index t carries the return earned over t to t+1, French
    # stores day t's own return at t, so the factors shift back one day (c14).
    ff = ff.shift(-1).dropna()
    fac = [c for c in ff.columns if c != "RF"]

    rows = []
    for extract in GRID:
        for horizon in (1, 3, 20):
            pred = load_pred(extract, horizon)
            for model in MONEY_MODELS:
                for arm in MONEY_ARMS:
                    cell = pred[(pred.model == model) & (pred.arm == arm)]
                    if cell.empty:
                        continue
                    by_round = {r: d for r, d in cell.groupby("round")}
                    for band in BANDS:
                        for cov in COVERAGES:
                            th = thresholds(by_round, band, cov)
                            picks = []
                            for r, t in th.items():
                                d = by_round[r]
                                keep = (d.prob - CUT).abs() >= t
                                k = d[keep]
                                picks.append(pd.DataFrame(
                                    {"ticker": k.ticker, "date": k.date,
                                     "side": np.where(k.prob > CUT, 1, -1)}))
                            if not picks:
                                continue
                            allc = pd.concat(picks, ignore_index=True)
                            # the evaluation window is every trading day spanned by
                            # this cell's test rows, so an out-of-market day counts
                            win = [d for d in ret.date.unique()
                                   if allc.date.min() <= d <= allc.date.max()]
                            for leg in ("long_only", "long_short"):
                                c = allc[allc.side > 0] if leg == "long_only" else allc
                                if len(c) < 30:
                                    continue
                                raw = book_returns(c, ret, horizon, window=win)
                                invested = raw.notna()
                                j = pd.concat([raw.rename("book_raw"), bench.rename("bench")],
                                              axis=1).join(ff, how="inner")
                                j = j[j["bench"].notna() & j["RF"].notna()]
                                if j.empty:
                                    continue
                                inv = j["book_raw"].notna()
                                # out of the market: cash for long-only, flat for long-short
                                j["book"] = j["book_raw"].fillna(j["RF"] if leg == "long_only" else 0.0)
                                if len(j) < 100:
                                    continue
                                X = j[fac].to_numpy()
                                mkt = j["bench"].to_numpy() - j["RF"].to_numpy()
                                y = (j["book"].to_numpy() - j["RF"].to_numpy()
                                     if leg == "long_only" else j["book"].to_numpy())
                                coef, tstat = nw_ols(y, X)
                                # a book that holds the benchmark whenever it is invested
                                # makes no selection, only a timing call. Say so instead of
                                # reporting a degenerate selection regression.
                                same = bool(np.allclose(
                                    j.loc[inv, "book_raw"], j.loc[inv, "bench"], atol=1e-12))
                                # vs-benchmark only for long-only books, as in C14: a
                                # self-financing long-short book is an absolute-return
                                # book and is not trying to beat a long benchmark, so
                                # differencing it against one invites a misreading.
                                bd = td = None
                                if leg == "long_only":
                                    diff = y - mkt
                                    if not np.allclose(diff, 0.0, atol=1e-15):
                                        bd, td = nw_ols(diff, X)
                                rows.append({
                                    "extract": extract, "horizon": horizon, "model": model,
                                    "arm": arm, "band": band, "coverage_target": cov,
                                    "leg": leg, "days": len(j), "days_invested": int(inv.sum()),
                                    "invested_share": float(inv.mean()), "n_positions": len(c),
                                    "holds_benchmark": same,
                                    "ret_ann": float(j["book"].mean() * TRADING_DAYS),
                                    "bench_ann": float(j["bench"].mean() * TRADING_DAYS),
                                    "vol_ann": float(j["book"].std() * np.sqrt(TRADING_DAYS)),
                                    "alpha_ann": float(coef[0] * TRADING_DAYS),
                                    "alpha_t": float(tstat[0]),
                                    "beta_mkt": float(coef[1]),
                                    "alpha_vs_bench_ann": float(bd[0] * TRADING_DAYS) if bd is not None else np.nan,
                                    "alpha_vs_bench_t": float(td[0]) if td is not None else np.nan,
                                })
    out = pd.DataFrame(rows)
    dest = ART / "p2b_money.csv"
    out.to_csv(dest, index=False)
    print(f"wrote {dest}: {len(out)} book-configurations. Benchmark is the "
          f"equal-weight 8 Tier B tickers, daily rebalanced, {len(bench)} days, "
          f"{bench.mean() * TRADING_DAYS:+.1%}/yr.")
    return out


def report():
    calls = pd.read_csv(ART / "p2b_calls.csv")
    print("")
    print("P2b DECISION OUTPUT. Precision on calls, with always-up on the same called rows beside it.")
    print("edge_up is precision on up-calls minus always-up on those rows. edge_down is precision on")
    print("down-calls minus always-down on those rows. Rounds won counts rounds with a positive edge.")
    for extract, horizon, model, arm, label in HEADLINE:
        for band in BANDS:
            sub = calls[(calls.extract == extract) & (calls.horizon == horizon)
                        & (calls.model == model) & (calls.arm == arm)
                        & (calls.band == band)].sort_values("coverage_target", ascending=False)
            if sub.empty:
                continue
            print("")
            print(f"{extract} h{horizon} {model} {arm}   band {band}   [{label}]")
            print(f"  {'cov':>6} {'called':>7} {'up':>6} {'prec_up':>8} {'base':>7} "
                  f"{'edge':>7} {'won':>6} {'down':>6} {'prec_dn':>8} {'base':>7} {'edge':>7} {'won':>6}")
            for _, r in sub.iterrows():
                print(f"  {r.coverage:>6.1%} {int(r.n_called):>7} {int(r.n_up_calls):>6} "
                      f"{r.precision_up:>8.3f} {r.always_up_called:>7.3f} {r.edge_up:>+7.3f} "
                      f"{int(r.edge_up_won):>3}/{int(r.edge_up_rounds):<2} "
                      f"{int(r.n_down_calls):>6} {r.precision_down:>8.3f} "
                      f"{1 - r.always_up_called:>7.3f} {r.edge_down:>+7.3f} "
                      f"{int(r.edge_down_won):>3}/{int(r.edge_down_rounds):<2}")

    print("")
    print("Best cells by up-call edge, walkforward band, coverage at or below 30 percent,")
    print("at least 8 contributing rounds, every configuration still in p2b_calls.csv:")
    w = calls[(calls.band == "walkforward") & (calls.coverage_target <= 0.30)
              & (calls.edge_up_rounds >= 8)].nlargest(12, "edge_up")
    for _, r in w.iterrows():
        print(f"  {r.extract:16s} h{int(r.horizon):<3d} {r.model:11s} {r.arm:16s} "
              f"cov {r.coverage:>5.1%} prec_up {r.precision_up:.3f} base {r.always_up_called:.3f} "
              f"edge {r.edge_up:+.3f} won {int(r.edge_up_won)}/{int(r.edge_up_rounds)}")

    if (ART / "p2b_money.csv").exists():
        money = pd.read_csv(ART / "p2b_money.csv")
        print("")
        print("MONEY SIDE. Long-only books in excess of RF, long-short as is. Alpha against the")
        print("Fama-French five factors, Newey-West 5 lags. For a long-only book the column that")
        print("matters is the last pair, alpha against the equal-weight 8, because the universe")
        print("carries alpha of its own. A long-short book is self-financing so it has no")
        print("vs-benchmark column (n/a); a long-only book that holds the benchmark itself")
        print("whenever it is invested is marked 'timing only' for the same reason.")
        for extract, horizon, model, arm, label in HEADLINE:
            sub = money[(money.extract == extract) & (money.horizon == horizon)
                        & (money.model == model) & (money.arm == arm)
                        & (money.band == "walkforward")]
            if sub.empty:
                continue
            print("")
            print(f"{extract} h{horizon} {model} {arm}   [{label}]")
            print(f"  {'leg':>11} {'cov':>6} {'in mkt':>7} {'ret/yr':>8} {'bench':>8} "
                  f"{'alpha/yr':>9} {'t':>6} {'beta':>6} {'vs bench/yr':>12} {'t':>6}")
            for _, r in sub.sort_values(["leg", "coverage_target"], ascending=[True, False]).iterrows():
                if pd.notna(r.alpha_vs_bench_ann):
                    vs = f"{r.alpha_vs_bench_ann:>+12.1%} {r.alpha_vs_bench_t:>6.2f}"
                elif r.leg == "long_short":
                    vs = f"{'n/a':>12} {'':>6}"
                else:
                    vs = f"{'timing only':>12} {'':>6}"
                print(f"  {r.leg:>11} {r.coverage_target:>6.0%} {r.invested_share:>7.0%} "
                      f"{r.ret_ann:>+8.1%} {r.bench_ann:>+8.1%} {r.alpha_ann:>+9.1%} "
                      f"{r.alpha_t:>6.2f} {r.beta_mkt:>6.2f} {vs}")
            if bool(sub.holds_benchmark.any()):
                print("  note: this book holds the equal-weight benchmark itself whenever it is "
                      "invested, because the arm's features are market-wide and give all 8 tickers "
                      "the same probability. Its only decision is in or out, so there is no "
                      "selection alpha to measure, only timing.")
        print("")
        print("The long-short book is NOT dollar-neutral: it is long every up-call and short every")
        print("down-call, equal weight across whatever is open, so its net exposure is whatever the")
        print("calls imply and its beta is reported beside it. It is the buy/sell output traded")
        print("literally, not a market-neutral construction.")
        print("")
        print("Books meeting the C14 reading rule. Long-only needs alpha t > 2 AND vs-bench t > 2;")
        print("long-short is self-financing so its own alpha t > 2 is the test:")
        hit = money[((money.leg == "long_only") & (money.alpha_t > 2) & (money.alpha_vs_bench_t > 2))
                    | ((money.leg == "long_short") & (money.alpha_t > 2))]
        if hit.empty:
            print("  none")
        else:
            for _, r in hit.sort_values(["extract", "horizon"]).iterrows():
                vs = (f", vs bench {r.alpha_vs_bench_ann:+.1%} t {r.alpha_vs_bench_t:.2f}"
                      if pd.notna(r.alpha_vs_bench_t) else "")
                print(f"  {r.extract} h{int(r.horizon)} {r.model} {r.arm} {r.leg} "
                      f"{r.band} cov {r.coverage_target:.0%}: alpha {r.alpha_ann:+.1%} "
                      f"t {r.alpha_t:.2f}{vs}")
            print("")
            n_all = int((hit.extract == "tierb").sum())
            n_pre = int((hit.extract == "tierb_preclose").sum())
            print(f"  Of these, {n_all} are on the all-posts extract and {n_pre} on the pre-close "
                  f"extract. Horizons: " +
                  ", ".join(f"h{h} {int((hit.horizon == h).sum())}" for h in (1, 3, 20)))


def self_test():
    rng = np.random.default_rng(5)
    # a probability that is right 70 percent of the time above the cut must show
    # precision near 0.70 on up-calls, and the no-call band must cut coverage
    n = 4000
    y = rng.integers(0, 2, n)
    prob = np.where(y == 1, rng.uniform(0.5, 1.0, n), rng.uniform(0.0, 0.5, n))
    flip = rng.random(n) < 0.30
    prob = np.where(flip, 1 - prob, prob)
    sub = pd.DataFrame({"y_true": y, "prob": prob})
    m = call_metrics(sub, 0.0)
    assert abs(m["coverage"] - 1.0) < 1e-9
    assert 0.66 < m["precision_up"] < 0.74, m["precision_up"]
    assert 0.66 < m["precision_down"] < 0.74, m["precision_down"]
    m50 = call_metrics(sub, float(np.quantile((sub.prob - CUT).abs(), 0.5)))
    assert 0.45 < m50["coverage"] < 0.55, m50["coverage"]
    assert m50["precision_up"] >= m["precision_up"] - 0.02
    print(f"call metrics recover a planted 70 percent signal: precision_up "
          f"{m['precision_up']:.3f}, precision_down {m['precision_down']:.3f}, "
          f"coverage at the median band {m50['coverage']:.2f}")

    # a pure coin flip must show no edge at any coverage
    y2 = rng.integers(0, 2, n)
    p2 = rng.uniform(0, 1, n)
    s2 = pd.DataFrame({"y_true": y2, "prob": p2})
    for cov in (1.0, 0.3, 0.1):
        t = 0.0 if cov >= 1 else float(np.quantile((s2.prob - CUT).abs(), 1 - cov))
        mm = call_metrics(s2, t)
        assert abs(mm["edge_up"]) < 0.08, (cov, mm["edge_up"])
    print("a coin flip shows no edge at 100, 30 or 10 percent coverage")

    # walkforward bands must drop round 1 and use only the prior round
    by_round = {r: pd.DataFrame({"y_true": rng.integers(0, 2, 200),
                                 "prob": rng.uniform(0, 1, 200)}) for r in range(1, 6)}
    th = thresholds(by_round, "walkforward", 0.2)
    assert 1 not in th and sorted(th) == [2, 3, 4, 5]
    assert sorted(thresholds(by_round, "insample", 0.2)) == [1, 2, 3, 4, 5]
    print("band rules behave: walkforward drops round 1, insample keeps every round")

    # the factor regression must recover a planted alpha and a planted beta
    X = rng.normal(0, 0.01, (800, 5))
    y3 = 0.0005 + 0.5 * X[:, 0] + rng.normal(0, 0.002, 800)
    b, t = nw_ols(y3, X)
    assert abs(b[0] - 0.0005) < 0.0002 and abs(b[1] - 0.5) < 0.05 and t[0] > 3
    y4 = 1.2 * X[:, 0] + rng.normal(0, 0.002, 800)
    b, t = nw_ols(y4, X)
    assert abs(b[0]) < 0.0002 and abs(t[0]) < 2.5
    print("factor regression recovers a planted alpha and rejects pure beta")

    # the overlapping book must hold a position for exactly `horizon` days
    dates = [f"2024-01-{d:02d}" for d in range(2, 12)]
    ret = pd.DataFrame({"ticker": "AAA", "date": dates, "ret_1": 0.01})
    calls = pd.DataFrame({"ticker": ["AAA"], "date": [dates[0]], "side": [1]})
    b3 = book_returns(calls, ret, 3)
    assert len(b3) == 3 and np.allclose(b3.to_numpy(), 0.01), b3
    two = pd.DataFrame({"ticker": ["AAA", "AAA"], "date": [dates[0], dates[1]], "side": [1, -1]})
    b2 = book_returns(two, ret, 3)
    assert abs(b2.iloc[0] - 0.01) < 1e-12 and abs(b2.iloc[1] - 0.0) < 1e-12
    bw = book_returns(calls, ret, 3, window=dates)
    assert len(bw) == len(dates) and bw.notna().sum() == 3 and bw.iloc[5:].isna().all(), bw
    print("overlapping book holds for exactly the horizon, averages open positions, "
          "and over a window leaves the out-of-market days empty to be filled")
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--control", action="store_true")
    ap.add_argument("--calls", action="store_true")
    ap.add_argument("--money", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if a.control:
        return control_check()
    if a.calls:
        run_calls()
    if a.money:
        run_money()
    if a.report:
        report()
    if not any([a.calls, a.money, a.report]):
        print("nothing to do, see --help")


if __name__ == "__main__":
    sys.exit(main())
