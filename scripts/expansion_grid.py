"""Walk-forward model grid on the 854-stock universe.

One pooled model per round, trained on rows resolved before the cutoff and
tested on the next quarter (16 rounds, 2019-2022).

Arms: technical, market_only, crowd_only, crowd_market, trust_spread,
      untrusted, crowd_market_spread, everything
Models: logistic, random forest, linear SVM, LightGBM (if installed)
Cells: power300 and thin; horizons 1, 3 and 20 days

Metrics per round, then averaged: accuracy, balanced accuracy, precision,
recall, F1, MCC, AUC, always-up, best constant, and accuracy at a cut tuned
on the previous round.

Check: the raw spread's 1-day AUC on power300 must match 0.5138 within 0.002.

Usage:
    python scripts/expansion_grid.py
    python scripts/expansion_grid.py --models logistic --cells power300
"""

import argparse
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "artifacts"
DB = REPO / "trustlens_expansion.db"
CUTOFFS = pd.date_range("2019-01-01", "2022-10-01", freq="QS")
CONTROL_SPREAD_1D = 0.5138

ARMS = {
    "technical": ["r_ma50", "r_ma100", "volatility_20d", "rsi_s", "macd_s"],
    "market_only": ["mkt_1", "mkt_5", "mkt_20"],
    "crowd_only": ["bull_share", "scored_share", "log_posts"],
    "crowd_market": ["bull_share", "scored_share", "log_posts", "mkt_1", "mkt_5", "mkt_20"],
    "trust_spread": ["spread", "top_share", "bot_share", "w_share", "log_top", "log_bot"],
    "crowd_market_spread": ["bull_share", "scored_share", "log_posts", "mkt_1", "mkt_5",
                            "mkt_20", "spread", "top_share", "bot_share", "w_share",
                            "log_top", "log_bot"],
}
ARMS["trusted_only"] = ["top_share", "log_top", "scored_share", "log_posts"]
ARMS["untrusted"] = ["bot_share", "log_bot", "scored_share", "log_posts"]
ARMS["everything"] = sorted(set(sum(ARMS.values(), [])))


def build_panel():
    conn = sqlite3.connect(f"file:{DB}?mode=ro&immutable=1", uri=True)
    px = pd.read_sql_query(
        "SELECT ticker, date, close, volume, ma_50, ma_100, volatility_20d, rsi_14, "
        "macd_hist FROM technical_features WHERE date >= '2018-06-01'",
        conn, parse_dates=["date"]).sort_values(["ticker", "date"])
    g = px.groupby("ticker", sort=False)
    px["ret1"] = g.close.pct_change()
    for h in (1, 3, 20):
        fut = g.close.shift(-h)
        px[f"up_{h}"] = (fut > px.close).astype(float).where(fut.notna())
        px[f"rescal_{h}"] = g.date.shift(-h)
    px["r_ma50"] = px.close / px.ma_50 - 1
    px["r_ma100"] = px.close / px.ma_100 - 1
    px["rsi_s"] = px.rsi_14 / 100 - 0.5
    px["macd_s"] = px.macd_hist / px.close
    mkt = px.groupby("date").ret1.mean().rename("m1")
    lg = np.log1p(mkt)
    mk = pd.DataFrame({"mkt_1": mkt,
                       "mkt_5": np.expm1(lg.rolling(5).sum()),
                       "mkt_20": np.expm1(lg.rolling(20).sum())})
    px = px.merge(mk, left_on="date", right_index=True, how="left")
    sig = pd.read_csv(ART / "expansion_signals.csv.gz", parse_dates=["d", "cutoff"])
    sig["spread"] = sig.top_share - sig.bot_share
    sig["log_posts"] = np.log1p(sig.post_count)
    sig["log_top"] = np.log1p(sig.top_n)
    sig["log_bot"] = np.log1p(sig.bot_n)
    p = px.merge(sig.rename(columns={"d": "date"}), on=["ticker", "date"], how="inner")
    return p


def metrics(y, prob, cut):
    call = (prob > cut).astype(float)
    tp = ((call == 1) & (y == 1)).sum(); fp = ((call == 1) & (y == 0)).sum()
    fn = ((call == 0) & (y == 1)).sum(); tn = ((call == 0) & (y == 0)).sum()
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else np.nan
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    up = y.mean()
    return dict(acc=(call == y).mean(),
                bal=0.5 * (((call == 1) & (y == 1)).sum() / max(y.sum(), 1)
                           + ((call == 0) & (y == 0)).sum() / max((1 - y).sum(), 1)),
                precision=prec, recall=rec, f1=f1,
                mcc=((tp * tn - fp * fn) / den) if den else np.nan,
                auc=roc_auc_score(y, prob), always_up=up,
                best_const=max(up, 1 - up))


def make(name):
    if name == "logistic":
        return LogisticRegression(max_iter=2000, class_weight="balanced")
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, min_samples_leaf=50,
                                      max_features="sqrt", class_weight="balanced",
                                      n_jobs=-1, random_state=0)
    if name == "svm_linear":
        return LinearSVC(C=0.01, class_weight="balanced")
    if name == "lgbm":
        import lightgbm as lgb
        return lgb.LGBMClassifier(n_estimators=300, num_leaves=15, learning_rate=0.03,
                                  min_child_samples=50, class_weight="balanced",
                                  random_state=0, verbosity=-1)
    raise ValueError(name)


def prob_of(mdl, X):
    if hasattr(mdl, "predict_proba"):
        return mdl.predict_proba(X)[:, 1]
    m = mdl.decision_function(X)
    return 1 / (1 + np.exp(-m))


def run_cell(p, cell_name, tickers, models, horizons):
    df = p[p.ticker.isin(tickers)]
    rows = []
    for h in horizons:
        y = f"up_{h}"
        prev_probs = {}
        for ci, c in enumerate(CUTOFFS):
            e = c + pd.offsets.QuarterBegin(startingMonth=1)
            for arm, cols in ARMS.items():
                base = df.dropna(subset=cols + [y])
                tr = base[(base.date < c) & (base[f"rescal_{h}"] < c)]
                te = base[(base.date >= c) & (base.date < e)]
                if len(te) < 200 or len(tr) < 2000 or te[y].nunique() < 2:
                    continue
                Xtr, Xte = tr[cols].to_numpy(float), te[cols].to_numpy(float)
                for mn in models:
                    t0 = time.time()
                    sc = StandardScaler().fit(Xtr)
                    mdl = make(mn)
                    mdl.fit(sc.transform(Xtr), tr[y].astype(int))
                    prob = prob_of(mdl, sc.transform(Xte))
                    cut = prev_probs.get((arm, mn), 0.5)
                    m = metrics(te[y].to_numpy(), prob, 0.5)
                    m_t = metrics(te[y].to_numpy(), prob, cut)
                    prev_probs[(arm, mn)] = float(np.median(prob))
                    m.update(acc_tuned=m_t["acc"], bal_tuned=m_t["bal"],
                             cell=cell_name, horizon=h, arm=arm, model=mn,
                             round=str(c.date()), n_test=len(te),
                             secs=round(time.time() - t0, 1))
                    rows.append(m)
            print(f"  {cell_name} {h}d round {ci+1}/16 done", flush=True)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="logistic,rf,svm_linear,lgbm")
    ap.add_argument("--cells", default="power300,thin")
    ap.add_argument("--horizons", default="1,3,20")
    args = ap.parse_args()
    models = args.models.split(",")
    try:
        make("lgbm")
    except Exception:
        if "lgbm" in models:
            models.remove("lgbm")
            print("lightgbm not installed, skipped")
    horizons = [int(h) for h in args.horizons.split(",")]

    p = build_panel()
    power = {t.strip() for t in open(ART / "expansion_power300.txt")}
    thin = {t.strip() for t in open(ART / "expansion_thin_band.txt")}

    ctl = p[p.ticker.isin(power)].dropna(subset=["spread", "up_1"])
    aucs = [roc_auc_score(g.up_1, g.spread) for _, g in ctl.groupby("cutoff")
            if g.up_1.nunique() == 2]
    m = float(np.mean(aucs))
    print(f"control: raw spread 1d on power300: {m:.4f} (recorded {CONTROL_SPREAD_1D})")
    if abs(m - CONTROL_SPREAD_1D) > 0.002:
        sys.exit("control failed")

    out = []
    cells = {"power300": power, "thin": thin}
    for name in args.cells.split(","):
        out.append(run_cell(p, name, cells[name], models, horizons))
    res = pd.concat(out, ignore_index=True)
    res.to_csv(ART / "expansion_grid.csv", index=False)
    keys = ["cell", "horizon", "arm", "model"]
    mets = ["acc", "bal", "precision", "recall", "f1", "mcc", "auc",
            "always_up", "best_const", "acc_tuned", "bal_tuned"]
    summ = res.groupby(keys)[mets].mean().round(4)
    summ["rounds_auc_above"] = res[res.auc > 0.5].groupby(keys).size()
    summ = summ.reset_index()
    summ.to_csv(ART / "expansion_grid_summary.csv", index=False)
    print(summ.sort_values(["cell", "horizon", "auc"], ascending=[True, True, False])
              .to_string(index=False))
    print("wrote artifacts/expansion_grid.csv and expansion_grid_summary.csv")


if __name__ == "__main__":
    main()
