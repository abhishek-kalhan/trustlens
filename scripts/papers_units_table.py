"""
papers_units_table.py

Agenda item 2: report the trust-versus-crowd comparison in the units the
comparable papers use, and with the baseline they use.

Why two tables
--------------
The papers that report trust weighting works (Zhou, Bouadjenek, Bar-Haim, the
Knowledge-Based Systems paper) compare a trust-filtered signal against the raw
crowd taken at face value, in accuracy, precision, recall, F1 and Sharpe. Our
H2 test compares against a trained model that is allowed to flip the crowd
when the crowd is wrong, in AUC. Those are different questions with different
baselines, so they can disagree without either being wrong. This script puts
both on one page.

TABLE A, the comparison the papers make. No model. Each raw signal is turned
into an up/down call by a threshold fixed at the median of the signal on the
TRAINING window (2018 to 2019), then scored on the test window (2020 onward).
Nothing is fitted to the test answer. Signals:

    crowd       bullish share of every post                (the baseline)
    trusted     bullish share of the top trust tier
    spread      top tier minus bottom tier                  (registered signal)
    zhou_expert bullish share among Zhou-gate experts       (R1)
    zhou_comb   experts plus inverse experts counted backwards

Two configurations, because faithfulness and comparability pull apart:
    registered   20 day trailing mean, 100 or more posts, our own path
    faithful     no smoothing, no post filter, the way Zhou measure

At 1 and 3 days, the horizons these papers use.

TABLE B, the stricter comparison. The walk-forward logistic models from
Milestone 8, every arm, in the same units. Metrics are computed INSIDE each of
the 12 quarterly rounds and then averaged, never pooled across rounds (see
slide3_metrics.py for why pooling is wrong here). At 1, 3 and 20 days.

Units, and the two traps in them
--------------------------------
accuracy      is reported beside the majority baseline (always predict the
              class the training window favoured), because up days are 50 to
              68 percent of the sample and a model can clear 50 percent having
              learned nothing.
F1            is reported beside "F1 if always up", because at a 68 percent
              up rate a model that always says up scores F1 0.69, above every
              real model. MCC is reported beside F1 because MCC gives a
              constant predictor exactly zero.
Sharpe        long-short book, top tercile minus bottom tercile by signal, held
              for the horizon, overlapping portfolios. No transaction costs, so
              it is an upper bound. Table A only.
AUC           kept as one column for continuity with the rest of the project.

CONTROL CHECKS, run before anything is printed
----------------------------------------------
Table A reproduces, from artifacts/comparable_metrics.csv, the crowd at the
registered configuration, 3 days: accuracy 0.4939, AUC 0.4770. And from
artifacts/r1_zhou_metrics.csv, zhou_expert faithful at 1 day: accuracy 0.5082,
Sharpe 1.364. Table B reproduces crowd_only accuracy at every horizon from
artifacts/slide3_metrics.csv. If any check fails the run stops.

The metric code below is copied from comparable_metrics.py and
slide3_metrics.py so this file runs without the database. The control checks
are what pin the copies to the originals.

Usage:
    python papers_units_table.py
    python papers_units_table.py --self-test
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
OUT_A = ART / "papers_units_table_a_signals.csv"
OUT_B = ART / "papers_units_table_b_models.csv"

SPLIT = "2020-01-01"
SMOOTH_K = 20
HORIZONS_A = [1, 3]
HORIZONS_B = [1, 3, 20]
TRADING_DAYS = 252
MIN_ROWS = 200

CONFIGS = {
    "registered": dict(smooth=SMOOTH_K, min_posts=100),
    "faithful": dict(smooth=1, min_posts=0),
}
SIGNALS_A = [  # label, file, column
    ("crowd", "a3a7_signal_control.csv.gz", "unweighted"),
    ("trusted", "a3a7_signal_control.csv.gz", "top"),
    ("spread", "a3a7_signal_control.csv.gz", "spread"),
    ("zhou_expert", "r1_zhou_signal.csv.gz", "expert_share"),
    ("zhou_comb", "r1_zhou_signal.csv.gz", "zhou_signal"),
]
RUN_FILES = {1: "lstm_runs_logpool.csv", 3: "lstm_runs_h3_logpool.csv",
             20: "lstm_runs_h20_logpool.csv"}
PRED_FILES = {1: "predictions_logpool.csv", 3: "predictions_h3_logpool.csv",
              20: "predictions_h20_logpool.csv"}
ARM_ORDER = ["crowd_only", "trust", "sentiment", "attention", "technical",
             "crowd_attention", "trust_attention", "trust_technical"]

# recorded figures the script must reproduce before it is believed
CTRL_A = [  # (signal, config, horizon, source file, source signal name, cols, tol)
    ("crowd", "registered", 3, "comparable_metrics.csv", "crowd",
     {"accuracy": 0.003, "auc": 0.003}),
    ("zhou_expert", "faithful", 1, "r1_zhou_metrics.csv", "zhou_expert",
     {"accuracy": 0.003, "ls_sharpe": 0.08}),
]
CTRL_B_TOL = 0.0015


# --------------------------------------------------------------- metrics
def rank_auc(x, y):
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


def classify(pred, y, train_base):
    """Accuracy, precision, recall, F1, MCC from a 0/1 call."""
    pred = np.asarray(pred, float)
    y = np.asarray(y, float)
    tp = float(((pred == 1) & (y == 1)).sum())
    tn = float(((pred == 0) & (y == 0)).sum())
    fp = float(((pred == 1) & (y == 0)).sum())
    fn = float(((pred == 0) & (y == 1)).sum())
    n = max(tp + tn + fp + fn, 1.0)
    acc = (tp + tn) / n
    prec = tp / max(tp + fp, 1.0)
    rec = tp / max(tp + fn, 1.0)
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    base = float(y.mean())
    majority = base if train_base >= 0.5 else 1 - base
    always_up_f1 = 2 * base / (base + 1.0)
    return dict(accuracy=acc, majority_baseline=majority, precision=prec,
                recall=rec, f1=f1, f1_always_up=always_up_f1, mcc=mcc,
                up_rate=base, pred_up_rate=float(pred.mean()))


def long_short_daily(d, sig_col, h):
    """Copied from comparable_metrics.long_short_daily. Jegadeesh-Titman
    overlapping books, a book formed at the close of day t earns ret_1[t]."""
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
            out.append(float(np.mean(rets)))
    return np.array(out, float)


def sharpe(r):
    if r.size < 20 or r.std(ddof=1) == 0:
        return np.nan
    return float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS))


# ------------------------------------------------------------------ data
def load_prices():
    """Prefer the database through comparable_metrics, which is what every
    recorded Sharpe was built from. Fall back to the feature file, which has
    the same up/down labels but a close series from a different price pull:
    the long-short book comes out about 15 percent different on it, so in
    fallback mode Sharpe is NOT computed. It is filled from the recorded CSVs
    where one exists and left blank otherwise."""
    global SHARPE_MODE
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import comparable_metrics as cm
        px = cm.add_targets(cm.load_prices(), sorted(set(HORIZONS_A) | {1}))
        SHARPE_MODE = "computed"
        print("prices: technical_features via comparable_metrics, Sharpe computed")
        return px
    except Exception as e:  # noqa: BLE001
        print(f"prices: database not reachable ({type(e).__name__}), using "
              f"model_features.csv.gz. Sharpe taken from recorded CSVs only.")
    SHARPE_MODE = "recorded"
    px = pd.read_csv(ART / "model_features.csv.gz", dtype={"date": str},
                     usecols=["ticker", "date", "close"])
    px = px.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = px.groupby("ticker", sort=False)["close"]
    for h in sorted(set(HORIZONS_A) | {1}):
        ret = g.shift(-h) / px["close"] - 1.0
        px[f"ret_{h}"] = ret
        px[f"up_{h}"] = np.where(ret.isna(), np.nan, (ret > 0).astype(float))
    return px


SHARPE_MODE = "computed"
RECORDED_SHARPE = {  # (signal, config) -> (file, signal name there, config col)
    ("crowd", "registered"): ("comparable_metrics.csv", "crowd", None),
    ("trusted", "registered"): ("comparable_metrics.csv", "trusted_level", None),
    ("spread", "registered"): ("comparable_metrics.csv", "control_spread", None),
    ("zhou_expert", "faithful"): ("r1_zhou_metrics.csv", "zhou_expert", "faithful"),
    ("zhou_comb", "faithful"): ("r1_zhou_metrics.csv", "zhou_combined", "faithful"),
}


def recorded_sharpe(signal, cfg, h):
    key = RECORDED_SHARPE.get((signal, cfg))
    if key is None:
        return np.nan, 0
    fname, name, cfg_col = key
    r = pd.read_csv(ART / fname)
    r = r[(r.signal == name) & (r.horizon == h)]
    if cfg_col is not None:
        r = r[r.config == cfg_col]
    if r.empty:
        return np.nan, 0
    return float(r.ls_sharpe.iloc[0]), int(r.ls_days.iloc[0])


def load_signal(fname, col, px, smooth, min_posts):
    s = pd.read_csv(ART / fname, dtype={"date": str})
    if "min_calls" in s.columns:
        s = s[s["min_calls"] == 10].copy()
    if fname.startswith("a3a7"):
        s["spread"] = s["signal_top"] - s["signal_bot"]
        s["unweighted"] = s["signal_unweighted"]
        s["top"] = s["signal_top"]
    s = s[["ticker", "date", "post_count", col]]
    d = s.merge(px, on=["ticker", "date"], how="inner")
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    if smooth > 1:
        d["sig"] = d.groupby("ticker", sort=False)[col].transform(
            lambda x: x.rolling(smooth, min_periods=max(2, smooth // 2)).mean())
    else:
        d["sig"] = d[col]
    return d[d["post_count"] >= min_posts].reset_index(drop=True)


# ---------------------------------------------------------------- table A
def table_a(px):
    rows = []
    for cfg, opts in CONFIGS.items():
        for label, fname, col in SIGNALS_A:
            d = load_signal(fname, col, px, **opts)
            tr = d["date"] < SPLIT
            for h in HORIZONS_A:
                up = f"up_{h}"
                sub_tr = d.loc[tr & d[up].notna() & d["sig"].notna()]
                sub = d.loc[~tr & d[up].notna() & d["sig"].notna()].copy()
                if len(sub) < MIN_ROWS or len(sub_tr) < MIN_ROWS:
                    continue
                thr = float(sub_tr["sig"].median())
                train_base = float(sub_tr[up].mean())
                pred = (sub["sig"] > thr).astype(float).to_numpy()
                m = classify(pred, sub[up].to_numpy(), train_base)
                if SHARPE_MODE == "computed":
                    lsr = long_short_daily(sub, "sig", h)
                    sh, sh_days = sharpe(lsr), int(lsr.size)
                else:
                    sh, sh_days = recorded_sharpe(label, cfg, h)
                rows.append(dict(config=cfg, signal=label, horizon=h,
                                 n=len(sub), n_tickers=sub["ticker"].nunique(),
                                 threshold=thr,
                                 auc=rank_auc(sub["sig"], sub[up]), **m,
                                 ls_sharpe=sh, ls_days=sh_days,
                                 sharpe_source=SHARPE_MODE))
                print(f"  A {cfg:>10} {label:<12} h{h}  n {len(sub):>6,}",
                      flush=True)
    return pd.DataFrame(rows)


def control_a(df):
    print("CONTROL CHECK, table A")
    ok = True
    for sig, cfg, h, src, src_sig, cols in CTRL_A:
        rec = pd.read_csv(ART / src)
        rec = rec[(rec.signal == src_sig) & (rec.horizon == h)]
        if "config" in rec.columns:
            rec = rec[rec.config == cfg]
        if rec.empty:
            sys.exit(f"no recorded row for {src_sig} h{h} in {src}")
        rec = rec.iloc[0]
        got = df[(df.signal == sig) & (df.config == cfg) & (df.horizon == h)]
        if got.empty:
            sys.exit(f"table A has no row for {sig} {cfg} h{h}")
        got = got.iloc[0]
        for c, tol in cols.items():
            if c == "ls_sharpe" and SHARPE_MODE != "computed":
                print(f"  {sig:<12} {cfg:<10} h{h} {c:<10} not computed in "
                      f"this run, control skipped")
                continue
            diff = abs(float(got[c]) - float(rec[c]))
            flag = "ok" if diff <= tol else "FAIL"
            ok &= diff <= tol
            print(f"  {sig:<12} {cfg:<10} h{h} {c:<10} recorded {rec[c]:.4f}"
                  f"  here {got[c]:.4f}  diff {diff:.4f}  {flag}")
    if not ok:
        sys.exit("table A control check failed")
    print("  table A reproduces the recorded figures\n")


# ---------------------------------------------------------------- table B
def table_b():
    rows = []
    for h in HORIZONS_B:
        runs = pd.read_csv(ART / RUN_FILES[h])
        runs = runs[(runs.model == "logistic") & (runs.permuted == 0)]
        pred_path = ART / PRED_FILES[h]
        preds = pd.read_csv(pred_path) if pred_path.exists() else None
        if preds is not None:
            preds = preds[(preds.model == "logistic") & (preds.permuted == 0)]
        for arm in ARM_ORDER:
            r = runs[runs.arm == arm]
            if r.empty:
                continue
            by = r.groupby("cutoff")
            row = dict(horizon=h, arm=arm, n_rounds=r["cutoff"].nunique(),
                       auc=by["auc"].mean().mean(),
                       accuracy=by["accuracy"].mean().mean(),
                       majority_baseline=by["baseline"].mean().mean(),
                       balanced_acc=by["balanced_acc"].mean().mean(),
                       mcc=by["mcc"].mean().mean())
            if preds is not None:
                p = preds[preds.arm == arm]
                per = []
                for _, g in p.groupby("cutoff"):
                    y = g["y_true"].to_numpy(float)
                    m = classify((g["prob"] >= 0.5).astype(float).to_numpy(),
                                 y, float(y.mean()))
                    per.append(m)
                per = pd.DataFrame(per)
                row.update(precision=per["precision"].mean(),
                           recall=per["recall"].mean(),
                           f1=per["f1"].mean(),
                           f1_always_up=per["f1_always_up"].mean(),
                           pred_up_rate=per["pred_up_rate"].mean())
            rows.append(row)
            print(f"  B h{h:<2} {arm:<16} rounds {row['n_rounds']}", flush=True)
    return pd.DataFrame(rows)


def control_b(df):
    print("CONTROL CHECK, table B, against slide3_metrics.csv")
    rec = pd.read_csv(ART / "slide3_metrics.csv").set_index("horizon")
    ok = True
    for h in HORIZONS_B:
        got = df[(df.horizon == h) & (df.arm == "crowd_only")].iloc[0]
        for c in ("accuracy", "mcc"):
            diff = abs(float(got[c]) - float(rec.loc[h, c]))
            flag = "ok" if diff <= CTRL_B_TOL else "FAIL"
            ok &= diff <= CTRL_B_TOL
            print(f"  crowd_only h{h:<2} {c:<9} recorded {rec.loc[h, c]:.4f}"
                  f"  here {got[c]:.4f}  diff {diff:.4f}  {flag}")
    if not ok:
        sys.exit("table B control check failed")
    print("  table B reproduces the recorded figures\n")


# ------------------------------------------------------------------ show
def show_a(df):
    print("=" * 112)
    print("TABLE A. Raw signals at face value, threshold fixed on the training "
          "window. The comparison the papers make.")
    print("=" * 112)
    for cfg in CONFIGS:
        for h in HORIZONS_A:
            q = df[(df.config == cfg) & (df.horizon == h)]
            print(f"\n  {cfg}, {h} day{'s' if h > 1 else ''}")
            print(f"  {'signal':<12}{'n':>7} {'acc':>7}{'maj':>7} {'prec':>7}"
                  f"{'rec':>7} {'F1':>7}{'F1up':>7} {'MCC':>8} {'Sharpe':>8}"
                  f" {'AUC':>7}")
            for _, r in q.iterrows():
                sh_txt = (f"{r.ls_sharpe:>8.3f}" if pd.notna(r.ls_sharpe)
                          else f"{'blank':>8}")
                print(f"  {r.signal:<12}{int(r.n):>7,} {r.accuracy:>7.4f}"
                      f"{r.majority_baseline:>7.4f} {r.precision:>7.4f}"
                      f"{r.recall:>7.4f} {r.f1:>7.4f}{r.f1_always_up:>7.4f}"
                      f" {r.mcc:>+8.4f} {sh_txt} {r.auc:>7.4f}")
    print("\n  maj = accuracy of always predicting the training window's "
          "majority class. F1up = F1 if always predicting up.")
    print("  Sharpe is a long-short tercile book with no costs, an upper bound.")
    if SHARPE_MODE != "computed":
        print("  Sharpe column filled from recorded CSVs only (database not "
              "reachable); blank cells will fill when run on the repo machine.")


def show_b(df):
    print("\n" + "=" * 112)
    print("TABLE B. Walk-forward logistic models, metrics inside each round "
          "then averaged over 12 rounds. The stricter comparison.")
    print("=" * 112)
    for h in HORIZONS_B:
        q = df[df.horizon == h]
        print(f"\n  {h} day{'s' if h > 1 else ''}")
        print(f"  {'arm':<16} {'acc':>7}{'maj':>7} {'prec':>7}{'rec':>7} "
              f"{'F1':>7}{'F1up':>7} {'MCC':>8} {'AUC':>7}")
        for _, r in q.iterrows():
            f = lambda c: f"{r[c]:>7.4f}" if c in r and pd.notna(r[c]) else f"{'n/a':>7}"
            print(f"  {r.arm:<16} {r.accuracy:>7.4f}{r.majority_baseline:>7.4f} "
                  f"{f('precision')}{f('recall')} {f('f1')}{f('f1_always_up')} "
                  f"{r.mcc:>+8.4f} {r.auc:>7.4f}")
    print("\n  crowd_only is the baseline every trust arm has to beat here. "
          "AUC is the mean of 12 round-wise AUCs, matching slide3_metrics.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    px = load_prices()
    A = table_a(px)
    B = table_b()
    print()
    control_a(A)
    control_b(B)
    show_a(A)
    show_b(B)
    ART.mkdir(exist_ok=True)
    A.to_csv(OUT_A, index=False)
    B.to_csv(OUT_B, index=False)
    print(f"\nwrote {OUT_A}\nwrote {OUT_B}")


def self_test():
    """classify() must match hand-computed values, MCC of a constant call must
    be zero, always-up F1 must beat a coin flip at a 68 percent up rate, and
    rank_auc must be 1, 0 and 0.5 on perfect, inverted and constant scores."""
    y = np.array([1, 1, 1, 0, 0, 0, 1, 0])
    p = np.array([1, 1, 0, 0, 0, 1, 1, 1])
    m = classify(p, y, 0.5)
    # tp 3, fp 2, fn 1, tn 2
    assert abs(m["accuracy"] - 5 / 8) < 1e-12
    assert abs(m["precision"] - 3 / 5) < 1e-12
    assert abs(m["recall"] - 3 / 4) < 1e-12
    assert abs(m["f1"] - 2 * 0.6 * 0.75 / 1.35) < 1e-12
    assert abs(classify(np.ones(8), y, 0.5)["mcc"]) < 1e-12
    rng = np.random.default_rng(1)
    yy = (rng.random(20000) < 0.68).astype(float)
    coin = classify((rng.random(20000) < 0.5).astype(float), yy, 0.68)
    assert coin["f1_always_up"] > coin["f1"]
    assert abs(rank_auc([1, 2, 3, 4], [0, 0, 1, 1]) - 1) < 1e-12
    assert abs(rank_auc([4, 3, 2, 1], [0, 0, 1, 1])) < 1e-12
    assert abs(rank_auc([1, 1, 1, 1], [0, 0, 1, 1]) - 0.5) < 1e-12
    print("self-test passed")


if __name__ == "__main__":
    sys.exit(main())
