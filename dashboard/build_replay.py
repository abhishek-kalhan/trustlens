"""Precompute the data for the 2022 replay dashboard.

Reads trustlens_expansion.db (read-only) and the recorded artifacts, trains
with the routine imported from scripts/expansion_grid.py, and writes
dashboard/replay/. The app itself needs no model and no database.

Contents: per-round probabilities for random forest and logistic, with and
without trust, on the same days; confident calls from the previous round's
5th/95th percentile band; rounds 2021-10-01 (band only) and the four 2022
quarters.
"""

import importlib.util
import json
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "replay"
ART = REPO / "artifacts"
DB = REPO / "trustlens_expansion.db"

spec = importlib.util.spec_from_file_location("eg", REPO / "scripts" / "expansion_grid.py")
eg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eg)
eg.ARMS["everything_no_trust"] = sorted(set(eg.ARMS["crowd_market"] + eg.ARMS["technical"]))
TRUST = eg.ARMS["trust_spread"]

RECORDED_CONTROL = 0.5138          # raw spread 1d mean AUC, Busy 300, 16 rounds
COVERAGE = 0.1                     # the top-10% confidence band
GROUPS = {"power300": "Busy 300", "thin": "Quiet 554"}
# model -> {arm: column prefix}. Band rows carry the arm name with the
# model's band prefix ("" for rf), so the app's rf lookups ("everything",
# ...) are untouched.
MODEL_ARMS = {
    "rf": {"everything": "", "everything_no_trust": "nt_"},
    "logistic": {"everything": "lg_", "everything_no_trust": "lg_nt_"},
    "svm_linear": {"everything": "svm_", "everything_no_trust": "svm_nt_"},
    "lgbm": {"everything": "gbm_", "everything_no_trust": "gbm_nt_"},
}
BAND_PREFIX = {"rf": "", "logistic": "lg_", "svm_linear": "svm_", "lgbm": "gbm_"}
PREFIXES = [p for arms in MODEL_ARMS.values() for p in arms.values()]
HORIZONS = (1, 3, 20)
REPLAY_ROUNDS = [c for c in eg.CUTOFFS if c >= pd.Timestamp("2022-01-01")]
BAND_SOURCE = pd.Timestamp("2021-10-01")   # trained only to set 2022 Q1's band


def control_value(p, power):
    ctl = p[p.ticker.isin(power)].dropna(subset=["spread", "up_1"])
    aucs = [roc_auc_score(g.up_1, g.spread) for _, g in ctl.groupby("cutoff")
            if g.up_1.nunique() == 2]
    return float(np.mean(aucs))


def check_control(p, power, moment):
    m = control_value(p, power)
    if round(m, 4) != RECORDED_CONTROL:
        print(f"CONTROL FAILED ({moment}): recomputed {m:.6f} -> {round(m, 4)}, "
              f"recorded {RECORDED_CONTROL}")
        sys.exit(1)
    return m


def forward_returns():
    """Actual outcome per stock-day once the horizon resolved, from prices."""
    conn = sqlite3.connect(f"file:{DB}?mode=ro&immutable=1", uri=True)
    px = pd.read_sql_query(
        "SELECT ticker, date, close FROM technical_features WHERE date >= '2020-06-01'",
        conn, parse_dates=["date"]).sort_values(["ticker", "date"])
    conn.close()
    g = px.groupby("ticker", sort=False)
    for h in HORIZONS:
        px[f"fwd_ret_{h}"] = g.close.shift(-h) / px.close - 1
        px[f"res_date_{h}"] = g.date.shift(-h)
    return px


def replay_probabilities(p, cells):
    """Per-round probabilities and confident-call flags, the recorded recipe,
    for the forest and the logistic twin pair. Returns one frame per
    (model, arm, horizon) with disjoint (cell, ticker, date) rows."""
    frames = {(prefix, h): [] for prefix in PREFIXES for h in HORIZONS}
    band_rows = []
    rounds = [BAND_SOURCE] + list(REPLAY_ROUNDS)
    for cell, tickers in cells.items():
        gated = p[p.ticker.isin(tickers)].dropna(subset=TRUST)
        for h in HORIZONS:
            y = f"up_{h}"
            for model, arms in MODEL_ARMS.items():
                for arm, prefix in arms.items():
                    band_arm = BAND_PREFIX[model] + arm
                    cols = eg.ARMS[arm]
                    base = gated.dropna(subset=cols + [y])
                    prev = None
                    for c in rounds:
                        e = c + pd.offsets.QuarterBegin(startingMonth=1)
                        tr = base[(base.date < c) & (base[f"rescal_{h}"] < c)]
                        te = base[(base.date >= c) & (base.date < e)]
                        if len(te) < 200 or len(tr) < 2000 or te[y].nunique() < 2:
                            prev = None
                            continue
                        t0 = time.time()
                        sc = StandardScaler().fit(tr[cols].to_numpy(float))
                        mdl = eg.make(model)
                        mdl.fit(sc.transform(tr[cols].to_numpy(float)), tr[y].astype(int))
                        prob = eg.prob_of(mdl, sc.transform(te[cols].to_numpy(float)))
                        if c in REPLAY_ROUNDS:
                            f = te[["ticker", "date"]].copy()
                            f["cell"] = cell
                            f[f"{prefix}prob_{h}"] = prob
                            call = np.zeros(len(f), dtype=np.int8)
                            if prev is not None:
                                hi = float(np.quantile(prev, 1 - COVERAGE / 2))
                                lo = float(np.quantile(prev, COVERAGE / 2))
                                call[prob > hi] = 1
                                call[prob < lo] = -1
                                band_rows.append(dict(cell=cell, horizon=h,
                                                      arm=band_arm,
                                                      round=str(c.date()),
                                                      lo=lo, hi=hi))
                            f[f"{prefix}call_{h}"] = call
                            frames[(prefix, h)].append(f)
                        prev = prob
                        print(f"  {cell} {h}d {model} {arm} round {c.date()}: "
                              f"train {len(tr)} test {len(te)} {time.time()-t0:.0f}s",
                              flush=True)
    merged = [pd.concat(v, ignore_index=True) for v in frames.values() if v]
    return merged, pd.DataFrame(band_rows)


def verify_against_recorded(stock):
    """Regenerated confident-call accuracy per 2022 round must match the
    recorded selective_sweep.csv (thin + power300, everything, 20d, 10%),
    for the forest and for the logistic."""
    rec_all = pd.read_csv(ART / "selective_sweep.csv")
    ok = True
    for model, prefix in (("rf", ""), ("logistic", "lg_"),
                          ("svm_linear", "svm_"), ("lgbm", "gbm_")):
        rec = rec_all[(rec_all.model == model) & (rec_all.arm == "everything")
                      & (rec_all.horizon == 20) & (rec_all.coverage == COVERAGE)
                      & rec_all["round"].str.startswith("2022")]
        print(f"verify: regenerated vs recorded confident-call accuracy "
              f"({model}, everything, 20d, 10% band)")
        for _, r in rec.iterrows():
            q = pd.Timestamp(r["round"])
            e = q + pd.offsets.QuarterBegin(startingMonth=1)
            s = stock[(stock.cell == r.cell) & (stock.date >= q) & (stock.date < e)
                      & (stock[f"{prefix}call_20"] != 0) & stock.up_20.notna()]
            acc = ((s[f"{prefix}call_20"] == 1) == (s.up_20 == 1)).mean()
            flag = "" if abs(acc - r.acc) <= 0.02 else "  <-- MISMATCH"
            if flag:
                ok = False
            print(f"  {r.cell:9s} {r['round']}: regenerated {acc:.4f} (n={len(s)}) "
                  f"recorded {r.acc:.4f} (n={int(r.n)}){flag}")
    if not ok:
        sys.exit("verification against recorded selective_sweep.csv failed; extract not written")


def author_tables():
    """One scan of message_labels -> per-author per-quarter resolved calls,
    then point-in-time scores at each 2022 cutoff (the expansion_signals rule:
    hits / calls on calls resolved strictly before the cutoff, min 10)."""
    conn = sqlite3.connect(f"file:{DB}?mode=ro&immutable=1", uri=True)
    print("scanning message_labels for author histories (a few minutes)...", flush=True)
    hist = pd.read_sql_query(
        "SELECT user_id, substr(target_date, 1, 4) || ' Q' || "
        "((cast(substr(target_date, 6, 2) as integer) + 2) / 3) AS yq, "
        "COUNT(*) calls, SUM(hit) hits FROM message_labels GROUP BY user_id, yq",
        conn)
    conn.close()
    hist = hist.sort_values(["user_id", "yq"]).reset_index(drop=True)
    g = hist.groupby("user_id", sort=False)
    hist["cum_calls"] = g.calls.cumsum()
    hist["cum_hits"] = g.hits.cumsum()

    author_frames, edge_rows = [], []
    for c in REPLAY_ROUNDS:
        cut_q = f"{c.year} Q{(c.month + 2) // 3}"       # calls resolved before this quarter
        prior = hist[hist.yq < cut_q]
        last = prior.groupby("user_id", sort=False).tail(1)
        scored = last[last.cum_calls >= 10].copy()
        scored["score"] = scored.cum_hits / scored.cum_calls
        lo, hi = scored.score.quantile([1 / 3, 2 / 3])
        scored["tier"] = np.where(scored.score > hi, "top",
                                  np.where(scored.score <= lo, "bottom", "middle"))
        a = scored[["user_id", "cum_calls", "cum_hits", "score", "tier"]].rename(
            columns={"cum_calls": "n_calls", "cum_hits": "n_hits"})
        a["cutoff"] = str(c.date())
        author_frames.append(a)
        edge_rows.append(dict(cutoff=str(c.date()), lo=float(lo), hi=float(hi),
                              n_scored=len(scored)))
        print(f"  {c.date()}: {len(scored)} scored authors, tercile edges "
              f"{lo:.3f}/{hi:.3f}", flush=True)
    authors = pd.concat(author_frames, ignore_index=True)
    return hist[["user_id", "yq", "calls", "hits"]], authors, edge_rows


def main():
    t0 = time.time()
    OUT.mkdir(exist_ok=True)

    print("building panel (imported from scripts/expansion_grid.py)...", flush=True)
    p = eg.build_panel()
    cells = {"power300": {t.strip() for t in open(ART / "expansion_power300.txt")},
             "thin": {t.strip() for t in open(ART / "expansion_thin_band.txt")}}

    # control first: do not train from a panel that fails it
    m0 = check_control(p, cells["power300"], "before build")
    print(f"control (before build): raw spread 1d mean AUC, Busy 300 = {m0:.4f} "
          f"(recorded {RECORDED_CONTROL})", flush=True)

    p["group"] = np.where(p.ticker.isin(cells["power300"]), "Busy 300", "Quiet 554")
    p["active"] = p[TRUST].notna().all(axis=1)

    # ---- replay probabilities and confident calls -------------------------
    prob_frames, bands = replay_probabilities(p, cells)

    stock = p[(p.date >= "2022-01-01") & (p.date < "2023-01-01") & p.active][
        ["date", "ticker", "group", "close", "post_count", "bull_share", "scored_share",
         "top_share", "bot_share", "spread", "w_share", "up_1", "up_3", "up_20",
         "cutoff"]].copy()
    stock["cell"] = np.where(stock.group == "Busy 300", "power300", "thin")
    for f in prob_frames:
        stock = stock.merge(f, on=["cell", "ticker", "date"], how="left")
    for pre in PREFIXES:
        for h in HORIZONS:
            stock[f"{pre}call_{h}"] = stock[f"{pre}call_{h}"].fillna(0).astype(np.int8)

    fr = forward_returns()
    stock = stock.merge(fr.drop(columns=["close"]), on=["ticker", "date"], how="left")

    verify_against_recorded(stock)

    # ---- series for the ticker view (all posting days, trailing context) --
    series = p[(p.date >= "2021-01-01") & (p.date < "2023-01-01")][
        ["date", "ticker", "group", "post_count", "bull_share", "scored_share",
         "top_share", "bot_share", "spread", "active"]]
    conn = sqlite3.connect(f"file:{DB}?mode=ro&immutable=1", uri=True)
    prices = pd.read_sql_query(
        "SELECT ticker, date, close FROM technical_features "
        "WHERE date >= '2020-12-01' AND date < '2023-02-01'",
        conn, parse_dates=["date"])
    conn.close()
    tick_group = pd.concat([
        pd.DataFrame({"ticker": sorted(cells["power300"]), "group": "Busy 300"}),
        pd.DataFrame({"ticker": sorted(cells["thin"]), "group": "Quiet 554"})])
    prices = prices.merge(tick_group, on="ticker", how="inner")

    # ---- authors -----------------------------------------------------------
    history, authors, edges = author_tables()

    # ---- evidence tables: verbatim copies of the recorded artifacts --------
    ev = OUT / "evidence"
    ev.mkdir(exist_ok=True)
    for f in ("battery_main_paired.csv", "battery_main.csv",
              "sameday_check_logistic_full_summary.csv",
              "sameday_check_logistic_selective_summary.csv",
              "sameday_check_logistic_selective.csv",
              "sameday_check_rf_h1-3-20_power300_selective_summary.csv",
              "sameday_check_svm_linear_h1-3-20_selective_summary.csv",
              "sameday_check_lgbm_h1-3-20_selective_summary.csv",
              "expansion_spread_ci.csv",
              "expansion_spread_ci_horizons.csv",
              "t3_strictness_summary.csv",
              "selective_sweep_summary.csv", "selective_sweep.csv",
              "sameday_check_rf_h20_crowd_market-everything_no_trust_thin_selective_summary.csv",
              "sameday_check_postsgate_rf_h20_everything_no_trust_thin_selective_summary.csv",
              "m8_trust_constructions.csv"):
        shutil.copy(ART / f, ev / f)

    # ---- write -------------------------------------------------------------
    stock.to_parquet(OUT / "stockdays.parquet", index=False)
    series.to_parquet(OUT / "series.parquet", index=False)
    prices.to_parquet(OUT / "prices.parquet", index=False)
    bands.to_parquet(OUT / "bands.parquet", index=False)
    authors.to_parquet(OUT / "authors.parquet", index=False)
    history.to_parquet(OUT / "author_history.parquet", index=False)

    # ---- control again at the very end: the shipped extract carries it -----
    m1 = check_control(p, cells["power300"], "after build")
    meta = dict(
        built=pd.Timestamp.now().isoformat(timespec="seconds"),
        control_recomputed=round(m1, 6), control_recorded=RECORDED_CONTROL,
        control_label=("raw trust-spread, 1-day horizon, mean AUC over the 16 "
                       "walk-forward rounds, Busy 300"),
        coverage=COVERAGE, tercile_edges=edges,
        rows=dict(stockdays=len(stock), series=len(series), prices=len(prices),
                  authors=len(authors), history=len(history)),
    )
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote extract to {OUT} ({time.time()-t0:.0f}s total)")
    print(f"control check passed: {round(m1, 4)}")


if __name__ == "__main__":
    main()
