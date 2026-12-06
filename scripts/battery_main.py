"""
battery_main.py (21 September 2026)

Cells T1, T2, T4, T5, T6, T7 of the declared battery, on the expansion
signal extract. Raw signals only, no model. Every cell is reported
whatever it says; the deciding comparison in each cell is the trust arm
against the plain crowd, paired by round, and every table carries the
papers' units (accuracy at the bullish-majority cut, precision, recall,
F1, MCC) beside AUC, with always-up on the same rows.

Cells:
    T1 power       tickers in expansion_power300.txt
    T2 thin        tickers in expansion_thin_band.txt whose MEDIAN daily
                   post count over trading days is 5 to 30 (zero-post
                   days counted)
    T4 regime      T1 rows split at 2021-02-01 (Bradley et al. break),
                   both halves reported
    T5 spikes      days with posts above 3x the ticker's trailing 20-day
                   mean (Divernois and Filipovic)
    T6 consensus   thin-cell days where 2+ trusted authors all agree
    T7 fade        1 - bottom-tier share as the signal (Bouadjenek, C6)

Arms: crowd = bull_share; trusted = top_share; spread = top minus bottom;
weighted = w_share. Horizons 1, 3, 20 from the expansion price table.
Rounds are the extract's own quarterly cutoffs; metrics are computed
within a round and averaged (the 15 September aggregation rule). The
confirmation columns split every cell into pre-2022 and 2022 rounds.

Control before anything is believed: the crowd signal on the 36 overlap
tickers, 100+ post days, 3 days, 2020 on, must land within 0.005 of the
recorded 0.4770.

Usage
    python battery_main.py --self-test
    python battery_main.py
Writes artifacts/battery_main.csv and prints the summary.
"""

import argparse
import sqlite3
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "artifacts"
DB = REPO / "trustlens_expansion.db"
BREAK = pd.Timestamp("2021-02-01")
RECORDED_CONTROL = 0.4770
OLD38 = set("""META NFLX SNAP GOOG PINS VZ TSLA DKNG CCL GM HD WMT COST TGT XOM OXY RIG ET
BAC PYPL JPM GS MRNA PFE SLS IBRX JNJ BA PLUG AAL DAL AAPL NVDA SHOP ENPH QCOM""".split())
ARMS = {"crowd": "bull_share", "trusted": "top_share",
        "spread": "spread", "weighted": "w_share", "fade_untrusted": "fade"}


def sign_p(k, n):
    if n == 0:
        return float("nan")
    return min(1.0, sum(comb(n, i) for i in range(min(k, n - k) + 1)) * 0.5 ** n * 2)


def load_panel(db_path, sig_path):
    sig = pd.read_csv(sig_path, parse_dates=["d", "cutoff"])
    conn = sqlite3.connect(db_path)
    px = pd.read_sql_query("SELECT ticker, date, close FROM technical_features", conn,
                           parse_dates=["date"])
    conn.close()
    px = px.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"])
    g = px.groupby("ticker", sort=False)
    for h in (1, 3, 20):
        fut = g.close.shift(-h)
        px[f"up_{h}"] = np.where(fut.isna(), np.nan, (fut > px.close).astype(float))
    panel = px[(px.date >= "2019-01-01") & (px.date <= "2022-12-31")].copy()
    panel = panel.merge(sig.rename(columns={"d": "date"}), on=["ticker", "date"], how="left")
    panel["post_count"] = panel.post_count.fillna(0)
    panel["spread"] = panel.top_share - panel.bot_share
    panel["fade"] = 1 - panel.bot_share
    gp = panel.groupby("ticker", sort=False)
    panel["post_trail"] = gp.post_count.transform(lambda s: s.rolling(20, min_periods=5).mean())
    panel["round"] = panel.cutoff
    return panel


def units(y, call, kept):
    yk, ck = y[kept], call[kept]
    if len(yk) < 10:
        return {}
    tp = ((ck == 1) & (yk == 1)).sum(); fp = ((ck == 1) & (yk == 0)).sum()
    fn = ((ck == 0) & (yk == 1)).sum(); tn = ((ck == 0) & (yk == 0)).sum()
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec == prec and rec == rec and prec + rec else np.nan
    den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    mcc = ((tp * tn - fp * fn) / den) if den else np.nan
    return dict(acc=(ck == yk).mean(), always_up=yk.mean(),
                precision=prec, recall=rec, f1=f1, mcc=mcc)


def score_cell(df, cell, h):
    ycol = f"up_{h}"
    rows = []
    for arm, col in ARMS.items():
        per_round = []
        for r, grp in df.groupby("round"):
            m = grp[ycol].notna() & grp[col].notna()
            g = grp[m]
            if g[ycol].nunique() < 2 or len(g) < 30:
                continue
            rec = dict(round=r, auc=roc_auc_score(g[ycol], g[col]), n=len(g))
            rec.update(units(g[ycol].to_numpy(), (g[col] > 0.5).astype(float).to_numpy(),
                             np.ones(len(g), bool)))
            per_round.append(rec)
        if not per_round:
            continue
        pr = pd.DataFrame(per_round)
        for period, sel in [("full", pr), ("pre2022", pr[pr["round"] < "2022-01-01"]),
                            ("2022", pr[pr["round"] >= "2022-01-01"])]:
            if len(sel) == 0:
                continue
            rows.append(dict(cell=cell, horizon=h, arm=arm, period=period,
                             rounds=len(sel), mean_auc=round(sel.auc.mean(), 4),
                             rounds_above=int((sel.auc > 0.5).sum()),
                             acc=round(100 * sel.acc.mean(), 2),
                             always_up=round(100 * sel.always_up.mean(), 2),
                             f1=round(sel.f1.mean(), 4), mcc=round(sel.mcc.mean(), 4),
                             n_days=int(sel.n.sum())))
    return pd.DataFrame(rows)


def paired(df, cell, h, arm_a="trusted", arm_b="crowd"):
    ycol, a, b = f"up_{h}", ARMS[arm_a], ARMS[arm_b]
    rows = []
    for r, grp in df.groupby("round"):
        m = grp[ycol].notna() & grp[a].notna() & grp[b].notna()
        g = grp[m]
        if g[ycol].nunique() < 2 or len(g) < 30:
            continue
        rows.append(dict(round=r, a=roc_auc_score(g[ycol], g[a]),
                         b=roc_auc_score(g[ycol], g[b])))
    pr = pd.DataFrame(rows)
    out = []
    for period, sel in [("full", pr), ("pre2022", pr[pr["round"] < "2022-01-01"]),
                        ("2022", pr[pr["round"] >= "2022-01-01"])]:
        if len(sel) == 0:
            continue
        w = int((sel.a > sel.b).sum())
        out.append(dict(cell=cell, horizon=h, comparison=f"{arm_a} vs {arm_b}",
                        period=period, rounds=len(sel), wins=w,
                        p_sign=round(sign_p(w, len(sel)), 4),
                        gap=round((sel.a - sel.b).mean(), 4)))
    return pd.DataFrame(out)


def build_cells(panel):
    power = {t.strip() for t in open(ART / "expansion_power300.txt")}
    thin_list = {t.strip() for t in open(ART / "expansion_thin_band.txt")}
    med = panel[panel.date >= "2020-01-01"].groupby("ticker").post_count.median()
    thin = {t for t in thin_list if t in med.index and 5 <= med[t] <= 30}
    print(f"thin cell after median check: {len(thin)} of {len(thin_list)} tickers")
    has_sig = panel.post_count > 0
    cells = {
        "T1_power": panel[panel.ticker.isin(power) & has_sig],
        "T2_thin": panel[panel.ticker.isin(thin) & has_sig],
        "T4_pre_break": panel[panel.ticker.isin(power) & has_sig & (panel.date < BREAK)],
        "T4_post_break": panel[panel.ticker.isin(power) & has_sig & (panel.date >= BREAK)],
        "T5_spikes": panel[has_sig & (panel.post_count > 3 * panel.post_trail)
                           & panel.post_trail.notna()],
        "T6_consensus": panel[panel.ticker.isin(thin) & (panel.top_n >= 2)
                              & panel.top_share.isin([0.0, 1.0])],
        "T7_fade_universe": panel[has_sig],
    }
    return cells


def control(panel):
    m = panel[panel.ticker.isin(OLD38) & (panel.date >= "2020-01-01")
              & (panel.post_count >= 100) & panel.up_3.notna() & panel.bull_share.notna()]
    sm = m.sort_values(["ticker", "date"]).groupby("ticker", sort=False).bull_share \
          .transform(lambda s: s.rolling(20).mean())
    ok = sm.notna()
    auc = roc_auc_score(m.up_3[ok], sm[ok])
    print(f"control: overlap crowd smoothed, 100+ posts, 3d, 2020 on: {auc:.4f} "
          f"(recorded {RECORDED_CONTROL}, tolerance 0.005)")
    if abs(auc - RECORDED_CONTROL) > 0.005:
        sys.exit("control failed, nothing below is to be believed")


def self_test():
    rng = np.random.default_rng(0)
    days = pd.date_range("2020-01-01", "2021-12-31", freq="B")
    rows = []
    for t in [f"THIN{i}" for i in range(20)] + [f"BIG{i}" for i in range(20)]:
        thin = t.startswith("THIN")
        up = rng.random(len(days)) < 0.5
        top = np.where(thin, np.where(up, 0.8, 0.2), 0.5) + rng.normal(0, 0.25, len(days))
        rows.append(pd.DataFrame(dict(
            ticker=t, date=days, up_3=up.astype(float), up_1=up.astype(float),
            up_20=up.astype(float),
            bull_share=rng.random(len(days)), top_share=np.clip(top, 0, 1),
            bot_share=rng.random(len(days)), w_share=rng.random(len(days)),
            post_count=np.where(thin, 10, 500), top_n=2)))
    p = pd.concat(rows, ignore_index=True)
    p["spread"] = p.top_share - p.bot_share
    p["fade"] = 1 - p.bot_share
    p["round"] = p.date.dt.to_period("Q").dt.start_time
    thin_rows, big_rows = p[p.post_count == 10], p[p.post_count == 500]
    a = paired(thin_rows, "planted_thin", 3)
    b = paired(big_rows, "planted_big", 3)
    ga = a[a.period == "full"].gap.iloc[0]
    gb = b[b.period == "full"].gap.iloc[0]
    print(f"self-test: planted thin gap {ga:+.3f}, unplanted big gap {gb:+.3f}")
    assert ga > 0.05, "planted thin-cell trust edge not recovered"
    assert abs(gb) < 0.03, "edge found where none was planted"
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--db-path", default=str(DB))
    ap.add_argument("--signals", default=str(ART / "expansion_signals.csv.gz"))
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    panel = load_panel(args.db_path, args.signals)
    control(panel)
    cells = build_cells(panel)
    res, cmp_rows = [], []
    for cell, df in cells.items():
        for h in (1, 3, 20):
            res.append(score_cell(df, cell, h))
            cmp_rows.append(paired(df, cell, h, "trusted", "crowd"))
            cmp_rows.append(paired(df, cell, h, "spread", "crowd"))
            if cell == "T7_fade_universe":
                cmp_rows.append(paired(df, cell, h, "fade_untrusted", "crowd"))
        print(f"{cell}: {df.ticker.nunique()} tickers, {len(df)} rows")
    all_res = pd.concat(res, ignore_index=True)
    all_cmp = pd.concat(cmp_rows, ignore_index=True)
    all_res.to_csv(ART / "battery_main.csv", index=False)
    all_cmp.to_csv(ART / "battery_main_paired.csv", index=False)
    print()
    print(all_cmp[all_cmp.period == "full"].to_string(index=False))
    print()
    hits = all_cmp[(all_cmp.period == "full") & (all_cmp.p_sign < 0.05) & (all_cmp.gap > 0)]
    print(f"cells where a trust arm beats the crowd, paired, p<0.05: {len(hits)}")
    if len(hits):
        print(hits.to_string(index=False))
        print("next step for any hit: the 2022 column above is the confirmation split")
    print("wrote artifacts/battery_main.csv and battery_main_paired.csv")


if __name__ == "__main__":
    main()
