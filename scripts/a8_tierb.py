"""a8_tierb.py

The Tier B money side for ledger A8: follow the low-trust authors' most-liked
third for 3 days, long only, measured against the equal-weight benchmark after
the Fama-French five factors with Newey-West errors.

The rule is c12_backtest.py's, unchanged: signal_bot smoothed over 20 days,
rank the tickers each day, the top third is the "most liked" leg, books overlap
and each day averages the open books (Jegadeesh and Titman). On 8 tickers a
third is 2 names, which is thin, and that is stated in the output. The factor
regression is c14's, imported from p2b_decision_output.py so it is the same
code. Every signal, horizon, slice and leg is reported (standing rule 7); A8
is the single cell "all days, 3 days, untrusted, follow, long-only".

Usage:
  python a8_tierb.py --self-test
  python a8_tierb.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p2b_decision_output import nw_ols, read_french, load_returns, FF5, TRADING_DAYS

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "artifacts"
SPLIT = "2024-01-01"
SMOOTH_K = 20
HORIZONS = [3, 20]
SIGNALS = {"untrusted": "signal_bot", "crowd": "signal_unweighted", "trusted": "signal_top"}
SLICES = {"all days": 0, "100+ posts": 100}
MIN_NAMES = 6          # c12 uses 9 on 38 tickers; 6 of 8 keeps a third at 2 names
A8 = ("tierb", "all days", 3, "untrusted", "follow", "long-only")


def load_signals(extract, ret):
    d = pd.read_csv(ART / f"model_features_{extract}.csv.gz")
    d["date"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d")
    d["post_count"] = np.expm1(d["log_posts"])
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = d.groupby("ticker", sort=False)
    for c in SIGNALS.values():
        d[f"sm_{c}"] = g[c].transform(
            lambda x: x.rolling(SMOOTH_K, min_periods=max(2, SMOOTH_K // 2)).mean())
    d = d.merge(ret, on=["ticker", "date"], how="inner")
    return d[d["date"] >= SPLIT].reset_index(drop=True)


def build_books(d, sig_col, h, min_posts, follow):
    """c12's build_books, unchanged in logic. Returns dates, long-short, long-only, skipped."""
    d = d[d[sig_col].notna() & d["ret_1"].notna()]
    days = sorted(d["date"].unique())
    r1 = {(t, dt): r for t, dt, r in zip(d["ticker"], d["date"], d["ret_1"])}
    legs, skipped = {}, 0
    for day, g in d.groupby("date", sort=True):
        g = g[g["post_count"] >= min_posts]
        if len(g) < MIN_NAMES:
            skipped += 1
            continue
        o = g.sort_values(sig_col, ascending=False)
        n = len(o) // 3
        most, least = list(o["ticker"].iloc[:n]), list(o["ticker"].iloc[-n:])
        legs[day] = (most, least) if follow else (least, most)
    ls, lo, dates = [], [], []
    for i, day in enumerate(days):
        ls_r, lo_r = [], []
        for j in range(max(0, i - h + 1), i + 1):
            lg_sh = legs.get(days[j])
            if lg_sh is None:
                continue
            lg, sh = lg_sh
            lr = [r1[(t, day)] for t in lg if (t, day) in r1]
            sr = [r1[(t, day)] for t in sh if (t, day) in r1]
            if lr and sr:
                ls_r.append(np.mean(lr) - np.mean(sr))
                lo_r.append(np.mean(lr))
        if ls_r:
            ls.append(float(np.mean(ls_r)))
            lo.append(float(np.mean(lo_r)))
            dates.append(day)
    return np.array(dates), np.array(ls), np.array(lo), skipped


def regress(book, bench, ff, fac, long_only):
    """Full-window series: cash on out days for long-only (standing rule 11),
    flat for long-short. Alpha, and alpha against the benchmark for long-only."""
    j = pd.concat([book.rename("book_raw"), bench.rename("bench")], axis=1).join(ff, how="inner")
    j = j[j["bench"].notna() & j["RF"].notna()]
    inv = j["book_raw"].notna()
    j["book"] = j["book_raw"].fillna(j["RF"] if long_only else 0.0)
    X = j[fac].to_numpy()
    y = j["book"].to_numpy() - j["RF"].to_numpy() if long_only else j["book"].to_numpy()
    b, t = nw_ols(y, X)
    out = dict(days=len(j), invested_share=float(inv.mean()),
               ret_ann=float(j["book"].mean() * TRADING_DAYS),
               bench_ann=float(j["bench"].mean() * TRADING_DAYS),
               alpha_ann=float(b[0] * TRADING_DAYS), alpha_t=float(t[0]), beta_mkt=float(b[1]),
               alpha_vs_bench_ann=np.nan, alpha_vs_bench_t=np.nan)
    if long_only:
        mkt = j["bench"].to_numpy() - j["RF"].to_numpy()
        bd, td = nw_ols(y - mkt, X)
        out["alpha_vs_bench_ann"] = float(bd[0] * TRADING_DAYS)
        out["alpha_vs_bench_t"] = float(td[0])
    return out


def main():
    ret = load_returns()
    bench = ret.groupby("date")["ret_1"].mean().sort_index()
    bench = bench[bench.index >= SPLIT]
    ff = read_french(FF5).shift(-1).dropna()
    fac = [c for c in ff.columns if c != "RF"]
    window = sorted(bench.index)
    rows = []
    for extract in ("tierb", "tierb_preclose"):
        d = load_signals(extract, ret)
        for slice_name, min_posts in SLICES.items():
            for h in HORIZONS:
                for label, col in SIGNALS.items():
                    for follow in (True, False):
                        dates, ls, lo, skipped = build_books(d, f"sm_{col}", h, min_posts, follow)
                        if len(dates) < 100:
                            rows.append(dict(extract=extract, slice=slice_name, horizon=h, signal=label,
                                             rule="follow" if follow else "fade", leg="long-only",
                                             days=len(dates), skipped_days=skipped, note="too few days"))
                            continue
                        for leg, series, lo_flag in (("long-short", ls, False), ("long-only", lo, True)):
                            s = pd.Series(series, index=dates).reindex(window)
                            m = regress(s, bench, ff, fac, lo_flag)
                            rows.append(dict(extract=extract, slice=slice_name, horizon=h, signal=label,
                                             rule="follow" if follow else "fade", leg=leg,
                                             skipped_days=skipped, **m))
    df = pd.DataFrame(rows)
    df.to_csv(ART / "a8_tierb.csv", index=False)

    print(f"Tier B, 8 tickers, {len(window)} days from {SPLIT}. Benchmark equal-weight 8, "
          f"{bench.mean() * TRADING_DAYS:+.1%}/yr. A third of 8 tickers is 2 names per leg.")
    print("Reading rule (C14): long-only needs alpha t > 2 AND vs-bench t > 2; long-short its own alpha t > 2.")
    a8 = df[(df.extract == A8[0]) & (df["slice"] == A8[1]) & (df.horizon == A8[2])
            & (df.signal == A8[3]) & (df.rule == A8[4]) & (df.leg == A8[5])]
    print("")
    print("THE A8 CELL, all days, 3 days, untrusted, follow, long-only:")
    for _, r in a8.iterrows():
        print(f"  {r.extract}: return {r.ret_ann:+.1%}/yr against benchmark {r.bench_ann:+.1%}, "
              f"alpha {r.alpha_ann:+.1%} t {r.alpha_t:.2f}, vs benchmark {r.alpha_vs_bench_ann:+.1%} t {r.alpha_vs_bench_t:.2f}")
    pre = df[(df.extract == "tierb_preclose") & (df["slice"] == A8[1]) & (df.horizon == A8[2])
             & (df.signal == A8[3]) & (df.rule == A8[4]) & (df.leg == A8[5])]
    for _, r in pre.iterrows():
        print(f"  {r.extract}: return {r.ret_ann:+.1%}/yr against benchmark {r.bench_ann:+.1%}, "
              f"alpha {r.alpha_ann:+.1%} t {r.alpha_t:.2f}, vs benchmark {r.alpha_vs_bench_ann:+.1%} t {r.alpha_vs_bench_t:.2f}")
    print("  Tier A recorded: +42.8%/yr, alpha t 3.62, vs the equal-weight 38 +22.0%/yr t 2.45")

    print("")
    print("Every long-only follow book, both extracts:")
    print(f"  {'extract':<16}{'slice':<12}{'h':>3}{'signal':<11}{'in mkt':>7}{'ret/yr':>8}{'bench':>8}{'alpha':>8}{'t':>6}{'vs bench':>10}{'t':>6}")
    sub = df[(df.leg == "long-only") & (df.rule == "follow") & df.alpha_t.notna()]
    for _, r in sub.iterrows():
        print(f"  {r.extract:<16}{r['slice']:<12}{int(r.horizon):>3}{r.signal:<11}{r.invested_share:>7.0%}"
              f"{r.ret_ann:>+8.1%}{r.bench_ann:>+8.1%}{r.alpha_ann:>+8.1%}{r.alpha_t:>6.2f}"
              f"{r.alpha_vs_bench_ann:>+10.1%}{r.alpha_vs_bench_t:>6.2f}")
    hit = df[((df.leg == "long-only") & (df.alpha_t > 2) & (df.alpha_vs_bench_t > 2))
             | ((df.leg == "long-short") & (df.alpha_t > 2))]
    print("")
    print(f"books meeting the reading rule: {len(hit)}")
    for _, r in hit.iterrows():
        print(f"  {r.extract} {r['slice']} h{int(r.horizon)} {r.signal} {r.rule} {r.leg}: alpha {r.alpha_ann:+.1%} t {r.alpha_t:.2f}")
    print(f"\nwrote {ART / 'a8_tierb.csv'}")


def self_test():
    # a planted ticker that always rises must end up in the follow long leg and earn it
    days = [f"2024-01-{d:02d}" for d in range(2, 30) if d not in (6, 7, 13, 14, 20, 21, 27, 28)]
    tk = list("ABCDEFGH")
    rows = []
    for dt in days:
        for t in tk:
            rows.append(dict(ticker=t, date=dt, ret_1=0.02 if t == "A" else 0.0,
                             sm_x=1.0 if t == "A" else 0.5, post_count=500))
    d = pd.DataFrame(rows)
    dates, ls, lo, sk = build_books(d, "sm_x", 3, 0, follow=True)
    assert sk == 0 and len(dates) == len(days), (sk, len(dates))
    assert abs(np.mean(lo) - 0.01) < 1e-9, np.mean(lo)   # A plus one zero name, equal weight
    assert abs(np.mean(ls) - 0.01) < 1e-9
    dates, ls, lo, sk = build_books(d, "sm_x", 3, 0, follow=False)
    assert abs(np.mean(ls) + 0.01) < 1e-9
    print("self-test passed: the planted winner lands in the follow leg and the fade leg is its mirror")


if __name__ == "__main__":
    self_test() if "--self-test" in sys.argv else main()
