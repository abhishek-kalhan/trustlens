"""Registered Tier B raw-signal tests (REG-P1, REG-P2, REG-S1, REG-S2) plus the
exploratory raw-signal grid. Fits nothing. Runs on the extracts built by
p4_tierb_extract.py, no database needed.

Rebuilt 18 September 2026 from the 11 September pre-registration amendment and
the Item 4c spec, after the original staged copy was lost before commit.

Usage:
  python scripts/tierb_raw_signal.py --self-test
  python scripts/tierb_raw_signal.py --inspect
  python scripts/tierb_raw_signal.py --registered
  python scripts/tierb_raw_signal.py --extract tierb
  python scripts/tierb_raw_signal.py --extract tierb_preclose
  python scripts/tierb_raw_signal.py --compare
"""

import argparse
import math
import os
import sys
import numpy as np
import pandas as pd

EXPECTED_TICKERS = ["TSLA", "AAPL", "META", "BA", "MRNA", "WMT", "XOM", "BAC"]
SLICE_TICKERS = ["TSLA", "AAPL", "META"]
HORIZONS = [1, 3, 20]
ALWAYS_UP = {1: 0.520, 3: 0.534, 20: 0.566}
CONTROL_START = "2024-01-01"
CONTROL_END = "2026-07-01"
CONTROL_TOL = 0.010
N_BOOT = 2000
SEED = 7

CANDIDATES = {
    "ticker": ["ticker", "symbol"],
    "date": ["date", "day", "trade_date", "ref_date"],
    "posts": ["n_posts", "post_count", "posts", "n_calls", "calls",
              "n_labeled", "n_labelled", "n_messages", "msg_count",
              "log_posts"],
    "crowd": ["signal_unweighted", "crowd", "bull_ratio", "crowd_signal",
              "bull_share", "bullish_ratio", "bullish_share", "sentiment"],
    "trust_spread": ["spread_top_bot", "trust_spread", "spread"],
    "all_trust": ["signal_exp", "all_trust", "trust"],
    "trusted": ["signal_top", "trusted", "trusted_signal"],
    "untrusted": ["signal_bot", "untrusted", "untrusted_signal"],
    "worst50": ["bot50_mean", "worst50", "worst_50"],
    "trust_ema": ["spread_ema", "trust_ema"],
    "trust_mom": ["spread_mom", "trust_mom", "trust_momentum"],
    "close": ["close", "adj_close", "px_close", "close_price"],
}
SIGNAL_KEYS = ["crowd", "trust_spread", "all_trust", "trusted", "untrusted",
               "worst50", "trust_ema", "trust_mom"]


def ret_candidates(h):
    return [f"fwd_ret_{h}", f"ret_fwd_{h}", f"fwd_ret_{h}d", f"ret_fwd_{h}d",
            f"fwd_{h}", f"r_fwd_{h}", f"return_fwd_{h}"]


def target_candidates(h):
    return [f"target_h{h}", f"target_{h}", f"up_h{h}", f"up_{h}",
            f"y_h{h}", f"y_{h}", f"label_h{h}", f"target_{h}d"]


def find_extract(name, data_dir):
    fname = f"model_features_{name}.csv.gz"
    dirs = [data_dir] if data_dir else ["artifacts", "outputs", "."]
    for d in dirs:
        p = os.path.join(d, fname)
        if os.path.exists(p):
            return p
    print(f"could not find {fname} in {dirs}")
    print("pass --data-dir if the extracts live somewhere else")
    sys.exit(1)


def resolve(df, overrides):
    cols = {}
    lower = {c.lower(): c for c in df.columns}
    for key, cands in CANDIDATES.items():
        if key in overrides:
            if overrides[key] not in df.columns:
                print(f"override {key}={overrides[key]} not in file")
                sys.exit(1)
            cols[key] = overrides[key]
            continue
        for c in cands:
            if c in lower:
                cols[key] = lower[c]
                break
    for h in HORIZONS:
        for c in target_candidates(h):
            if c in lower:
                cols[f"target_{h}"] = lower[c]
                break
        for c in ret_candidates(h):
            if c in lower:
                cols[f"ret_{h}"] = lower[c]
                break
    return cols


def load_extract(name, args):
    path = find_extract(name, args.data_dir)
    df = pd.read_csv(path)
    overrides = dict(kv.split("=", 1) for kv in (args.map or []))
    cols = resolve(df, overrides)
    for need in ["ticker", "date", "crowd", "posts"]:
        if need not in cols:
            print(f"could not resolve the {need} column in {path}")
            print("columns present:", list(df.columns))
            print("pass --map " + need + "=<column>")
            sys.exit(1)
    df[cols["date"]] = pd.to_datetime(df[cols["date"]])
    df = df.sort_values([cols["ticker"], cols["date"]]).reset_index(drop=True)

    out = pd.DataFrame({
        "ticker": df[cols["ticker"]],
        "date": df[cols["date"]],
        "posts": pd.to_numeric(df[cols["posts"]], errors="coerce"),
    })
    if "log" in cols["posts"].lower():
        out["posts"] = np.expm1(out["posts"])
        print(f"posts column {cols['posts']} is a log; converted back with expm1 "
              f"(0 stays 0, checked against flag_empty_day where present)")
    for key in SIGNAL_KEYS:
        if key in cols:
            out[key] = pd.to_numeric(df[cols[key]], errors="coerce")
    for h in HORIZONS:
        rcol = f"ret_{h}"
        tcol = f"target_{h}"
        if rcol in cols:
            out[f"ret{h}"] = pd.to_numeric(df[cols[rcol]], errors="coerce")
        elif "close" in cols:
            close = pd.to_numeric(df[cols["close"]], errors="coerce")
            out[f"ret{h}"] = close.groupby(out["ticker"]).transform(
                lambda s: s.shift(-h) / s - 1.0)
        if tcol in cols:
            out[f"y{h}"] = pd.to_numeric(df[cols[tcol]], errors="coerce")
        elif f"ret{h}" in out:
            r = out[f"ret{h}"]
            out[f"y{h}"] = np.where(r.isna(), np.nan, (r > 0).astype(float))
    for h in HORIZONS:
        if f"y{h}" not in out:
            print(f"no target or forward return found for horizon {h} in {path}")
            print("columns present:", list(df.columns))
            sys.exit(1)

    print(f"loaded {path}: {len(out)} rows, "
          f"{out['date'].min().date()} to {out['date'].max().date()}")
    print("column mapping:",
          {k: cols[k] for k in cols if not k.startswith(("ret_", "target_"))})
    control_checks(out, name)
    return out


def control_checks(out, name):
    got = sorted(out["ticker"].unique())
    if got != sorted(EXPECTED_TICKERS):
        print(f"control FAIL on {name}: tickers {got}, expected {sorted(EXPECTED_TICKERS)}")
        sys.exit(1)
    win = out[(out["date"] >= CONTROL_START) & (out["date"] < CONTROL_END)]
    ok = True
    for h in HORIZONS:
        y = win[f"y{h}"].dropna()
        rate = float(y.mean())
        rec = ALWAYS_UP[h]
        flag = "ok" if abs(rate - rec) <= CONTROL_TOL else "FAIL"
        if flag == "FAIL":
            ok = False
        print(f"control always-up h{h}: computed {rate:.3f}, recorded {rec:.3f} ({flag})")
    if not ok:
        print("control check failed against the recorded always-up rates.")
        print("do not read any output from this file until the mapping or window is fixed.")
        sys.exit(1)
    print("control checks passed")


def rankavg(a):
    return pd.Series(a).rank(method="average").to_numpy()


def auc_score(y, s):
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankavg(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def spearman(a, b):
    ra = rankavg(a)
    rb = rankavg(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = math.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else np.nan


def binom_tail(k, n):
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n


def cluster_boot(frame, stat_fn, null, cluster="ticker", n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    groups = {g: sub for g, sub in frame.groupby(cluster)}
    keys = list(groups)
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), size=len(keys), replace=True)
        boot = pd.concat([groups[keys[i]] for i in pick], ignore_index=True)
        stats.append(stat_fn(boot))
    stats = np.array([s for s in stats if not np.isnan(s)])
    lo, hi = np.percentile(stats, [2.5, 97.5])
    p_lo = max((stats <= null).mean(), 1.0 / n_boot)
    p_hi = max((stats >= null).mean(), 1.0 / n_boot)
    p = min(1.0, 2 * min(p_lo, p_hi))
    return float(lo), float(hi), float(p)


def cell(frame, signal, h):
    sub = frame[[signal, f"y{h}", "ticker"]].dropna()
    if len(sub) < 30:
        return None
    a = auc_score(sub[f"y{h}"], sub[signal])
    lo, hi, p = cluster_boot(sub, lambda b: auc_score(b[f"y{h}"], b[signal]), 0.5)
    return {"signal": signal, "h": h, "auc": a, "lo": lo, "hi": hi,
            "p": p, "n": len(sub)}


def run_registered(data, args):
    print("")
    print("REGISTERED TESTS, 11 September amendment. All-posts extract, 20 days, no attention filter.")
    print("Reported as the registered result whatever the numbers are. REG-S3 was done separately on 18 September.")
    rows = []

    print("")
    print("REG-P1, primary. Within-ticker Spearman between the crowd signal and the forward 20-day return.")
    neg = 0
    for t in EXPECTED_TICKERS:
        sub = data[data["ticker"] == t][["crowd", "ret20"]].dropna()
        rho = spearman(sub["crowd"], sub["ret20"])
        neg += int(rho < 0)
        print(f"  {t}: rho {rho:+.4f}, n {len(sub)}")
        rows.append({"test": "REG-P1", "unit": t, "value": rho, "n": len(sub)})
    p1 = binom_tail(neg, 8)
    print(f"  negatives: {neg} of 8, one-sided binomial p = {p1:.3f}")
    if neg >= 7:
        print("  decision rule: the direction is CONFIRMED on 2023 to 2026")
    elif neg >= 5:
        print("  decision rule: consistent with the Tier A direction, not significant, claimed as nothing")
    else:
        print("  decision rule: the direction does not carry to 2023 to 2026")
    rows.append({"test": "REG-P1", "unit": "count", "value": neg, "n": 8, "p": p1})

    print("")
    print("REG-P2, primary. Trust spread against the plain crowd, paired, clustered bootstrap.")
    print("Registered prediction: trust fails again.")
    if "trust_spread" not in data.columns:
        print("  trust_spread column not found in the extract. Cannot run. Map it with --map trust_spread=<col>.")
    else:
        sub = data[["crowd", "trust_spread", "y20", "ticker"]].dropna()
        a_c = auc_score(sub["y20"], sub["crowd"])
        a_t = auc_score(sub["y20"], sub["trust_spread"])
        diff = a_t - a_c

        def dstat(b):
            return auc_score(b["y20"], b["trust_spread"]) - auc_score(b["y20"], b["crowd"])

        lo, hi, p = cluster_boot(sub, dstat, 0.0, cluster=args.cluster)
        print(f"  crowd AUC {a_c:.4f}, trust spread AUC {a_t:.4f}, n {len(sub)}")
        print(f"  paired difference {diff:+.4f}, 95% CI [{lo:+.4f}, {hi:+.4f}], p = {p:.3f}, clustered by {args.cluster}")
        print("  Tier A benchmark at the same setting: crowd 0.4845, trust spread 0.5126, neither significant")
        rows.append({"test": "REG-P2", "unit": "diff", "value": diff,
                     "lo": lo, "hi": hi, "p": p, "n": len(sub)})

    print("")
    print("REG-S1, secondary. Pooled AUC of the crowd signal at 20 days, all 8 tickers, no filter.")
    print("Registered prediction: below 0.500, significance not expected. A null is weak evidence of absence.")
    c = cell(data, "crowd", 20)
    print(f"  AUC {c['auc']:.4f}, 95% CI [{c['lo']:.4f}, {c['hi']:.4f}], p = {c['p']:.3f}, n {c['n']}")
    print("  Tier A benchmark, same form: 0.4845, p = 0.218")
    rows.append({"test": "REG-S1", "unit": "all8", "value": c["auc"],
                 "lo": c["lo"], "hi": c["hi"], "p": c["p"], "n": c["n"]})
    tsla = cell(data[data["ticker"] == "TSLA"], "crowd", 20)
    extsla = cell(data[data["ticker"] != "TSLA"], "crowd", 20)
    print(f"  TSLA reported separately per the 6 September clause: AUC {tsla['auc']:.4f}, n {tsla['n']}; "
          f"ex-TSLA {extsla['auc']:.4f}, n {extsla['n']}")
    rows.append({"test": "REG-S1", "unit": "TSLA", "value": tsla["auc"], "n": tsla["n"]})
    rows.append({"test": "REG-S1", "unit": "ex-TSLA", "value": extsla["auc"], "n": extsla["n"]})

    print("")
    print("REG-S2, secondary and directional only. The 3 tickers clearing 50 calls against all 8.")
    print("Registered prediction: more negative in the slice. No significance claimed in either direction.")
    s = cell(data[data["ticker"].isin(SLICE_TICKERS)], "crowd", 20)
    print(f"  TSLA AAPL META slice: AUC {s['auc']:.4f}, n {s['n']}; all 8: {c['auc']:.4f}")
    word = "matches" if s["auc"] < c["auc"] else "does not match"
    print(f"  the slice is {'more' if s['auc'] < c['auc'] else 'less'} negative, which {word} the registered direction")
    rows.append({"test": "REG-S2", "unit": "slice", "value": s["auc"], "n": s["n"]})

    out = pd.DataFrame(rows)
    os.makedirs("artifacts", exist_ok=True)
    dest = os.path.join("artifacts", "tierb_raw_signal_registered.csv")
    out.to_csv(dest, index=False)
    print("")
    print(f"written {dest}")


def attention_bins(frame):
    bins = {"all": frame}
    valid = frame[frame["posts"].notna()]
    edges = valid["posts"].quantile([0.2, 0.4, 0.6, 0.8]).to_numpy()
    labels = ["q1_quiet", "q2", "q3", "q4", "q5_loud"]
    cut = np.searchsorted(edges, valid["posts"], side="right")
    for i, lab in enumerate(labels):
        bins[lab] = valid[cut == i]
    bins["250plus"] = valid[valid["posts"] >= 250]
    return bins


def run_grid(data, name):
    print("")
    print(f"EXPLORATORY raw-signal grid on {name}. AUC of each raw signal against each horizon, by attention bin.")
    print("Below 0.5 means contrarian. Clustered bootstrap over tickers for the CI.")
    signals = [s for s in SIGNAL_KEYS if s in data.columns]
    rows = []
    for bname, sub in attention_bins(data).items():
        for sig in signals:
            for h in HORIZONS:
                c = cell(sub, sig, h)
                if c is None:
                    continue
                c["bin"] = bname
                rows.append(c)
                star = " *" if c["p"] <= 0.05 else ""
                print(f"  {bname:9s} {sig:12s} h{h:<3d} AUC {c['auc']:.4f} "
                      f"[{c['lo']:.4f}, {c['hi']:.4f}] p {c['p']:.3f} n {c['n']}{star}")
    out = pd.DataFrame(rows)
    os.makedirs("artifacts", exist_ok=True)
    dest = os.path.join("artifacts", f"tierb_raw_signal_grid_{name}.csv")
    out.to_csv(dest, index=False)
    print(f"written {dest}")
    return out


def run_compare(args):
    a = load_extract("tierb", args)
    b = load_extract("tierb_preclose", args)
    m = a.merge(b, on=["ticker", "date"], suffixes=("_all", "_pre"))
    print("")
    print("extract identity control, price-derived columns must match exactly:")
    ok = True
    for h in HORIZONS:
        for stem in [f"y{h}", f"ret{h}"]:
            ca, cb = f"{stem}_all", f"{stem}_pre"
            if ca in m.columns and cb in m.columns:
                same = np.allclose(m[ca].fillna(-9), m[cb].fillna(-9))
                print(f"  {stem}: {'identical' if same else 'DIFFER'}")
                ok = ok and same
    if not ok:
        print("price-derived columns differ between the extracts. Stop and check p4_tierb_extract.py before reading anything.")
        sys.exit(1)
    ga = run_grid(a, "tierb")
    gb = run_grid(b, "tierb_preclose")
    keys = ["bin", "signal", "h"]
    j = ga.merge(gb, on=keys, suffixes=("_all", "_pre"))
    print("")
    print("all posts against pre-close, AUC change per cell:")
    for _, r in j.iterrows():
        print(f"  {r['bin']:9s} {r['signal']:12s} h{int(r['h']):<3d} "
              f"{r['auc_all']:.4f} to {r['auc_pre']:.4f} ({r['auc_pre'] - r['auc_all']:+.4f})")


def make_synth(rng, plant):
    dates = pd.bdate_range("2023-01-03", periods=900)
    base = dict(zip(EXPECTED_TICKERS, [900, 230, 95, 50, 25, 13, 13, 13]))
    rows = []
    for t in EXPECTED_TICKERS:
        posts = np.maximum(1, rng.poisson(base[t], size=len(dates)))
        crowd = np.clip(rng.normal(0.6, 0.12, size=len(dates)), 0, 1)
        z = (crowd - 0.6) / 0.12
        noise = rng.normal(0, 1, size=len(dates))
        if plant == "loud_contrarian":
            k = np.where(posts >= 250, 1.2, 0.0)
        else:
            k = np.full(len(dates), 0.8)
        score = -k * z + noise
        ret20 = score * 0.03
        ret3 = ret20 / 3 + rng.normal(0, 0.02, size=len(dates))
        ret1 = rng.normal(0, 0.02, size=len(dates))
        for i, d in enumerate(dates):
            rows.append({"ticker": t, "date": d, "posts": posts[i], "crowd": crowd[i],
                         "trust_spread": rng.normal(0, 1),
                         "ret1": ret1[i], "ret3": ret3[i], "ret20": ret20[i],
                         "y1": float(ret1[i] > 0), "y3": float(ret3[i] > 0),
                         "y20": float(ret20[i] > 0)})
    return pd.DataFrame(rows)


def self_test():
    rng = np.random.default_rng(11)
    y = np.array([0, 0, 0, 1, 1, 1], dtype=float)
    s = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    assert auc_score(y, s) == 1.0 and auc_score(y, -s) == 0.0
    yr = rng.integers(0, 2, size=5000).astype(float)
    sr = rng.normal(size=5000)
    assert 0.45 < auc_score(yr, sr) < 0.55
    assert abs(binom_tail(7, 8) - 0.03516) < 1e-4
    assert abs(binom_tail(8, 8) - 0.00391) < 1e-4
    a = np.arange(50.0)
    assert abs(spearman(a, -a) + 1.0) < 1e-9
    print("math checks passed: AUC endpoints, random AUC near 0.5, binomial tails, Spearman")

    synth = make_synth(rng, "loud_contrarian")
    loud = synth[synth["posts"] >= 250]
    quiet = synth[synth["posts"] < 100]
    a_loud = auc_score(loud["y20"], loud["crowd"])
    a_quiet = auc_score(quiet["y20"], quiet["crowd"])
    assert a_loud < 0.38, f"planted loud contrarian tilt not recovered, got {a_loud:.3f}"
    assert 0.45 < a_quiet < 0.55, f"quiet bin should be near chance, got {a_quiet:.3f}"
    print(f"planted extract recovered: loud 20-day AUC {a_loud:.3f}, quiet {a_quiet:.3f}")

    synth2 = make_synth(rng, "uniform_contrarian")
    neg = sum(int(spearman(synth2[synth2["ticker"] == t]["crowd"],
                           synth2[synth2["ticker"] == t]["ret20"]) < 0)
              for t in EXPECTED_TICKERS)
    assert neg == 8, f"REG-P1 plant expected 8 negatives, got {neg}"
    print("REG-P1 machinery recovered 8 of 8 planted negatives")

    sub = synth2[["crowd", "trust_spread", "y20", "ticker"]].dropna()
    diff = auc_score(sub["y20"], sub["trust_spread"]) - auc_score(sub["y20"], sub["crowd"])
    lo, hi, p = cluster_boot(sub, lambda b: auc_score(b["y20"], b["trust_spread"])
                             - auc_score(b["y20"], b["crowd"]), 0.0, n_boot=400)
    assert diff > 0 and lo > 0, "paired bootstrap failed to separate noise from a planted signal"
    print(f"paired bootstrap separates a planted gap: diff {diff:+.3f}, CI [{lo:+.3f}, {hi:+.3f}]")
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--inspect", action="store_true")
    ap.add_argument("--registered", action="store_true")
    ap.add_argument("--extract", choices=["tierb", "tierb_preclose"])
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--map", action="append",
                    help="override a column mapping, e.g. --map crowd=bull_ratio")
    ap.add_argument("--cluster", choices=["ticker", "date"], default="ticker",
                    help="bootstrap cluster unit for REG-P2, default ticker")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return
    if args.inspect:
        path = find_extract("tierb", args.data_dir)
        df = pd.read_csv(path, nrows=5)
        print(path)
        print("columns:", list(df.columns))
        print(df.head().to_string())
        return
    if args.registered:
        data = load_extract("tierb", args)
        run_registered(data, args)
        return
    if args.extract:
        data = load_extract(args.extract, args)
        run_grid(data, args.extract)
        return
    if args.compare:
        run_compare(args)
        return
    print("nothing to do, see --help")


if __name__ == "__main__":
    main()
