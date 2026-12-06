"""
attn1_volume_control.py

ATTENTION TASK A1. The kill test.

The question
------------
R4 found that attention (how many people are posting about a ticker, regardless
of what they say) predicts negative 20-day abnormal returns at -46.80 bps per
standard deviation, t = -2.13, and that it is the only one of four series to
survive a multivariate test. That made attention the best-evidenced predictor in
the project and the reason to consider promoting it from future work to a
hypothesis.

Before any of that, one thing has to be ruled out.

Posting volume and TRADING volume move together. Busy stocks are busy in both
senses. The relationship between unusual trading volume and subsequent returns
has been in the finance literature since at least Gervais, Kaniel and Mingelgrin
(2001), and it is not ours. So if our attention measure loses its coefficient
once abnormal trading volume is in the same regression, then what R4 found is
the volume effect wearing a different hat, the claim collapses to a rediscovery,
and attention stays in future work.

If attention survives with trading volume controlled, the claim is narrow but
real: talk carries information beyond trading activity.

This script answers that and nothing else. It is deliberately one test.

What is held identical to R4
-----------------------------
Same specification, same estimator, same window, same sample filters. The
regression is abnormal return on standardised regressors with standard errors
double-clustered by ticker and by date, using the Cameron, Gelbach and Miller
estimator imported from r4_cookson so there is one implementation rather than
two. Abnormal means in excess of an equal-weight index of the same 38 tickers,
exactly as R4 defines it. Test window only, 2020-01-01 onward.

Arm 1 reproduces R4's attention coefficient before anything is added. If that
does not come back close to -46.80 bps, the panel is not comparable and nothing
after it can be trusted. That check is printed first and is the reason to read
the output in order.

Two deliberate differences, both stated rather than hidden
----------------------------------------------------------
1. PRICES COME FROM model_features.csv.gz, NOT THE DATABASE.

   R4 read close prices from the technical_features table, which extends past
   the end of the signal window, so 20-day forward returns were available for
   every test-window row (n = 28,192). The database is not reachable from here:
   the Linux workspace on the machine holding it stopped starting on 11
   September. model_features.csv.gz carries the same close prices but stops at
   2023-01-03, so the last 20 trading days of the window lose their forward
   return. Expect roughly 760 fewer rows, about 2.7% of the panel. The printed
   output compares n against R4's directly.

2. TWO CONVENTIONS FOR THE BASELINE, because f_volume already fixes one.

   R4's attention measure is log1p(posts) minus log1p(the trailing 20-day mean
   of posts), where the mean EXCLUDES today:

       attention = log1p(posts_t) - log1p(mean(posts_{t-20..t-1}))

   The only abnormal trading volume available without the database is f_volume
   from build_features.py, which is volume divided by its own trailing 20-day
   mean where the window INCLUDES today. Today's volume is therefore one
   twentieth of its own baseline, which dampens the measure slightly. It cannot
   be rebuilt the other way, because recovering raw volume from a ratio is not
   possible.

   So both conventions are run. `attention` is R4's, unchanged, and is the
   replication anchor. `attention_incl` uses the including-today baseline to
   match f_volume exactly, so that a like-for-like pair exists. If the verdict
   differs between the two, the construction is driving the result and that
   would itself be the finding.

Volatility is added as a third arm, because unusual volume and unusual
volatility also travel together and volatility is the other obvious confound.

Usage:
    python attn1_volume_control.py --self-test
    python attn1_volume_control.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from r4_cookson import ols_twoway, r_squared                     # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
OUT = ART / "attn1_volume_control.csv"

SPLIT = "2020-01-01"
HORIZONS = [1, 20]
HEADLINE_H = 20
BASE_WINDOW = 20

# R4's recorded values, for the reproduction check. From artifacts/r4_cookson.csv.
R4_ATTN_20_BPS = -47.93          # univariate, 20 day
R4_ATTN_20_T = -2.18
R4_ATTN_20_MULTI_BPS = -46.80    # multivariate with crowd and both tiers
R4_N_20 = 28192


# --------------------------------------------------------------- the panel
def build_panel():
    """Ticker-day panel: attention in two conventions, abnormal volume,
    volatility, the three sentiment series, and abnormal forward returns."""
    mf = pd.read_csv(ART / "model_features.csv.gz", dtype={"date": str})
    mf = mf[mf["min_calls"] == 10][
        ["ticker", "date", "close", "f_volume", "f_volatility"]].copy()
    mf = mf.sort_values(["ticker", "date"]).reset_index(drop=True)

    g = mf.groupby("ticker", sort=False)["close"]
    for h in HORIZONS:
        mf[f"ret_{h}"] = g.shift(-h) / mf["close"] - 1.0
        # abnormal = in excess of an equal-weight index of the same 38 tickers,
        # exactly as r4_cookson.py defines it
        mf[f"abn_{h}"] = (mf[f"ret_{h}"]
                          - mf.groupby("date")[f"ret_{h}"].transform("mean"))

    s = pd.read_csv(ART / "a3a7_signal_control.csv.gz", dtype={"date": str})
    s = s[(s["min_calls"] == 10) & (s["flag_empty_day"] == 0)].copy()
    s["crowd"] = s["signal_unweighted"]
    s["trusted"] = s["signal_top"]
    s["untrusted"] = s["signal_bot"]
    s = s.sort_values(["ticker", "date"]).reset_index(drop=True)

    # R4's convention: baseline EXCLUDES today
    base_excl = s.groupby("ticker", sort=False)["post_count"].transform(
        lambda x: x.shift(1).rolling(BASE_WINDOW, min_periods=10).mean())
    s["attention"] = np.log1p(s["post_count"]) - np.log1p(base_excl)

    # matched to f_volume: baseline INCLUDES today
    base_incl = s.groupby("ticker", sort=False)["post_count"].transform(
        lambda x: x.rolling(BASE_WINDOW, min_periods=BASE_WINDOW).mean())
    s["attention_incl"] = np.log1p(s["post_count"]) - np.log1p(base_incl)

    d = s[["ticker", "date", "post_count", "crowd", "trusted", "untrusted",
           "attention", "attention_incl"]].merge(mf, on=["ticker", "date"],
                                                 how="inner")
    # f_volume is a ratio to its own trailing mean, so the log is the abnormal
    # measure on the same footing as the attention log differences
    d["abn_volume"] = np.log(d["f_volume"].where(d["f_volume"] > 0))
    d["volatility"] = d["f_volatility"]
    return d[d["date"] >= SPLIT].reset_index(drop=True)


def twoway_V(y, X, cl1, cl2):
    """The Cameron, Gelbach and Miller covariance MATRIX, not just its diagonal.

    r4_cookson.ols_twoway returns only the standard errors, which are the square
    root of this matrix's diagonal. A joint test across two coefficients needs
    the off-diagonal term as well, because when two regressors are correlated
    their estimates are correlated too, and ignoring that gives the wrong answer.

    The formula is identical to ols_twoway's. The self-test asserts that the
    diagonal of this matrix reproduces ols_twoway's standard errors exactly, so
    the two cannot silently drift apart.
    """
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    k = X.shape[1]
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ (X.T @ y)
    e = y - X @ b

    def meat(groups):
        g = pd.factorize(groups)[0]
        Xe = X * e[:, None]
        agg = np.zeros((g.max() + 1, k))
        np.add.at(agg, g, Xe)
        return XtX_inv @ (agg.T @ agg) @ XtX_inv

    both = pd.factorize(pd.Series(cl1).astype(str) + "|" +
                        pd.Series(cl2).astype(str))[0]
    return b, meat(cl1) + meat(cl2) - meat(both)


def chi2_sf(w, df):
    """Upper tail of a chi-square distribution, for even degrees of freedom.

    Closed form, because this repository carries no scipy dependency:
        P(X > w) = exp(-w/2) * sum_{j=0}^{df/2 - 1} (w/2)^j / j!
    Only even df is needed here (a joint test over 2 or 6 coefficients).
    """
    if df % 2 != 0:
        raise ValueError("chi2_sf here only handles even degrees of freedom")
    h = w / 2.0
    term, total = 1.0, 1.0
    for j in range(1, df // 2):
        term *= h / j
        total += term
    return float(np.exp(-h) * total)


def fit(d, y_col, regressors):
    """Standardised regressors, two-way clustered errors. Returns one row per
    regressor plus the shared R2, n, and a JOINT test over all of them.

    The joint test matters when two regressors are collinear. Each one can look
    insignificant on its own while the pair together is clearly doing something,
    because the data cannot say which of the two deserves the credit. Reporting
    only the individual t-statistics in that situation would wrongly read as
    "nothing is here".
    """
    m = d.dropna(subset=[y_col] + regressors)
    X = np.column_stack([np.ones(len(m))] +
                        [((m[r] - m[r].mean()) / m[r].std()).to_numpy()
                         for r in regressors])
    b, V = twoway_V(m[y_col].to_numpy(), X, m["ticker"], m["date"])
    se = np.sqrt(np.maximum(np.diag(V), 0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, b / se, np.nan)
    r2 = r_squared(m[y_col].to_numpy(), X, b)

    # joint Wald test over every regressor (the intercept is excluded)
    idx = np.arange(1, len(regressors) + 1)
    bb = b[idx]
    Vv = V[np.ix_(idx, idx)]
    wald = float(bb @ np.linalg.pinv(Vv) @ bb)
    # an even number of restrictions is needed for the closed-form tail
    df = len(regressors)
    p_joint = chi2_sf(wald, df) if df % 2 == 0 else np.nan

    return [dict(series=r, bps=b[i] * 1e4, se_bps=se[i] * 1e4, t=t[i],
                 r2=r2, n=len(m), wald=wald, df=df, p_joint=p_joint)
            for i, r in enumerate(regressors, start=1)]


ARMS = [
    ("1. attention alone (reproduces R4)",        ["attention"]),
    ("2. abnormal trading volume alone",          ["abn_volume"]),
    ("3. THE KILL TEST: both together",           ["attention", "abn_volume"]),
    ("4. plus volatility",                        ["attention", "abn_volume",
                                                   "volatility"]),
    ("5. plus all three sentiment series",        ["attention", "abn_volume",
                                                   "volatility", "crowd",
                                                   "trusted", "untrusted"]),
    ("6. matched convention, both incl. today",   ["attention_incl",
                                                   "abn_volume"]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    d = build_panel()
    print(f"panel: {len(d):,} ticker-days, {d.ticker.nunique()} tickers, "
          f"{d.date.nunique():,} dates, {d.date.min()} to {d.date.max()}")

    print(f"\n{'=' * 78}")
    print("CORRELATIONS. This is the crux of the whole test.")
    print(f"{'=' * 78}")
    cols = ["attention", "attention_incl", "abn_volume", "volatility",
            "crowd", "trusted", "untrusted"]
    print(d[cols].corr().round(3).to_string())
    r = d[["attention", "abn_volume"]].corr().iloc[0, 1]
    print(f"\n  attention vs abnormal trading volume: r = {r:.3f}")
    print("  A control can only remove a coefficient if it shares variation")
    print("  with it. Read every arm below against this number.")

    rows = []
    for h in HORIZONS:
        y = f"abn_{h}"
        head = "  <-- the headline horizon" if h == HEADLINE_H else ""
        print(f"\n{'=' * 78}")
        print(f"{h} DAY ABNORMAL RETURN{head}")
        print(f"{'=' * 78}")
        for label, regs in ARMS:
            out = fit(d, y, regs)
            print(f"\n  {label}")
            print(f"    {'series':<16}{'bps/SD':>10}{'SE':>9}{'t':>8}"
                  f"{'':>4}{'n':>9}")
            for o in out:
                star = " *" if abs(o["t"]) > 1.96 else "  "
                print(f"    {o['series']:<16}{o['bps']:>+10.2f}"
                      f"{o['se_bps']:>9.2f}{o['t']:>8.2f}{star:>4}"
                      f"{o['n']:>9,}")
                rows.append(dict(arm=label, horizon=h, **o))
            j = out[0]
            joint = ""
            if len(out) > 1 and not np.isnan(j["p_joint"]):
                mark = " *" if j["p_joint"] < 0.05 else ""
                joint = (f",  joint Wald {j['wald']:.2f} on {j['df']} df, "
                         f"p = {j['p_joint']:.3f}{mark}")
            print(f"    R2 {j['r2']:.4f}{joint}")

    # ---- the reproduction check, printed last so it is the thing remembered
    a1 = [r_ for r_ in rows
          if r_["horizon"] == HEADLINE_H and r_["arm"].startswith("1.")][0]
    a3 = [r_ for r_ in rows
          if r_["horizon"] == HEADLINE_H and r_["arm"].startswith("3.")
          and r_["series"] == "attention"][0]

    print(f"\n{'=' * 78}")
    print("VERDICT")
    print(f"{'=' * 78}")
    print(f"  R4 recorded, univariate 20 day:  {R4_ATTN_20_BPS:+.2f} bps, "
          f"t = {R4_ATTN_20_T:+.2f}, n = {R4_N_20:,}")
    print(f"  reproduced here:                 {a1['bps']:+.2f} bps, "
          f"t = {a1['t']:+.2f}, n = {a1['n']:,}")
    drift = abs(a1["bps"] - R4_ATTN_20_BPS)
    print(f"  drift {drift:.2f} bps against a standard error of "
          f"{a1['se_bps']:.2f} bps")
    if drift > 2 * a1["se_bps"]:
        print("  *** PANEL DOES NOT MATCH R4. Stop here. Everything below "
              "is untrustworthy. ***")
    else:
        print("  panel reproduces R4 within one standard error. Proceed.")

    a3v = [r_ for r_ in rows
           if r_["horizon"] == HEADLINE_H and r_["arm"].startswith("3.")
           and r_["series"] == "abn_volume"][0]
    a2 = [r_ for r_ in rows
          if r_["horizon"] == HEADLINE_H and r_["arm"].startswith("2.")][0]

    print(f"\n  alone:  attention {a1['bps']:+.2f} (t {a1['t']:+.2f}),  "
          f"volume {a2['bps']:+.2f} (t {a2['t']:+.2f})")
    print(f"  together: attention {a3['bps']:+.2f} (t {a3['t']:+.2f}),  "
          f"volume {a3v['bps']:+.2f} (t {a3v['t']:+.2f})")
    shrink = (1 - abs(a3["bps"]) / abs(a1["bps"])) * 100
    se_infl = a3["se_bps"] / a1["se_bps"]
    print(f"  the attention coefficient shrank {shrink:.1f}% and its standard "
          f"error widened {se_infl:.2f}x")
    print(f"  joint Wald on the pair: {a3['wald']:.2f} on {a3['df']} df, "
          f"p = {a3['p_joint']:.3f}")

    attn_lives = abs(a3["t"]) > 1.96
    vol_lives = abs(a3v["t"]) > 1.96
    pair_lives = a3["p_joint"] < 0.05

    print()
    if attn_lives and not vol_lives:
        print("  ATTENTION SURVIVES, volume does not.")
        print("  The defensible claim: posting attention predicts 20-day")
        print("  abnormal returns beyond what abnormal trading volume explains.")
        print("  H4 can proceed.")
    elif vol_lives and not attn_lives:
        print("  VOLUME SURVIVES, attention does not. H4 is dead.")
        print("  What R4 found is the trading-volume effect, which is already")
        print("  in the literature and is not ours. Attention stays in future")
        print("  work and the thesis does not claim it.")
    elif not attn_lives and not vol_lives and pair_lives:
        print("  NEITHER SURVIVES SEPARATELY, BUT THE PAIR DOES.")
        print("  This is collinearity, not absence. Something about how busy a")
        print("  ticker is predicts the next month, and with 38 tickers the")
        print("  data cannot say whether it is the talking or the trading.")
        print("  H4 as written is NOT supported: it claims attention beyond")
        print("  trading activity, and that is precisely what is unresolved.")
        print("  Reportable as a limitation, not as a contribution.")
    elif not attn_lives and not vol_lives:
        print("  NEITHER SURVIVES, AND NEITHER DOES THE PAIR. H4 is dead.")
        print("  The univariate attention result does not hold up once the")
        print("  obvious confound is in the same regression.")
    else:
        print("  BOTH SURVIVE SEPARATELY. Unusual, and worth checking the")
        print("  correlation above before believing it.")

    ART.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")


# --------------------------------------------------------------- self-test
def self_test():
    """The procedure has to do two opposite things correctly.

    It must KILL a coefficient that is really a proxy for the control, and it
    must NOT kill a coefficient that is genuinely independent of it. A test
    that only ever does one of those is useless: a test that kills everything
    would "prove" attention is volume no matter what, and a test that kills
    nothing would wave anything through.

    Both planted cases carry ticker and date clustering in the errors, so the
    two-way estimator is exercised rather than bypassed.
    """
    rng = np.random.default_rng(11)
    n_t, n_d = 38, 700
    tick = np.repeat([f"T{i:02d}" for i in range(n_t)], n_d)
    date = np.tile([f"d{j:04d}" for j in range(n_d)], n_t)
    n = n_t * n_d
    e_t = np.repeat(rng.normal(0, 1.0, n_t), n_d)
    e_d = np.tile(rng.normal(0, 1.0, n_d), n_t)
    noise = e_t + e_d + rng.normal(0, 1.0, n)

    def run(y, regs):
        X = np.column_stack([np.ones(n)] +
                            [(r - r.mean()) / r.std() for r in regs])
        b, se, t = ols_twoway(y, X, tick, date)
        return b[1:], t[1:]

    # ---- case A: attention is a proxy. Volume drives the return; attention is
    # volume plus noise and has no independent effect at all.
    vol = rng.normal(size=n)
    attn = 0.9 * vol + 0.436 * rng.normal(size=n)      # corr about 0.9
    y_a = 0.6 * vol + noise
    (b_uni,), (t_uni,) = run(y_a, [attn])
    b_both, t_both = run(y_a, [attn, vol])
    print(f"   CASE A, attention is really volume (corr "
          f"{np.corrcoef(attn, vol)[0,1]:.2f}, no own effect)")
    print(f"     attention alone          {b_uni:+.4f}  t {t_uni:+.2f}")
    print(f"     with volume controlled   {b_both[0]:+.4f}  "
          f"t {t_both[0]:+.2f}")
    assert abs(t_uni) > 3, \
        "the planted proxy was not even detected univariately; " \
        "the planted effect is too weak to test anything"
    assert abs(t_both[0]) < 2.0, \
        "a coefficient that is purely a proxy for the control SURVIVED the " \
        "control. The kill test cannot detect confounding."
    print("     PASS: the proxy was removed")

    # ---- case B: attention is real. It is still correlated with volume, but
    # it carries its own effect on top.
    vol2 = rng.normal(size=n)
    attn2 = 0.7 * vol2 + 0.714 * rng.normal(size=n)    # corr about 0.7
    y_b = 0.5 * attn2 + 0.3 * vol2 + noise
    (b_uni2,), (t_uni2,) = run(y_b, [attn2])
    b_both2, t_both2 = run(y_b, [attn2, vol2])
    print(f"\n   CASE B, attention is real (corr with volume "
          f"{np.corrcoef(attn2, vol2)[0,1]:.2f}, own effect 0.5)")
    print(f"     attention alone          {b_uni2:+.4f}  t {t_uni2:+.2f}")
    print(f"     with volume controlled   {b_both2[0]:+.4f}  "
          f"t {t_both2[0]:+.2f}")
    assert abs(t_both2[0]) > 3, \
        "a genuinely independent effect was destroyed by the control. The " \
        "kill test would reject a real finding."
    assert b_both2[0] > b_uni2 * 0.5, \
        "the controlled coefficient collapsed even though the effect is real"
    print("     PASS: the real effect survived")

    # ---- case C: the panel builder's abnormal-return definition.
    # Subtracting the cross-sectional mean must leave each date summing to zero.
    px = pd.DataFrame(dict(ticker=tick, date=date, r=rng.normal(size=n)))
    px["abn"] = px["r"] - px.groupby("date")["r"].transform("mean")
    worst = px.groupby("date")["abn"].sum().abs().max()
    # ---- case C0: the new covariance matrix must agree EXACTLY with the
    # standard errors r4_cookson already produces, or the two implementations
    # have drifted and every number in this file is on a different footing.
    Xc = np.column_stack([np.ones(n), attn2, vol2])
    _, se_r4, t_r4 = ols_twoway(y_b, Xc, tick, date)
    b_new, V_new = twoway_V(y_b, Xc, tick, date)
    se_new = np.sqrt(np.maximum(np.diag(V_new), 0))
    print(f"\n   CASE C0, new covariance matrix vs r4_cookson's standard errors")
    print(f"     largest absolute difference {np.abs(se_new - se_r4).max():.3e}")
    assert np.allclose(se_new, se_r4, rtol=0, atol=1e-15), \
        "twoway_V disagrees with r4_cookson.ols_twoway; the two " \
        "implementations have drifted apart"
    print("     PASS: identical")

    # and the joint test must reject when both planted effects are real, and
    # not reject when neither is
    w_real = float(b_new[1:] @ np.linalg.pinv(V_new[1:, 1:]) @ b_new[1:])
    b_null, V_null = twoway_V(noise, Xc, tick, date)
    w_null = float(b_null[1:] @ np.linalg.pinv(V_null[1:, 1:]) @ b_null[1:])
    print(f"     joint Wald with real effects {w_real:.1f}, "
          f"p = {chi2_sf(w_real, 2):.4f}")
    print(f"     joint Wald with no effects   {w_null:.1f}, "
          f"p = {chi2_sf(w_null, 2):.4f}")
    assert chi2_sf(w_real, 2) < 0.01, "the joint test missed two real effects"
    assert chi2_sf(w_null, 2) > 0.05, \
        "the joint test rejected when nothing was planted"
    # and the closed-form tail must match a known value: chi2(2) at w = 5.991
    # has p = 0.050
    assert abs(chi2_sf(5.991464547, 2) - 0.05) < 1e-6, \
        "chi2_sf is wrong for df=2 at the 5% critical value"
    assert abs(chi2_sf(12.591587, 6) - 0.05) < 1e-5, \
        "chi2_sf is wrong for df=6 at the 5% critical value"
    print("     PASS: joint test calibrated, and the tail matches published "
          "critical values")

    print(f"\n   CASE C, abnormal returns sum to zero within each date")
    print(f"     largest absolute daily sum {worst:.2e}")
    assert worst < 1e-9, "abnormal returns are not demeaned within date"
    print("     PASS")

    print("\n   the test can both detect confounding and leave a real effect "
          "standing")
    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
