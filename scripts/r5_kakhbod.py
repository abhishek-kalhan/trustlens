"""
r5_kakhbod.py

R5: replicate Kakhbod, Kazempour, Livdan and Schurhoff (2023), "Finfluencers",
on our data.

Why this one matters
--------------------
Their headline finding is our finding in their units. They report that the
average StockTwits author has an alpha of -0.63% per month, that 56% of authors
are anti-skilled at -2.3% monthly, and that a contrarian strategy trading
against those authors earns 1.2% monthly out of sample. Their primary horizon
is 20 trading days, which is exactly where our contrarian effect is strongest.

Everything else in this project measures direction. This measures money, per
author, which is what the finance literature actually reports.

What they do, and what this does
---------------------------------
They fit a finite mixture separating authors into three groups by their TRUE
skill: skilled (alpha > 0), unskilled (alpha = 0), anti-skilled (alpha < 0).
Each author gets a posterior probability rather than a rank. The point of the
mixture is to separate skill from luck: with a short track record, a high
measured alpha is usually luck, and a mixture makes that explicit instead of
ranking on the raw number.

**This is a simplified version of their specification and is described as such.**
They model true alpha as two exponential components plus a point mass and
estimate by maximum likelihood on returns. Here the mixture is fitted on each
author's t-statistic, with the middle component fixed at N(0, 1), which is what
the t-statistic of a genuinely zero-skill author looks like. The outer two
components are free Gaussians constrained to lie either side of zero. That
captures the same skill-versus-luck decomposition, is estimable in a few lines,
and does not pretend to be their exact model. Their full machinery is a week of
work and does not fit before the development freeze.

Market adjustment
-----------------
Their alphas are abnormal returns, so raw direction will not do. We have no
factor model, so "abnormal" here means in excess of an equal-weight index of
our own 38 tickers on the same day. That is item B2 from the old improvement
queue, built here because R5 requires it. It is a weaker adjustment than a
factor model and the limitation is stated rather than hidden.

Point-in-time discipline
------------------------
Unchanged. At each of the 12 quarterly cutoffs an author is classified using
only calls that had already RESOLVED before that cutoff, and is then measured
on the calls they make in the following quarter. Nothing an author does in the
measurement quarter can affect the class they were put in.

The real test is the out-of-sample one
---------------------------------------
Any classifier will separate groups in the window it was fitted on. The test
that means something is whether the groups still separate in the NEXT quarter,
which is what `--report oos` shows and what the verdict rests on.

Usage:
    python r5_kakhbod.py --self-test
    python r5_kakhbod.py --build
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
ART = REPO_ROOT / "artifacts"
OUT = ART / "r5_kakhbod.csv"
AUTHORS_OUT = ART / "r5_author_alpha.csv.gz"

HORIZON = 20           # trading days, Kakhbod's primary specification
MIN_CALLS = 20         # estimation window floor, matching their track-record rule
CHUNK = 500_000
CUTOFFS = ["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01",
           "2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01",
           "2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01"]
SPAN_END = {c: n for c, n in zip(CUTOFFS, CUTOFFS[1:] + ["2023-01-01"])}
N_BOOT = 1000
SEED = 20260911


# ------------------------------------------------------------ returns
def abnormal_returns(conn, horizon=HORIZON):
    """Forward return over `horizon` trading days, in excess of an equal-weight
    index of the same 38 tickers on the same day."""
    px = pd.read_sql_query(
        "SELECT ticker, date, close FROM technical_features ORDER BY ticker, date",
        conn)
    px = px.sort_values(["ticker", "date"]).reset_index(drop=True)
    fwd = px.groupby("ticker", sort=False)["close"].shift(-horizon)
    px["ret"] = fwd / px["close"] - 1.0
    mkt = px.groupby("date")["ret"].transform("mean")
    px["abn"] = px["ret"] - mkt
    return px[["ticker", "date", "ret", "abn"]]


def load_calls(conn, px):
    """One row per call: author, date, direction of the call, abnormal return.

    Streamed into arrays rather than read through a DataFrame, because
    message_labels is 7.2 million rows and this machine has 3 GB."""
    n = conn.execute("SELECT COUNT(*) FROM message_labels").fetchone()[0]
    key = {(t, d): i for i, (t, d) in
           enumerate(zip(px["ticker"], px["date"]))}
    abn = px["abn"].to_numpy(float)

    # Date strings are interned against a single canonical instance per date.
    # sqlite3 hands back a fresh str object for every row, so 7.2 million rows
    # would hold 7.2 million separate strings, several hundred MB of pure
    # duplication on a 3 GB machine. There are only about 1,260 distinct dates.
    canon = {}
    u = np.empty(n, np.int64)
    a = np.empty(n, np.float64)
    dt = np.empty(n, object)
    tkarr = np.empty(n, object)
    cur = conn.execute(
        "SELECT user_id, ticker, reference_date, sentiment FROM message_labels")
    i = 0
    while True:
        rows = cur.fetchmany(CHUNK)
        if not rows:
            break
        for uid, tk, d, sent in rows:
            k = key.get((tk, d))
            if k is None:
                continue
            v = abn[k]
            if not np.isfinite(v):
                continue
            u[i] = uid
            # a bearish call is a bet the stock falls, so its payoff is the
            # negative of the abnormal return
            a[i] = v if sent == "Bullish" else -v
            cd = canon.get(d)
            if cd is None:
                cd = canon[d] = d
            dt[i] = cd
            tkc = canon.get(tk)
            if tkc is None:
                tkc = canon[tk] = tk
            tkarr[i] = tkc
            i += 1
    u, a, dt, tkarr = u[:i], a[:i], dt[:i], tkarr[:i]

    # ONE CALL PER AUTHOR PER TICKER-DAY.
    # Posting about the same stock five times in an afternoon is one opinion,
    # not five, and every copy carries the identical abnormal return. Left in,
    # those duplicates give an author zero within-author variance, so the
    # standard error collapses to nearly zero and the t-statistic explodes.
    # Measured on the real data before this fix: the author t-statistics had a
    # standard deviation of 16,372 against the 1.0 they should have, and the
    # mixture consequently labelled 75.7% of authors "skilled" with an alpha of
    # -0.017%, which is zero.
    key = pd.DataFrame({"u": u, "t": tkarr, "d": dt})
    keep = ~key.duplicated(subset=["u", "t", "d"]).to_numpy()
    dropped = int((~keep).sum())
    print(f"  dropped {dropped:,} duplicate same-author same-ticker same-day "
          f"calls ({100*dropped/len(u):.1f}%)")
    return u[keep], a[keep], dt[keep]


# ------------------------------------------------------------ mixture
def permutation_null(u, a, dt, hi, min_calls, seed=SEED):
    """The distribution of author t-statistics when nobody has any skill.

    Author labels are shuffled across calls, which destroys any real
    author-outcome link while leaving the calls, their tickers, their dates and
    their overlapping 20-day windows exactly as they are. Whatever spread
    survives that is luck plus the data's own structure.

    This replaces the textbook assumption that a zero-skill author's
    t-statistic is N(0, 1). That assumption requires independent calls, and 20
    day forward returns on overlapping days are not independent. Calibrating
    the luck component empirically is what makes the skilled and anti-skilled
    shares mean anything. None of the comparable papers do this.
    """
    rng = np.random.default_rng(seed)
    st = author_stats(u[rng.permutation(len(u))], a, dt, None, hi)
    st = st[st["n"] >= min_calls]
    t = st["t"].to_numpy()
    t = t[np.isfinite(t)]
    return float(np.mean(t)), float(max(np.std(t), 0.2))


def fit_mixture(t, iters=300, seed=SEED, null=(0.0, 1.0)):
    """Three components on the author t-statistics.

    The middle component is FIXED at N(0, 1): that is exactly the distribution
    of the t-statistic of an author with no skill at all, so it is the luck
    component and it has no free parameters. The outer two are free Gaussians
    pinned either side of zero. Fitting the luck component rather than fixing
    it would let it absorb the skilled authors and the split would be
    meaningless.

    Returns mixing weights and the posterior probability of each class.
    """
    t = np.asarray(t, float)
    t = t[np.isfinite(t)]
    rng = np.random.default_rng(seed)
    w = np.array([0.25, 0.5, 0.25])
    mu_s, sd_s = 1.5, 1.0
    mu_a, sd_a = -1.5, 1.0

    def pdf(x, m, s):
        s = max(s, 0.15)
        return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))

    for _ in range(iters):
        p_s = w[0] * pdf(t, mu_s, sd_s)
        p_u = w[1] * pdf(t, null[0], null[1])  # fixed: the empirical luck null
        p_a = w[2] * pdf(t, mu_a, sd_a)
        tot = p_s + p_u + p_a
        tot = np.where(tot > 0, tot, 1e-300)
        r_s, r_u, r_a = p_s / tot, p_u / tot, p_a / tot
        w_new = np.array([r_s.mean(), r_u.mean(), r_a.mean()])
        if r_s.sum() > 1:
            mu_s = max(1e-3, (r_s * t).sum() / r_s.sum())
            sd_s = np.sqrt(max((r_s * (t - mu_s) ** 2).sum() / r_s.sum(), 0.02))
        if r_a.sum() > 1:
            mu_a = min(-1e-3, (r_a * t).sum() / r_a.sum())
            sd_a = np.sqrt(max((r_a * (t - mu_a) ** 2).sum() / r_a.sum(), 0.02))
        if np.max(np.abs(w_new - w)) < 1e-9:
            w = w_new
            break
        w = w_new
    return dict(w=w, mu_s=mu_s, sd_s=sd_s, mu_a=mu_a, sd_a=sd_a, null=null)


def classify(t, fit):
    null = fit.get("null", (0.0, 1.0))
    def pdf(x, m, s):
        s = max(s, 0.15)
        return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
    w = fit["w"]
    p = np.column_stack([w[0] * pdf(t, fit["mu_s"], fit["sd_s"]),
                         w[1] * pdf(t, null[0], null[1]),
                         w[2] * pdf(t, fit["mu_a"], fit["sd_a"])])
    p = p / np.maximum(p.sum(1, keepdims=True), 1e-300)
    return p                      # columns: skilled, unskilled, anti-skilled


def author_stats(u, a, dt, lo, hi):
    """Mean signed abnormal return per author over a date window, with its
    standard error and t-statistic."""
    m = (dt >= lo) & (dt < hi) if lo else (dt < hi)
    if not m.any():
        return None
    uu, aa = u[m], a[m]
    order = np.argsort(uu, kind="mergesort")
    uu, aa = uu[order], aa[order]
    uniq, start = np.unique(uu, return_index=True)
    cnt = np.diff(np.append(start, len(uu)))
    csum = np.concatenate([[0], np.cumsum(aa)])
    csq = np.concatenate([[0], np.cumsum(aa ** 2)])
    s1 = csum[start + cnt] - csum[start]
    s2 = csq[start + cnt] - csq[start]
    mean = s1 / cnt
    var = np.maximum(s2 / cnt - mean ** 2, 0)
    se = np.sqrt(var / np.maximum(cnt - 1, 1))
    t = np.where(se > 0, mean / np.maximum(se, 1e-12), 0.0)
    return pd.DataFrame(dict(user_id=uniq, n=cnt, alpha=mean, se=se, t=t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--build", action="store_true")
    a_ = ap.parse_args()
    if a_.self_test:
        return self_test()
    if not a_.build:
        ap.error("pass --build or --self-test")

    conn = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    print(f"computing {HORIZON}-day market-adjusted returns")
    px = abnormal_returns(conn)
    print("loading calls")
    u, a, dt = load_calls(conn, px)
    print(f"{len(u):,} calls with a usable {HORIZON}-day abnormal return")

    rows, oos = [], []
    for cut in CUTOFFS:
        prior = author_stats(u, a, dt, None, cut)
        if prior is None:
            continue
        prior = prior[prior["n"] >= MIN_CALLS]
        if len(prior) < 500:
            continue
        nl = permutation_null(u, a, dt, cut, MIN_CALLS)
        fit = fit_mixture(prior["t"].to_numpy(), null=nl)
        post = classify(prior["t"].to_numpy(), fit)
        prior["cls"] = np.array(["skilled", "unskilled", "anti"])[post.argmax(1)]
        prior["p_skill"] = post[:, 0]
        prior["p_anti"] = post[:, 2]

        nxt = author_stats(u, a, dt, cut, SPAN_END[cut])
        if nxt is None:
            continue
        j = prior[["user_id", "cls", "alpha", "n"]].merge(
            nxt[["user_id", "alpha", "n"]], on="user_id",
            suffixes=("_in", "_out"))
        for cls, g in j.groupby("cls"):
            oos.append(dict(cutoff=cut, cls=cls, authors=len(g),
                            alpha_in=g["alpha_in"].mean(),
                            alpha_out=g["alpha_out"].mean(),
                            calls_out=int(g["n_out"].sum())))
        rows.append(dict(cutoff=cut, authors=len(prior),
                         w_skilled=fit["w"][0], w_unskilled=fit["w"][1],
                         w_anti=fit["w"][2],
                         mean_alpha=prior["alpha"].mean(),
                         mu_s=fit["mu_s"], mu_a=fit["mu_a"]))
        print(f"  {cut}: {len(prior):,} authors, "
              f"skilled {fit['w'][0]:.1%} unskilled {fit['w'][1]:.1%} "
              f"anti {fit['w'][2]:.1%}   "
              f"luck null N({nl[0]:+.2f}, {nl[1]:.2f})", flush=True)

    res = pd.DataFrame(rows)
    o = pd.DataFrame(oos)
    ART.mkdir(exist_ok=True)
    pd.concat([res.assign(kind="fit"), o.assign(kind="oos")],
              ignore_index=True).to_csv(OUT, index=False)

    print("\n" + "=" * 78)
    print("CLASS SPLIT, averaged over 12 cutoffs")
    print("=" * 78)
    print(f"  skilled    {res.w_skilled.mean():6.1%}   "
          f"(Kakhbod report 28%)")
    print(f"  unskilled  {res.w_unskilled.mean():6.1%}   "
          f"(Kakhbod report 16%)")
    print(f"  anti       {res.w_anti.mean():6.1%}   "
          f"(Kakhbod report 56%)")
    print(f"\n  average author alpha, {HORIZON}d market-adjusted: "
          f"{res.mean_alpha.mean()*100:+.3f}%   "
          f"(Kakhbod report -0.63% monthly)")

    print("\n" + "=" * 78)
    print("THE TEST THAT MATTERS: do the classes separate NEXT quarter?")
    print("=" * 78)
    piv = o.pivot_table(index="cls", values=["alpha_in", "alpha_out", "authors"],
                        aggfunc="mean")
    print(f"  {'class':<12}{'authors':>9}{'alpha in':>12}{'alpha out':>12}")
    for cls in ("skilled", "unskilled", "anti"):
        if cls in piv.index:
            r = piv.loc[cls]
            print(f"  {cls:<12}{r['authors']:>9.0f}{r['alpha_in']*100:>11.3f}%"
                  f"{r['alpha_out']*100:>11.3f}%")

    # paired across cutoffs: skilled minus anti, next quarter
    w = o.pivot_table(index="cutoff", columns="cls", values="alpha_out")
    if {"skilled", "anti"} <= set(w.columns):
        d = (w["skilled"] - w["anti"]).dropna()
        rng = np.random.default_rng(SEED)
        bs = np.array([rng.choice(d, len(d), replace=True).mean()
                       for _ in range(N_BOOT)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
        print(f"\n  skilled minus anti, next quarter: {d.mean()*100:+.3f}% "
              f"[{lo*100:+.3f}%, {hi*100:+.3f}%]  p={p:.3f}  "
              f"({(d > 0).sum()} of {len(d)} quarters positive)")
        print(f"  CONTRARIAN read: trading AGAINST the anti-skilled group "
              f"earns {-w['anti'].mean()*100:+.3f}% per {HORIZON} days")
        print(f"  (Kakhbod report +1.2% monthly out of sample)")
    print(f"\nwrote {OUT}")


def self_test():
    """Synthetic authors with known true skill.

    Three planted groups and a known answer for each:
      genuinely skilled     true alpha +2% per call
      genuinely zero skill  true alpha 0
      genuinely anti        true alpha -2% per call

    Two things must hold. The mixture must recover roughly the planted
    proportions. And, more importantly, the classes must still separate in a
    FRESH sample the classifier never saw, because separating in the fitting
    window is guaranteed and proves nothing.
    """
    rng = np.random.default_rng(4)
    n_auth, n_calls, noise = 3000, 40, 0.12
    true = np.concatenate([np.full(600, 0.02), np.zeros(1800),
                           np.full(600, -0.02)])
    lab = np.array(["skilled"] * 600 + ["unskilled"] * 1800 + ["anti"] * 600)

    def sample():
        r = rng.normal(true[:, None], noise, (n_auth, n_calls))
        mean = r.mean(1)
        se = r.std(1, ddof=1) / np.sqrt(n_calls)
        return mean, mean / se

    m_in, t_in = sample()
    m_out, _ = sample()                      # fresh draw, same authors

    fit = fit_mixture(t_in)
    post = classify(t_in, fit)
    cls = np.array(["skilled", "unskilled", "anti"])[post.argmax(1)]

    print(f"   planted   skilled 20.0%  unskilled 60.0%  anti 20.0%")
    print(f"   recovered skilled {fit['w'][0]:.1%}  "
          f"unskilled {fit['w'][1]:.1%}  anti {fit['w'][2]:.1%}")
    acc = (cls == lab).mean()
    print(f"   classification accuracy {acc:.1%}")

    print(f"\n   {'assigned':<12}{'alpha, fitting window':>24}"
          f"{'alpha, FRESH sample':>22}")
    got = {}
    for c in ("skilled", "unskilled", "anti"):
        k = cls == c
        if k.sum() < 10:
            continue
        got[c] = (m_in[k].mean(), m_out[k].mean())
        print(f"   {c:<12}{m_in[k].mean()*100:>23.3f}%"
              f"{m_out[k].mean()*100:>21.3f}%")

    # Confusion between ADJACENT classes is expected and is not a failure. With
    # true alpha of 2% and 40 calls at 12% noise, a genuinely skilled author
    # has a t-statistic of only about 1.05, so the skilled and unskilled
    # distributions overlap heavily by construction. That is the realistic
    # case and the reason the mixture exists. What must not happen is
    # confusion between OPPOSITE classes, and what must hold is that the
    # groups still separate out of sample. An earlier version asserted raw
    # accuracy above 70%, which is unreachable at this signal-to-noise and
    # was testing the planted difficulty rather than the estimator.
    flipped = ((cls == "skilled") & (lab == "anti")).sum() + \
              ((cls == "anti") & (lab == "skilled")).sum()
    print(f"   opposite-class errors: {flipped} of {n_auth:,} "
          f"({100*flipped/n_auth:.2f}%)")
    assert abs(fit["w"][0] - 0.20) < 0.12, "skilled share badly off"
    assert abs(fit["w"][2] - 0.20) < 0.12, "anti share badly off"
    assert acc > 0.55, \
        f"classification accuracy {acc:.1%} is too close to the 33% chance rate"
    assert flipped / n_auth < 0.02, \
        "the mixture confused skilled authors with anti-skilled ones"
    assert got["skilled"][1] > got["anti"][1] + 0.01, \
        "the classes do not separate in a fresh sample, which is the only " \
        "separation that means anything"
    print("\n   PASS: proportions recovered, and the classes still separate")
    print("   on a sample the classifier never saw")

    # a null case: no real skill anywhere, so out-of-sample separation must vanish
    true[:] = 0.0
    m_in2, t_in2 = sample()
    m_out2, _ = sample()
    f2 = fit_mixture(t_in2)
    c2 = np.array(["skilled", "unskilled", "anti"])[classify(t_in2, f2).argmax(1)]
    sep_in = m_in2[c2 == "skilled"].mean() - m_in2[c2 == "anti"].mean()
    sep_out = m_out2[c2 == "skilled"].mean() - m_out2[c2 == "anti"].mean()
    print(f"\n   NULL case, nobody has any skill:")
    print(f"     separation in the fitting window {sep_in*100:+.3f}%  "
          f"(large, and entirely luck)")
    print(f"     separation in a fresh sample     {sep_out*100:+.3f}%  "
          f"(must be near zero)")
    assert abs(sep_out) < 0.15 * abs(sep_in), \
        "the null case still separated out of sample, so this test cannot " \
        "tell skill from luck"
    print("   PASS: luck separates in-sample and vanishes out-of-sample,")
    print("   which is exactly what this design has to be able to detect")
    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
