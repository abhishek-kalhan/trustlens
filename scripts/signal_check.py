"""
signal_check.py

Does any feature relate to the target at all, before a model is involved?
Milestone 7 (SCRUM-92).

Why this exists
---------------
The baseline models all landed on AUC 0.50, which is a coin flip. That has two
possible causes and they need very different responses.

    The feature carries a relationship and the model failed to find it.
    The feature carries no relationship and no model could ever find it.

A model cannot tell you which. This can. It ranks the days by one feature and
asks whether the up days sit higher in that ranking than the down days. No
fitting, no parameters, nothing to tune. It is the same AUC the models report,
so the two numbers are directly comparable.

If a raw feature scores 0.52 here and the model scored 0.50, the model is the
problem. If the raw feature scores 0.50 too, the model is behaving correctly
and the signal is not there.

Horizons
--------
Next day direction is close to a coin flip by construction. Sentiment effects
in the published work usually show up over several days rather than one, so the
same test runs at 1, 3, 5 and 10 trading days forward. If the number climbs
with the horizon, the target is the thing to change and not the model.

What data this is allowed to see
--------------------------------
By default everything strictly before the last round's cutoff, 2022-10-01,
which is round twelve's own training window. That is fine for describing the
data but it is not fine for choosing a feature, because those years were test
quarters for rounds one through eleven. Choosing a feature on them would
contaminate every earlier round.

So anything acted on must be checked with --end 2020-01-01, which shows only
what round one could already see. A feature that survives there can be added to
the model without touching the walk forward, because it was chosen from data
that was in-sample for every round.

Forward directions are computed after the cut, not before, so a row near the
boundary is dropped rather than labelled from the held out period.

Usage:
    python signal_check.py
    python signal_check.py --end 2020-01-01     # what round one could see
    python signal_check.py --self-test
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import CUTOFFS  # noqa: E402
from build_sequences import open_frame, ALL_COLS  # noqa: E402

HORIZONS = [1, 3, 5, 10]
DIAG_END = CUTOFFS[-1]          # 2022-10-01, the last round's cutoff
MIN_TICKER_ROWS = 200

# the features worth asking about, in the order they get reported
LOOK_AT = ["signal_unweighted", "signal_exp", "signal_top", "signal_bot",
           "spread_top_bot", "log_posts", "scored_share",
           "f_ma50", "f_ma100", "f_rsi", "f_macd", "f_volume", "f_volatility"]


def rank_auc(x, y):
    """AUC of a raw feature against a binary outcome. Ties averaged."""
    x, y = np.asarray(x, float), np.asarray(y, int)
    ok = np.isfinite(x)
    x, y = x[ok], y[ok]
    n_pos, n_neg = int(y.sum()), int((1 - y).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    sx = x[order]
    i = 0
    while i < len(sx):
        j = i
        while j + 1 < len(sx) and sx[j + 1] == sx[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = ranks[order[i:j + 1]].mean()
        i = j + 1
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def auc_ci(n_pos, n_neg, auc=0.5):
    """Rough 95 percent band for an AUC under the null, Hanley and McNeil."""
    q1 = auc / (2 - auc)
    q2 = 2 * auc ** 2 / (1 + auc)
    var = (auc * (1 - auc) + (n_pos - 1) * (q1 - auc ** 2)
           + (n_neg - 1) * (q2 - auc ** 2)) / (n_pos * n_neg)
    return 1.96 * np.sqrt(var)


def build(frame, diag_end=DIAG_END):
    """Features, forward directions and ticker ids, cut at diag_end."""
    df = pd.DataFrame(frame["X"], columns=ALL_COLS)
    df["ticker"] = frame["ticker"]
    df["date"] = frame["date"]
    # spread_top_bot is now a stored column rather than something this script
    # invents. Cross check it against the definition rather than recomputing,
    # so a change in build_features.py cannot silently diverge from this table.
    assert "spread_top_bot" in df.columns, \
        "spread_top_bot is missing, rebuild with build_features.py"
    assert np.allclose(df["spread_top_bot"],
                       df["signal_top"] - df["signal_bot"]), \
        "stored spread_top_bot is not signal_top minus signal_bot"

    # forward direction at each horizon, from this ticker's own close series
    close = pd.read_csv(Path(__file__).resolve().parent.parent / "artifacts"
                        / "model_features.csv.gz",
                        usecols=["ticker", "date", "min_calls", "close"],
                        dtype={"date": str})
    close = close[close.min_calls == 10].sort_values(["ticker", "date"])
    df = df.merge(close[["ticker", "date", "close"]], on=["ticker", "date"],
                  how="left", validate="one_to_one")
    assert df["close"].notna().all(), "close did not join onto every row"

    # cut to the diagnostic window FIRST, then look forward inside it, so a row
    # near the boundary is dropped rather than labelled from the held out
    # quarter. Costs a few rows per ticker and removes the objection entirely.
    df = df[df["date"] < diag_end].sort_values(["ticker", "date"]).reset_index(drop=True)
    df.attrs["end"] = diag_end
    g = df.groupby("ticker", sort=False)["close"]
    for h in HORIZONS:
        fwd = g.shift(-h)
        df[f"up_{h}"] = np.where(fwd.isna(), np.nan,
                                 (fwd > df["close"]).astype(float))
    return df


def report(df):
    print(f"rows before {df.attrs['end']}: {len(df):,}   "
          f"tickers: {df.ticker.nunique()}")
    band = auc_ci(int(df["up_1"].sum()), int((1 - df["up_1"]).sum()))
    print(f"pooled 95% band around 0.500 at this sample size: "
          f"+/-{band:.4f}  (anything inside 0.500 +/- {band:.3f} is chance)\n")

    print("POOLED AUC of each raw feature against forward direction")
    print("(0.500 is a coin flip; the models all scored about 0.500)\n")
    head = "feature".ljust(20) + "".join(f"{h:>4}d    " for h in HORIZONS)
    print(head)
    print("-" * len(head))
    rows = {}
    for f in LOOK_AT:
        cells, vals = "", {}
        for h in HORIZONS:
            ok = df[f"up_{h}"].notna()
            a = rank_auc(df.loc[ok, f], df.loc[ok, f"up_{h}"])
            vals[h] = a
            mark = "*" if abs(a - 0.5) > band else " "
            cells += f"{a:.4f}{mark}  "
        rows[f] = vals
        print(f"{f:<20}{cells}")
    print("\n* marks a value outside the chance band for this sample size")

    print("\n\nUP RATE BY DECILE of the strongest sentiment feature, "
          "1 day and 5 day")
    best = max(["signal_unweighted", "signal_exp", "signal_top", "signal_bot",
                "spread_top_bot"], key=lambda f: abs(rows[f][1] - 0.5))
    d = df.copy()
    d["decile"] = pd.qcut(d[best].rank(method="first"), 10, labels=False) + 1
    tab = d.groupby("decile").agg(n=("up_1", "size"),
                                  value=(best, "mean"),
                                  up_1=("up_1", "mean"),
                                  up_5=("up_5", "mean"))
    print(f"feature: {best}")
    print((tab.assign(up_1=(100 * tab.up_1).round(1),
                      up_5=(100 * tab.up_5).round(1),
                      value=tab.value.round(4))).to_string())
    sp1 = 100 * (tab.up_1.iloc[-1] - tab.up_1.iloc[0])
    sp5 = 100 * (tab.up_5.iloc[-1] - tab.up_5.iloc[0])
    print(f"\ntop decile minus bottom decile: {sp1:+.1f} points at 1 day, "
          f"{sp5:+.1f} points at 5 days")

    print("\n\nSAME TEST PER TICKER, then averaged (macro), 1 day")
    print("this is the unit the models are scored on\n")
    macro = {}
    for f in LOOK_AT[:6]:
        per = []
        for t, g in df.groupby("ticker"):
            if len(g) < MIN_TICKER_ROWS:
                continue
            ok = g["up_1"].notna()
            a = rank_auc(g.loc[ok, f], g.loc[ok, "up_1"])
            if np.isfinite(a):
                per.append(a)
        macro[f] = (float(np.mean(per)), float(np.std(per)), len(per))
    for f, (m, s, k) in macro.items():
        print(f"  {f:<20} {m:.4f}  +/- {s:.4f} across {k} tickers")

    print("\n\nDOES TRUST WEIGHTING BEAT NO WEIGHTING? (H2, with no model)")
    for h in HORIZONS:
        ok = df[f"up_{h}"].notna()
        u = rank_auc(df.loc[ok, "signal_unweighted"], df.loc[ok, f"up_{h}"])
        t = rank_auc(df.loc[ok, "spread_top_bot"], df.loc[ok, f"up_{h}"])
        e = rank_auc(df.loc[ok, "signal_exp"], df.loc[ok, f"up_{h}"])
        print(f"  {h:>2} day   unweighted {u:.4f}   sharpened {e:.4f}   "
              f"top minus bottom {t:.4f}")


def self_test(df):
    # a feature that IS the answer must score 1.0, its negation 0.0
    y = df["up_1"].dropna()
    idx = y.index
    assert abs(rank_auc(y.values, y.values.astype(int)) - 1.0) < 1e-9
    assert abs(rank_auc(-y.values, y.values.astype(int)) - 0.0) < 1e-9
    # pure noise must land near 0.5
    rng = np.random.default_rng(0)
    a = rank_auc(rng.normal(size=len(y)), y.values.astype(int))
    assert 0.49 < a < 0.51, f"noise scored {a}, the measure is broken"
    # nothing at or after the last cutoff may be in the diagnostic frame
    assert (df["date"] < df.attrs["end"]).all(), "diagnostic reaches past its bound"
    # forward direction must agree with a direct recomputation
    g = df[df.ticker == df.ticker.iloc[0]].sort_values("date")
    manual = (g["close"].shift(-3) > g["close"]).astype(float)
    both = g["up_3"].notna() & manual.notna()
    assert (g.loc[both, "up_3"] == manual[both]).all(), "up_3 is wrong"
    print(f"self-test passed: AUC is 1.0 on a perfect feature, {a:.4f} on noise, "
          f"forward direction matches a direct recomputation, "
          f"nothing on or after {df.attrs['end']}")


def main():
    ap = argparse.ArgumentParser(description="is there a signal at all")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--end", default=None,
                    help="upper date bound; default is the last round cutoff. "
                         "Pass 2020-01-01 to see only what round one could see.")
    args = ap.parse_args()
    df = build(open_frame(), args.end or DIAG_END)
    if args.self_test:
        self_test(df)
    else:
        report(df)


if __name__ == "__main__":
    main()
