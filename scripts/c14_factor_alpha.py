"""
c14_factor_alpha.py

C14: is any backtest book alpha, or is it beta?

The follow books in c12_backtest.py beat the equal-weight 38 in 2020 to 2022.
The stocks low-trust authors pile into are high-volatility, high-attention
names, and in a melt-up those outperform for reasons that have nothing to do
with who posted. Kakhbod (2023) and Cookson (2024) both strip that out before
claiming anything. This does the same thing to every daily series the
backtest wrote.

Method
------
For each book's daily return r_t (long-only books in excess of the risk-free
rate; long-short books are already self-financing):

    r_t - RF_t = alpha + b1 (Mkt-RF)_t + b2 SMB_t + b3 HML_t + b4 RMW_t
                 + b5 CMA_t [+ b6 MOM_t] + e_t

fitted by OLS with Newey-West standard errors (5 lags, the books hold
positions for 3 or 20 days so residuals are autocorrelated). Alpha is
reported in basis points per day and annualised, with its t-statistic. The
market benchmark (equal-weight 38) goes through the same regression so its
own alpha is on the table, because a universe of 38 attention stocks can
carry alpha against the factors on its own.

Reading rule, set before running: a book counts as alpha only if its
annualised alpha t-statistic is above 2 AND it exceeds the alpha of the
equal-weight 38 by a margin whose own t is above 2 (tested by regressing the
DIFFERENCE of the two series on the factors). Beating the factors while
matching the 38 means the universe carries the alpha, not the signal.

Inputs
------
    artifacts/c12_backtest_daily.csv.gz     one column per book, from c12_backtest.py
    data/F-F_Research_Data_5_Factors_2x3_daily.CSV   Ken French, percent units
    data/F-F_Momentum_Factor_daily.CSV      optional, adds MOM

Output: artifacts/c14_factor_alpha.csv

Usage:
    python c14_factor_alpha.py
    python c14_factor_alpha.py --self-test
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
DATA = REPO_ROOT / "data"
SERIES = ART / "c12_backtest_daily.csv.gz"
FF5 = DATA / "F-F_Research_Data_5_Factors_2x3_daily.CSV"
MOM = DATA / "F-F_Momentum_Factor_daily.CSV"
OUT = ART / "c14_factor_alpha.csv"
NW_LAGS = 5
TRADING_DAYS = 252


def read_french(path):
    """Ken French CSVs carry a text header, then a header row starting with a
    comma, then YYYYMMDD rows in percent, then a footer. Keep the rows."""
    rows = []
    with open(path) as fh:
        for line in fh:
            if re.match(r"^\d{8},", line):
                rows.append(line.strip().split(","))
    df = pd.DataFrame(rows)
    df.iloc[:, 0] = pd.to_datetime(df.iloc[:, 0], format="%Y%m%d").dt.strftime("%Y-%m-%d")
    df = df.set_index(0)
    df = df.apply(pd.to_numeric) / 100.0
    return df


def load_factors():
    ff = read_french(FF5)
    ff.columns = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    if MOM.exists():
        m = read_french(MOM)
        m.columns = ["MOM"]
        ff = ff.join(m, how="inner")
    return ff


def nw_ols(y, X, lags=NW_LAGS):
    """OLS with Newey-West (Bartlett) standard errors. Returns coef, t."""
    X = np.column_stack([np.ones(len(y)), X])
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lags + 1):
        w = 1 - L / (lags + 1)
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.diag(V))
    return b, b / se


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    ff = load_factors()
    fac_cols = [c for c in ff.columns if c != "RF"]
    # ALIGNMENT: c12_backtest stores the return EARNED on day t+1 at index t
    # (ret_1[t] = close[t+1]/close[t] - 1, a book formed at the close of t).
    # French stores day t's return at t. So the factor row that belongs with
    # book index t is the next trading day's. Shift the factors back one day.
    ff = ff.shift(-1).dropna()
    books = pd.read_csv(SERIES, index_col=0)
    books.index = books.index.astype(str)
    j_all = books.join(ff, how="inner")
    print(f"factors: {', '.join(fac_cols)} (shifted one day to match the "
          f"backtest's return convention)   days matched {len(j_all):,} of {len(books):,}")
    if len(j_all) < 0.95 * len(books):
        sys.exit("fewer than 95 percent of book days matched a factor row, check the dates")

    rows = []
    for col in books.columns:
        cols = list(dict.fromkeys([col, "market", "RF"] + fac_cols))
        j = j_all[cols].dropna(subset=[col])
        if len(j) < 100:
            continue
        X = j[fac_cols].to_numpy()
        mkt = j["market"].to_numpy() - j["RF"].to_numpy()
        r = j[col].to_numpy()
        long_only = col == "market" or col.endswith("long-only")
        y = r - j["RF"].to_numpy() if long_only else r
        b, t = nw_ols(y, X)
        row = dict(book=col, days=len(y),
                   alpha_bps_day=b[0] * 1e4, alpha_ann=b[0] * TRADING_DAYS,
                   alpha_t=t[0])
        for i, c in enumerate(fac_cols):
            row[f"b_{c}"] = b[i + 1]
            row[f"t_{c}"] = t[i + 1]
        if col != "market" and long_only:
            # does the book beat the equal-weight 38 after factors?
            bd, td = nw_ols(y - mkt, X)
            row["alpha_vs_ew38_ann"] = bd[0] * TRADING_DAYS
            row["alpha_vs_ew38_t"] = td[0]
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)

    print(f"\n{'=' * 118}")
    print("Alpha against the Fama-French factors, Newey-West t (5 lags). "
          "Long-only in excess of RF; long-short as is.")
    print(f"{'=' * 118}")
    print(f"  {'book':<44}{'alpha/yr':>10}{'t':>7}{'  beta mkt':>11}{'SMB':>7}{'HML':>7}"
          f"{'RMW':>7}{'CMA':>7}{'MOM' if 'MOM' in fac_cols else '':>7}"
          f"{'  vs EW38/yr':>13}{'t':>7}")
    for _, r in df.iterrows():
        mom = f"{r.get('b_MOM', np.nan):>7.2f}" if "MOM" in fac_cols else f"{'':>7}"
        vs = (f"{r['alpha_vs_ew38_ann']:>+13.1%}{r['alpha_vs_ew38_t']:>7.2f}"
              if "alpha_vs_ew38_ann" in r and pd.notna(r["alpha_vs_ew38_ann"]) else f"{'':>20}")
        print(f"  {r.book:<44}{r.alpha_ann:>+10.1%}{r.alpha_t:>7.2f}"
              f"{r['b_Mkt-RF']:>11.2f}{r.b_SMB:>7.2f}{r.b_HML:>7.2f}{r.b_RMW:>7.2f}"
              f"{r.b_CMA:>7.2f}{mom}{vs}")
    print("\n  Reading rule: alpha only if t > 2 AND the 'vs EW38' t > 2. "
          "Beating the factors while matching the 38 means the universe carries it.")
    print(f"\nwrote {OUT}")


def self_test():
    """A series built as 0.5 x market plus a known daily alpha must recover
    both. A pure-market series must show zero alpha."""
    rng = np.random.default_rng(1)
    n = 800
    X = rng.normal(0, 0.01, (n, 5))
    y_alpha = 0.0005 + 0.5 * X[:, 0] + rng.normal(0, 0.002, n)
    b, t = nw_ols(y_alpha, X)
    assert abs(b[0] - 0.0005) < 0.0002 and abs(b[1] - 0.5) < 0.05 and t[0] > 3, (b, t)
    y_beta = 1.2 * X[:, 0] + rng.normal(0, 0.002, n)
    b, t = nw_ols(y_beta, X)
    assert abs(b[0]) < 0.0002 and abs(t[0]) < 2.5 and abs(b[1] - 1.2) < 0.05
    # French parser on a synthetic file
    tmp = ART / "_ff_selftest.csv"
    tmp.write_text("header text\n\n,Mkt-RF,SMB,HML,RMW,CMA,RF\n"
                   "20200102,    0.86,   -0.97,   -0.34,    0.23,   -0.22,    0.01\n"
                   "20200103,   -0.67,    0.29,    0.01,   -0.14,   -0.17,    0.01\n\n"
                   "Copyright\n")
    f = read_french(tmp)
    tmp.unlink()
    assert list(f.index) == ["2020-01-02", "2020-01-03"] and abs(f.iloc[0, 0] - 0.0086) < 1e-12
    print("self-test passed")


if __name__ == "__main__":
    sys.exit(main())
