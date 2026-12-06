"""
c15_author_portfolio.py

C15: the Kakhbod-style author portfolio. Sort authors into trust deciles each
month, follow every call each decile makes, and see what each decile earns
after factors.

Why
---
Kakhbod et al. (2023) report per-author alpha over 20 trading days and a
contrarian strategy against the anti-skilled authors of +1.2 percent a month.
Their unit is the AUTHOR, not the ticker-day. Every portfolio test so far in
this project (C12, C13) ranks tickers by an aggregated signal. This one follows
authors directly, which is the closest match to what Kakhbod actually do and
the natural test of "does trust find people whose calls make money".

Construction
------------
On the first trading day of each month, every author with at least min_calls
resolved calls before that day (the same point-in-time rule as trust_pit) is
ranked by trust score and split into ten deciles. Decile 10 is the most
reliable. Authors with fewer calls are unscored and form an eleventh group.

Every call an author makes during that month is a position: +1 on the ticker
if bullish, -1 if bearish, opened at the close of the call's reference date
and held HOLD trading days (20, Kakhbod's horizon). One position per author
per ticker per day, so a prolific author does not dominate (the D1
person-weighted convention).

Each decile's daily return is the equal-weight average of its open positions'
daily returns. That is a long-short book whose sides are set by the authors'
own calls. Decile 10 is "follow the best", decile 1 is "follow the worst",
and (decile 10 minus decile 1) is the Kakhbod spread. The negative of decile 1
is "fade the worst".

Then every decile's daily series goes through the same Fama-French
five-factor regression as c14_factor_alpha.py, Newey-West t with 5 lags, with
the monthly alpha reported in Kakhbod's units.

Reading rule, set before running: the claim "trust finds people whose calls
make money" needs decile alpha to rise with decile rank (a monotone pattern
across 10 groups, not one significant cell) and the top-minus-bottom spread
to have t above 2. A single decile at t above 2 with no pattern is noise.

Inputs: trustlens.db (message_labels, trust_pit, technical_features),
data/F-F_Research_Data_5_Factors_2x3_daily.CSV.
Outputs: artifacts/c15_decile_daily.csv.gz, artifacts/c15_author_portfolio.csv

Usage
-----
    python c15_author_portfolio.py --self-test
    python c15_author_portfolio.py
    python c15_author_portfolio.py --hold 3      # also try the short horizon
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c14_factor_alpha import load_factors, nw_ols, TRADING_DAYS  # noqa: E402

REPO_ROOT = HERE.parent
ART = REPO_ROOT / "artifacts"
DB_PATH = REPO_ROOT / "trustlens.db"
DAILY_OUT = ART / "c15_decile_daily.csv.gz"
OUT = ART / "c15_author_portfolio.csv"

SPLIT = "2020-01-01"
END = "2023-01-04"
MIN_CALLS = 10
N_DECILES = 10
UNSCORED = 0            # group id for authors below min_calls


# -------------------------------------------------------------- database
def month_starts(conn):
    days = [r[0] for r in conn.execute(
        "SELECT DISTINCT date FROM technical_features WHERE date >= ? AND date < ? "
        "ORDER BY date", (SPLIT, END))]
    starts = []
    seen = set()
    for d in days:
        ym = d[:7]
        if ym not in seen:
            seen.add(ym)
            starts.append(d)
    return days, starts


def decile_snapshot(conn, day):
    """Every scored author's decile as of the morning of `day`."""
    df = pd.read_sql_query("""
        SELECT p.user_id, p.n_calls, p.n_hits
        FROM trust_pit p
        JOIN (SELECT user_id, MAX(effective_from) AS ef FROM trust_pit
              WHERE effective_from <= ? GROUP BY user_id) m
          ON m.user_id = p.user_id AND m.ef = p.effective_from
        WHERE p.n_calls >= ?
    """, conn, params=(day, MIN_CALLS))
    if df.empty:
        return df.assign(decile=[])
    df["trust"] = df["n_hits"] / df["n_calls"]
    # rank with a deterministic tiebreak so deciles are reproducible
    df = df.sort_values(["trust", "n_calls", "user_id"]).reset_index(drop=True)
    df["decile"] = (np.arange(len(df)) * N_DECILES // len(df)) + 1
    return df[["user_id", "decile"]]


def calls_in_month(conn, start, next_start):
    """One row per author per ticker per reference day, with the net call."""
    df = pd.read_sql_query("""
        SELECT user_id, ticker, reference_date AS date,
               SUM(CASE WHEN sentiment = 'Bullish' THEN 1 ELSE -1 END) AS net,
               COUNT(*) AS n
        FROM message_labels
        WHERE reference_date >= ? AND reference_date < ?
        GROUP BY user_id, ticker, reference_date
    """, conn, params=(start, next_start))
    # one position per author per ticker-day, sign of the net call
    df["pos"] = np.sign(df["net"]).astype(float)
    return df[df["pos"] != 0][["user_id", "ticker", "date", "pos"]]


# ------------------------------------------------------------ portfolios
def decile_returns(positions, px, days, hold):
    """positions: rows (group, ticker, date, pos). Each position is held
    `hold` trading days from the close of `date`. Returns a DataFrame indexed
    by day with one column per group: equal-weight daily return of that
    group's open positions."""
    cal = {d: i for i, d in enumerate(days)}
    n = len(days)
    # exposure[group][ticker] = array over days of net open positions
    groups = sorted(positions["group"].unique())
    tickers = sorted(positions["ticker"].unique())
    ti = {t: i for i, t in enumerate(tickers)}
    r1 = np.full((len(tickers), n), np.nan)
    for t, g in px.groupby("ticker"):
        if t not in ti:
            continue
        idx = g["date"].map(cal)
        ok = idx.notna()
        r1[ti[t], idx[ok].astype(int)] = g.loc[ok, "ret_1"].to_numpy()
    out = {}
    for grp in groups:
        p = positions[positions["group"] == grp]
        opened = np.zeros((len(tickers), n))
        for t, d, s in zip(p["ticker"], p["date"], p["pos"]):
            if d in cal:
                opened[ti[t], cal[d]] += s
        # open exposure on day k = sum of positions opened on k-hold+1 .. k
        c = np.cumsum(opened, axis=1)
        exposure = c - np.concatenate([np.zeros((len(tickers), hold)), c[:, :-hold]], axis=1)
        gross = np.abs(exposure).sum(axis=0)
        pnl = np.nansum(exposure * np.nan_to_num(r1), axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[grp] = np.where(gross > 0, pnl / gross, np.nan)
    return pd.DataFrame(out, index=days)


def build(conn, hold):
    days, starts = month_starts(conn)
    px = pd.read_sql_query("SELECT ticker, date, close FROM technical_features "
                           "ORDER BY ticker, date", conn)
    px["ret_1"] = px.groupby("ticker")["close"].shift(-1) / px["close"] - 1
    frames = []
    for i, start in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else END
        dec = decile_snapshot(conn, start)
        calls = calls_in_month(conn, start, nxt)
        calls = calls.merge(dec, on="user_id", how="left")
        calls["group"] = calls["decile"].fillna(UNSCORED).astype(int)
        frames.append(calls[["group", "ticker", "date", "pos"]])
        print(f"  {start}: {len(dec):,} scored authors, {len(calls):,} positions",
              flush=True)
    positions = pd.concat(frames, ignore_index=True)
    daily = decile_returns(positions, px, days, hold)
    daily.columns = [f"decile_{c}" if c else "unscored" for c in daily.columns]
    if "decile_10" in daily and "decile_1" in daily:
        daily["spread_10_minus_1"] = daily["decile_10"] - daily["decile_1"]
        daily["fade_decile_1"] = -daily["decile_1"]
    return daily, positions


def score(daily):
    ff = load_factors().shift(-1).dropna()           # same alignment as C14
    fac = [c for c in ff.columns if c != "RF"]
    j_all = daily.join(ff, how="inner")
    rows = []
    for col in daily.columns:
        j = j_all[[col] + fac].dropna()
        if len(j) < 100:
            continue
        b, t = nw_ols(j[col].to_numpy(), j[fac].to_numpy())
        r = j[col].to_numpy()
        rows.append(dict(book=col, days=len(j),
                         ann_return=float(r.mean() * TRADING_DAYS),
                         sharpe=float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS)),
                         alpha_monthly=b[0] * 21, alpha_ann=b[0] * TRADING_DAYS,
                         alpha_t=t[0], **{f"b_{c}": b[i + 1] for i, c in enumerate(fac)}))
    return pd.DataFrame(rows)


def show(df, hold):
    print(f"\n{'=' * 100}\nAuthor deciles by point-in-time trust, monthly rebalance, "
          f"{hold} day hold, 2020 to 2022. Fama-French alpha, Newey-West t.\n{'=' * 100}")
    print(f"  {'book':<20}{'days':>6}{'ann ret':>10}{'Sharpe':>8}{'alpha/month':>13}{'t':>7}"
          f"{'beta mkt':>10}{'SMB':>7}{'RMW':>7}")
    for _, r in df.iterrows():
        print(f"  {r.book:<20}{int(r.days):>6}{r.ann_return:>+10.1%}{r.sharpe:>8.2f}"
              f"{r.alpha_monthly:>+13.2%}{r.alpha_t:>7.2f}{r['b_Mkt-RF']:>10.2f}"
              f"{r.b_SMB:>7.2f}{r.b_RMW:>7.2f}")
    print("\n  Kakhbod report: average author alpha -0.63%/month, skilled +2.6%, "
          "anti-skilled -2.3%, contrarian strategy +1.2%/month.")
    print("  Reading rule: alpha must rise with decile AND the 10-minus-1 spread "
          "needs t > 2. One decile alone is noise.")


def self_test():
    """Two tickers, four days. One position opened day 0 on ticker A, held 2
    days: exposure on days 0 and 1, none after. A second group shorts B."""
    days = ["d0", "d1", "d2", "d3"]
    px = pd.DataFrame({"ticker": ["A"] * 4 + ["B"] * 4, "date": days * 2,
                       "ret_1": [0.01, 0.02, 0.03, np.nan, -0.01, -0.02, -0.03, np.nan]})
    pos = pd.DataFrame({"group": [1, 2], "ticker": ["A", "B"], "date": ["d0", "d1"],
                        "pos": [1.0, -1.0]})
    out = decile_returns(pos, px, days, hold=2)
    a = out[1].to_numpy()
    assert abs(a[0] - 0.01) < 1e-12 and abs(a[1] - 0.02) < 1e-12 and (np.isnan(a[2]) or a[2] == 0)
    b = out[2].to_numpy()
    assert np.isnan(b[0]) and abs(b[1] - 0.02) < 1e-12 and abs(b[2] - 0.03) < 1e-12, b
    print("self-test passed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--hold", type=int, default=20)
    ap.add_argument("--db-path", default=str(DB_PATH))
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    conn = sqlite3.connect(a.db_path)
    daily, positions = build(conn, a.hold)
    daily.to_csv(DAILY_OUT if a.hold == 20 else ART / f"c15_decile_daily_h{a.hold}.csv.gz",
                 compression="gzip")
    df = score(daily)
    df.insert(0, "hold", a.hold)
    df.to_csv(OUT if a.hold == 20 else ART / f"c15_author_portfolio_h{a.hold}.csv", index=False)
    show(df, a.hold)
    print(f"\n  positions {len(positions):,}, groups {positions['group'].nunique()}")


if __name__ == "__main__":
    sys.exit(main())
