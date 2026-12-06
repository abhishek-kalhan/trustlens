"""
c12_backtest.py

What would have happened if we had traded the inverse trust rule?

The rule
--------
Every trading day, rank the tickers by the smoothed bullish share of the
LOW-trust authors (signal_bot, 20 day trailing mean). Bet against the top
third (the names the reliably-wrong authors like most) and bet on the bottom
third. Hold each book for H trading days. Books overlap: a new one is formed
every day and up to H are open at once, so a day's return is the average of
the open books (Jegadeesh and Titman). Equal weight inside each leg.

Three signals go through the same rule so the comparison is like for like:
    untrusted   the inverse trust rule (the one being tested)
    crowd       fade everyone (the project's crowd model does this)
    trusted     fade the high-trust authors (expected to be weakest)

Two books per signal:
    long-short  long the bottom third, short the top third. Market neutral,
                so it does not "beat the market", it earns on its own.
    long-only   just the long leg. This is the one to compare with the
                market, because it holds the same kind of exposure.

The market here is an equal-weight buy-and-hold of the same 38 tickers,
rebalanced daily. That is the only fair benchmark: the 38 were chosen for
posting volume and are not an index.

Two slices: all days, and only days where the ticker had 100+ posts (the
registered attention filter; a day with fewer than 9 eligible tickers is
skipped, and the count of skipped days is reported).

Metrics per book: annualised return, annualised volatility, Sharpe with a
20-day moving-block bootstrap interval, max drawdown, share of positive
months, average daily turnover, and the round-trip cost at which the book
breaks even. NO COSTS are applied to the headline numbers.

Prices: the database via comparable_metrics when reachable (the recorded
Sharpe figures were built from it), else artifacts/model_features.csv.gz,
labelled as such. Test window 2020-01-01 onward, same as everything else.

What this can and cannot say, decided before running
-----------------------------------------------------
It can say whether the rule, applied mechanically, would have earned money
in 2020 to 2022 on these 38 names, and whether the untrusted authors were a
better thing to fade than the crowd. It cannot say the rule is tradeable:
38 tickers, three years containing a crash and a mania, no costs in the
headline, no borrow costs on the short leg, and daily rebalancing. Report the
break-even cost beside every Sharpe.

Usage
-----
    python c12_backtest.py
    python c12_backtest.py --boot 300
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REPO_ROOT = HERE.parent
ART = REPO_ROOT / "artifacts"
SIGNAL_FILE = ART / "a3a7_signal_control.csv.gz"
OUT = ART / "c12_backtest.csv"
SERIES_OUT = ART / "c12_backtest_daily.csv.gz"

SPLIT = "2020-01-01"
SMOOTH_K = 20
HORIZONS = [3, 20]
SIGNALS = {"untrusted": "signal_bot", "crowd": "signal_unweighted",
           "trusted": "signal_top", "zhou_expert": "expert_share",
           "zhou_inverse": "inverse_share"}
ZHOU_FILE = ART / "r1_zhou_signal.csv.gz"
SLICES = {"all days": 0, "100+ posts": 100}
TRADING_DAYS = 252
BLOCK = 20
SEED = 20260916
MIN_NAMES = 9


# ------------------------------------------------------------------ prices
def load_prices():
    try:
        import comparable_metrics as cm
        px = cm.load_prices()
        src = "technical_features (database)"
    except Exception:  # noqa: BLE001
        px = pd.read_csv(ART / "model_features.csv.gz", dtype={"date": str},
                         usecols=["ticker", "date", "close"])
        src = "model_features.csv.gz (feature file)"
    px = px.sort_values(["ticker", "date"]).reset_index(drop=True)
    px["ret_1"] = px.groupby("ticker", sort=False)["close"].shift(-1) / px["close"] - 1
    print(f"prices from {src}")
    return px[["ticker", "date", "ret_1"]]


def load_signals(px):
    s = pd.read_csv(SIGNAL_FILE, dtype={"date": str})
    s = s[s["min_calls"] == 10][["ticker", "date", "post_count", "signal_bot",
                                 "signal_unweighted", "signal_top"]]
    z = pd.read_csv(ZHOU_FILE, dtype={"date": str})[
        ["ticker", "date", "expert_share", "inverse_share"]]
    s = s.merge(z, on=["ticker", "date"], how="left")
    d = s.merge(px, on=["ticker", "date"], how="inner")
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = d.groupby("ticker", sort=False)
    for c in SIGNALS.values():
        d[f"sm_{c}"] = g[c].transform(
            lambda x: x.rolling(SMOOTH_K, min_periods=max(2, SMOOTH_K // 2)).mean())
    return d[d["date"] >= SPLIT].reset_index(drop=True)


# -------------------------------------------------------------------- books
def build_books(d, sig_col, h, min_posts, follow=False):
    """Daily return series of the long-short book and the long-only leg,
    plus daily turnover. A book formed at the close of day t earns ret_1[t]."""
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
        # fade: long the least bullish, short the most. follow: the reverse.
        legs[day] = (most, least) if follow else (least, most)
    ls, lo, turn, dates = [], [], [], []
    prev = None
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
            cur = legs.get(day)
            if cur is not None and prev is not None:
                a, b = set(cur[0]) | set(cur[1]), set(prev[0]) | set(prev[1])
                turn.append(1 - len(a & b) / max(1, len(a | b)))
            prev = cur if cur is not None else prev
    return (np.array(dates), np.array(ls), np.array(lo),
            float(np.mean(turn)) if turn else np.nan, skipped)


def market(d):
    """Equal-weight buy and hold of every ticker with a price that day."""
    m = d[d["ret_1"].notna()].groupby("date", sort=True)["ret_1"].mean()
    return m.index.to_numpy(), m.to_numpy()


# ------------------------------------------------------------------- stats
def sharpe(r):
    return float(r.mean() / r.std(ddof=1) * np.sqrt(TRADING_DAYS)) if r.size > 20 and r.std(ddof=1) > 0 else np.nan


def block_boot(r, n_boot, block=BLOCK, seed=SEED):
    n = r.size
    if n < block * 3:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    draws = np.empty(n_boot)
    for i in range(n_boot):
        st = rng.integers(0, n - block + 1, nb)
        draws[i] = sharpe(np.concatenate([r[s:s + block] for s in st])[:n])
    return tuple(np.nanpercentile(draws, [2.5, 97.5]))


def max_drawdown(r):
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1).min())


def positive_months(dates, r):
    s = pd.Series(r, index=pd.to_datetime(dates))
    m = (1 + s).resample("ME").prod() - 1
    return float((m > 0).mean()), int(m.size)


def by_year(dates, r):
    s = pd.Series(r, index=pd.to_datetime(dates))
    return {f"ret_{y}": float((1 + g).prod() - 1) for y, g in s.groupby(s.index.year)}


def summarise(label, dates, r, n_boot, turnover=np.nan, h=np.nan):
    lo, hi = block_boot(r, n_boot)
    # concentration: what is left after the 10 best days are removed
    keep = np.argsort(r)[:-10] if r.size > 10 else np.arange(r.size)
    r_trim = r[np.sort(keep)]
    pm, nm = positive_months(dates, r)
    # break-even round-trip cost: daily gross return / daily one-way turnover,
    # each side of the book pays, so divide by 2 x turnover
    be = (r.mean() / (2 * turnover / h) * 1e4) if turnover == turnover and h == h and turnover > 0 else np.nan
    return dict(book=label, days=int(r.size),
                ann_return=float(r.mean() * TRADING_DAYS),
                ann_vol=float(r.std(ddof=1) * np.sqrt(TRADING_DAYS)),
                sharpe=sharpe(r), sharpe_lo=lo, sharpe_hi=hi,
                max_drawdown=max_drawdown(r), positive_months=pm, n_months=nm,
                daily_turnover=turnover, breakeven_cost_bps=be,
                total_return=float(np.prod(1 + r) - 1),
                ann_return_ex_top10_days=float(r_trim.mean() * TRADING_DAYS),
                sharpe_ex_top10_days=sharpe(r_trim),
                **by_year(dates, r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    px = load_prices()
    d = load_signals(px)
    print(f"test window {d['date'].min()} to {d['date'].max()}, "
          f"{d['ticker'].nunique()} tickers, {d['date'].nunique()} days\n")

    rows, series = [], {}
    md, mr = market(d)
    rows.append(dict(slice="all days", horizon=np.nan, signal="market", rule="hold",
                     **summarise("EW38 buy and hold", md, mr, a.boot)))
    series["market"] = pd.Series(mr, index=md)

    for sname, mp in SLICES.items():
        for h in HORIZONS:
            for label, col in SIGNALS.items():
                for orient in ("fade", "follow"):
                    dates, ls, lo, turn, skipped = build_books(
                        d, f"sm_{col}", h, mp, follow=(orient == "follow"))
                    if ls.size < 60:
                        print(f"  {sname} h{h} {label} {orient}: only {ls.size} days, skipped")
                        continue
                    base = dict(slice=sname, horizon=h, signal=label, rule=orient,
                                skipped_days=skipped)
                    rows.append({**base, **summarise("long-short", dates, ls, a.boot, turn, h)})
                    rows.append({**base, **summarise("long-only", dates, lo, a.boot, turn, h)})
                    series[f"{sname}|h{h}|{label}|{orient}|long-short"] = pd.Series(ls, index=dates)
                    series[f"{sname}|h{h}|{label}|{orient}|long-only"] = pd.Series(lo, index=dates)
                print(f"  {sname:>10} h{h:<2} {label:<12} done ({skipped} days skipped)",
                      flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    pd.DataFrame(series).to_csv(SERIES_OUT, compression="gzip")

    m = df[df.signal == "market"].iloc[0]
    print(f"\n{'=' * 100}\nTHE MARKET (equal-weight buy and hold of the 38, daily rebalanced)\n{'=' * 100}")
    print(f"  ann return {m.ann_return:+.1%}   vol {m.ann_vol:.1%}   Sharpe {m.sharpe:.2f} "
          f"[{m.sharpe_lo:.2f}, {m.sharpe_hi:.2f}]   max drawdown {m.max_drawdown:.1%}   "
          f"ex top 10 days {m.ann_return_ex_top10_days:+.1%}   "
          f"2020 {m.get('ret_2020', np.nan):+.1%}  2021 {m.get('ret_2021', np.nan):+.1%}  "
          f"2022 {m.get('ret_2022', np.nan):+.1%}   total {m.total_return:+.1%}")
    for sname in SLICES:
        for h in HORIZONS:
            q = df[(df.slice == sname) & (df.horizon == h)]
            if q.empty:
                continue
            print(f"\n{'=' * 100}\n{sname}, hold {h} days, no costs\n{'=' * 100}")
            print(f"  {'signal':<13}{'rule':<7}{'book':<11}{'ann ret':>9}{'Sharpe':>8}"
                  f"{'  95% interval':>16}{'maxDD':>8}{'ex top10':>10}"
                  f"{'2020':>8}{'2021':>8}{'2022':>8}{'brkev bps':>11}")
            for _, r in q.iterrows():
                print(f"  {r.signal:<13}{r.rule:<7}{r.book:<11}{r.ann_return:>+9.1%}"
                      f"{r.sharpe:>8.2f}  [{r.sharpe_lo:>5.2f}, {r.sharpe_hi:>5.2f}]"
                      f"{r.max_drawdown:>8.1%}{r.ann_return_ex_top10_days:>+10.1%}"
                      f"{r.get('ret_2020', np.nan):>+8.1%}{r.get('ret_2021', np.nan):>+8.1%}"
                      f"{r.get('ret_2022', np.nan):>+8.1%}"
                      f"{(f'{r.breakeven_cost_bps:.0f}' if r.breakeven_cost_bps == r.breakeven_cost_bps else 'n/a'):>11}")
    print("\n  Read: long-short earns on its own (compare with zero). long-only "
          "is the leg to compare with the market line above.")
    print("  Breakeven bps is the round-trip cost per trade at which the book's "
          "return goes to zero. NO costs are in the numbers.")
    print(f"\nwrote {OUT} and {SERIES_OUT.name}")


if __name__ == "__main__":
    sys.exit(main())
