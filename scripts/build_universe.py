"""Build the stock universe from artifacts/symbol_counts.csv with a fixed rule.

Rule:
  1. Equity symbols only: no dots, which drops crypto tags such as BTC.X.
  2. At least MIN_POSTS tagged posts in the study window.
  3. Price bars covering the window (at least COVERAGE of trading days).
  4. Optional: quote type EQUITY (--check-type, slow).
Then keep the top N by post count.

Usage:
    python scripts/build_universe.py --dry-run
    python scripts/build_universe.py --min-posts 25000 --top 300 [--check-type]
    python scripts/build_universe.py --self-test
"""

import argparse
import csv
import os
import sys
import time

WINDOW = ("2018-01-01", "2022-12-31")


def _shift(day, days):
    """Move an ISO date by a number of days, without importing anything heavy."""
    import datetime as _dt
    d = _dt.date.fromisoformat(day[:10]) + _dt.timedelta(days=days)
    return d.isoformat()

# the 38 currently in message_labels, reported so the rule can be sanity checked
CURRENT_38 = {
    "META", "NFLX", "SNAP", "GOOG", "PINS", "VZ",
    "TSLA", "DKNG", "CCL", "QS", "GM", "HD",
    "WMT", "COST", "TGT",
    "XOM", "OXY", "RIG", "ET",
    "BAC", "PYPL", "JPM", "GS",
    "MRNA", "PFE", "SLS", "IBRX", "JNJ",
    "BA", "PLUG", "AAL", "DAL",
    "AAPL", "NVDA", "SHOP", "ENPH", "SNOW", "QCOM",
}


# ---------------------------------------------------------------- the rule

def symbol_is_equity_shaped(sym):
    """Condition 1: no dot, plain letters, sane length (drops crypto and class-share tags)."""
    if not sym:
        return False
    s = sym.strip().upper()
    if "." in s or "-" in s or "^" in s or "$" in s:
        return False
    if not s.isalpha():
        return False
    return 1 <= len(s) <= 5


def load_counts(path, window_col="posts_in_window"):
    rows = []
    with open(path, newline="", encoding="utf-8") as fh:
        r = csv.DictReader(fh)
        if window_col not in (r.fieldnames or []):
            sys.exit(f"{path} has no column {window_col!r}. Got {r.fieldnames}")
        for d in r:
            try:
                n = int(d[window_col])
            except (TypeError, ValueError):
                continue
            rows.append((d["symbol"].strip().upper(), n))
    return rows


# ---------------------------------------------------------------- prices

def load_cache(path):
    cache = {}
    if not os.path.exists(path):
        return cache
    with open(path, newline="", encoding="utf-8") as fh:
        for d in csv.DictReader(fh):
            cache[d["symbol"]] = d
    return cache


def save_cache(path, cache):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cols = ["symbol", "bars", "bars_eval", "avg_close", "first", "last", "quote_type"]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for s in sorted(cache):
            w.writerow({c: cache[s].get(c, "") for c in cols})


def fetch_prices(symbols, start, end, cache, batch=40, check_type=False,
                 retry_empty=False, pause=0.4, eval_start="2020-01-01"):
    try:
        import yfinance as yf
        import pandas as pd
    except ImportError:
        sys.exit("yfinance and pandas are needed for the price check. "
                 "Use --dry-run to skip it.")

    # a cached row written before bars_eval existed has to be refetched
    todo = [s for s in symbols
            if s not in cache
            or "bars_eval" not in cache[s]
            or (retry_empty and not int(cache[s].get("bars") or 0))]
    if not todo:
        print("  every symbol already cached")
        return cache

    failed_batches = []
    print(f"  {len(todo)} symbols to fetch, in batches of {batch}")
    for i in range(0, len(todo), batch):
        chunk = todo[i:i + batch]
        try:
            df = yf.download(" ".join(chunk), start=start, end=end,
                             progress=False, group_by="ticker",
                             auto_adjust=False, threads=True)
        except Exception as e:
            print(f"    batch {i // batch + 1} FAILED, not cached, rerun to retry: {e}")
            failed_batches.append(len(chunk))
            continue

        for s in chunk:
            bars, bars_eval, avg_close, first, last = 0, 0, "", "", ""
            try:
                sub = df[s] if isinstance(df.columns, pd.MultiIndex) else df
                close = sub["Close"].dropna()
                bars = int(len(close))
                if bars:
                    first = str(close.index[0].date())
                    last = str(close.index[-1].date())
                    ev = close[close.index >= pd.Timestamp(eval_start)]
                    bars_eval = int(len(ev))
                    if bars_eval:
                        avg_close = f"{float(ev.mean()):.4f}"
            except Exception:
                pass
            cache[s] = dict(symbol=s, bars=bars, bars_eval=bars_eval,
                            avg_close=avg_close, first=first, last=last,
                            quote_type="")
        got = sum(1 for x in chunk if int(cache.get(x, {}).get("bars") or 0))
        print(f"    {min(i + batch, len(todo)):>5}/{len(todo)} fetched, "
              f"{got}/{len(chunk)} with data")
        time.sleep(pause)

    if check_type:
        print("  checking quote types, this is the slow part")
        for j, s in enumerate(symbols, 1):
            if cache[s].get("quote_type"):
                continue
            try:
                info = yf.Ticker(s).get_info()
                cache[s]["quote_type"] = str(info.get("quoteType", "")).upper()
            except Exception:
                cache[s]["quote_type"] = "UNKNOWN"
            if j % 25 == 0:
                print(f"    {j}/{len(symbols)}")
            time.sleep(0.2)

    if failed_batches:
        print(f"\n  {len(failed_batches)} batch(es) failed and were NOT cached. "
              f"Run the same command again to retry just those.")
    return cache


# ---------------------------------------------------------------- report

def run(a):
    counts = load_counts(a.counts)
    print(f"\nLoaded {len(counts):,} symbols from {a.counts}")

    # ---- condition 1 and 2, no network ----
    shaped = [(s, n) for s, n in counts if symbol_is_equity_shaped(s)]
    dropped_shape = len(counts) - len(shaped)
    passing = [(s, n) for s, n in shaped if n >= a.min_posts]
    passing.sort(key=lambda x: -x[1])

    print(f"\n{'=' * 72}")
    print("CONDITIONS 1 AND 2, no network needed")
    print("=" * 72)
    print(f"  Dropped by symbol shape (crypto, classes, indexes)  {dropped_shape:>8,}")
    print(f"  Remaining                                           {len(shaped):>8,}")
    print(f"  With at least {a.min_posts:,} posts in window          {len(passing):>8,}")

    crypto = [s for s, _ in counts if "." in s][:8]
    if crypto:
        print(f"  Examples dropped by shape: {', '.join(crypto)}")

    kept38 = [s for s in CURRENT_38 if any(s == x for x, _ in passing)]
    lost38 = sorted(CURRENT_38 - set(kept38))
    print(f"\n  Of the current 38, surviving conditions 1 and 2:  {len(kept38)}")
    if lost38:
        print(f"  Would be dropped: {', '.join(lost38)}")
        print("  The rule is working as intended. Report it, do not patch around it.")

    if a.dry_run:
        print(f"\n  Candidates for the price check: {len(passing):,}")
        for n in (50, 100, 200, 300, 500):
            if n <= len(passing):
                tot = sum(c for _, c in passing[:n])
                print(f"    top {n:>4}: {tot:>14,} posts, smallest {passing[n-1][1]:>10,}")
        print("\n  Dry run, nothing fetched. Drop --dry-run to check prices.\n")
        return

    # ---- condition 3, prices ----
    cands = [s for s, _ in passing][:a.candidates]
    print(f"\n{'=' * 72}")
    print(f"CONDITION 3, price coverage for the top {len(cands):,} candidates")
    print("=" * 72)
    cache = load_cache(a.cache)
    cache = fetch_prices(cands, a.start, a.end, cache,
                         batch=a.batch, check_type=a.check_type,
                         retry_empty=a.retry_empty, pause=a.pause,
                         eval_start=a.eval_start)
    save_cache(a.cache, cache)
    print(f"  cache written to {a.cache}")

    max_bars = max((int(cache[s].get("bars_eval") or 0) for s in cands), default=0)
    if not max_bars:
        sys.exit("  No price data came back at all. Check the network.")
    need = int(max_bars * a.coverage)
    print(f"  Evaluation window is {a.eval_start} to {a.end}.")
    print(f"  Fullest calendar in that window: {max_bars} bars. "
          f"Requiring at least {need} ({a.coverage:.0%}).")
    print(f"  History before {a.eval_start} is used for author records only, so a")
    print(f"  ticker that listed after 2018 is NOT excluded for that reason.")

    # a week of slack at each end, so a holiday or a late first print does not
    # disqualify a ticker that is otherwise present for the whole window
    start_by = _shift(a.eval_start, +7)
    end_by = _shift(a.end, -9)
    print(f"  Requiring first bar on or before {start_by} "
          f"and last bar on or after {end_by}")
    if a.min_price > 0:
        print(f"  Requiring average close over the evaluation window "
              f"of at least ${a.min_price:.2f}, which is the standard")
        print(f"  penny-stock screen and removes the pink-sheet names.")

    survivors, failed = [], []
    by_count = dict(passing)
    drop_reason = {}
    for s in cands:
        c = cache[s]
        bars = int(c.get("bars_eval") or 0)
        why = None
        if not bars:
            why = "no price data"
        elif bars < need:
            why = f"only {bars} bars"
        elif not c["first"] or c["first"] > start_by:
            why = f"starts {c['first'] or 'never'}"
        elif not c["last"] or c["last"] < end_by:
            why = f"ends {c['last'] or 'never'}"
        elif a.min_price > 0 and float(c.get("avg_close") or 0) < a.min_price:
            why = f"avg ${float(c.get('avg_close') or 0):.2f}"
        elif a.check_type and c.get("quote_type") not in ("", "EQUITY", "UNKNOWN"):
            why = f"type {c['quote_type']}"
        if why:
            drop_reason[s] = why
            failed.append(s)
        else:
            survivors.append(s)

    print(f"\n  Passed   {len(survivors):,}")
    print(f"  Failed   {len(failed):,}")
    from collections import Counter as _C
    tally = _C(r.split()[0] + " " + (r.split()[1] if len(r.split()) > 1 and
               not r.split()[1][0].isdigit() and r.split()[1][0] != "$" else "")
               for r in drop_reason.values())
    for reason, n in _C(
            ("no price data" if "no price" in r else
             "too few bars" if "bars" in r else
             "starts too late" if "starts" in r else
             "ends too early" if "ends" in r else
             "below min price" if "$" in r else
             "not an equity")
            for r in drop_reason.values()).most_common():
        print(f"    {reason:<20} {n:>5}")
    ex = [s for s in failed if s in CURRENT_38]
    if ex:
        print(f"  Of the current 38, dropped here: " +
              ", ".join(f"{s} ({drop_reason[s]})" for s in ex))

    if a.check_type:
        etf = [s for s in cands if cache[s].get("quote_type") == "ETF"]
        if etf:
            print(f"  Dropped as non-equity: {', '.join(etf[:10])}"
                  + (f" and {len(etf) - 10} more" if len(etf) > 10 else ""))

    final = survivors[:a.top]
    tot = sum(by_count[s] for s in final)

    print(f"\n{'=' * 72}")
    print("THE UNIVERSE")
    print("=" * 72)
    print(f"  Rule: equity-shaped symbol; at least {a.min_posts:,} tagged posts "
          f"{a.start} to {a.end};")
    print(f"        price coverage at least {a.coverage:.0%} of {a.eval_start} to {a.end};")
    if a.min_price > 0:
        print(f"        average close at least ${a.min_price:.2f};")
    if a.check_type:
        print(f"        quote type EQUITY;")
    print(f"        then the top {a.top} by post count")
    print(f"\n  Tickers in the universe          {len(final):,}")
    print(f"  Tagged posts in the universe     {tot:,}")
    print(f"  Against 7,216,458 today          {tot / 7_216_458:.1f}x")
    print(f"  Smallest ticker                  {by_count[final[-1]]:,} posts"
          f"  ({by_count[final[-1]] / max(max_bars, 1):.0f} a day)")
    kept = [s for s in final if s in CURRENT_38]
    print(f"  Of the current 38, in the universe  {len(kept)}")

    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["symbol", "posts_in_window", "bars_eval", "avg_close",
                    "price_first", "price_last", "quote_type", "in_current_38"])
        for s in final:
            c = cache[s]
            w.writerow([s, by_count[s], c.get("bars_eval", ""),
                        c.get("avg_close", ""), c["first"], c["last"],
                        c.get("quote_type", ""), int(s in CURRENT_38)])
    print(f"\n  Universe written to {a.out}")
    print("  This file, and the rule printed above, are what goes in the")
    print("  pre-registration amendment before anything downstream runs.\n")


# ---------------------------------------------------------------- self-test

def self_test():
    print("self-test")
    for s in ("AAPL", "TSLA", "GS", "A", "GOOG"):
        assert symbol_is_equity_shaped(s), s
    for s in ("BTC.X", "DOGE.X", "SHIB.X", "BRK.B", "^GSPC", "", "TOOLONG",
              "AA-PL", "123", "A1"):
        assert not symbol_is_equity_shaped(s), s
    print("  symbol rule: crypto and index tags excluded, plain equities kept")

    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "counts.csv")
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["symbol", "posts_in_window", "posts_all_dates", "in_current_38"])
            w.writerow(["AMC", 5811433, 5811433, 0])
            w.writerow(["BTC.X", 2260795, 2260795, 0])
            w.writerow(["TSLA", 2297467, 2297467, 1])
            w.writerow(["TINY", 12, 12, 0])
        got = load_counts(p)
        assert len(got) == 4
        shaped = [s for s, _ in got if symbol_is_equity_shaped(s)]
        assert "BTC.X" not in shaped and "AMC" in shaped
        print("  loader and shape filter agree on a planted file")
    assert _shift("2020-01-01", 7) == "2020-01-08"
    assert _shift("2022-12-31", -9) == "2022-12-22"
    print("  window slack: first bar by 2020-01-08, last bar from 2022-12-22")
    print("self-test passed\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", default=os.path.join("artifacts", "symbol_counts.csv"))
    ap.add_argument("--out", default=os.path.join("artifacts", "universe.csv"))
    ap.add_argument("--cache", default=os.path.join("artifacts", "price_coverage_cache.csv"))
    ap.add_argument("--min-posts", type=int, default=25_000)
    ap.add_argument("--candidates", type=int, default=600,
                    help="how many to price-check, before taking the top N")
    ap.add_argument("--top", type=int, default=300)
    ap.add_argument("--coverage", type=float, default=0.95)
    ap.add_argument("--eval-start", default="2020-01-01",
                    help="the evaluation window start. Price coverage is judged "
                         "from here, not from --start, because earlier data is "
                         "only used to build author records")
    ap.add_argument("--min-price", type=float, default=1.0,
                    help="minimum average close over the evaluation window. "
                         "0 disables the penny-stock screen")
    ap.add_argument("--start", default=WINDOW[0])
    ap.add_argument("--end", default=WINDOW[1])
    ap.add_argument("--batch", type=int, default=40)
    ap.add_argument("--check-type", action="store_true")
    ap.add_argument("--retry-empty", action="store_true",
                    help="re-fetch symbols cached with no bars, in case it was transient")
    ap.add_argument("--pause", type=float, default=0.4,
                    help="seconds between batches, raise it if yfinance rate limits")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()

    if a.self_test:
        self_test()
        sys.exit(0)
    self_test()
    run(a)
