"""
scan_symbol_sentiments.py   (version 2)

Read-only. Streams data/symbol_sentiments/*.csv once and reports what universe
of tickers is actually available, which is what the expansion decision needs.

VERSION 2. The real columns are:
    message_id, user_id, created_at, sentiment, symbol_list
and symbol_list is a list, for example "['ZNGA', 'META']". One message can
carry several tickers. Version 1 would have counted the whole bracketed string
as a single symbol, which is wrong, so it is parsed properly here and the share
of multi-symbol messages is reported.

Built-in validation: the 38 tickers currently in message_labels should come
back at roughly 7,216,458 rows for 2018 to 2022. If they do not, the parse is
wrong and nothing else in the output should be believed.

Memory stays flat. Only per-symbol counts and a user id set are held.

Usage:
    python scripts/scan_symbol_sentiments.py --peek
    python scripts/scan_symbol_sentiments.py --out artifacts/symbol_counts.csv
    python scripts/scan_symbol_sentiments.py --no-users      (if RAM is tight)
"""

import argparse
import csv
import glob
import gzip
import io
import os
import re
import sys
import time
from collections import Counter

WINDOW = ("2018-01-01", "2022-12-31")
THRESHOLDS = (1_000, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000)
TOP_N = (38, 50, 100, 150, 200, 300, 500, 1000)

# the universe currently in message_labels, used as a parse check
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
EXPECTED_38_ROWS = 7_216_458

SYM_RE = re.compile(r"['\"]\s*([A-Za-z0-9._\-]{1,12})\s*['\"]")
csv.field_size_limit(min(sys.maxsize, 2**31 - 1))


def open_any(path):
    if path.endswith(".gz"):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8",
                                errors="replace", newline="")
    return open(path, "r", encoding="utf-8", errors="replace", newline="")


def parse_symbols(cell):
    """'[\\'ZNGA\\', \\'META\\']' -> ['ZNGA', 'META']. Bare values also work."""
    if not cell:
        return ()
    if "[" in cell or "'" in cell or '"' in cell:
        return tuple(m.upper() for m in SYM_RE.findall(cell))
    c = cell.strip().upper()
    return (c,) if c else ()


def peek(files, n=4):
    p = files[0]
    print(f"\nFirst shard: {os.path.basename(p)}  "
          f"({os.path.getsize(p) / 1024 / 1024:,.1f} MB)")
    with open_any(p) as fh:
        r = csv.reader(fh)
        header = next(r, None)
        if header is None:
            print("  empty")
            return None
        print(f"\nColumns ({len(header)}): " + ", ".join(header))
        print(f"\nFirst {n} rows, with symbol_list parsed:")
        try:
            si = header.index("symbol_list")
        except ValueError:
            si = None
        for i, row in enumerate(r):
            if i >= n:
                break
            print("  " + " | ".join(f"{c}={v}" for c, v in zip(header, row)))
            if si is not None:
                print(f"     parsed -> {parse_symbols(row[si])}")
        print()
    return header


def scan(files, idx, lo, hi, out_path, track_users):
    i_date, i_sym, i_sent, i_user = idx
    win = Counter()
    allt = Counter()
    users = set() if track_users else None
    rows = 0
    rows_win = 0
    multi = 0
    pairs_win = 0
    bull = bear = other = 0
    dmin = dmax = None
    t0 = time.time()

    for fi, p in enumerate(files, 1):
        with open_any(p) as fh:
            r = csv.reader(fh)
            next(r, None)
            for row in r:
                rows += 1
                try:
                    d = row[i_date][:10]
                    syms = parse_symbols(row[i_sym])
                except IndexError:
                    continue
                if not syms:
                    continue
                if len(syms) > 1:
                    multi += 1
                if len(d) == 10:
                    if dmin is None or d < dmin:
                        dmin = d
                    if dmax is None or d > dmax:
                        dmax = d
                inwin = len(d) == 10 and lo <= d <= hi
                if inwin:
                    rows_win += 1
                    pairs_win += len(syms)
                    if track_users and i_user is not None:
                        users.add(row[i_user])
                    if i_sent is not None:
                        v = row[i_sent].strip().lower()
                        if v.startswith("1") or v == "bullish":
                            bull += 1
                        elif v.startswith("-1") or v == "bearish":
                            bear += 1
                        else:
                            other += 1
                for s in syms:
                    allt[s] += 1
                    if inwin:
                        win[s] += 1
        el = time.time() - t0
        print(f"  shard {fi:>2}/{len(files)}  {os.path.basename(p):<30} "
              f"{rows:>12,} rows   {rows / max(el, 0.01):>9,.0f}/s")

    print(f"\n{'=' * 74}")
    print("WHAT IS IN THESE FILES")
    print("=" * 74)
    print(f"  Shards                              {len(files)}")
    print(f"  Messages, total                     {rows:,}")
    print(f"  Date range                          {dmin}  to  {dmax}")
    print(f"  Messages in {lo} to {hi}    {rows_win:,}")
    print(f"  Ticker mentions in window           {pairs_win:,}"
          f"   (a message with 2 tickers counts twice)")
    print(f"  Messages naming more than 1 ticker  {multi:,}"
          f"  ({100 * multi / max(rows, 1):.2f}% of all)")
    print(f"  Distinct tickers, all dates         {len(allt):,}")
    print(f"  Distinct tickers, in window         {len(win):,}")
    if track_users:
        print(f"  Distinct users in window            {len(users):,}")
    if i_sent is not None:
        tot = bull + bear + other
        if tot:
            print(f"  Sentiment in window                 "
                  f"bullish {bull:,} ({100*bull/tot:.1f}%), "
                  f"bearish {bear:,} ({100*bear/tot:.1f}%)"
                  + (f", other {other:,}" if other else ""))

    # ---- parse check against what is already loaded ----
    got38 = sum(win.get(s, 0) for s in CURRENT_38)
    miss = sorted(s for s in CURRENT_38 if s not in win)
    diff = abs(got38 - EXPECTED_38_ROWS) / EXPECTED_38_ROWS
    print(f"\n{'=' * 74}")
    print("PARSE CHECK, against the 38 tickers already in message_labels")
    print("=" * 74)
    print(f"  This scan, those 38 in window       {got38:,}")
    print(f"  message_labels holds                {EXPECTED_38_ROWS:,}")
    print(f"  Difference                          {100 * diff:.1f}%")
    if miss:
        print(f"  NOT FOUND in the archive            {', '.join(miss)}")
    if diff < 0.15 and not miss:
        print("  -> Parse looks right. The numbers below can be used.")
    else:
        print("  -> Does NOT line up. Something is off in the parse, the window,")
        print("     or how message_labels was built. Send me this output before")
        print("     acting on anything below.")

    print(f"\n{'=' * 74}")
    print(f"HOW MANY TICKERS CLEAR EACH THRESHOLD, {lo} to {hi}")
    print("=" * 74)
    vals = sorted(win.values(), reverse=True)
    for t in THRESHOLDS:
        print(f"  at least {t:>8,} tagged posts     "
              f"{sum(1 for v in vals if v >= t):>7,} tickers")

    print(f"\n{'=' * 74}")
    print("SIZE OF THE JOB IF THE UNIVERSE IS THE TOP N BY POSTS")
    print("=" * 74)
    print(f"  {'N':>6}  {'posts in those N':>18}  {'smallest of the N':>18}  vs today")
    for n in TOP_N:
        if n > len(vals):
            continue
        r_ = sum(vals[:n])
        print(f"  {n:>6}  {r_:>18,}  {vals[n-1]:>18,}  "
              f"{r_ / EXPECTED_38_ROWS:>6.1f}x")

    print(f"\n  Busiest: " +
          ", ".join(f"{s}({c:,})" for s, c in win.most_common(12)))

    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["symbol", "posts_in_window", "posts_all_dates",
                        "in_current_38"])
            for s, c in allt.most_common():
                w.writerow([s, win.get(s, 0), c, int(s in CURRENT_38)])
        print(f"\n  Per-ticker counts written to {out_path}")
        print("  That file is what the universe rule gets defined from.")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join("data", "symbol_sentiments"))
    ap.add_argument("--glob", default="*.csv*")
    ap.add_argument("--peek", action="store_true")
    ap.add_argument("--start", default=WINDOW[0])
    ap.add_argument("--end", default=WINDOW[1])
    ap.add_argument("--out", default="")
    ap.add_argument("--no-users", action="store_true",
                    help="skip the distinct-user count if memory is tight")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.dir, a.glob)))
    if not files:
        sys.exit(f"No files matching {a.glob} in {os.path.abspath(a.dir)}")
    size = sum(os.path.getsize(f) for f in files)
    print(f"Found {len(files)} files, {size / 1024**3:,.2f} GB, in "
          f"{os.path.abspath(a.dir)}")

    header = peek(files)
    if a.peek or header is None:
        return

    need = ("created_at", "symbol_list")
    for c in need:
        if c not in header:
            sys.exit(f"Expected column {c!r}, got {header}")
    idx = (header.index("created_at"),
           header.index("symbol_list"),
           header.index("sentiment") if "sentiment" in header else None,
           header.index("user_id") if "user_id" in header else None)

    print("Scanning. One pass, per-ticker counts only.\n")
    scan(files, idx, a.start, a.end, a.out, track_users=not a.no_users)


if __name__ == "__main__":
    main()
