"""
check_archive_scope.py

Read-only. Answers one question: do we have the full JQD StockTwits archive on
disk, or only the 38-ticker extract?

It looks in two places.

1. The database. Every table is introspected, row-counted, and where a ticker
   column exists the distinct tickers are counted. If the only ticker sets in
   there are ~38 and ~8, this machine holds an extract.

2. The filesystem. Anything that looks like bulk source data (csv, csv.gz,
   parquet, zip, json, jsonl, tar) above a size floor is listed with its size.
   The full archive is 550M+ posts, so it would be tens of gigabytes. An
   extract would not be.

Nothing is written. Nothing is downloaded. Safe to run at any time.

Usage:
    python scripts/check_archive_scope.py
    python scripts/check_archive_scope.py --root . --min-mb 20
"""

import argparse
import os
import shutil
import sqlite3
import sys

TICKER_COLS = ("ticker", "symbol", "cashtag", "stock")
DATE_COLS = ("date", "post_date", "created_at", "target_date", "timestamp")
DATA_EXT = (".csv", ".gz", ".parquet", ".zip", ".json", ".jsonl", ".tar",
            ".bz2", ".xz", ".feather", ".db", ".sqlite", ".sqlite3")

# what an extract looks like, so the verdict can be stated rather than guessed
EXTRACT_SIZES = (38, 45, 8)


def human(n):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:,.1f} {unit}" if unit != "B" else f"{n:,} B"
        n /= 1024


def find_dbs(root):
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d not in (".git", "__pycache__", ".venv", "venv", "node_modules")]
        for f in filenames:
            if f.lower().endswith((".db", ".sqlite", ".sqlite3")):
                hits.append(os.path.join(dirpath, f))
    return sorted(hits, key=lambda p: -os.path.getsize(p))


def inspect_db(path):
    print(f"\n{'=' * 72}")
    print(f"DATABASE  {path}")
    print(f"          {human(os.path.getsize(path))}")
    print("=" * 72)

    uri = "file:" + path.replace("?", "%3f").replace("#", "%23") + "?mode=ro"
    try:
        con = sqlite3.connect(uri, uri=True)
    except sqlite3.Error as e:
        print(f"  could not open read-only: {e}")
        return []

    cur = con.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [r[0] for r in cur.fetchall()]
    if not tables:
        print("  no tables")
        con.close()
        return []

    found = []
    for t in tables:
        try:
            cur.execute(f'SELECT COUNT(*) FROM "{t}"')
            n = cur.fetchone()[0]
        except sqlite3.Error as e:
            print(f"\n  {t}: could not count ({e})")
            continue

        cur.execute(f'PRAGMA table_info("{t}")')
        cols = [r[1] for r in cur.fetchall()]
        tcol = next((c for c in cols if c.lower() in TICKER_COLS), None)
        dcol = next((c for c in cols if c.lower() in DATE_COLS), None)

        line = f"\n  {t:<28} {n:>14,} rows"
        print(line)

        if tcol and n:
            cur.execute(f'SELECT COUNT(DISTINCT "{tcol}") FROM "{t}"')
            k = cur.fetchone()[0]
            print(f"      distinct {tcol:<18} {k:>10,}")
            found.append((t, n, k))
            if k <= 60:
                cur.execute(
                    f'SELECT "{tcol}", COUNT(*) c FROM "{t}" '
                    f'GROUP BY 1 ORDER BY c DESC')
                rows = cur.fetchall()
                shown = ", ".join(f"{a}({b:,})" for a, b in rows[:12])
                print(f"      top: {shown}")
                if len(rows) > 12:
                    print(f"           and {len(rows) - 12} more")
        if dcol and n:
            try:
                cur.execute(f'SELECT MIN("{dcol}"), MAX("{dcol}") FROM "{t}"')
                lo, hi = cur.fetchone()
                print(f"      {dcol} range           {lo}  to  {hi}")
            except sqlite3.Error:
                pass

    con.close()
    return found


def scan_files(root, min_mb):
    print(f"\n{'=' * 72}")
    print(f"BULK DATA FILES over {min_mb} MB under {os.path.abspath(root)}")
    print("=" * 72)
    floor = min_mb * 1024 * 1024
    hits = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames
                       if d not in (".git", "__pycache__", ".venv", "venv", "node_modules")]
        for f in filenames:
            if not f.lower().endswith(DATA_EXT):
                continue
            p = os.path.join(dirpath, f)
            try:
                sz = os.path.getsize(p)
            except OSError:
                continue
            if sz >= floor:
                hits.append((sz, os.path.relpath(p, root)))
    if not hits:
        print(f"  none found over {min_mb} MB")
        return 0
    hits.sort(reverse=True)
    total = sum(s for s, _ in hits)
    for sz, rel in hits[:40]:
        print(f"  {human(sz):>12}   {rel}")
    if len(hits) > 40:
        print(f"  ... and {len(hits) - 40} more")
    print(f"\n  {len(hits)} files, {human(total)} total")
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--min-mb", type=float, default=20)
    a = ap.parse_args()

    root = os.path.abspath(a.root)
    if not os.path.isdir(root):
        sys.exit(f"{root} is not a directory")

    dbs = find_dbs(root)
    if not dbs:
        print(f"\nNo .db / .sqlite file found under {root}")
    all_found = []
    for p in dbs[:4]:
        all_found += inspect_db(p)

    bulk_total = scan_files(root, a.min_mb)

    try:
        free = shutil.disk_usage(root).free
    except OSError:
        free = None

    # ---- verdict ----
    print(f"\n{'=' * 72}")
    print("VERDICT")
    print("=" * 72)

    if all_found:
        widest = max(all_found, key=lambda x: x[2])
        t, n, k = widest
        print(f"  Widest ticker set in any table: {k:,} tickers in '{t}' ({n:,} rows)")
        if k in EXTRACT_SIZES or k <= 60:
            print("  -> This looks like an EXTRACT, not the full archive.")
            print("     A full JQD archive would carry thousands of tickers.")
        elif k < 1000:
            print("  -> Partial. More than an extract, well short of the full archive.")
        else:
            print("  -> Looks like a broad archive is present in the database.")
    else:
        print("  No table with a ticker column was found.")

    if bulk_total:
        gb = bulk_total / (1024 ** 3)
        print(f"\n  Bulk data on disk: {human(bulk_total)}")
        if gb < 10:
            print("     Too small to be 550M raw posts. The raw archive is")
            print("     probably NOT here, only what was already loaded.")
        else:
            print("     Large enough that raw archive files may be present.")
            print("     Check the file names above before concluding.")

    if free is not None:
        print(f"\n  Free disk on this drive: {human(free)}")
        print("     A ~300 ticker rebuild plausibly needs 40 to 80 GB of headroom,")
        print("     counting the raw pull, the labels and the trust tables.")

    print("\n  What to send back: the whole of this output.\n")


if __name__ == "__main__":
    main()
