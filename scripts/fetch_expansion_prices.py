"""Fetch daily prices and technical indicators for the expansion universe.

Reads artifacts/expansion_tickers.txt and fills technical_features in
trustlens_expansion.db (separate from trustlens.db). Tickers already present
are skipped, so after a rate limit just run it again.

Usage:  python scripts/fetch_expansion_prices.py
"""

import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_technical_features import compute_features, save_to_db

REPO = Path(__file__).resolve().parent.parent
DB = str(REPO / "trustlens_expansion.db")
LIST = REPO / "artifacts" / "expansion_tickers.txt"
PAUSE = 1.5


def done_tickers():
    conn = sqlite3.connect(DB)
    try:
        rows = conn.execute("SELECT DISTINCT ticker FROM technical_features").fetchall()
        return {r[0] for r in rows}
    except sqlite3.OperationalError:
        return set()
    finally:
        conn.close()


def main():
    tickers = [t.strip() for t in LIST.read_text().splitlines() if t.strip()]
    have = done_tickers()
    todo = [t for t in tickers if t not in have]
    print(f"{len(tickers)} in list, {len(have)} already in {Path(DB).name}, {len(todo)} to fetch")
    failed = []
    for i, t in enumerate(todo, 1):
        try:
            data = compute_features(t, start="2015-01-01")
            save_to_db(t, data, DB)
            print(f"{i}/{len(todo)} {t} {len(data)} rows")
        except Exception as e:
            failed.append(t)
            print(f"{i}/{len(todo)} {t} FAILED: {e}")
        time.sleep(PAUSE)
    if failed:
        print(f"{len(failed)} failed, rerun this script after a pause to retry: {' '.join(failed)}")
    else:
        print("all fetched")


if __name__ == "__main__":
    main()
