"""Grade tagged StockTwits posts against the next trading day's close.

Input:  data/symbol_sentiments/*.csv (JQD tagged-post index) and the cached
        price table technical_features.
Output: table message_labels, one row per (message, ticker).
        Reference close = first trading day on or after the post date;
        target close = the next trading day.

Usage:
    python build_labels.py --start 2018-01-01 --end 2022-12-31
    python build_labels.py --tickers-file artifacts/expansion_tickers.txt \
        --start 2018-01-01 --end 2022-12-31 --db-path trustlens_expansion.db
    python build_labels.py --tickers AAPL TSLA
    python build_labels.py --limit-files 2
    python build_labels.py --resume
"""

import argparse
import re
import sqlite3
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ARCHIVE_DIR = REPO_ROOT / "data" / "symbol_sentiments"
DB_PATH = REPO_ROOT / "trustlens.db"

# Final 38-ticker set, SCRUM-82 (RIOT manually excluded).
TICKERS = {
    # Communication Services
    "META", "NFLX", "SNAP", "GOOG", "PINS", "VZ",
    # Consumer Cyclical
    "TSLA", "DKNG", "CCL", "QS", "GM", "HD",
    # Consumer Defensive
    "WMT", "COST", "TGT",
    # Energy
    "XOM", "OXY", "RIG", "ET",
    # Financial Services
    "BAC", "PYPL", "JPM", "GS",
    # Healthcare
    "MRNA", "PFE", "SLS", "IBRX", "JNJ",
    # Industrials
    "BA", "PLUG", "AAL", "DAL",
    # Technology
    "AAPL", "NVDA", "SHOP", "ENPH", "SNOW", "QCOM",
}
assert len(TICKERS) == 38, f"expected 38 tickers, got {len(TICKERS)}"

SENTIMENT_MAP = {1.0: "Bullish", -1.0: "Bearish"}

CHUNKSIZE = 200_000

ORPHANS = Counter()


def build_patterns(tickers):
    alts = "|".join(re.escape(t) for t in sorted(tickers))
    ticker_pattern = re.compile(r"'(" + alts + r")'")
    mask_pattern = re.compile(r"'(?:" + alts + r")'")
    return ticker_pattern, mask_pattern


def init_db(conn, tickers):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS message_labels (
            ticker TEXT NOT NULL,
            message_id INTEGER NOT NULL,
            user_id INTEGER NOT NULL,
            post_date TEXT NOT NULL,
            reference_date TEXT NOT NULL,
            reference_close REAL NOT NULL,
            target_date TEXT NOT NULL,
            target_close REAL NOT NULL,
            direction TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            hit INTEGER NOT NULL,
            PRIMARY KEY (ticker, message_id)
        )
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS label_build_state (
            source_file TEXT PRIMARY KEY,
            rows_scanned INTEGER,
            rows_matched INTEGER,
            rows_labeled INTEGER,
            rows_skipped INTEGER,
            completed_at TEXT
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS label_build_progress (
            source_file TEXT PRIMARY KEY,
            next_chunk INTEGER NOT NULL,
            rows_scanned INTEGER NOT NULL,
            rows_matched INTEGER NOT NULL,
            rows_labeled INTEGER NOT NULL,
            rows_skipped INTEGER NOT NULL,
            updated_at TEXT
        )
    """)
    conn.commit()


def load_price_frame(conn, tickers):
    """Price frame for all tickers with each row's next trading day and close.

    merge_asof needs the right frame sorted by date globally, so the
    frame is re-sorted by date after computing next_date per ticker.
    """
    placeholders = ",".join("?" for _ in tickers)
    df = pd.read_sql_query(
        f"SELECT ticker, date, close FROM technical_features WHERE ticker IN ({placeholders})",
        conn, params=list(tickers),
    )
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df["date_str"] = df["date"].dt.strftime("%Y-%m-%d")
    df["next_date_str"] = df.groupby("ticker")["date_str"].shift(-1)
    df["next_close"] = df.groupby("ticker")["close"].shift(-1)
    missing = tickers - set(df["ticker"].unique())
    if missing:
        print(f"  WARNING: no technical_features price data for: {sorted(missing)}")
    return df.sort_values("date").reset_index(drop=True)


def report_price_coverage(price_df, start, end):
    """Print each ticker's price date range so a truncated fetch shows up early."""
    g = price_df.groupby("ticker")["date"].agg(["min", "max", "count"])
    g = g.sort_values("min", ascending=False)
    expected = g["count"].max()
    print("price coverage by ticker")
    for ticker, r in g.iterrows():
        flag = ""
        if start and r["min"] > pd.Timestamp(start):
            flag = "  <- starts late"
        print(f"  {ticker:6s} {r['min'].date()} to {r['max'].date()}  {int(r['count']):4d} rows{flag}")
    print(f"  most complete ticker has {int(expected)} rows")


def process_file(path, price_df, px_min, start, end, ticker_pattern, mask_pattern,
                 keep_tickers, conn, start_chunk=0, prior_totals=(0, 0, 0, 0),
                 wall_budget=None):
    """Process one archive file in chunks, saving a resume point after each."""
    rows_scanned, rows_matched, rows_labeled, rows_skipped = prior_totals
    t_start = time.time()

    t_read = time.time()
    skiprows = range(1, 1 + start_chunk * CHUNKSIZE) if start_chunk else None
    reader = pd.read_csv(path, chunksize=CHUNKSIZE, dtype={"message_id": "int64", "user_id": "int64"}, skiprows=skiprows)
    print(f"    [reader init, incl. skiprows seek: {time.time() - t_read:.1f}s]", flush=True)

    for chunk_idx, chunk in enumerate(reader, start=start_chunk):
        t_chunk = time.time()
        rows_scanned += len(chunk)

        if start:
            chunk = chunk[chunk["created_at"] >= start]
        if end:
            chunk = chunk[chunk["created_at"] <= end]

        n_labeled_chunk = 0
        timings = {}
        if not chunk.empty:
            _t = time.time()
            mask = chunk["symbol_list"].str.contains(mask_pattern, regex=True, na=False)
            matched = chunk[mask].copy()
            timings["regex_mask"] = time.time() - _t

            if not matched.empty:
                _t = time.time()
                matched["ticker"] = matched["symbol_list"].str.findall(ticker_pattern)
                matched = matched.explode("ticker").dropna(subset=["ticker"])
                matched = matched[matched["ticker"].isin(keep_tickers)]
                matched = matched.drop_duplicates(subset=["message_id", "ticker"])
                rows_matched += len(matched)
                timings["explode"] = time.time() - _t

            if not matched.empty:
                _t = time.time()
                matched["sentiment"] = pd.to_numeric(matched["sentiment"], errors="coerce").map(SENTIMENT_MAP)
                matched = matched.dropna(subset=["sentiment"])
                timings["sentiment"] = time.time() - _t

                if not matched.empty:
                    # drop messages posted before the ticker has any price data.
                    # merge_asof forward would pin all of them to the first
                    # available row, giving them a shared reference date and a
                    # shared direction.
                    _t = time.time()
                    matched["post_date_dt"] = pd.to_datetime(matched["created_at"])
                    first_px = matched["ticker"].map(px_min)
                    orphan_mask = matched["post_date_dt"] < first_px
                    n_orphan = int(orphan_mask.sum())
                    if n_orphan:
                        ORPHANS.update(matched.loc[orphan_mask, "ticker"].value_counts().to_dict())
                        matched = matched[~orphan_mask]
                        rows_skipped += n_orphan
                        timings["orphans"] = time.time() - _t

                if not matched.empty:
                    _t = time.time()
                    # reference: first trading date >= post date, per ticker
                    matched = matched.sort_values("post_date_dt")
                    joined = pd.merge_asof(
                        matched, price_df[["ticker", "date", "date_str", "close"]],
                        left_on="post_date_dt", right_on="date", by="ticker", direction="forward",
                    ).rename(columns={"date_str": "reference_date", "close": "reference_close"})
                    timings["merge_asof"] = time.time() - _t

                    _t = time.time()
                    # target: the precomputed next trading day for that reference_date
                    joined = joined.merge(
                        price_df[["ticker", "date_str", "next_date_str", "next_close"]],
                        left_on=["ticker", "reference_date"], right_on=["ticker", "date_str"],
                        how="left",
                    )
                    timings["merge_target"] = time.time() - _t

                    ok = joined.dropna(subset=["reference_date", "next_date_str"])
                    rows_skipped += len(joined) - len(ok)

                    if not ok.empty:
                        direction = np.where(ok["next_close"] > ok["reference_close"], "up", "down")
                        said_up = (ok["sentiment"] == "Bullish").to_numpy()
                        went_up = direction == "up"
                        hit = (said_up == went_up).astype(int)

                        out = pd.DataFrame({
                            "ticker": ok["ticker"],
                            "message_id": ok["message_id"].astype("int64"),
                            "user_id": ok["user_id"].astype("int64"),
                            "post_date": ok["created_at"],
                            "reference_date": ok["reference_date"],
                            "reference_close": ok["reference_close"],
                            "target_date": ok["next_date_str"],
                            "target_close": ok["next_close"],
                            "direction": direction,
                            "sentiment": ok["sentiment"],
                            "hit": hit,
                        })
                        _t = time.time()
                        _flush(conn, out.itertuples(index=False, name=None))
                        timings["insert"] = time.time() - _t
                        n_labeled_chunk = len(out)
                        rows_labeled += n_labeled_chunk
        if timings:
            print(f"    [{', '.join(f'{k}={v:.1f}s' for k, v in timings.items())}]", flush=True)

        # checkpoint after every chunk so a restart resumes here
        conn.execute("""
            INSERT OR REPLACE INTO label_build_progress
            (source_file, next_chunk, rows_scanned, rows_matched, rows_labeled, rows_skipped, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, datetime('now'))
        """, (path.name, chunk_idx + 1, rows_scanned, rows_matched, rows_labeled, rows_skipped))
        conn.commit()
        print(f"    chunk {chunk_idx}: {n_labeled_chunk} labeled ({time.time() - t_chunk:.1f}s)", flush=True)

        if wall_budget and (time.time() - t_start) > wall_budget:
            print(f"    wall budget ({wall_budget}s) reached, pausing mid-file; rerun with --resume", flush=True)
            return rows_scanned, rows_matched, rows_labeled, rows_skipped, False

    return rows_scanned, rows_matched, rows_labeled, rows_skipped, True


def _flush(conn, rows):
    conn.executemany("""
        INSERT OR REPLACE INTO message_labels
        (ticker, message_id, user_id, post_date, reference_date, reference_close,
         target_date, target_close, direction, sentiment, hit)
        VALUES (?,?,?,?,?,?,?,?,?,?,?)
    """, rows)
    conn.commit()


def build_secondary_indexes(conn):
    t0 = time.time()
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ml_ticker ON message_labels(ticker)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_ml_user ON message_labels(user_id)")
    conn.commit()
    print(f"secondary indexes built ({time.time() - t0:.0f}s)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tickers", nargs="*", help="subset of the 38 to label (resume state is not recorded for a subset run)")
    parser.add_argument("--tickers-file", help="path to a ticker list file (one per line); the list is validated against technical_features in --db-path instead of the 38, and is treated as the full set for that DB, so resume state IS recorded")
    parser.add_argument("--start", default="2020-01-01", help="post date lower bound, YYYY-MM-DD, empty string for no bound")
    parser.add_argument("--end", default="2022-12-31", help="post date upper bound, YYYY-MM-DD, empty string for no bound")
    parser.add_argument("--limit-files", type=int, default=None, help="only process the first N archive files (smoke test)")
    parser.add_argument("--resume", action="store_true", help="skip files already recorded as completed")
    parser.add_argument("--db-path", default=str(DB_PATH), help="override trustlens.db location (testing)")
    parser.add_argument("--archive-dir", default=str(ARCHIVE_DIR), help="override archive CSV directory (testing)")
    parser.add_argument("--wall-budget", type=float, default=None,
                         help="stop cleanly (mid-file if needed) after this many seconds, for callers with a hard wall-clock limit")
    parser.add_argument("--finalize", action="store_true",
                         help="just build the secondary indexes on message_labels (run once after all files are done) and exit")
    args = parser.parse_args()

    if args.tickers_file:
        keep_tickers = {t.strip().upper() for t in open(args.tickers_file) if t.strip()}
        probe = sqlite3.connect(args.db_path)
        try:
            have = {r[0] for r in probe.execute("SELECT DISTINCT ticker FROM technical_features")}
        except sqlite3.OperationalError:
            parser.error(f"{args.db_path} has no technical_features table; run the price build first")
        finally:
            probe.close()
        missing = keep_tickers - have
        if missing:
            parser.error(f"no price data in {args.db_path} for {len(missing)} tickers, "
                         f"first few: {sorted(missing)[:10]}; run the price build first")
        is_subset = False
    else:
        keep_tickers = set(t.upper() for t in args.tickers) if args.tickers else set(TICKERS)
        unknown = keep_tickers - TICKERS
        if unknown:
            parser.error(f"not in the confirmed 38-ticker set: {sorted(unknown)}")
        is_subset = keep_tickers != TICKERS

    start = args.start or None
    end = args.end or None

    conn = sqlite3.connect(args.db_path, timeout=60)
    # WAL + relaxed sync: faster bulk load; chunk checkpoints cover crashes
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    init_db(conn, TICKERS)

    if args.finalize:
        build_secondary_indexes(conn)
        conn.close()
        return

    if is_subset:
        print(f"subset run: {sorted(keep_tickers)}")
        print("label_build_state will not be written, so a later full run is not skipped by --resume")
        if args.resume:
            parser.error("--resume with --tickers would skip files based on full-run state; run one or the other")

    price_df = load_price_frame(conn, keep_tickers)
    print(f"loaded price series for {price_df['ticker'].nunique()} tickers, {len(price_df):,} rows")
    report_price_coverage(price_df, start, end)
    px_min = price_df.groupby("ticker")["date"].min()

    ticker_pattern, mask_pattern = build_patterns(keep_tickers)

    files = sorted(Path(args.archive_dir).glob("symbol_sentiments_*.csv"))

    done = set()
    if args.resume:
        done = {r[0] for r in conn.execute("SELECT source_file FROM label_build_state").fetchall()}
        skipped_names = [p.name for p in files if p.name in done]
        if skipped_names:
            print(f"skipping {len(skipped_names)} already-done files: {skipped_names}")
        files = [p for p in files if p.name not in done]

    if args.limit_files:
        files = files[: args.limit_files]

    totals = [0, 0, 0, 0]
    t0 = time.time()
    for path in files:
        t_file = time.time()

        prog = conn.execute(
            "SELECT next_chunk, rows_scanned, rows_matched, rows_labeled, rows_skipped "
            "FROM label_build_progress WHERE source_file = ?", (path.name,)
        ).fetchone()
        if prog:
            start_chunk, prior = prog[0], tuple(prog[1:])
            print(f"{path.name} ... resuming at chunk {start_chunk} "
                  f"(scanned so far {prior[0]:,})", flush=True)
        else:
            start_chunk, prior = 0, (0, 0, 0, 0)
            print(f"{path.name} ...", flush=True)

        file_budget = None
        if args.wall_budget:
            remaining = args.wall_budget - (time.time() - t0)
            if remaining <= 0:
                print("wall budget exhausted before starting this file; rerun with --resume", flush=True)
                break
            file_budget = remaining

        scanned, matched, labeled, skipped, completed = process_file(
            path, price_df, px_min, start, end, ticker_pattern, mask_pattern,
            keep_tickers, conn,
            start_chunk=start_chunk, prior_totals=prior, wall_budget=file_budget,
        )
        for i, v in enumerate((scanned, matched, labeled, skipped)):
            totals[i] += v

        print(f"  scanned {scanned:,}  matched {matched:,}  labeled {labeled:,}  "
              f"skipped {skipped:,}  ({time.time() - t_file:.0f}s)", flush=True)

        if not completed:
            print("stopping this run (file paused mid-way); rerun with --resume to continue", flush=True)
            break

        if not is_subset:
            conn.execute("""
                INSERT OR REPLACE INTO label_build_state
                (source_file, rows_scanned, rows_matched, rows_labeled, rows_skipped, completed_at)
                VALUES (?, ?, ?, ?, ?, datetime('now'))
            """, (path.name, scanned, matched, labeled, skipped))
        conn.execute("DELETE FROM label_build_progress WHERE source_file = ?", (path.name,))
        conn.commit()

    print(f"\ndone in {time.time() - t0:.0f}s")
    print(f"totals: scanned {totals[0]:,}  matched {totals[1]:,}  labeled {totals[2]:,}  skipped {totals[3]:,}")

    if ORPHANS:
        print(f"\ndropped {sum(ORPHANS.values()):,} messages posted before price coverage")
        for ticker, n in ORPHANS.most_common():
            print(f"  {ticker:6s} {n:,} (first price row {px_min[ticker].date()})")
    else:
        print("\nno messages dropped for missing price coverage")

    print("\nper-ticker summary")
    placeholders = ",".join("?" for _ in keep_tickers)
    for row in conn.execute(f"""
        SELECT ticker, COUNT(*),
               SUM(CASE WHEN sentiment='Bullish' THEN 1 ELSE 0 END),
               SUM(CASE WHEN sentiment='Bearish' THEN 1 ELSE 0 END),
               SUM(hit), ROUND(100.0*SUM(hit)/COUNT(*), 1),
               COUNT(DISTINCT user_id)
        FROM message_labels WHERE ticker IN ({placeholders}) GROUP BY ticker ORDER BY ticker
    """, list(keep_tickers)):
        print(row)

    conn.close()


if __name__ == "__main__":
    main()