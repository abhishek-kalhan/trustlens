import sqlite3
import argparse

import pandas as pd
import yfinance as yf


# Indicators computed and stored. ma_200 is retained in the table but is
# excluded from model input: it is unavailable inside the 2020Q1-2022Q4
# evaluation window for DKNG, PINS, QS and SNOW. See the indicator coverage
# table. Storing it keeps a sensitivity run available without a rebuild.
INDICATORS = ["ma_50", "ma_100", "ma_200", "volatility_20d", "rsi_14", "macd_hist"]


def compute_features(ticker, start="2015-01-01"):
    data = yf.download(ticker, start=start, progress=False)
    if data.empty:
        raise ValueError(f"no price data returned for {ticker}")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data["ma_50"] = data["Close"].rolling(50).mean()
    data["ma_100"] = data["Close"].rolling(100).mean()
    data["ma_200"] = data["Close"].rolling(200).mean()

    daily_return = data["Close"].pct_change()
    data["volatility_20d"] = daily_return.rolling(20).std()

    delta = data["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    data["rsi_14"] = 100 - 100 / (1 + avg_gain / avg_loss)

    ema_12 = data["Close"].ewm(span=12, adjust=False, min_periods=12).mean()
    ema_26 = data["Close"].ewm(span=26, adjust=False, min_periods=26).mean()
    macd_line = ema_12 - ema_26
    signal_line = macd_line.ewm(span=9, adjust=False, min_periods=9).mean()
    data["macd_hist"] = macd_line - signal_line

    data = data.dropna(subset=["Close"])
    return data


def _num(v):
    return None if pd.isna(v) else float(v)


def _int(v):
    return None if pd.isna(v) else int(v)


def save_to_db(ticker, data, db_path="trustlens.db"):
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS technical_features (
            ticker TEXT,
            date TEXT,
            close REAL,
            volume INTEGER,
            ma_50 REAL,
            ma_100 REAL,
            ma_200 REAL,
            volatility_20d REAL,
            rsi_14 REAL,
            macd_hist REAL,
            PRIMARY KEY (ticker, date)
        )
    """)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(technical_features)")}
    for col in ("volatility_20d", "rsi_14", "macd_hist"):
        if col not in cols:
            conn.execute(f"ALTER TABLE technical_features ADD COLUMN {col} REAL")

    rows = [
        (
            ticker,
            str(idx.date()),
            _num(row["Close"]),
            _int(row["Volume"]),
            _num(row["ma_50"]),
            _num(row["ma_100"]),
            _num(row["ma_200"]),
            _num(row["volatility_20d"]),
            _num(row["rsi_14"]),
            _num(row["macd_hist"]),
        )
        for idx, row in data.iterrows()
    ]

    conn.executemany(
        "INSERT OR REPLACE INTO technical_features "
        "(ticker, date, close, volume, ma_50, ma_100, ma_200, volatility_20d, rsi_14, macd_hist) "
        "VALUES (?,?,?,?,?,?,?,?,?,?)",
        rows,
    )
    conn.commit()
    conn.close()


def prune_stale(tickers, db_path):
    """Remove rows for tickers no longer in the study set."""
    conn = sqlite3.connect(db_path)
    placeholders = ",".join("?" * len(tickers))
    stale = [r[0] for r in conn.execute(
        f"SELECT DISTINCT ticker FROM technical_features "
        f"WHERE ticker NOT IN ({placeholders})", tickers)]
    if stale:
        conn.execute(
            f"DELETE FROM technical_features WHERE ticker NOT IN ({placeholders})",
            tickers)
        conn.commit()
        print(f"pruned {len(stale)} stale tickers: {' '.join(sorted(stale))}")
    else:
        print("no stale tickers")
    conn.close()


TICKERS = [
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
]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tickers", nargs="*", default=TICKERS)
    parser.add_argument("--db", default="trustlens.db")
    parser.add_argument("--start", default="2015-01-01")
    parser.add_argument("--prune", action="store_true",
                        help="delete rows for tickers not in the study set")
    args = parser.parse_args()

    tickers = args.tickers or TICKERS
    failed = []

    for ticker in tickers:
        try:
            data = compute_features(ticker, start=args.start)
        except Exception as e:
            print(f"{ticker} failed: {e}")
            failed.append(ticker)
            continue
        save_to_db(ticker, data, args.db)

        firsts = []
        for col in INDICATORS:
            ok = data.index[data[col].notna()]
            firsts.append(f"{col}={ok[0].date() if len(ok) else 'never'}")
        print(f"{ticker} {len(data)} rows, "
              f"{data.index[0].date()} to {data.index[-1].date()} | "
              + " ".join(firsts))

    if failed:
        print(f"failed: {' '.join(failed)}")

    if args.prune and not failed:
        prune_stale(TICKERS, args.db)
    elif args.prune:
        print("skipped prune: some tickers failed this run")