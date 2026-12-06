import sqlite3
import sys
import pandas as pd

DB = "trustlens.db"
TICKERS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["SNOW", "QS", "TSLA", "AAPL"]
START = "2020-01-01"
END = "2022-12-31"


def price_side(conn, ticker):
    q = """select date, close from technical_features
           where ticker = ? and date between ? and ?
           order by date"""
    df = pd.read_sql_query(q, conn, params=(ticker, START, END))
    if len(df) < 2:
        return None
    df["prev"] = df["close"].shift(1)
    df = df.dropna()
    return {
        "ticker": ticker,
        "price_days": len(df) + 1,
        "first_day": df["date"].min(),
        "last_day": df["date"].max(),
        "day_up_rate": round((df["close"] > df["prev"]).mean() * 100, 2),
    }


def msg_side(conn, ticker):
    q = """select direction, count(*) as n from message_labels
           where ticker = ? group by direction"""
    df = pd.read_sql_query(q, conn, params=(ticker,))
    if len(df) == 0:
        return {}
    total = df["n"].sum()
    up = df[df["direction"].astype(str).str.lower().str.startswith("up")]["n"].sum()
    return {"n_calls": int(total), "msg_up_rate": round(up / total * 100, 2)}


def main():
    conn = sqlite3.connect(DB)
    rows = []
    try:
        for t in TICKERS:
            p = price_side(conn, t)
            if p is None:
                print("no price rows for %s" % t)
                continue
            p.update(msg_side(conn, t))
            rows.append(p)
    finally:
        conn.close()

    out = pd.DataFrame(rows)
    out["gap"] = (out["msg_up_rate"] - out["day_up_rate"]).round(2)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print()
    print("expect roughly 756 trading days between %s and %s" % (START, END))


if __name__ == "__main__":
    main()