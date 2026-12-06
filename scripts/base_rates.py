import sqlite3
import sys
import pandas as pd
from pandas.api.types import is_numeric_dtype

DB = sys.argv[1] if len(sys.argv) > 1 else "trustlens.db"
TABLE = "message_labels"


def to_bool(s, positive):
    if is_numeric_dtype(s):
        return s > 0
    return s.astype(str).str.strip().str.lower().str.startswith(positive)


def flat_count(conn):
    q = "select count(*) from %s where target_close = reference_close" % TABLE
    ties = conn.execute(q).fetchone()[0]
    total = conn.execute("select count(*) from %s" % TABLE).fetchone()[0]
    print("exact ties (target_close = reference_close): %d of %d (%.4f%%)" % (
        ties, total, ties / total * 100))


def load(conn):
    q = "select ticker, hit, direction, sentiment from %s" % TABLE
    df = pd.read_sql_query(q, conn)
    df["up"] = to_bool(df["direction"], "up")
    df["bullish"] = to_bool(df["sentiment"], "bull")
    return df


def report(df):
    rows = []
    for ticker, g in df.groupby("ticker"):
        bull = g[g["bullish"]]
        bear = g[~g["bullish"]]
        up_rate = g["up"].mean()
        rows.append({
            "ticker": ticker,
            "n_calls": len(g),
            "up_rate": round(up_rate * 100, 2),
            "bullish_share": round(len(bull) / len(g) * 100, 2),
            "hit_bull": round(bull["hit"].mean() * 100, 2) if len(bull) else None,
            "edge_bull": round((bull["hit"].mean() - up_rate) * 100, 2) if len(bull) else None,
            "hit_bear": round(bear["hit"].mean() * 100, 2) if len(bear) else None,
            "edge_bear": round((bear["hit"].mean() - (1 - up_rate)) * 100, 2) if len(bear) else None,
        })
    return pd.DataFrame(rows).sort_values("n_calls", ascending=False)


def main():
    conn = sqlite3.connect(DB)
    try:
        flat_count(conn)
        df = load(conn)
    finally:
        conn.close()

    print("loaded %d rows, %d tickers" % (len(df), df["ticker"].nunique()))
    print("sentiment values: %s" % df["sentiment"].unique()[:5])
    print("direction values: %s" % df["direction"].unique()[:5])

    out = report(df)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))

    print()
    print("pooled across all tickers")
    up = df["up"].mean()
    bull = df[df["bullish"]]
    bear = df[~df["bullish"]]
    print("up_rate %.2f%%" % (up * 100))
    print("bullish share %.2f%%" % (len(bull) / len(df) * 100))
    print("hit_bull %.2f%%, edge %.2f pp" % (
        bull["hit"].mean() * 100, (bull["hit"].mean() - up) * 100))
    print("hit_bear %.2f%%, edge %.2f pp" % (
        bear["hit"].mean() * 100, (bear["hit"].mean() - (1 - up)) * 100))

    out.to_csv("base_rates.csv", index=False)
    print()
    print("written to base_rates.csv")


if __name__ == "__main__":
    main()