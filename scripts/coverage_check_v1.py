import sqlite3
import pandas as pd

DB = "trustlens.db"


def main():
    conn = sqlite3.connect(DB)

    px = pd.read_sql_query("""
        select ticker, min(date) as px_start, max(date) as px_end, count(*) as px_days
        from technical_features
        where date between '2020-01-01' and '2022-12-31'
        group by ticker
    """, conn)

    lab = pd.read_sql_query("""
        select ticker, min(post_date) as post_start, count(*) as n_calls
        from message_labels group by ticker
    """, conn)

    pile = pd.read_sql_query("""
        select ticker, reference_date, count(*) as n
        from message_labels
        group by ticker, reference_date
    """, conn)
    top = pile.sort_values("n", ascending=False).groupby("ticker").head(1)
    top = top.rename(columns={"reference_date": "top_ref_date", "n": "top_ref_n"})

    df = lab.merge(px, on="ticker", how="left").merge(top, on="ticker", how="left")
    df["orphans"] = 0
    for i, r in df.iterrows():
        if pd.isna(r["px_start"]):
            continue
        q = "select count(*) from message_labels where ticker = ? and post_date < ?"
        df.at[i, "orphans"] = conn.execute(q, (r["ticker"], r["px_start"])).fetchone()[0]

    conn.close()

    df["orphan_pct"] = (df["orphans"] / df["n_calls"] * 100).round(2)
    df["top_ref_pct"] = (df["top_ref_n"] / df["n_calls"] * 100).round(2)
    df = df.sort_values("orphan_pct", ascending=False)

    pd.set_option("display.width", 250)
    cols = ["ticker", "n_calls", "post_start", "px_start", "px_days",
            "orphans", "orphan_pct", "top_ref_date", "top_ref_n", "top_ref_pct"]
    print(df[cols].to_string(index=False))

    bad = df[df["orphan_pct"] > 0.5]
    print()
    print("tickers with more than 0.5%% of calls before price coverage: %d of %d" % (
        len(bad), len(df)))
    if len(bad):
        print(", ".join(bad["ticker"].tolist()))
    print("total affected calls: %d of %d" % (df["orphans"].sum(), df["n_calls"].sum()))

    df.to_csv("coverage_audit.csv", index=False)
    print()
    print("written to coverage_audit.csv")


if __name__ == "__main__":
    main()