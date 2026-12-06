import sqlite3
import sys
import pandas as pd
import numpy as np

DB = sys.argv[1] if len(sys.argv) > 1 else "trustlens.db"
TABLE = "message_labels"
COL_USER = "user_id"
COL_MSG = "message_id"
COL_DATE = "post_date"
COL_HIT = "hit"

MIN_CALLS = [3, 5, 10, 15]
EDGES = [0, 7, 30, 90, 180, 100000]
NAMES = ["under 7d", "7-30d", "30-90d", "90-180d", "over 180d"]


def load(conn):
    q = "select {u}, {m}, {d}, {h} from {t}".format(
        u=COL_USER, m=COL_MSG, d=COL_DATE, h=COL_HIT, t=TABLE)
    df = pd.read_sql_query(q, conn)
    df.columns = ["user_id", "message_id", "post_date", "hit"]
    df["post_date"] = pd.to_datetime(df["post_date"])
    return df


def add_gap(df):
    dates = df[["user_id", "post_date"]].drop_duplicates()
    dates = dates.sort_values(["user_id", "post_date"])
    dates["prev_date"] = dates.groupby("user_id")["post_date"].shift(1)
    dates["gap_days"] = (dates["post_date"] - dates["prev_date"]).dt.days
    return df.merge(dates[["user_id", "post_date", "gap_days"]],
                    on=["user_id", "post_date"], how="left")


def add_prior_calls(df):
    df = df.sort_values(["user_id", "post_date", "message_id"])
    df["prior_calls"] = df.groupby("user_id").cumcount()
    return df


def report(df, mc):
    sub = df[(df["prior_calls"] >= mc) & (df["gap_days"].notna())].copy()
    sub["bucket"] = pd.cut(sub["gap_days"], bins=EDGES, labels=NAMES,
                           right=False)
    g = sub.groupby("bucket", observed=True)["hit"].agg(["count", "mean"])
    g.columns = ["n_calls", "hit_rate"]
    g["hit_rate"] = (g["hit_rate"] * 100).round(2)
    g["share_of_calls"] = (g["n_calls"] / g["n_calls"].sum() * 100).round(2)
    return g


def main():
    conn = sqlite3.connect(DB)
    try:
        df = load(conn)
    finally:
        conn.close()

    print("loaded %d label rows, %d authors" % (len(df), df["user_id"].nunique()))
    print("overall hit rate %.2f%%" % (df["hit"].mean() * 100))

    df = add_gap(df)
    df = add_prior_calls(df)

    out = []
    for mc in MIN_CALLS:
        g = report(df, mc)
        print()
        print("min_calls %d" % mc)
        print(g.to_string())
        g = g.reset_index()
        g["min_calls"] = mc
        out.append(g)

    full = pd.concat(out)
    full.to_csv("dormancy_accuracy.csv", index=False)
    print()
    print("written to dormancy_accuracy.csv")


if __name__ == "__main__":
    main()