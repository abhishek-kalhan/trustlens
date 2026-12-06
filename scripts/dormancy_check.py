import sqlite3
import sys
import pandas as pd

DB = sys.argv[1] if len(sys.argv) > 1 else "trustlens.db"
TABLE = "message_labels"
COL_USER = "user_id"
COL_MSG = "message_id"
COL_DATE = "post_date"

MIN_CALLS = [3, 5, 10, 15]
GAPS = [30, 60, 90, 180]

CUTOFFS = ["2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01",
           "2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01",
           "2023-01-01"]


def load(conn):
    q = "select distinct {u}, {m}, {d} from {t}".format(
        u=COL_USER, m=COL_MSG, d=COL_DATE, t=TABLE)
    df = pd.read_sql_query(q, conn)
    df.columns = ["user_id", "message_id", "post_date"]
    df["post_date"] = pd.to_datetime(df["post_date"])
    return df


def run(df):
    rows = []
    for i in range(len(CUTOFFS) - 1):
        cutoff = pd.Timestamp(CUTOFFS[i])
        nxt = pd.Timestamp(CUTOFFS[i + 1])

        prior = df[df["post_date"] < cutoff]
        test = df[(df["post_date"] >= cutoff) & (df["post_date"] < nxt)]
        if len(test) == 0:
            continue

        agg = prior.groupby("user_id")["post_date"].agg(["count", "max"])
        agg.columns = ["n_calls", "last_post"]
        agg["dormant_days"] = (cutoff - agg["last_post"]).dt.days

        joined = test.merge(agg, left_on="user_id", right_index=True, how="left")
        joined["n_calls"] = joined["n_calls"].fillna(0)

        for mc in MIN_CALLS:
            scored = joined[joined["n_calls"] >= mc]
            scored_share = len(scored) / len(joined)
            row = {"cutoff": cutoff.date(), "min_calls": mc,
                   "test_posts": len(joined),
                   "scored_share": round(scored_share, 4)}
            for g in GAPS:
                if len(scored) == 0:
                    row["gap_%d" % g] = 0.0
                    continue
                share = (scored["dormant_days"] > g).sum() / len(joined)
                row["gap_%d" % g] = round(share, 4)
            rows.append(row)

    return pd.DataFrame(rows)


def main():
    conn = sqlite3.connect(DB)
    try:
        df = load(conn)
    finally:
        conn.close()

    print("loaded %d distinct message rows, %d authors" % (
        len(df), df["user_id"].nunique()))
    print("date range %s to %s" % (
        df["post_date"].min().date(), df["post_date"].max().date()))

    out = run(df)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))

    print()
    print("mean across rounds by min_calls")
    cols = ["scored_share"] + ["gap_%d" % g for g in GAPS]
    print(out.groupby("min_calls")[cols].mean().round(4).to_string())

    out.to_csv("dormancy_check.csv", index=False)
    print()
    print("written to dormancy_check.csv")


if __name__ == "__main__":
    main()