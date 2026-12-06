import argparse

import duckdb


def rank(src, start, end, floor, min_rounds, out):
    con = duckdb.connect()

    con.execute(f"""
        CREATE OR REPLACE TABLE exploded AS
        SELECT
            message_id,
            user_id,
            created_at,
            sentiment,
            trim(sym) AS ticker
        FROM read_csv_auto('{src}'),
        UNNEST(string_split(regexp_replace(symbol_list, '[\\[\\]'' ]', '', 'g'), ',')) AS t(sym)
        WHERE sym NOT LIKE '%.X'
          AND created_at >= DATE '{start}'
          AND created_at <= DATE '{end}'
          AND dayofweek(created_at) BETWEEN 1 AND 5
    """)

    n = con.execute("SELECT count(*), count(DISTINCT ticker) FROM exploded").fetchone()
    print(f"{n[0]:,} weekday rows across {n[1]:,} tickers in {start} to {end}")

    con.execute("""
        CREATE OR REPLACE TABLE per_quarter AS
        WITH daily AS (
            SELECT ticker, year(created_at) AS yr, quarter(created_at) AS q,
                   created_at, count(*) AS n
            FROM exploded GROUP BY ticker, yr, q, created_at
        )
        SELECT ticker, yr, q, count(*) AS days, median(n) AS med, sum(n) AS posts
        FROM daily GROUP BY ticker, yr, q
    """)

    total_q = con.execute("SELECT count(DISTINCT (yr, q)) FROM per_quarter").fetchone()[0]
    print(f"{total_q} quarters in window")

    con.execute(f"""
        CREATE OR REPLACE TABLE ranked AS
        WITH q AS (
            SELECT ticker,
                   count(*) FILTER (WHERE med >= {floor}) AS rounds_clear,
                   count(*) AS rounds_present,
                   sum(posts) AS posts,
                   median(med) AS med_per_weekday,
                   min(med) AS worst_quarter
            FROM per_quarter GROUP BY ticker
        ),
        a AS (
            SELECT ticker, count(DISTINCT user_id) AS authors
            FROM exploded GROUP BY ticker
        )
        SELECT q.*, a.authors
        FROM q JOIN a USING (ticker)
        WHERE q.rounds_clear >= {min_rounds}
        ORDER BY med_per_weekday DESC
    """)

    rows = con.execute("SELECT * FROM ranked").fetchall()
    print(f"{len(rows)} tickers clear {floor} posts per weekday in at least {min_rounds} of {total_q} quarters")

    with open(out, "w") as f:
        f.write("ticker,rounds_clear,rounds_present,posts,med_per_weekday,worst_quarter,authors\n")
        for r in rows:
            f.write(",".join(str(x) for x in r) + "\n")
    print(f"written to {out}")

    print("top 40 by median posts per weekday")
    for r in rows[:40]:
        print(f"  {r[0]:8s} med {r[4]:7.0f}  worst {r[5]:6.0f}  clear {r[1]:2d}/{r[2]:2d}  "
              f"posts {r[3]:9,}  authors {r[6]:7,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/symbol_sentiments/*.csv")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2022-12-31")
    parser.add_argument("--floor", type=int, default=10)
    parser.add_argument("--min-rounds", type=int, default=12)
    parser.add_argument("--out", default="ticker_universe.csv")
    args = parser.parse_args()

    rank(args.src, args.start, args.end, args.floor, args.min_rounds, args.out)