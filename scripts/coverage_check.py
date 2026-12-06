import argparse

import duckdb


def build(con, src, start, end, min_calls):
    con.execute(f"""
        CREATE OR REPLACE TABLE ex AS
        SELECT message_id, user_id, created_at, sentiment, trim(sym) AS ticker
        FROM read_csv_auto('{src}'),
        UNNEST(string_split(regexp_replace(symbol_list, '[\\[\\]'' ]', '', 'g'), ',')) AS t(sym)
        WHERE sym NOT LIKE '%.X'
    """)

    # a user's prior tagged call count as of the start of the window
    con.execute(f"""
        CREATE OR REPLACE TABLE scorable AS
        SELECT user_id, count(*) AS prior
        FROM ex WHERE created_at < DATE '{start}'
        GROUP BY user_id HAVING count(*) >= {min_calls}
    """)
    n = con.execute("SELECT count(*) FROM scorable").fetchone()[0]
    print(f"{n:,} authors have {min_calls} or more tagged calls before {start}")

    con.execute(f"""
        CREATE OR REPLACE TABLE win AS
        SELECT e.*, (s.user_id IS NOT NULL) AS scored
        FROM ex e LEFT JOIN scorable s USING (user_id)
        WHERE e.created_at >= DATE '{start}' AND e.created_at <= DATE '{end}'
          AND dayofweek(e.created_at) BETWEEN 1 AND 5
    """)


def daily(con, min_posts, min_authors):
    con.execute(f"""
        CREATE OR REPLACE TABLE day_stats AS
        SELECT ticker, created_at,
               year(created_at) AS yr, quarter(created_at) AS q,
               count(*) AS posts,
               count(DISTINCT user_id) AS authors,
               count(*) FILTER (WHERE scored) AS scored_posts,
               count(DISTINCT user_id) FILTER (WHERE scored) AS scored_authors
        FROM win GROUP BY ticker, created_at
    """)

    con.execute(f"""
        CREATE OR REPLACE TABLE day_ok AS
        SELECT *, (scored_posts >= {min_posts} AND scored_authors >= {min_authors}) AS usable
        FROM day_stats
    """)


def quarterly(con, start, end):
    con.execute(f"""
        CREATE OR REPLACE TABLE cal AS
        SELECT year(d) AS yr, quarter(d) AS q, count(*) AS window_days
        FROM (SELECT unnest(generate_series(DATE '{start}', DATE '{end}', INTERVAL 1 DAY)) AS d)
        WHERE dayofweek(d) BETWEEN 1 AND 5
        GROUP BY yr, q
    """)

    con.execute("""
        CREATE OR REPLACE TABLE qtr AS
        SELECT d.ticker, d.yr, d.q,
               count(*) AS active_days,
               count(*) FILTER (WHERE d.usable) AS usable_days,
               any_value(c.window_days) AS window_days,
               count(*) FILTER (WHERE d.usable) * 1.0 / any_value(c.window_days) AS coverage,
               median(d.posts) AS med_posts,
               median(d.authors) AS med_authors,
               median(d.scored_authors) AS med_scored_authors,
               sum(d.scored_posts) * 1.0 / nullif(sum(d.posts), 0) AS scored_share
        FROM day_ok d JOIN cal c ON d.yr = c.yr AND d.q = c.q
        GROUP BY d.ticker, d.yr, d.q
    """)


def report(con, tickers, min_coverage):
    tk = "','".join(tickers)
    rows = con.execute(f"""
        SELECT ticker,
               min(coverage) AS worst_cov,
               median(coverage) AS med_cov,
               count(*) FILTER (WHERE coverage >= {min_coverage}) AS q_ok,
               count(*) AS q_present,
               median(med_posts) AS posts,
               median(med_authors) AS authors,
               median(med_scored_authors) AS scored_authors,
               median(scored_share) AS scored_share
        FROM qtr WHERE ticker IN ('{tk}')
        GROUP BY ticker ORDER BY posts DESC
    """).fetchall()

    print(f"coverage is the share of the quarter's weekdays that are usable, floor {min_coverage}")
    print("ticker    posts  auth  scored  share   worst   med   quarters ok")
    for r in rows:
        flag = "" if r[3] == r[4] else "   <-- fails in some quarters"
        print(f"  {r[0]:6s} {r[5]:7.0f} {r[6]:5.0f} {r[7]:7.0f}  {r[8]:.2f}   "
              f"{r[1]:.2f}  {r[2]:.2f}   {r[3]:2d}/{r[4]:2d}{flag}")

    missing = set(tickers) - {r[0] for r in rows}
    if missing:
        print(f"no data in window: {' '.join(sorted(missing))}")


def rank_all(con, min_coverage, min_quarters, min_share, out):
    rows = con.execute(f"""
        SELECT ticker,
               count(*) FILTER (WHERE coverage >= {min_coverage}) AS q_ok,
               count(*) AS q_present,
               min(coverage) AS worst_cov,
               median(coverage) AS med_cov,
               median(med_posts) AS posts,
               median(med_scored_authors) AS scored_authors,
               median(scored_share) AS scored_share
        FROM qtr GROUP BY ticker
        HAVING count(*) FILTER (WHERE coverage >= {min_coverage}) >= {min_quarters}
           AND median(scored_share) >= {min_share}
        ORDER BY posts DESC
    """).fetchall()

    print(f"{len(rows)} tickers reach coverage {min_coverage} in at least {min_quarters} "
          f"quarters and scored share {min_share}")
    with open(out, "w") as f:
        f.write("ticker,q_ok,q_present,worst_coverage,med_coverage,med_posts,"
                "med_scored_authors,scored_share\n")
        for r in rows:
            f.write(",".join(f"{x:.4f}" if isinstance(x, float) else str(x) for x in r) + "\n")
    print(f"written to {out}")

    print("top 30")
    for r in rows[:30]:
        print(f"  {r[0]:6s} posts {r[5]:6.0f}  scored auth {r[6]:5.0f}  "
              f"share {r[7]:.2f}  worst cov {r[3]:.2f}  ok {r[1]:2d}/{r[2]:2d}")


def share_growth(con, src, start, end, min_calls, tickers):
    """Scored share at each round's cutoff, to check whether coverage trends upward."""
    print("scored share by round cutoff, checks for a coverage trend across the walk forward")
    cutoffs = []
    y, q = int(start[:4]), 1
    while (y, q) <= (int(end[:4]), 4):
        cutoffs.append(f"{y}-{[1, 4, 7, 10][q - 1]:02d}-01")
        q += 1
        if q > 4:
            q = 1
            y += 1

    tk = "','".join(tickers) if tickers else None
    print("  cutoff      scorable authors   share on selected tickers")
    for c in cutoffs:
        n = con.execute(f"""
            SELECT count(*) FROM (
              SELECT user_id FROM ex WHERE created_at < DATE '{c}'
              GROUP BY user_id HAVING count(*) >= {min_calls})
        """).fetchone()[0]
        if tk:
            share = con.execute(f"""
                WITH s AS (
                  SELECT user_id FROM ex WHERE created_at < DATE '{c}'
                  GROUP BY user_id HAVING count(*) >= {min_calls})
                SELECT count(*) FILTER (WHERE user_id IN (SELECT user_id FROM s)) * 1.0
                       / nullif(count(*), 0)
                FROM ex
                WHERE ticker IN ('{tk}')
                  AND created_at >= DATE '{c}'
                  AND created_at < DATE '{c}' + INTERVAL 3 MONTH
            """).fetchone()[0]
            sv = f"{share:.3f}" if share is not None else "  n/a"
        else:
            sv = "  n/a"
        print(f"  {c}  {n:12,}   {sv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/symbol_sentiments/*.csv")
    parser.add_argument("--start", default="2020-01-01")
    parser.add_argument("--end", default="2022-12-31")
    parser.add_argument("--min-calls", type=int, default=20)
    parser.add_argument("--min-posts", type=int, default=5)
    parser.add_argument("--min-authors", type=int, default=3)
    parser.add_argument("--min-coverage", type=float, default=0.5)
    parser.add_argument("--min-quarters", type=int, default=10)
    parser.add_argument("--min-share", type=float, default=0.0)
    parser.add_argument("--check", default="")
    parser.add_argument("--growth", default="")
    parser.add_argument("--out", default="coverage_universe.csv")
    args = parser.parse_args()

    con = duckdb.connect()
    build(con, args.src, args.start, args.end, args.min_calls)
    daily(con, args.min_posts, args.min_authors)
    quarterly(con, args.start, args.end)

    if args.growth:
        share_growth(con, args.src, args.start, args.end, args.min_calls,
                     [t.strip().upper() for t in args.growth.split(",")])
    elif args.check:
        report(con, [t.strip().upper() for t in args.check.split(",")], args.min_coverage)
    else:
        rank_all(con, args.min_coverage, args.min_quarters, args.min_share, args.out)