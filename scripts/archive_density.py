import argparse

import duckdb

CANDIDATES = {
    "semis": ["NVDA", "AMD", "INTC", "MU", "QCOM", "TSM", "AMAT"],
    "megacap_tech": ["AAPL", "MSFT", "META", "GOOGL", "AMZN", "NFLX"],
    "energy": ["XOM", "CVX", "OXY", "DVN", "MRO", "SU", "HAL", "SLB"],
    "financials": ["JPM", "BAC", "WFC", "C", "GS", "SOFI", "PYPL"],
    "healthcare": ["PFE", "JNJ", "MRNA", "NVAX", "BMY", "MRK", "ABBV"],
    "consumer": ["WMT", "KO", "SBUX", "NKE", "DIS", "MCD", "TGT"],
    "industrials": ["BA", "GE", "F", "GM", "CAT", "DAL", "AAL"],
    "ev_auto": ["TSLA", "NIO", "LCID", "RIVN", "FSR"],
}

FLAT = sorted({t for v in CANDIDATES.values() for t in v})


def inspect(con, src):
    print("schema")
    for row in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{src}')").fetchall():
        print(f"  {row[0]} {row[1]}")

    print("sample rows")
    for row in con.execute(f"SELECT * FROM read_csv_auto('{src}') LIMIT 5").fetchall():
        print(f"  {row}")


def basic_counts(con, src):
    total, authors, first, last = con.execute(f"""
        SELECT count(*), count(DISTINCT user_id), min(created_at), max(created_at)
        FROM read_csv_auto('{src}')
    """).fetchone()

    print(f"tagged posts {total:,}")
    print(f"unique authors {authors:,}")
    print(f"date range {first} to {last}")

    print("sentiment values")
    for val, n in con.execute(f"""
        SELECT sentiment, count(*) FROM read_csv_auto('{src}')
        GROUP BY sentiment ORDER BY 2 DESC
    """).fetchall():
        print(f"  {val} {n:,}")


def author_distribution(con, src):
    con.execute(f"""
        CREATE OR REPLACE TABLE author_counts AS
        SELECT user_id, count(*) AS n
        FROM read_csv_auto('{src}')
        GROUP BY user_id
    """)

    print("posts per author percentiles")
    for q in [0.5, 0.75, 0.9, 0.95, 0.99, 0.999]:
        v = con.execute(f"SELECT quantile_cont(n, {q}) FROM author_counts").fetchone()[0]
        print(f"  p{q * 100:g} {v:.0f}")

    print("authors clearing thresholds")
    for t in [10, 20, 50, 100, 250, 500]:
        n = con.execute(f"SELECT count(*) FROM author_counts WHERE n >= {t}").fetchone()[0]
        share = con.execute(f"""
            SELECT coalesce(sum(n), 0) FROM author_counts WHERE n >= {t}
        """).fetchone()[0]
        print(f"  >= {t} calls: {n:,} authors, {share:,} posts")


def build_exploded(con, src):
    con.execute(f"""
        CREATE OR REPLACE TABLE exploded AS
        SELECT
            message_id,
            user_id,
            created_at,
            sentiment,
            trim(sym) AS ticker,
            len(string_split(regexp_replace(symbol_list, '[\\[\\]'' ]', '', 'g'), ',')) AS n_syms
        FROM read_csv_auto('{src}'),
        UNNEST(string_split(regexp_replace(symbol_list, '[\\[\\]'' ]', '', 'g'), ',')) AS t(sym)
        WHERE sym NOT LIKE '%.X'
    """)

    single, multi, posts = con.execute("""
        SELECT
            count(*) FILTER (WHERE n_syms = 1),
            count(*) FILTER (WHERE n_syms > 1),
            count(DISTINCT message_id)
        FROM exploded
    """).fetchone()
    print(f"non crypto rows {single + multi:,} covering {posts:,} distinct posts")
    print(f"single ticker rows {single:,}")
    print(f"multi ticker rows {multi:,}")


def top_tickers(con, limit=40):
    print(f"top {limit} non crypto tickers")
    for tk, n, u, d in con.execute(f"""
        SELECT ticker, count(*) AS n, count(DISTINCT user_id) AS u,
               count(DISTINCT created_at) AS d
        FROM exploded GROUP BY ticker ORDER BY n DESC LIMIT {limit}
    """).fetchall():
        print(f"  {tk} {n:,} posts {u:,} authors {n / d:.0f} per active day")


def candidate_scan(con):
    tickers = "','".join(FLAT)
    con.execute(f"""
        CREATE OR REPLACE TABLE cand_daily AS
        SELECT ticker, created_at, count(*) AS n
        FROM exploded WHERE ticker IN ('{tickers}')
        GROUP BY ticker, created_at
    """)

    con.execute(f"""
        CREATE OR REPLACE TABLE cand_authors AS
        SELECT ticker, user_id, count(*) AS local_n
        FROM exploded WHERE ticker IN ('{tickers}')
        GROUP BY ticker, user_id
    """)

    stats = dict()
    for tk, posts, days, med in con.execute("""
        SELECT ticker, sum(n), count(*), median(n) FROM cand_daily GROUP BY ticker
    """).fetchall():
        stats[tk] = [posts, days, med, 0, 0]

    for tk, loc, glo in con.execute("""
        SELECT ca.ticker,
               count(*) FILTER (WHERE ca.local_n >= 20),
               count(*) FILTER (WHERE ac.n >= 20)
        FROM cand_authors ca JOIN author_counts ac USING (user_id)
        GROUP BY ca.ticker
    """).fetchall():
        if tk in stats:
            stats[tk][3] = loc
            stats[tk][4] = glo

    for sector, tickers in CANDIDATES.items():
        print(sector)
        rows = [(t, stats[t]) for t in tickers if t in stats]
        rows.sort(key=lambda r: -r[1][0])
        for tk, s in rows:
            posts, days, med, loc, glo = s
            gain = f"{glo / loc:.0f}x" if loc else "n/a"
            print(f"  {tk} {posts:,} posts, {days:,} active days, median {med:.0f}/day, "
                  f"scorable {loc:,} local {glo:,} global, gain {gain}")


def yearly_coverage(con, floor=20, out="ticker_year_coverage.csv"):
    tickers = "','".join(FLAT)
    rows = con.execute(f"""
        WITH daily AS (
            SELECT ticker, year(created_at) AS yr, created_at, count(*) AS n
            FROM exploded WHERE ticker IN ('{tickers}')
            GROUP BY ticker, yr, created_at
        )
        SELECT ticker, yr, sum(n) AS posts, count(*) AS active_days, median(n) AS med
        FROM daily GROUP BY ticker, yr ORDER BY ticker, yr
    """).fetchall()

    by_ticker = dict()
    for tk, yr, posts, days, med in rows:
        by_ticker.setdefault(tk, []).append((yr, posts, days, med))

    with open(out, "w") as f:
        f.write("ticker,year,posts,active_days,median_per_day\n")
        for tk, years in by_ticker.items():
            for yr, posts, days, med in years:
                f.write(f"{tk},{yr},{posts},{days},{med:.0f}\n")

    print(f"years clearing {floor} posts per day median")
    summary = []
    for tk, years in by_ticker.items():
        ok = [y for y, _, _, m in years if m >= floor]
        summary.append((len(ok), tk, min(ok) if ok else None, len(years)))
    summary.sort(reverse=True)
    for n_ok, tk, first, n_years in summary:
        first = first if first else "never"
        print(f"  {tk} {n_ok}/{n_years} years, first clears {first}")

    print(f"full matrix written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/symbol_sentiments/*.csv")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--floor", type=int, default=20)
    args = parser.parse_args()

    con = duckdb.connect()
    inspect(con, args.src)
    if args.inspect_only:
        raise SystemExit

    basic_counts(con, args.src)
    author_distribution(con, args.src)
    build_exploded(con, args.src)
    top_tickers(con)
    candidate_scan(con)
    yearly_coverage(con, floor=args.floor)