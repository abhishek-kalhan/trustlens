import argparse

import duckdb

SHORTLIST = {
    "semis": ["AMD", "NVDA", "INTC", "MU"],
    "megacap_tech": ["AAPL", "AMZN", "MSFT", "META"],
    "healthcare": ["MRNA", "NVAX", "PFE", "JNJ"],
    "industrials": ["BA", "F", "AAL", "GE"],
    "financials": ["BAC", "PYPL", "JPM", "WFC"],
    "energy": ["XOM", "OXY", "CVX", "DVN", "HAL", "SLB", "SU", "MRO"],
}

# MRO delisted Nov 2024 after the ConocoPhillips merger, no yfinance price history.
# Kept here only to compare its StockTwits density against the replacements.
DELISTED = {"MRO"}

FLAT = sorted({t for v in SHORTLIST.values() for t in v})


def load(con, src):
    tickers = "','".join(FLAT)
    con.execute(f"""
        CREATE OR REPLACE TABLE posts AS
        SELECT
            message_id,
            user_id,
            created_at,
            sentiment,
            trim(sym) AS ticker,
            dayofweek(created_at) AS dow
        FROM read_csv_auto('{src}'),
        UNNEST(string_split(regexp_replace(symbol_list, '[\\[\\]'' ]', '', 'g'), ',')) AS t(sym)
        WHERE sym NOT LIKE '%.X' AND trim(sym) IN ('{tickers}')
    """)
    n = con.execute("SELECT count(*) FROM posts").fetchone()[0]
    print(f"loaded {n:,} rows for {len(FLAT)} tickers")


def weekend_share(con):
    rows = con.execute("""
        SELECT dow, count(*) FROM posts GROUP BY dow ORDER BY dow
    """).fetchall()
    names = ["sun", "mon", "tue", "wed", "thu", "fri", "sat"]
    total = sum(r[1] for r in rows)
    print("posts by day of week")
    for dow, n in rows:
        print(f"  {names[dow]} {n:,} {100 * n / total:.1f}%")
    weekend = sum(n for d, n in rows if d in (0, 6))
    print(f"weekend share {100 * weekend / total:.1f}%")


def trading_day_coverage(con, start_year):
    print(f"weekday coverage by year from {start_year}, denominator is weekdays in year")
    rows = con.execute(f"""
        WITH daily AS (
            SELECT ticker, year(created_at) AS yr, created_at, count(*) AS n
            FROM posts
            WHERE dow BETWEEN 1 AND 5 AND year(created_at) >= {start_year}
            GROUP BY ticker, yr, created_at
        )
        SELECT ticker, yr, count(*) AS days, sum(n) AS posts, median(n) AS med
        FROM daily GROUP BY ticker, yr ORDER BY ticker, yr
    """).fetchall()

    by_ticker = dict()
    for tk, yr, days, posts, med in rows:
        by_ticker.setdefault(tk, {})[yr] = (days, posts, med)

    years = sorted({r[1] for r in rows})
    header = "  ticker  " + "  ".join(str(y) for y in years)
    print(header)
    for sector, tickers in SHORTLIST.items():
        print(f" {sector}")
        for tk in tickers:
            if tk not in by_ticker:
                continue
            cells = []
            for y in years:
                if y in by_ticker[tk]:
                    days, posts, med = by_ticker[tk][y]
                    cells.append(f"{days:3d}d/{med:.0f}")
                else:
                    cells.append("  none")
            print(f"  {tk:6s}  " + "  ".join(cells))
    print("cell format is active weekdays / median posts per active weekday")
    print("a full year has roughly 250 weekdays and 252 trading days")


def quarters(first_test, last):
    out = []
    y, q = first_test
    while (y, q) <= last:
        out.append((y, q))
        q += 1
        if q > 4:
            q = 1
            y += 1
    return out


def round_plan(con, train_start, first_test, last, floor):
    print(f"round plan, train from {train_start}, test {first_test[0]}Q{first_test[1]} "
          f"through {last[0]}Q{last[1]}")
    qs = quarters(first_test, last)
    print(f"{len(qs)} rounds")

    con.execute(f"""
        CREATE OR REPLACE TABLE qcov AS
        WITH daily AS (
            SELECT ticker, year(created_at) AS yr, quarter(created_at) AS q,
                   created_at, count(*) AS n
            FROM posts WHERE dow BETWEEN 1 AND 5
            GROUP BY ticker, yr, q, created_at
        )
        SELECT ticker, yr, q, count(*) AS days, median(n) AS med
        FROM daily GROUP BY ticker, yr, q
    """)

    cov = dict()
    for tk, yr, q, days, med in con.execute("SELECT * FROM qcov").fetchall():
        cov[(tk, yr, q)] = (days, med)

    print("per ticker, rounds where median posts per weekday is below floor")
    for sector, tickers in SHORTLIST.items():
        print(f" {sector}")
        for tk in tickers:
            weak = []
            missing = []
            for y, q in qs:
                key = (tk, y, q)
                if key not in cov:
                    missing.append(f"{y}Q{q}")
                elif cov[key][1] < floor:
                    weak.append(f"{y}Q{q}")
            status = "ok" if not weak and not missing else ""
            if tk in DELISTED:
                status = "DELISTED, no price data"
            print(f"  {tk:6s} weak {len(weak):2d} missing {len(missing):2d} {status}")
            if weak:
                print(f"         {' '.join(weak)}")

    print("training window sizes in weekdays")
    for i, (y, q) in enumerate(qs, 1):
        end_y, end_q = (y, q - 1) if q > 1 else (y - 1, 4)
        n = con.execute(f"""
            SELECT count(DISTINCT created_at) FROM posts
            WHERE dow BETWEEN 1 AND 5
              AND created_at >= DATE '{train_start}-01-01'
              AND (year(created_at) < {end_y}
                   OR (year(created_at) = {end_y} AND quarter(created_at) <= {end_q}))
        """).fetchone()[0]
        print(f"  round {i:2d} test {y}Q{q} train days {n}")


def volume_growth(con, start_year):
    print("total posts per year across shortlist, checks signal scale drift")
    for yr, n, d in con.execute(f"""
        SELECT year(created_at), count(*), count(DISTINCT created_at)
        FROM posts WHERE year(created_at) >= {start_year}
        GROUP BY 1 ORDER BY 1
    """).fetchall():
        print(f"  {yr} {n:,} posts over {d} days, {n / d:.0f} per day")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", default="data/symbol_sentiments/*.csv")
    parser.add_argument("--start-year", type=int, default=2016)
    parser.add_argument("--train-start", type=int, default=2018)
    parser.add_argument("--first-test", default="2020Q1")
    parser.add_argument("--last", default="2022Q4")
    parser.add_argument("--floor", type=int, default=10)
    args = parser.parse_args()

    ft = (int(args.first_test[:4]), int(args.first_test[-1]))
    lt = (int(args.last[:4]), int(args.last[-1]))

    con = duckdb.connect()
    load(con, args.src)
    weekend_share(con)
    volume_growth(con, args.start_year)
    trading_day_coverage(con, args.start_year)
    round_plan(con, args.train_start, ft, lt, args.floor)