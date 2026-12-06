# check_label_range.py
import sqlite3

con = sqlite3.connect("trustlens.db")
c = con.cursor()

lo, hi, n = c.execute(
    "SELECT MIN(post_date), MAX(post_date), COUNT(*) FROM message_labels").fetchone()
print(f"range {lo} to {hi}, {n:,} rows")

pre = c.execute(
    "SELECT COUNT(*) FROM message_labels WHERE post_date < '2020-01-01'").fetchone()[0]
print(f"before 2020-01-01: {pre:,}")

bull = c.execute(
    "SELECT ROUND(100.0*SUM(sentiment='Bullish')/COUNT(*), 2) FROM message_labels").fetchone()[0]
print(f"bullish share: {bull} percent")

hit = c.execute(
    "SELECT ROUND(100.0*SUM(hit)/COUNT(*), 2) FROM message_labels").fetchone()[0]
print(f"overall hit rate: {hit} percent")

w = c.execute(
    "SELECT COUNT(*), ROUND(100.0*SUM(sentiment='Bullish')/COUNT(*),2), "
    "ROUND(100.0*SUM(hit)/COUNT(*),2) FROM message_labels "
    "WHERE post_date BETWEEN '2020-01-01' AND '2022-12-31'").fetchone()
print(f"2020-2022 window: {w[0]:,} rows, {w[1]} percent bullish, {w[2]} percent hit")

con.close()