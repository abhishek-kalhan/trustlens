import sqlite3

con = sqlite3.connect("trustlens.db")
cur = con.cursor()

rows = cur.execute("select count(*) from message_labels").fetchone()[0]
tickers = cur.execute("select count(distinct ticker) from message_labels").fetchone()[0]
authors = cur.execute("select count(distinct user_id) from message_labels").fetchone()[0]
lo, hi = cur.execute("select min(post_date), max(post_date) from message_labels").fetchone()
hits = cur.execute("select avg(hit) from message_labels").fetchone()[0]

print("message_labels summary")
print(f"labeled messages  {rows:,}")
print(f"distinct tickers  {tickers}")
print(f"distinct authors  {authors:,}")
print(f"date range        {lo} to {hi}")
print(f"overall hit rate  {hits:.4f}")

con.close()