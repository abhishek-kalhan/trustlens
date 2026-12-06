import sqlite3
conn = sqlite3.connect("trustlens.db")
conn.execute("drop table trust_scores")
conn.commit()
conn.close()