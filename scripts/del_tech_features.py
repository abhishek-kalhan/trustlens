import sqlite3
conn = sqlite3.connect("trustlens.db")
for t in ["QS", "SNOW", "DKNG", "PINS"]:
    n = conn.execute("delete from technical_features where ticker = ?", (t,)).rowcount
    print(t, n)
conn.commit()
conn.close()