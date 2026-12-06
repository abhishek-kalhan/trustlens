import sqlite3
conn = sqlite3.connect("trustlens.db")
for t in ["message_labels", "label_build_state", "label_build_progress"]:
    print(t, conn.execute("delete from %s" % t).rowcount)
conn.commit()
conn.execute("vacuum")
conn.close()