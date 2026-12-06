from pathlib import Path
import sqlite3
import pandas as pd

# Get user 5's info from live data
DB_PATH = Path(__file__).resolve().parent.parent / "data" / "stocktwits.db"
conn = sqlite3.connect(DB_PATH)
result = conn.execute("""
    SELECT id, user_id, username, body, created_at 
    FROM messages 
    WHERE user_id = 5 
    LIMIT 5
""").fetchall()
conn.close()

print("User 5 in your live data")
if result:
    for row in result:
        print(f"  msg {row[0]}: @{row[2]}: {row[3][:80]}... ({row[4]})")
else:
    print("No messages from user 5 found")

print("Searching JQD for user_id 5")
for file_num in [0, 100, 200, 247]:
    try:
        url = f"s3://stocktwits-nyu/dataset/v1/data/csv/feature_wo_messages/feature_wo_messages_{file_num:03d}.csv"
        df = pd.read_csv(url, storage_options={"anon": True}, dtype={"user_id": "Int64"})
        matches = df[df["user_id"] == 5]
        print(f"  File {file_num:03d}: {len(matches)} messages from user_id=5")
        if len(matches) > 0:
            print(f"Date range: {matches['created_at'].min()} to {matches['created_at'].max()}")
            print(f"Sample message_ids: {matches['message_id'].head(3).tolist()}")
    except Exception as e:
        print(f"  File {file_num:03d}: ERROR — {e}")