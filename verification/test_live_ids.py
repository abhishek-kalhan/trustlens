from pathlib import Path
import sqlite3

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "stocktwits.db"

conn = sqlite3.connect(DB_PATH)

sample = conn.execute("""
    SELECT id, user_id, username, created_at
    FROM messages
    WHERE ticker = 'AAPL'
      AND user_id IS NOT NULL
    ORDER BY RANDOM()
    LIMIT 5000
""").fetchall()

user_ids = [r[1] for r in sample]
message_ids = [r[0] for r in sample]

print("Live-collected AAPL data")
print(f"Rows sampled: {len(sample)}")
print()

print("user_id statistics")
print(f"min:  {min(user_ids):,}")
print(f"max:  {max(user_ids):,}")
print(f"mean: {sum(user_ids) // len(user_ids):,}")
print(f"sample (15 random): {user_ids[:15]}")
print()

print("message_id statistics ")
print(f"min:  {min(message_ids):,}")
print(f"max:  {max(message_ids):,}")
print()

print("Sample rows (username + user_id) ")
for row in sample[:10]:
    print(f"  user_id={row[1]:>10}  username={row[2]:<20}  created_at={row[3]}")

conn.close()
