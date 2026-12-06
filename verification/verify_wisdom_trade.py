import pandas as pd

TARGET_USER_ID = 222493  # wisdom_trade
TARGET_USERNAME = "wisdom_trade"

print(f"Searching JQD for user_id={TARGET_USER_ID} (@{TARGET_USERNAME})")
print("=" * 60)

# Check across several files spanning different years
for file_num in [200, 210, 220, 230, 240, 245, 247]:
    try:
        url = f"s3://stocktwits-nyu/dataset/v1/data/csv/feature_wo_messages/feature_wo_messages_{file_num:03d}.csv"

        df = pd.read_csv(url, storage_options={"anon": True}, dtype={"user_id": "Int64"})
        matches = df[df["user_id"] == TARGET_USER_ID]
        print(f"File {file_num:03d}: {len(matches):>5} messages from user_id={TARGET_USER_ID}")
        if len(matches) > 0:
            print(f"  Date range: {matches['created_at'].min()} to {matches['created_at'].max()}")
    except Exception as e:
        print(f"File {file_num:03d}: ERROR — {str(e)[:80]}")