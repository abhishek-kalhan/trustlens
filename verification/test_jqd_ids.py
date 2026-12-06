import pandas as pd

# File 247 = most recent JQD data (closest to end of 2022)
url = "s3://stocktwits-nyu/dataset/v1/data/csv/feature_wo_messages/feature_wo_messages_247.csv"
print(f"Loading from {url}...")

df = pd.read_csv(
    url,
    nrows=5000,
    storage_options={"anon": True},
    dtype={"user_id": "Int64", "message_id": "Int64"}
)

print("JQD user_id statistics (file 247, ~2022 data)")
print(f"Rows sampled: {len(df)}")
print(f"min:  {df['user_id'].min():,}")
print(f"max:  {df['user_id'].max():,}")
print(f"mean: {int(df['user_id'].mean()):,}")
print(f"sample (15 random): {df['user_id'].sample(15).tolist()}")

print(f"JQD message_id statistics")
print(f"min:  {df['message_id'].min():,}")
print(f"max:  {df['message_id'].max():,}")

print(f"created_at range in this file")
print(f"earliest: {df['created_at'].min()}")
print(f"latest:   {df['created_at'].max()}")