import pandas as pd

#  Few different files to find recent data
for file_num in [200, 210, 220, 230, 240, 245, 247]:
    try:
        url = f"s3://stocktwits-nyu/dataset/v1/data/csv/feature_wo_messages/feature_wo_messages_{file_num:03d}.csv"
        df = pd.read_csv(
            url,
            nrows=100,
            storage_options={"anon": True},
            dtype={"user_id": "Int64", "message_id": "Int64"}
        )
        print(f"File {file_num:03d}: dates {df['created_at'].min()} to {df['created_at'].max()}, "
              f"user_id max {df['user_id'].max():,}, message_id max {df['message_id'].max():,}")
    except Exception as e:
        print(f"File {file_num:03d}: ERROR — {e}")