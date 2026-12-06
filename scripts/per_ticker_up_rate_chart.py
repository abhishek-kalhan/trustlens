import sqlite3
import pandas as pd
import matplotlib.pyplot as plt

conn = sqlite3.connect("trustlens.db")
df = pd.read_sql("SELECT ticker, direction FROM message_labels", conn)
conn.close()

up_rate = df.groupby("ticker")["direction"].apply(lambda x: (x == "up").mean() * 100).sort_values()

fig, ax = plt.subplots(figsize=(10, 8))
ax.barh(up_rate.index, up_rate.values, color="#4c72b0")
ax.set_xlabel("Up rate (%)")
ax.set_title("Per-ticker up rate after the label fix")
ax.axvline(50, color="gray", linestyle="--", linewidth=1)
plt.tight_layout()
plt.savefig("trustlens-uprate-spread.png", dpi=150)

print(up_rate.index[0], up_rate.iloc[0])
print(up_rate.index[-1], up_rate.iloc[-1])