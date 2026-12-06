import sqlite3
import matplotlib.pyplot as plt

CUTOFF = "2021-01-01"
ALPHA = 0.1
MIN_CALLS = 5

con = sqlite3.connect("trustlens.db")
cur = con.cursor()

q = """
with scored as (
  select user_id,
         ntile(10) over (order by trust_score) as decile
  from trust_scores
  where cutoff_date = ? and alpha = ? and min_calls = ? and is_scored = 1
)
select s.decile, count(*), avg(m.hit)
from scored s
join message_labels m on m.user_id = s.user_id
where m.post_date >= ?
group by s.decile
order by s.decile
"""

rows = cur.execute(q, (CUTOFF, ALPHA, MIN_CALLS, CUTOFF)).fetchall()
con.close()

deciles = [r[0] for r in rows]
counts = [r[1] for r in rows]
acc = [r[2] * 100 for r in rows]

for d, n, a in zip(deciles, counts, acc):
    print(f"decile {d:2}  n={n:>9,}  acc={a:.2f}")

fig, ax = plt.subplots(figsize=(3.6, 2.4))
ax.bar(deciles, acc, color="#4a6fa5")
ax.axhline(50, color="black", linestyle="--", linewidth=0.8)
ax.set_xlabel("Trust score decile", fontsize=9)
ax.set_ylabel("Accuracy (%)", fontsize=9)
ax.set_ylim(min(acc) - 1, max(acc) + 1)
ax.set_xticks(deciles)
ax.tick_params(labelsize=8)
plt.savefig("decile_accuracy.png", dpi=300, bbox_inches="tight")
print("saved decile_accuracy.png")