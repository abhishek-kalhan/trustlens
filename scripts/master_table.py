"""
master_table.py

The five-paper replication table, in one exhibit.

Every number here is copied from a RESULT doc that has its own script and its
own artifact. Nothing is recomputed. This file exists so the table has one
machine-readable source instead of being retyped into each chapter.

Column meaning:
  primary_metric   the metric THAT PAPER uses to decide whether its method
                   worked. Not AUC. AUC is not used by any of the five.
  theirs           what the paper reports
  ours             what their method produced on our data
  verdict          replicates / partial / does not replicate / inverts
"""
import csv
from pathlib import Path

ROWS = [
 dict(id="R2", paper="Bar-Haim et al. 2011", method="chi-square per author vs base rate",
      primary_metric="precision of top experts vs the base rate",
      their_horizon="1 day", theirs="expert set beats base rate",
      ours="19,766 pass at alpha 0.05 vs 20,137 expected by luck (ratio 0.98x); 58 of 402,749 survive BH correction; selected group still +0.0108, p<0.0001; precision curve declines with k as they report",
      verdict="splits",
      note="This is the only rule tested that can return nobody. The ranking replicates: top 50 at +0.0269, falling to +0.0086 at k=5000. But the significance test that defines an expert selects people at about the rate chance would produce."),
 dict(id="R1", paper="Zhou et al. 2025", method="two-window expert gate, then a graph network",
      primary_metric="accuracy, IC, annualised return, Sharpe",
      their_horizon="T+1", theirs="Sharpe 2.92; gate fires on ~4% of ticker-days",
      ours="Sharpe 1.364 [0.343, 2.373]; AUC 0.5128, p = 0.003; gate fires on 91.2% of ticker-days",
      verdict="partial",
      note="The only trust signal I tested that clears chance out of sample. The plain crowd still beats it on Sharpe, 1.983. At 20 days their experts invert to 0.4489, p < 0.001."),
 dict(id="R5", paper="Kakhbod et al. 2023", method="finite mixture, skilled / unskilled / anti-skilled",
      primary_metric="per-author alpha with t-statistic, contrarian strategy return",
      their_horizon="20 days", theirs="split 28 / 16 / 56; average alpha -0.63% monthly; contrarian +1.2% monthly out of sample",
      ours="split 73.1 / 9.2 / 17.6; average alpha -0.297% per 20 days, p = 0.464; skilled vs anti-skilled next quarter 0.022 pts, p = 0.962",
      verdict="does not replicate",
      note="Separates authors by 2.2 points in the window it is fitted on, and by zero the next quarter. Fading the skilled group pays slightly more than fading the anti-skilled group."),
 dict(id="R4", paper="Cookson et al. 2024 (JFE)", method="groups as parallel series, OLS, two-way clustered SE",
      primary_metric="basis points per standard deviation with t-statistic",
      their_horizon="1 day", theirs="sentiment +5.8 bps/SD, t = 4.83; attention -14.3 bps, t = -2.75",
      ours="sentiment +8.26 bps/SD, t = 2.87; attention -1.48 bps, t = -0.37",
      verdict="replicates (sentiment)",
      note="Sentiment replicates at their horizon. Attention does not at 1 day. It appears at 20 days at -46.80 bps, t = -2.13, and of the four series only that one survives. Trust tiers add nothing, t = -0.15 and +0.11."),
 dict(id="R3", paper="Bouadjenek et al. 2022", method="drop the 200 most consistently wrong users by PMI",
      primary_metric="accuracy and Precision@k",
      their_horizon="4 to 149 days", theirs="about 4 accuracy points from filtering, across 330,000 users",
      ours="+0.10 accuracy points at their setting; +0.0002 AUC. Removing 10,000 makes the signal insignificant (p = 0.005 to 0.107)",
      verdict="inverts",
      note="The reliably wrong authors carry the signal. Their own metric shows the contrarian pattern: bottom-5 minus top-5 spread +0.0693, p = 0.013 at 60 days."),
]

OUT = Path(__file__).resolve().parent.parent / "artifacts" / "master_replication_table.csv"
if not OUT.parent.exists():                      # running outside the repo
    OUT = Path(__file__).resolve().parent / "master_replication_table.csv"

with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(ROWS[0].keys()))
    w.writeheader()
    w.writerows(ROWS)

print(f"wrote {OUT}")
for r in ROWS:
    print(f"{r['id']:>3}  {r['paper']:<28} {r['verdict']}")
print()
print("All five run. One replicates, one partially, one does not, one inverts, one splits.")
print("None of the five produces a trust construction that beats the plain crowd.")
