"""
tierb_power.py

How many Tier B ticker-days clear each attention threshold?

The registered Tier A headline is measured on ticker-days with 250 or more
LABELLED calls. A cross-sectional AUC ranks tickers against each other within
a day, so it needs several tickers to survive the filter on the same day.
Tier A has 34 tickers and ~8.8 of them clear 250 on a typical day.

Tier B has 8 tickers. This estimates how many clear each threshold.

Inputs, both already recorded, no new query:
  tier_b_tickers.csv  -> med_per_weekday and worst_quarter, ALL posts
  Tier B doc 6 Sep    -> labelled counts per ticker, so the tagged share

The threshold is applied to labelled calls, because post_count in the signal
table is built from message_labels. So an all-posts median has to be scaled by
each ticker's tagged share before it is comparable to the threshold.

This is an estimate from two medians, not a count of days. The exact figure
needs one GROUP BY on message_labels_live, noted at the bottom.
"""
import pandas as pd

# labelled posts per ticker, Tier B doc, 6 September
LABELLED = {"TSLA": 853697, "AAPL": 206768, "META": 125936, "BA": 56355,
            "MRNA": 29557, "WMT": 19830, "XOM": 13841, "BAC": 12757}

t = pd.read_csv("/mnt/user-data/uploads/TrustLens/capstone-project-trustlens/tier_b_tickers.csv")
t = t[["ticker", "med_per_weekday", "worst_quarter", "posts"]].copy()
t["labelled"] = t["ticker"].map(LABELLED)
t["tagged_share"] = t["labelled"] / t["posts"]
t["med_calls"] = t["med_per_weekday"] * t["tagged_share"]
t["worst_calls"] = t["worst_quarter"] * t["tagged_share"]
t = t.sort_values("med_calls", ascending=False).reset_index(drop=True)

print(t.round(3).to_string(index=False))
print()

for thr in [0, 50, 100, 250, 500]:
    typical = t[t["med_calls"] >= thr]["ticker"].tolist()
    worst = t[t["worst_calls"] >= thr]["ticker"].tolist()
    print(f"threshold {thr:>4}:  typical day {len(typical)} tickers {typical}")
    print(f"{'':>15}worst quarter {len(worst)} tickers {worst}")

print()
print("Tier A for comparison, 20-day crowd, from attention_sweep.csv:")
a = pd.read_csv("/mnt/user-data/uploads/TrustLens/capstone-project-trustlens/artifacts/attention_sweep.csv")
a = a[(a.signal == "crowd") & (a.horizon == 20)][["min_posts", "n", "n_tickers", "n_ic_days", "auc", "auc_p"]]
a = a.copy()
a["tickers_per_day"] = a["n"] / a["n_ic_days"]
print(a.round(4).to_string(index=False))
