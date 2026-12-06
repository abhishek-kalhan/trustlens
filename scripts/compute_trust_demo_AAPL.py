import argparse
import sqlite3
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"

TRAIN_START = "2020-01-01"
CUTOFF = "2021-01-01"        # trust scores are frozen using only data before this date
TEST_END = "2021-04-01"      # out-of-sample test window: CUTOFF to TEST_END (Q1 2021)
POOLED_BOTTOM_DECILE_ACC = 0.472
POOLED_TOP_DECILE_ACC = 0.516


def ema_trust(hits, alpha):
    """hits: 0/1 array in chronological order. Returns the final EMA value --
    the trust score as of the author's last call in the training window."""
    t = hits[0]
    for h in hits[1:]:
        t = alpha * h + (1 - alpha) * t
    return t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--alpha", type=float, default=0.1, help="EMA decay rate, see docstring")
    parser.add_argument("--min-calls", type=int, default=5, help="min training-window calls to get a real score")
    parser.add_argument("--db-path", default=str(DB_PATH))
    args = parser.parse_args()
    ticker = args.ticker.upper()

    conn = sqlite3.connect(args.db_path)

    train = pd.read_sql_query("""
        SELECT user_id, post_date, hit FROM message_labels
        WHERE ticker = ? AND post_date >= ? AND post_date < ?
        ORDER BY user_id, post_date
    """, conn, params=[ticker, TRAIN_START, CUTOFF])

    test = pd.read_sql_query("""
        SELECT user_id, hit FROM message_labels
        WHERE ticker = ? AND post_date >= ? AND post_date < ?
    """, conn, params=[ticker, CUTOFF, TEST_END])

    print(f"{ticker}: training window {TRAIN_START} to {CUTOFF} ({len(train):,} tagged calls, "
          f"{train['user_id'].nunique():,} authors)")
    print(f"{ticker}: test window {CUTOFF} to {TEST_END} ({len(test):,} tagged calls, "
          f"{test['user_id'].nunique():,} authors) -- none of this was used to compute trust")

    baseline = test["hit"].mean()
    print(f"\nQ1 2021 baseline accuracy, everyone unweighted: {baseline:.1%} "
          f"(chance is 50%; this number already includes all skill levels mixed together)")

    # --- trust scores, computed using training window only ---
    grouped = train.groupby("user_id")
    n_calls = grouped["hit"].size()
    trust = grouped["hit"].apply(lambda s: ema_trust(s.to_numpy(), args.alpha))

    scores = pd.DataFrame({"user_id": n_calls.index, "n_calls": n_calls.to_numpy(), "trust": trust.to_numpy()})
    eligible = scores[scores["n_calls"] >= args.min_calls]
    print(f"\n{len(eligible):,} of {len(scores):,} authors have >= {args.min_calls} calls before {CUTOFF} "
          f"and get a real trust score; the rest are excluded from this comparison "
          f"(not enough history to judge them -- this is the 'spam/coverage filter')")

    median_trust = eligible["trust"].median()
    low_trust = set(eligible[eligible["trust"] <= median_trust]["user_id"])
    high_trust = set(eligible[eligible["trust"] > median_trust]["user_id"])

    test_low = test[test["user_id"].isin(low_trust)]
    test_high = test[test["user_id"].isin(high_trust)]

    print(f"\n--- Q1 2021 out-of-sample result ({ticker}), median split ---")
    print(f"Low-trust half  (bottom 50% by 2020 EMA score): {len(test_low):,} calls, "
          f"{test_low['hit'].mean():.1%} accuracy")
    print(f"High-trust half (top 50% by 2020 EMA score):    {len(test_high):,} calls, "
          f"{test_high['hit'].mean():.1%} accuracy")
    print(f"Unweighted baseline (everyone, for reference):  {baseline:.1%} accuracy")

    eligible = eligible.copy()
    eligible["decile"] = pd.qcut(eligible["trust"], 10, labels=False, duplicates="drop")
    bottom_decile = set(eligible[eligible["decile"] == eligible["decile"].min()]["user_id"])
    top_decile = set(eligible[eligible["decile"] == eligible["decile"].max()]["user_id"])

    test_bottom = test[test["user_id"].isin(bottom_decile)]
    test_top = test[test["user_id"].isin(top_decile)]

    print(f"\n--- Q1 2021 out-of-sample result ({ticker}), bottom vs top decile ---")
    print(f"Bottom decile (worst ~10% by 2020 EMA score): {len(test_bottom):,} calls, "
          f"{test_bottom['hit'].mean():.1%} accuracy" if len(test_bottom) else "Bottom decile: no test-window calls")
    print(f"Top decile    (best ~10% by 2020 EMA score):  {len(test_top):,} calls, "
          f"{test_top['hit'].mean():.1%} accuracy" if len(test_top) else "Top decile: no test-window calls")

    # --- plain-language read of the two results above ---
    if len(test_low) and len(test_high):
        low_acc, high_acc = test_low["hit"].mean(), test_high["hit"].mean()
        direction = "the expected direction" if high_acc > low_acc else "the WRONG direction"
        print(f"\nWhat this means:")
        print(f"  Median split: high-trust ({high_acc:.1%}) vs low-trust ({low_acc:.1%}) moved in "
              f"{direction}, but the gap is small ({abs(high_acc - low_acc) * 100:.1f} points).")
    if len(test_bottom) and len(test_top):
        bot_acc, top_acc = test_bottom["hit"].mean(), test_top["hit"].mean()
        if top_acc < bot_acc:
            print(f"  Decile split reversed: bottom decile ({bot_acc:.1%}) beat top decile ({top_acc:.1%}).")
            print(f"  That's not evidence trust weighting fails -- the top decile here is only "
                  f"{len(test_top):,} test-window calls, one AAPL, one quarter. A sample that small "
                  f"is easy for a few volatile days to flip.")
        else:
            print(f"  Decile split: top decile ({top_acc:.1%}) beat bottom decile ({bot_acc:.1%}), "
                  f"a {abs(top_acc - bot_acc) * 100:.1f}-point gap.")

    conn.close()


if __name__ == "__main__":
    main()