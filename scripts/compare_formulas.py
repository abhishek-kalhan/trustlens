"""
compare_formulas.py

Walk-forward test of the agreed trust formula against absence decay variants.
For each quarterly cutoff, authors are scored on everything before the cutoff,
then evaluated on the calls they make in the following quarter.

Usage:
    python compare_formulas.py
    python compare_formulas.py --lam 0 0.25 0.5 0.75 1.0 --grace 30 90 180
    python compare_formulas.py --min-calls 5 10
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"

CUTOFFS = ["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01",
           "2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01",
           "2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01",
           "2023-01-01"]

NEUTRAL = 0.5


def load(conn):
    q = "select ticker, user_id, post_date, sentiment, hit from message_labels"
    df = pd.read_sql_query(q, conn)
    df["post_date"] = pd.to_datetime(df["post_date"])
    df["bullish"] = df["sentiment"].astype(str).str.startswith("Bull")
    df["up"] = (df["hit"] == 1) == df["bullish"]
    return df[["ticker", "user_id", "post_date", "bullish", "up", "hit"]]


def aggregate(prior, cutoff):
    g = prior.groupby("user_id").agg(
        n_calls=("hit", "size"),
        raw=("hit", "mean"),
        last_post=("post_date", "max"),
    )
    g["dormant_days"] = (cutoff - g["last_post"]).dt.days
    return g


def apply_decay(g, grace, lam):
    if lam == 0:
        return g["raw"]
    dormant = g["dormant_days"] > grace
    return g["raw"].where(~dormant, NEUTRAL + (g["raw"] - NEUTRAL) * (1 - lam))


def evaluate(test):
    """accuracy and out-of-sample pss for a set of test-quarter calls"""
    if len(test) == 0:
        return np.nan, np.nan
    acc = test["hit"].mean()
    up = test[test["up"]]
    dn = test[~test["up"]]
    if len(up) == 0 or len(dn) == 0:
        return acc, np.nan
    return acc, up["bullish"].mean() - dn["bullish"].mean()


def run(df, min_calls_values, grace_values, lam_values):
    rows, exposure = [], []
    for i in range(len(CUTOFFS) - 1):
        cutoff = pd.Timestamp(CUTOFFS[i])
        nxt = pd.Timestamp(CUTOFFS[i + 1])

        prior = df[df["post_date"] < cutoff]
        test = df[(df["post_date"] >= cutoff) & (df["post_date"] < nxt)]
        if len(prior) == 0 or len(test) == 0:
            print(f"{cutoff.date()}: skipped, prior {len(prior):,} test {len(test):,}")
            continue

        g = aggregate(prior, cutoff)
        base_acc, base_pss = evaluate(test)
        print(f"{cutoff.date()}: prior {len(prior):,}, test {len(test):,}, "
              f"baseline acc {base_acc*100:.2f}% pss {base_pss:.4f}")

        for mc in min_calls_values:
            elig = g[g["n_calls"] >= mc]
            if len(elig) < 100:
                continue

            # exposure: authors versus posts. these are not the same number.
            scored_test = test.merge(
                elig[["dormant_days"]], left_on="user_id", right_index=True, how="inner")
            scored_share_posts = len(scored_test) / len(test)
            for grace in grace_values:
                a_dorm = (elig["dormant_days"] > grace).mean()
                p_dorm = ((scored_test["dormant_days"] > grace).sum() / len(test)
                          if len(scored_test) else 0.0)
                exposure.append({
                    "cutoff": cutoff.date(), "min_calls": mc, "grace": grace,
                    "scored_share_posts": round(scored_share_posts, 4),
                    "dormant_share_authors": round(a_dorm, 4),
                    "dormant_share_posts": round(p_dorm, 4),
                })
            g30 = grace_values[0]
            print(f"  min_calls={mc:<3} scored authors cover "
                  f"{scored_share_posts*100:.1f}% of test posts, "
                  f"dormant past {g30}d is {(elig['dormant_days']>g30).mean()*100:.1f}% "
                  f"of authors but "
                  f"{(scored_test['dormant_days']>g30).sum()/max(len(test),1)*100:.1f}% "
                  f"of posts")

            for grace in grace_values:
                for lam in lam_values:
                    s = apply_decay(elig, grace, lam)
                    d = pd.qcut(s.rank(method="first"), 10, labels=False)
                    dec = pd.Series(d.values, index=elig.index, name="decile")
                    t = test.merge(dec, left_on="user_id", right_index=True, how="inner")
                    for decile, grp in t.groupby("decile"):
                        acc, pss = evaluate(grp)
                        rows.append({
                            "cutoff": cutoff.date(), "min_calls": mc,
                            "grace": grace, "lam": lam, "decile": int(decile),
                            "n_authors": int((dec == decile).sum()),
                            "n_calls": len(grp), "accuracy": acc, "pss": pss,
                            "base_acc": base_acc, "base_pss": base_pss,
                        })
    return pd.DataFrame(rows), pd.DataFrame(exposure)


def summarize(out):
    keys = ["cutoff", "min_calls", "grace", "lam"]
    top = out[out["decile"] == 9].set_index(keys)
    bot = out[out["decile"] == 0].set_index(keys)
    sep = pd.DataFrame({
        "acc_sep": (top["accuracy"] - bot["accuracy"]) * 100,
        "pss_sep": top["pss"] - bot["pss"],
    }).reset_index()

    print()
    print("mean across rounds, and how many rounds were positive")
    agg = sep.groupby(["min_calls", "grace", "lam"]).agg(
        acc_sep_mean=("acc_sep", "mean"),
        acc_sep_pos=("acc_sep", lambda s: int((s > 0).sum())),
        pss_sep_mean=("pss_sep", "mean"),
        pss_sep_pos=("pss_sep", lambda s: int((s > 0).sum())),
        rounds=("acc_sep", "size"),
    ).round(4)
    print(agg.to_string())

    print()
    print("decay minus no decay, same min_calls and grace")
    base = sep[sep["lam"] == 0].set_index(["cutoff", "min_calls", "grace"])
    deltas = []
    for lam in sorted(sep["lam"].unique()):
        if lam == 0:
            continue
        cur = sep[sep["lam"] == lam].set_index(["cutoff", "min_calls", "grace"])
        d = pd.DataFrame({
            "acc_delta": cur["acc_sep"] - base["acc_sep"],
            "pss_delta": cur["pss_sep"] - base["pss_sep"],
        }).reset_index()
        d["lam"] = lam
        deltas.append(d)
    if deltas:
        dd = pd.concat(deltas)
        print(dd.groupby(["min_calls", "grace", "lam"]).agg(
            acc_delta_mean=("acc_delta", "mean"),
            acc_delta_better=("acc_delta", lambda s: int((s > 0).sum())),
            pss_delta_mean=("pss_delta", "mean"),
            pss_delta_better=("pss_delta", lambda s: int((s > 0).sum())),
            rounds=("acc_delta", "size"),
        ).round(4).to_string())
    return sep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-calls", type=int, nargs="*", default=[5, 10])
    parser.add_argument("--grace", type=int, nargs="*", default=[90])
    parser.add_argument("--lam", type=float, nargs="*", default=[0.0, 0.5])
    parser.add_argument("--db-path", default=str(DB_PATH))
    args = parser.parse_args()

    if 0.0 not in args.lam:
        parser.error("include lam 0 as the no-decay control")

    conn = sqlite3.connect(args.db_path, timeout=60)
    try:
        df = load(conn)
    finally:
        conn.close()

    print(f"loaded {len(df):,} calls, {df['user_id'].nunique():,} authors, "
          f"{df['post_date'].min().date()} to {df['post_date'].max().date()}")

    out, exposure = run(df, args.min_calls, args.grace, args.lam)
    if out.empty:
        sys.exit("no results")

    out.to_csv("decay_deciles.csv", index=False)
    exposure.to_csv("decay_exposure.csv", index=False)

    print()
    print("dormancy exposure, mean across rounds")
    pd.set_option("display.width", 220)
    print(exposure.groupby(["min_calls", "grace"])[
        ["scored_share_posts", "dormant_share_authors", "dormant_share_posts"]
    ].mean().round(4).to_string())

    sep = summarize(out)
    sep.to_csv("decay_separation.csv", index=False)
    print()
    print("written to decay_deciles.csv, decay_exposure.csv, decay_separation.csv")


if __name__ == "__main__":
    main()