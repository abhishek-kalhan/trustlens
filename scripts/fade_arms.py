"""
fade_arms.py

Three agenda items in one harness run, on the walk-forward logistic:

    C11  "fade the untrusted" arms. Is betting against the low-trust authors
         better than betting against everyone?
    C9a  Zhou's expert gate fed into the model. It is the only trust signal
         that ever cleared chance out of sample (AUC 0.5128 at 1 day, raw), and
         it has never been given to a model.
    C2   crowd x attention interaction. One linear model that can follow the
         crowd on quiet days and fade it on loud days.

Every arm is compared against `crowd_only`, which is the control and must
reproduce its recorded round-wise AUC before anything else is read.

How it plugs in
---------------
The registered feature sets in build_sequences.py are not touched. This file
adds one more feature set, `fade_attn`, at import time, plus four columns to
the shared matrix. The results rows record `features=fade_attn`, so they can
never be confused with a registered run.

The four new columns live in a separate extract, artifacts/
model_features_fade.csv.gz, built by `--build` from model_features.csv.gz
and r1_zhou_signal.csv.gz. That extract is what this run reads, on every
machine, so the database is never consulted and the input is identical
wherever it runs.

    target_3d, target_20d   same convention as add_target_20d.py: 1 if the
                            close h trading days ahead is strictly higher,
                            NaN where the future close is not in the data.
                            Rows are consecutive trading days per ticker
                            (checked against the calendar), so the shift is
                            exact. The last h days of each ticker have no
                            label here, where the database version had a few
                            more from technical_features. So the
                            control check carries a tolerance.
    expert_share            Zhou's expert bullish share, 0.5 where no expert
                            posted that day
    zhou_signal             Zhou's combined signal, experts plus inverse
                            experts counted backwards
    flag_no_expert          1 on days where expert_share was filled
    crowd_x_posts           (signal_unweighted - 0.5) * log_posts

The arms
--------
    crowd_only            CONTROL, identical columns to the recorded arm
    untrusted_only        bottom trust tier level and its own flags
    trusted_only          top tier level, same shape, so the pair is symmetric
    untrusted_attention   bottom tier plus log_posts and f_volume
    zhou_expert           expert_share
    zhou_combined         zhou_signal
    crowd_x_attention     crowd_only plus log_posts plus the interaction

Usage
-----
    python fade_arms.py --build                     # write the extract once
    python fade_arms.py --self-test                 # extract sanity checks
    python fade_arms.py --horizon 20 --rounds all --dump-predictions
    python fade_arms.py --horizon 3  --rounds all --dump-predictions
    python fade_arms.py --horizon 1  --rounds all --dump-predictions
    python fade_arms.py --from-2019 --horizon 3 --rounds all --dump-predictions
                                                # 16 rounds, tag fade16

Everything after the script name that is not --build or --self-test is passed
straight to train_lstm.py, with --model logistic --unit pooled --features
fade_attn --tag fade set for you. Results go to artifacts/lstm_runs[_hN]_fade.csv
and predictions to artifacts/predictions[_hN]_fade.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_sequences as bs                                     # noqa: E402

REPO_ROOT = HERE.parent
ART = REPO_ROOT / "artifacts"
BASE = ART / "model_features.csv.gz"
ZHOU = ART / "r1_zhou_signal.csv.gz"
CAL = ART / "trading_calendar.csv.gz"
FADE = ART / "model_features_fade.csv.gz"

NEW_COLS = ["expert_share", "zhou_signal", "flag_no_expert", "crowd_x_posts"]
# C6 select-crowd columns, present only when artifacts/c6_topk_signal.csv.gz
# exists at --build time (it is built on the repo machine from the database)
TOPK_FILE = ART / "c6_topk_signal.csv.gz"
TOPK_COLS = ["bot25_mean", "bot50_mean", "top25_mean", "top50_mean",
             "flag_short50"]
# C3 columns: the tiers rebuilt with trust scored on 20 day outcomes (h20)
# and with the 3-percent-in-three-weeks rule (advisors). Present only when
# the c3 signal dumps exist at --build time.
C3_FILES = {"h20": ART / "c3_signal_h20.csv.gz",
            "adv": ART / "c3_signal_advisors.csv.gz"}
C3_COLS = ["bot_h20", "top_h20", "spread_h20", "botflag_h20", "topflag_h20",
           "bot_adv", "top_adv", "spread_adv", "botflag_adv", "topflag_adv"]


# ------------------------------------------------------------ the extract
def build_extract():
    df = pd.read_csv(BASE, dtype={"date": str})
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    cal = pd.read_csv(CAL, dtype={"date": str})["date"].tolist()
    nxt = dict(zip(cal[:-1], cal[1:]))

    # rows must be consecutive trading days per ticker or the shift is wrong
    nr = df.groupby("ticker")["date"].shift(-1)
    nc = df["date"].map(nxt)
    bad = nr.notna() & (nr != nc)
    if bad.any():
        sys.exit(f"{int(bad.sum())} rows are not followed by the next trading "
                 f"day, the target shift would be wrong")

    g = df.groupby("ticker", sort=False)["close"]
    for h, col in ((3, "target_3d"), (20, "target_20d")):
        ahead = g.shift(-h)
        t = (ahead > df["close"]).astype(float)
        t[ahead.isna()] = np.nan
        if col in df.columns:
            same = (df[col].fillna(-1) == t.fillna(-1)).all()
            if not same:
                sys.exit(f"{col} already present and differs from the "
                         f"recomputed value")
        df[col] = t
    # the 1 day target must agree with the same rule, as a check on the rule
    t1 = (g.shift(-1) > df["close"]).astype(float)
    t1[g.shift(-1).isna()] = np.nan
    both = df["target"].notna() & t1.notna()
    mism = int((df.loc[both, "target"] != t1[both]).sum())
    if mism:
        sys.exit(f"recomputed 1 day target disagrees with the recorded one on "
                 f"{mism} rows")
    edge = int((df["target"].notna() & t1.isna()).sum())
    print(f"1 day target agrees on every shared row; {edge} rows (the last "
          f"row per ticker) have a recorded label the extract cannot rebuild")

    z = pd.read_csv(ZHOU, dtype={"date": str})[
        ["ticker", "date", "expert_share", "zhou_signal"]]
    df = df.merge(z, on=["ticker", "date"], how="left")
    df["flag_no_expert"] = df["expert_share"].isna().astype(float)
    df["expert_share"] = df["expert_share"].fillna(0.5)
    df["zhou_signal"] = df["zhou_signal"].fillna(0.5)
    df["crowd_x_posts"] = (df["signal_unweighted"] - 0.5) * df["log_posts"]
    if TOPK_FILE.exists():
        t = pd.read_csv(TOPK_FILE, dtype={"date": str})
        t = t[t["min_calls"] == 10][["ticker", "date"] + TOPK_COLS]
        df = df.merge(t, on=["ticker", "date"], how="left")
        for c in TOPK_COLS:
            df[c] = df[c].fillna(0.5 if "mean" in c else 0.0)
        print(f"merged C6 columns from {TOPK_FILE.name}")
    if all(f.exists() for f in C3_FILES.values()):
        for tag, f in C3_FILES.items():
            t = pd.read_csv(f, dtype={"date": str})
            t = t[t["min_calls"] == 10]
            t = t.assign(**{f"bot_{tag}": t["signal_bot"], f"top_{tag}": t["signal_top"],
                            f"spread_{tag}": t["signal_top"] - t["signal_bot"],
                            f"botflag_{tag}": t["flag_bot_fallback"],
                            f"topflag_{tag}": t["flag_top_fallback"]})
            df = df.merge(t[["ticker", "date"] + [c for c in C3_COLS if c.endswith(tag)]],
                          on=["ticker", "date"], how="left")
        for c in C3_COLS:
            df[c] = df[c].fillna(0.0 if "flag" in c or "spread" in c else 0.5)
        print("merged C3 columns from c3_signal_h20 and c3_signal_advisors")

    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df.to_csv(FADE, index=False, compression="gzip")
    print(f"wrote {FADE.name}: {len(df):,} rows, {df['ticker'].nunique()} "
          f"tickers, no-expert days {df['flag_no_expert'].mean():.1%}, "
          f"target_20d missing {df['target_20d'].isna().mean():.1%}")


def self_test():
    df = pd.read_csv(FADE, dtype={"date": str})
    for c in NEW_COLS + ["target_3d", "target_20d"]:
        assert c in df.columns, f"{c} missing from the extract"
    assert np.isfinite(df[bs.ALL_COLS + NEW_COLS].to_numpy()).all(), \
        "a feature column has a non-finite value"
    # a rising ticker must get up labels at every horizon
    one = df[df.ticker == df.ticker.iloc[0]].copy()
    assert one["target_20d"].isna().sum() == 20, \
        "exactly the last 20 rows of a ticker should lack a 20 day label"
    assert one["target_3d"].isna().sum() == 3
    # interaction is zero when the crowd is exactly neutral
    neutral = df[np.isclose(df["signal_unweighted"], 0.5)]
    if len(neutral):
        assert np.allclose(neutral["crowd_x_posts"], 0.0)
    print("self-test passed")


# -------------------------------------------------------------- the arms
def install():
    """Add the columns and the feature set to build_sequences, in place."""
    have_topk = TOPK_FILE.exists()
    have_c3 = all(f.exists() for f in C3_FILES.values())
    for c in NEW_COLS + (TOPK_COLS if have_topk else []) + (C3_COLS if have_c3 else []):
        if c not in bs.COL_INDEX:
            bs.ALL_COLS.append(c)
            bs.COL_INDEX[c] = len(bs.ALL_COLS) - 1
    crowd_only = bs.ARMS_ATTN["crowd_only"]
    untrusted = ["signal_bot", "log_n_bot", "flag_bot_fallback",
                 "scored_share", "flag_empty_day"]
    trusted = ["signal_top", "log_n_top", "flag_top_fallback",
               "scored_share", "flag_empty_day"]
    bs.ARM_SETS["fade_attn"] = {
        "crowd_only":          list(crowd_only),
        "untrusted_only":      untrusted,
        "trusted_only":        trusted,
        "untrusted_attention": list(dict.fromkeys(untrusted + bs.ATTENTION)),
        "zhou_expert":         ["expert_share", "flag_no_expert",
                                "scored_share", "flag_empty_day"],
        "zhou_combined":       ["zhou_signal", "flag_no_expert",
                                "scored_share", "flag_empty_day"],
        "crowd_x_attention":   list(dict.fromkeys(
            crowd_only + ["log_posts", "crowd_x_posts"])),
    }
    if have_topk:
        base_flags = ["scored_share", "flag_empty_day"]
        bs.ARM_SETS["topk_attn"] = {
            "crowd_only":        list(crowd_only),
            "worst25":           ["bot25_mean"] + base_flags,
            "worst50":           ["bot50_mean", "flag_short50"] + base_flags,
            "worst50_attention": list(dict.fromkeys(
                ["bot50_mean", "flag_short50"] + base_flags + bs.ATTENTION)),
            "best25":            ["top25_mean"] + base_flags,
            "best50":            ["top50_mean", "flag_short50"] + base_flags,
        }
    if have_c3:
        base_flags = ["scored_share", "flag_empty_day"]
        bs.ARM_SETS["c3_attn"] = {
            "crowd_only":              list(crowd_only),
            "untrusted_h20":           ["bot_h20", "botflag_h20"] + base_flags,
            "untrusted_h20_attention": list(dict.fromkeys(
                ["bot_h20", "botflag_h20"] + base_flags + bs.ATTENTION)),
            "trusted_h20":             ["top_h20", "topflag_h20"] + base_flags,
            "spread_h20":              ["spread_h20", "botflag_h20", "topflag_h20"] + base_flags,
            "untrusted_adv":           ["bot_adv", "botflag_adv"] + base_flags,
            "spread_adv":              ["spread_adv", "botflag_adv", "topflag_adv"] + base_flags,
        }
    # read the fade extract everywhere, never the database
    bs.EXTRACT_FEATURES = FADE
    bs.DB_PATH = REPO_ROOT / "__fade_arms_never_reads_the_db__"


EXTRA_CUTOFFS = ["2019-01-01", "2019-04-01", "2019-07-01", "2019-10-01"]


def extend_rounds():
    """Item 5, cheap form: four 2019 cutoffs in front of the registered
    twelve, giving 16 walk-forward rounds. Trust scores and features exist
    from 2018-01-02, so the first 2019 round trains on one year of history.
    CUTOFFS and SPAN_END are shared list and dict objects imported by name in
    build_sequences and train_lstm, so they are changed in place."""
    import aggregate as ag
    if ag.CUTOFFS[0] != EXTRA_CUTOFFS[0]:
        ag.CUTOFFS[:0] = EXTRA_CUTOFFS
    ag.SPAN_END.clear()
    ag.SPAN_END.update({c: n for c, n in zip(ag.CUTOFFS,
                                             ag.CUTOFFS[1:] + ["2023-01-01"])})
    print(f"rounds extended to {len(ag.CUTOFFS)}: first cutoff {ag.CUTOFFS[0]}")


def main():
    if "--build" in sys.argv:
        return build_extract()
    if not FADE.exists():
        sys.exit(f"{FADE.name} not found. run: python fade_arms.py --build")
    install()
    if "--self-test" in sys.argv:
        return self_test()
    import train_lstm as tl
    tag, fset = "fade", "fade_attn"
    if "--c3" in sys.argv:
        sys.argv.remove("--c3")
        if "c3_attn" not in bs.ARM_SETS:
            sys.exit("no C3 columns in the extract. Rebuild with --build after "
                     "the c3_signal dumps exist.")
        tag, fset = "c3", "c3_attn"
    if "--topk" in sys.argv:
        sys.argv.remove("--topk")
        if "topk_attn" not in bs.ARM_SETS:
            sys.exit("no C6 columns in the extract. Rebuild with --build after "
                     "c6_topk_signal.csv.gz exists.")
        tag, fset = "topk", "topk_attn"
    if "--from-2019" in sys.argv:
        sys.argv.remove("--from-2019")
        extend_rounds()
        tag += "16"
    model = ["--model", "logistic"]
    if "--lstm" in sys.argv:
        # item 8: the tuned LSTM declared on 12 September (16 hidden, 1 layer,
        # class-weighted loss, epoch chosen on validation balanced accuracy)
        sys.argv.remove("--lstm")
        model = ["--model", "lstm", "--hidden", "16", "--layers", "1",
                 "--pos-weight", "auto", "--select-on", "balacc"]
        tag += "lstm"
    forced = model + ["--unit", "pooled", "--features", fset, "--tag", tag]
    for f in ("--model", "--unit", "--features", "--tag", "--hidden", "--layers",
              "--pos-weight", "--select-on"):
        if f in sys.argv:
            sys.exit(f"{f} is set by fade_arms.py, do not pass it")
    sys.argv = [sys.argv[0]] + forced + sys.argv[1:]
    tl.main()


if __name__ == "__main__":
    main()
