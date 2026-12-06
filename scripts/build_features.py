"""
build_features.py

Joins the daily sentiment signal to the price indicators and attaches the
prediction target. One row per ticker per trading day. Milestone 7 (SCRUM-92).

This is the table the sequence model reads. It does NOT do any scaling. Scaling
has to be fitted on each round's training slice only, so it belongs in the
training script, not here. Everything in this table is either raw or a fixed
transform that involves no fitting.

The target
----------
target = 1 if the next trading day's close is higher than today's, else 0.

Ties count as down, matching build_labels.py exactly, which uses
next_close > reference_close. Ties are 0.58 percent of the label table. Keeping
the convention identical means the model target and the author labels can never
disagree about the same day.

A second target, target_3d, uses the close three trading days ahead under the
same tie convention. It is the secondary target from the pre-registration of
4 September. One day stays primary and its answer is no.

target_3d is deliberately nullable. Requiring it would drop the last three
rows of every ticker, which would move the primary one-day row count away from
the 45,092 already reported in the design document and the thesis, for no gain:
those rows sit at the very end of the price history, in January 2023, outside
every test quarter. So the one-day table is left byte identical and the
three-day target is simply absent on the days where it cannot be known.

Note on overlapping labels. Monday's and Tuesday's three-day answers share two
days of price movement, so consecutive three-day rows are not independent and
the data looks like it carries more evidence than it does. The clustered
bootstrap in h2_test.py resamples whole tickers, which absorbs most of this,
but it has to be stated in the write-up rather than left implied.

Indicators enter as ratios, not levels
--------------------------------------
Absolute prices and share volumes are not comparable across tickers or across
years, so a raw close of 250 means nothing on its own.

    f_ma50        close / 50-day moving average
    f_ma100       close / 100-day moving average
    f_volume      volume / its own trailing 20-day mean
    f_volatility  20-day rolling volatility, already scale free
    f_rsi         14-day RSI divided by 100, so it sits in 0 to 1
    f_macd        MACD histogram divided by close, since MACD is price scaled

ma_200 is computed and stored but deliberately excluded, per the indicator
decision record. It would hold QS and SNOW out of the study until roughly rounds
6 and 7, and it is strongly collinear with ma_100 anyway.

Post counts are stored as log1p. A day can carry 5 posts or 3,000, and that
range compresses badly under a linear scaler. log1p is a fixed transform with
nothing fitted, so it is safe to apply before the train and test split.

Usage:
    python build_features.py
    python build_features.py --dry-run
    python build_features.py --self-test
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"

VOL_WINDOW = 20          # trailing window for the volume baseline
HORIZON_2ND = 3          # secondary target, trading days ahead
HORIZON_3RD = 20         # the horizon the contrarian result lives at
SIGNAL_TABLE = "daily_signal_pit"

FEATURES = ["f_ma50", "f_ma100", "f_volume", "f_volatility", "f_rsi", "f_macd"]
SIGNALS = ["signal_unweighted", "signal_exp", "signal_top", "signal_bot"]

# Derived on top of the signals. spread_top_bot is the high trust group's mean
# minus the low trust group's. It was previously left for the model to work out
# for itself from signal_top and signal_bot, and no model ever did: learning
# "subtract column four from column three" is a specific thing to discover, and
# a few hundred training windows is nowhere near enough to discover it.
#
# It is also the strongest sentiment feature in the data. Measured on the
# pre-2020 window with no model involved (signal_check.py), it reaches AUC
# 0.5159 at one day and 0.5225 at three, while the unweighted average sits at
# 0.5073 and 0.4987. Both trust groups carry information and they carry it in
# opposite directions. So the difference beats either one alone, and averaging
# everybody together cancels it out.
#
# Unlike the SIGNALS it is a difference, so it spans -1 to 1 rather than 0 to 1
# and is checked against its own bound.
DERIVED = ["spread_top_bot"]
CONTEXT = ["log_posts", "log_n_top", "log_n_bot", "scored_share",
           "flag_empty_day", "flag_top_fallback", "flag_bot_fallback"]


def init_db(conn):
    conn.execute(f"""
        CREATE TABLE IF NOT EXISTS model_features (
            ticker             TEXT NOT NULL,
            date               TEXT NOT NULL,
            min_calls          INTEGER NOT NULL,
            close              REAL NOT NULL,
            {' REAL NOT NULL, '.join(FEATURES)} REAL NOT NULL,
            {' REAL NOT NULL, '.join(SIGNALS)} REAL NOT NULL,
            {' REAL NOT NULL, '.join(DERIVED)} REAL NOT NULL,
            log_posts          REAL NOT NULL,
            log_n_top          REAL NOT NULL,
            log_n_bot          REAL NOT NULL,
            scored_share       REAL NOT NULL,
            flag_empty_day     INTEGER NOT NULL,
            flag_top_fallback  INTEGER NOT NULL,
            flag_bot_fallback  INTEGER NOT NULL,
            target             INTEGER NOT NULL,
            target_3d          INTEGER,
            target_20d         INTEGER,
            PRIMARY KEY (ticker, date, min_calls)
        )
    """)
    # CREATE TABLE IF NOT EXISTS does nothing to a table that already exists,
    # so a database built before target_3d needs the column added by hand.
    have = {r[1] for r in conn.execute("PRAGMA table_info(model_features)")}
    for col in ("target_3d", "target_20d"):
        if col not in have:
            conn.execute(
                f"ALTER TABLE model_features ADD COLUMN {col} INTEGER")
            print(f"migrated model_features: added {col}")
    conn.commit()


def price_side(conn):
    """Ratio features and the next-day target, computed per ticker over the
    full price history so the trailing windows are never short."""
    px = pd.read_sql_query(
        "SELECT ticker, date, close, volume, ma_50, ma_100, volatility_20d, "
        "rsi_14, macd_hist FROM technical_features ORDER BY ticker, date", conn)
    if px.empty:
        sys.exit("technical_features is empty")

    g = px.groupby("ticker", sort=False)
    px["vol_base"] = g["volume"].transform(
        lambda v: v.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).mean())
    px["next_close"] = g["close"].shift(-1)
    px["close_h2nd"] = g["close"].shift(-HORIZON_2ND)
    px["close_h3rd"] = g["close"].shift(-HORIZON_3RD)

    px["f_ma50"] = px["close"] / px["ma_50"]
    px["f_ma100"] = px["close"] / px["ma_100"]
    px["f_volume"] = px["volume"] / px["vol_base"]
    px["f_volatility"] = px["volatility_20d"]
    px["f_rsi"] = px["rsi_14"] / 100.0
    px["f_macd"] = px["macd_hist"] / px["close"]

    # ties go down, exactly as build_labels.py does it
    px["target"] = (px["next_close"] > px["close"]).astype(int)
    px.loc[px["next_close"].isna(), "target"] = np.nan

    # same convention, three trading days out
    px["target_3d"] = (px["close_h2nd"] > px["close"]).astype(int)
    px.loc[px["close_h2nd"].isna(), "target_3d"] = np.nan

    # Same tie convention, same nullability. Twenty trading days loses the last
    # twenty rows of every ticker, which keep their 1 and 3 day labels.
    px["target_20d"] = (px["close_h3rd"] > px["close"]).astype(int)
    px.loc[px["close_h3rd"].isna(), "target_20d"] = np.nan

    return px[["ticker", "date", "close", "target", "target_3d",
               "target_20d"] + FEATURES]


def signal_side(conn, min_calls):
    s = pd.read_sql_query(
        f"SELECT ticker, date, post_count, scored_share, n_top, n_bot, "
        f"{', '.join(SIGNALS)}, flag_empty_day, flag_top_fallback, "
        f"flag_bot_fallback FROM {SIGNAL_TABLE} WHERE min_calls = ?",
        conn, params=(min_calls,))
    if s.empty:
        sys.exit(f"{SIGNAL_TABLE} has no rows at min_calls {min_calls}. "
                 f"run aggregate_pit.py first.")
    for src, dst in (("post_count", "log_posts"), ("n_top", "log_n_top"),
                     ("n_bot", "log_n_bot")):
        s[dst] = np.log1p(s[src])
    s["spread_top_bot"] = s["signal_top"] - s["signal_bot"]
    return s.drop(columns=["post_count", "n_top", "n_bot"])


def build(conn, min_calls):
    px = price_side(conn)
    sig = signal_side(conn, min_calls)

    df = sig.merge(px, on=["ticker", "date"], how="inner")
    before = len(df)

    # target_3d is left out of this list on purpose: dropping on it would
    # shorten the primary one-day table. See the note in the module docstring.
    cols = FEATURES + SIGNALS + DERIVED + CONTEXT + ["target", "close"]
    df = df.dropna(subset=cols)
    dropped = before - len(df)

    df["min_calls"] = min_calls
    out = df[["ticker", "date", "min_calls", "close"] + FEATURES + SIGNALS
             + DERIVED + CONTEXT + ["target", "target_3d",
                                     "target_20d"]].sort_values(
                 ["ticker", "date"])
    out["target_3d"] = out["target_3d"].astype("Int64")
    out["target_20d"] = out["target_20d"].astype("Int64")

    up = out["target"].mean()
    h2 = out["target_3d"].dropna()
    print(f"min_calls {min_calls}  rows {len(out):,}  tickers {out['ticker'].nunique()}  "
          f"{out['date'].min()} to {out['date'].max()}  "
          f"target up {100*up:.2f}%  dropped {dropped:,} incomplete rows")
    h20 = out["target_20d"].dropna()
    print(f"  target_20d on {len(h20):,} rows, up {100*h20.mean():.2f}%, "
          f"{len(out)-len(h20):,} rows have no twenty day answer")
    print(f"  target_3d on {len(h2):,} rows, up {100*h2.mean():.2f}%, "
          f"{len(out) - len(h2):,} rows have no three day answer")
    return out


def save(conn, rows, min_calls):
    conn.execute("DELETE FROM model_features WHERE min_calls = ?", (min_calls,))
    rows.to_sql("model_features", conn, if_exists="append", index=False,
                chunksize=20_000)
    conn.commit()


def self_test(conn, min_calls):
    df = build(conn, min_calls)
    assert not df.empty, "no rows produced"

    # nothing missing, nothing infinite. target_3d is exempt by design: it is
    # unknowable on the last HORIZON_2ND rows of each ticker.
    checked = df.drop(columns=["target_3d", "target_20d"])
    assert checked.notna().all().all(), "nulls survived the join"
    num = df[FEATURES + SIGNALS + DERIVED + CONTEXT]
    assert np.isfinite(num.to_numpy()).all(), "non-finite value in a feature"

    # every signal is a proportion, every flag is a flag
    for c in SIGNALS + ["scored_share"]:
        assert df[c].between(0, 1).all(), f"{c} outside 0 to 1"
    # a difference of two proportions, so it lives on -1 to 1, and it must
    # equal that difference exactly rather than being recomputed some other way
    assert df["spread_top_bot"].between(-1, 1).all(), "spread outside -1 to 1"
    recomputed = df["signal_top"] - df["signal_bot"]
    assert np.allclose(df["spread_top_bot"], recomputed), \
        "spread_top_bot is not signal_top minus signal_bot"
    for c in ("flag_empty_day", "flag_top_fallback", "flag_bot_fallback"):
        assert df[c].isin([0, 1]).all(), f"{c} is not a flag"
    assert df["target"].isin([0, 1]).all(), "target is not binary"
    assert df["target_3d"].dropna().isin([0, 1]).all(), "target_3d is not binary"
    assert df["target_20d"].dropna().isin([0, 1]).all(), \
        "target_20d is not binary"

    # the target must match the price table, recomputed independently
    px = pd.read_sql_query(
        "SELECT ticker, date, close FROM technical_features ORDER BY ticker, date",
        conn)
    px["next_close"] = px.groupby("ticker", sort=False)["close"].shift(-1)
    px["expected"] = (px["next_close"] > px["close"]).astype(int)
    chk = df.merge(px[["ticker", "date", "expected"]], on=["ticker", "date"])
    bad = int((chk["target"] != chk["expected"]).sum())
    assert bad == 0, f"{bad} rows where the target disagrees with the price table"
    print(f"target verified against the price table on {len(chk):,} rows")

    # the three day target, recomputed independently the same way
    px["close_h2nd"] = px.groupby("ticker", sort=False)["close"].shift(-HORIZON_2ND)
    px["expected_3d"] = (px["close_h2nd"] > px["close"]).astype(int)
    px.loc[px["close_h2nd"].isna(), "expected_3d"] = np.nan
    chk3 = df.merge(px[["ticker", "date", "expected_3d"]], on=["ticker", "date"])
    known = chk3["expected_3d"].notna()
    bad3 = int((chk3.loc[known, "target_3d"] != chk3.loc[known, "expected_3d"]).sum())
    assert bad3 == 0, f"{bad3} rows where target_3d disagrees with the price table"
    # and it must be missing exactly where it is unknowable, nowhere else
    assert (chk3.loc[~known, "target_3d"].isna()).all(), \
        "target_3d is filled in on a day whose third close does not exist"
    print(f"target_3d verified against the price table on {int(known.sum()):,} rows")

    # the twenty day target, the same way again. Worth verifying separately
    # rather than trusting the loop above, because twenty is long enough that an
    # off-by-one or a shift that crosses a ticker boundary stays plausible
    # looking: the label is still mostly right, just wrong near the edges.
    px["close_h3rd"] = px.groupby("ticker", sort=False)["close"].shift(-HORIZON_3RD)
    px["expected_20d"] = (px["close_h3rd"] > px["close"]).astype(int)
    px.loc[px["close_h3rd"].isna(), "expected_20d"] = np.nan
    chk20 = df.merge(px[["ticker", "date", "expected_20d"]],
                     on=["ticker", "date"])
    known20 = chk20["expected_20d"].notna()
    bad20 = int((chk20.loc[known20, "target_20d"]
                 != chk20.loc[known20, "expected_20d"]).sum())
    assert bad20 == 0, \
        f"{bad20} rows where target_20d disagrees with the price table"
    assert (chk20.loc[~known20, "target_20d"].isna()).all(), \
        "target_20d is filled in on a day whose twentieth close does not exist"
    print(f"target_20d verified against the price table on "
          f"{int(known20.sum()):,} rows")

    # no row may carry a target it could not have known, ie the last day
    last = df.groupby("ticker")["date"].max()
    px_last = px.dropna(subset=["next_close"]).groupby("ticker")["date"].max()
    for tk, d in last.items():
        assert d <= px_last[tk], f"{tk} has a row on {d} with no next close"

    # a coin flip, roughly, or something is wrong with the labelling
    up = df["target"].mean()
    assert 0.40 < up < 0.60, f"target is {100*up:.1f}% up, which is implausible"

    again = build(conn, min_calls)
    assert df.equals(again.sort_values(["ticker", "date"])), "rebuild differs"
    up3 = df["target_3d"].dropna().mean()
    assert 0.40 < up3 < 0.60, f"target_3d is {100*up3:.1f}% up, which is implausible"

    print(f"self-test passed: {len(df):,} rows, {len(FEATURES)} price features, "
          f"{len(SIGNALS)} signals + {len(DERIVED)} derived, "
          f"target {100*up:.2f}% up, target_3d {100*up3:.2f}% up, deterministic")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--min-calls", type=int, default=10)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--db-path", default=str(DB_PATH))
    a = p.parse_args()

    conn = sqlite3.connect(a.db_path)
    conn.execute("PRAGMA temp_store=MEMORY")
    init_db(conn)

    if a.self_test:
        self_test(conn, a.min_calls)
        return
    rows = build(conn, a.min_calls)
    if a.dry_run:
        print(rows.head(5).to_string(index=False))
        return
    save(conn, rows, a.min_calls)
    print(f"wrote {len(rows):,} rows to model_features")


if __name__ == "__main__":
    main()
