"""
build_sequences.py

Turns the flat model_features table into the fixed length windows the sequence
model reads, one set per walk forward round. Milestone 7 (SCRUM-92).

What a window is
----------------
Twenty consecutive trading days for one ticker. The window ending on day t is
the model input for predicting whether the close on the next trading day is
higher than the close on day t. Twenty days is roughly one trading month and it
is the window registered in the design document.

A window is only built when all twenty days sit on consecutive slots of the
trading calendar and all twenty belong to the same ticker. Nothing is padded and
nothing is interpolated, so a ticker has no windows until it has twenty days of
history with every indicator present.

Which round a window belongs to
-------------------------------
Each round has a cutoff C and a test quarter running from C to the next cutoff.

    training   the window label resolves strictly before C
    test       the window ends on or after C and before the end of the quarter

The word resolves is doing real work there. A window ending on day t is labelled
by the close on the next trading day. If t is the last trading day before C then
that label is only known on or after C, so the window is dropped from training
rather than handed a label that comes out of the test period. It is one window
per ticker per round and the count is printed so it can be checked.

The signal columns need no cutoff handling of their own. daily_signal_pit is
point in time, so the trust value used on any day was computed only from calls
that resolved before that day. That property is why the point in time rebuild
was done, and it is what lets one signal table serve all twelve rounds.

A test window is allowed to reach back across the cutoff for its first nineteen
days. Those days are ordinary past observations that a live system would have
had on the prediction day, so using them is not leakage. What may never cross
the cutoff is the label.

Scaling
-------
Mean and standard deviation are fitted on the training rows of that round only,
then applied to every row the round touches, test windows included. The scaler
is refitted from scratch for every round. A column with no spread in the
training period is left alone rather than divided by nearly zero.

The scaler follows the model. The registered design trains one model per
ticker, so by default each ticker is scaled by its own training rows and never
sees another ticker's statistics. That keeps the per ticker model structurally
isolated, which is the whole reason the design chose per ticker models.
scaler="per_sector" matches the sector fallback, and scaler="global" matches
the pooled diagnostic. In every case the scaler sees exactly what its model
sees, and nothing from the test period.

Arms
----
    technical         price indicators only
    sentiment         unweighted crowd signal only
    trust             trust weighted signal only
    trust_technical   price indicators plus the trust weighted signal

Every arm reads the same scaled matrix and picks its own columns out of it, so
two arms can never disagree about the scaling.

Nothing is written to disk. The training script imports build_round and gets the
arrays in memory, which keeps one definition of a round instead of a directory
of stale files.

The horizon
-----------
--horizon 1 is the primary target and the default. --horizon 3 is the secondary
target from the pre-registration of 4 September, and it reads target_3d.

The horizon needs no new cutoff logic. A round already trains on every row
whose label was settled before the cutoff, res < cutoff, and res is the day the
label resolves rather than the day the row sits on. Widening the horizon moves
res forward on its own, so the last two days before each cutoff fall out of
training automatically and the existing self-test assertion, that no training
label resolves on or after the cutoff, keeps covering it. The one thing that
does change is how much is held back at the boundary: roughly one window per
ticker at one day, three at three days.

Usage:
    python build_sequences.py --stats
    python build_sequences.py --self-test
    python build_sequences.py --self-test --horizon 3
"""

import argparse
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import CUTOFFS, SPAN_END, DEFAULT_MIN_CALLS  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"

WINDOW = 20
FAR_FUTURE = "9999-12-31"       # sentinel for a day with no next trading day

# horizon in trading days -> the column in model_features that answers it
# 20 is the horizon where this project's one strong result lives (the plain
# crowd on high attention days, AUC 0.4475, p = 0.003), and until 12 September
# no model had ever been fitted there because the column did not exist. Added by
# scripts/add_target_20d.py, which writes only that column and verifies every
# other one is unchanged. Consecutive rows at 20 days share 19 of their 20 days,
# so a test quarter holds about 3 non overlapping outcomes per ticker: train
# this horizon pooled or by sector, never per ticker.
TARGET_COL = {1: "target", 3: "target_3d", 20: "target_20d"}
DEFAULT_HORIZON = 1

PRICE = ["f_ma50", "f_ma100", "f_volume", "f_volatility", "f_rsi", "f_macd"]

# the crowd signal with every author counted once
SENT_UNWEIGHTED = ["signal_unweighted", "log_posts", "scored_share",
                   "flag_empty_day"]

# The trust weighted signal: both arms, their group sizes, and their fallbacks.
#
# spread_top_bot leads the list because it is the feature that carries the
# relationship. The models previously got signal_top and signal_bot separately
# and would have had to invent the subtraction themselves, which none of them
# did. Measured with no model on the pre-2020 window it reaches AUC 0.5225 at
# three days against 0.4987 for the unweighted average.
SENT_TRUST = ["spread_top_bot", "signal_top", "signal_bot", "signal_exp",
              "log_n_top", "log_n_bot",
              "flag_top_fallback", "flag_bot_fallback",
              "scored_share", "flag_empty_day"]

# ---------------------------------------------------------------------------
# Attention and abnormal trading volume, added 12 September.
#
# These are not new columns. log_posts is posting attention and f_volume is the
# day's share volume over its own trailing 20 day mean, which is abnormal
# trading volume, and both have been in model_features since Milestone 7. What
# has never existed is an arm built AROUND them, and no model has ever been
# fitted at the 20 day horizon where the project's own results say they act.
#
# The reason they were never the subject of an arm is worth writing down,
# because it is a mistake in the project's own feature screen rather than an
# oversight. Both were dropped from the pruned set on a univariate scan, with
# these numbers:
#
#     f_volume    AUC 0.4958
#     log_posts   AUC 0.4922 pooled, 0.4837 per ticker
#
# and the note recorded against log_posts was "worse than a coin flip". That is
# the wrong test for a model input. A feature at 0.4837 is not uninformative, it
# is informative in the negative direction, and a fitted model handles that with
# a negative coefficient. The right screen for a feature is how far it sits from
# 0.500, not whether it sits above it. By that measure log_posts (0.0163 away)
# was further from chance than several features that were kept.
#
# Worse, that scan was run at ONE day. Both of the project's findings about
# these two variables are at twenty:
#
#     crowd sentiment on 250+ post days, 20 days   AUC 0.4475, p = 0.003
#     attention alone, 20 days                     -48.66 bps, t = -2.25
#     abnormal volume alone, 20 days               -40.07 bps, t = -2.25
#
# So the pruned set was screened at a horizon where these variables do nothing,
# and then used at every horizon. The arms below exist to test them where the
# evidence says they live, and the pruned versions deliberately keep both.
#
# Caveat that travels with any result from these arms: attention and abnormal
# volume correlate at r = 0.627, and with both in one regression neither
# survives alone although the pair does (joint Wald p = 0.044). A model given
# both cannot separate them either. The claim these arms can support is "the
# pair carries something", never "it is the talking" or "it is the trading".
# ---------------------------------------------------------------------------
ATTENTION = ["log_posts", "f_volume"]

# THE REGISTERED FOUR. Do not add to this dict.
#
# Every results row ever written records its feature set by name in the
# `features` column, and every one of the 8,228 rows on record says "full" or
# "pruned" and means these four arms. Adding an arm here would silently change
# what those recorded rows mean, and would change what `--arm all` does to a run
# meant to reproduce an earlier one. The attention arms therefore live in their
# own feature sets below.
ARMS = {
    "technical":       PRICE,
    "sentiment":       SENT_UNWEIGHTED,
    "trust":           SENT_TRUST,
    "trust_technical": PRICE + SENT_TRUST,
}

# ---------------------------------------------------------------------------
# The pruned feature set.
#
# Chosen from the univariate scan on the pre-2020 window only (signal_check.py
# --end 2020-01-01), which is inside the training period of every round, so
# choosing from it costs nothing in the walk forward.
#
# Dropped, with the AUC that got them dropped:
#   f_ma50     0.5034 at one day, and strongly collinear with f_ma100
#   f_volume   0.4958, nothing at any horizon
#   log_posts  0.4922 pooled and 0.4837 per ticker, worse than a coin flip
#   log_n_top, log_n_bot   group sizes, not signals, and the fallback flags
#                          already carry the "this group was thin" information
#   signal_exp the sharpened weighting, which fails the paired test at every
#              horizon (+0.0048 at one day, +0.0039 at five, both spanning zero)
#
# Kept because every one of them measured something outside the chance band, or
# is needed to know when a signal is meaningless: the fallback flags mark days
# where a trust group was empty and its value was filled in, which makes the
# spread on that day uninformative rather than merely small.
#
# This matters more than the choice of model. Twenty days times fifteen
# features is 300 inputs against roughly 400 training windows per ticker. Even
# plain logistic regression was fitting 301 coefficients on 400 rows.
# ---------------------------------------------------------------------------
PRICE_PRUNED = ["f_ma100", "f_rsi", "f_volatility", "f_macd"]
SENT_UNWEIGHTED_PRUNED = ["signal_unweighted", "scored_share", "flag_empty_day"]
SENT_TRUST_PRUNED = ["spread_top_bot", "signal_top", "signal_bot",
                     "scored_share", "flag_empty_day",
                     "flag_top_fallback", "flag_bot_fallback"]

# The pruned attention arms keep log_posts and f_volume on purpose. They are the
# two columns the pruning scan removed, and removing them is the thing being
# tested, so a pruned arm that also dropped them would answer nothing.
SENT_UNWEIGHTED_ATTN_PRUNED = list(dict.fromkeys(
    SENT_UNWEIGHTED_PRUNED + ATTENTION))

ARMS_PRUNED = {
    "technical":       PRICE_PRUNED,
    "sentiment":       SENT_UNWEIGHTED_PRUNED,
    "trust":           SENT_TRUST_PRUNED,
    "trust_technical": list(dict.fromkeys(PRICE_PRUNED + SENT_TRUST_PRUNED)),
}

# ---------------------------------------------------------------------------
# The attention feature sets, added 12 September. Separate names on purpose, so
# "full" and "pruned" keep meaning exactly what they meant in every row already
# written, and a row from one of these is identifiable by its features column.
#
# Each one is the registered four plus four more: the two variables alone, a
# clean crowd baseline with neither of them, and the crowd and trust arms with
# both added.
# ---------------------------------------------------------------------------
ARMS_ATTN = dict(ARMS)
ARMS_ATTN.update({
    # attention and abnormal volume on their own, with no sentiment column in
    # the arm at all, so anything it finds cannot be a sentiment result.
    "attention":       ATTENTION + ["flag_empty_day"],

    # The crowd with NEITHER of them, which is the honest "without" arm.
    #
    # This arm has to exist, and finding out why corrected something. The
    # "sentiment" arm already contains log_posts, because SENT_UNWEIGHTED has
    # always carried it. So "sentiment" versus "crowd_attention" would differ by
    # f_volume alone, not by both. It also means the results log's line that
    # none of the 8,228 runs was ever given attention is wrong for every run
    # made with the full set: those sentiment arms had log_posts, and the
    # technical and trust_technical arms had f_volume.
    #
    # What is true is narrower and still worth testing: no arm was ever built
    # around them, none was ever pruned to keep them, and none was ever fitted
    # at 20 days.
    "crowd_only":      [c for c in SENT_UNWEIGHTED if c not in ATTENTION],

    # the headline's own ingredients: the plain crowd plus the two variables it
    # was conditioned on. The arm the 20 day result predicts should work, and
    # the one that falsifies it if it does not.
    "crowd_attention": list(dict.fromkeys(SENT_UNWEIGHTED + ATTENTION)),

    # so "does attention help trust" is answerable separately from "does
    # attention help the crowd".
    "trust_attention": list(dict.fromkeys(SENT_TRUST + ATTENTION)),
})

ARMS_PRUNED_ATTN = dict(ARMS_PRUNED)
ARMS_PRUNED_ATTN.update({
    "attention":       ATTENTION + ["flag_empty_day"],
    "crowd_only":      [c for c in SENT_UNWEIGHTED_PRUNED
                        if c not in ATTENTION],
    "crowd_attention": SENT_UNWEIGHTED_ATTN_PRUNED,
    "trust_attention": list(dict.fromkeys(SENT_TRUST_PRUNED + ATTENTION)),
})

ARM_SETS = {"full": ARMS, "pruned": ARMS_PRUNED,
            "full_attn": ARMS_ATTN, "pruned_attn": ARMS_PRUNED_ATTN}

# flags are shares of days, not levels, so they get one summary and not three
FLAG_COLS = {"flag_empty_day", "flag_top_fallback", "flag_bot_fallback"}

# one ordered union, so a column has the same index in every arm
ALL_COLS = list(dict.fromkeys(PRICE + SENT_UNWEIGHTED + SENT_TRUST))
COL_INDEX = {c: i for i, c in enumerate(ALL_COLS)}


def duplicate_arms(feature_set="full"):
    """Pairs of arms in one feature set that resolve to the same columns.

    Two arms with the same columns train the same model twice and write two
    indistinguishable rows to the results file, so this is worth reporting
    rather than discovering later while reading a results table.

    There is one such pair by construction and it is informative: in the pruned
    set, crowd_only and sentiment are identical, because the pruning scan had
    already dropped log_posts from the sentiment arm. That identity is the
    evidence that the screen removed attention, so the pair is kept and named
    rather than quietly merged. Use --arm to skip one of them when running.
    """
    arms = ARM_SETS[feature_set]
    names = list(arms)
    out = []
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if set(arms[a]) == set(arms[b]):
                out.append((a, b))
    return out


def arm_features(arm, feature_set="full"):
    """The named columns for one ablation arm under one feature set."""
    arms = ARM_SETS.get(feature_set)
    if arms is None:
        sys.exit(f"unknown feature set {feature_set}. known: {', '.join(ARM_SETS)}")
    if arm not in arms:
        sys.exit(f"unknown arm {arm}. known arms: {', '.join(arms)}")
    return arms[arm]


def arm_columns(arm, feature_set="full"):
    """Column positions in the scaled matrix for one ablation arm."""
    return np.array([COL_INDEX[c] for c in arm_features(arm, feature_set)],
                    dtype=np.int64)


def summary_names(arm, feature_set="pruned"):
    """Names of the narrowed inputs, in the order summarise() produces them."""
    cols = arm_features(arm, feature_set)
    cont = [c for c in cols if c not in FLAG_COLS]
    flags = [c for c in cols if c in FLAG_COLS]
    return ([f"{c}_last" for c in cont] + [f"{c}_mean5" for c in cont]
            + [f"{c}_delta" for c in cont] + [f"{c}_rate" for c in flags])


# The extract below exists so the sequence work can run on a machine that does
# not carry the 4.5 GB database, for example a GPU box that only needs the
# features. It is a straight dump of model_features and the trading calendar,
# nothing derived. Rebuild it with --export whenever the database changes.
SECTOR_MAP = REPO_ROOT / "selected_tickers.csv"
EXTRACT_DIR = REPO_ROOT / "artifacts"
EXTRACT_FEATURES = EXTRACT_DIR / "model_features.csv.gz"
EXTRACT_CALENDAR = EXTRACT_DIR / "trading_calendar.csv.gz"


def trading_calendar(conn):
    """Every trading day the price table knows about, in order."""
    return [r[0] for r in conn.execute(
        "SELECT DISTINCT date FROM technical_features ORDER BY date")]


def export_extract():
    """Write the portable copy the training script can read without SQLite."""
    EXTRACT_DIR.mkdir(exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        pd.read_sql_query("SELECT * FROM model_features", conn).to_csv(
            EXTRACT_FEATURES, index=False, compression="gzip")
        pd.read_sql_query(
            "SELECT DISTINCT date FROM technical_features ORDER BY date",
            conn).to_csv(EXTRACT_CALENDAR, index=False, compression="gzip")
    print(f"wrote {EXTRACT_FEATURES.name} and {EXTRACT_CALENDAR.name} "
          f"to {EXTRACT_DIR}")


def open_frame(min_calls=DEFAULT_MIN_CALLS, horizon=DEFAULT_HORIZON):
    """Load the frame from the database if it is here, else from the extract."""
    if DB_PATH.exists():
        with sqlite3.connect(DB_PATH) as conn:
            return load_frame(conn, min_calls, horizon)
    if EXTRACT_FEATURES.exists():
        return load_frame_from_extract(min_calls, horizon)
    sys.exit(f"found neither {DB_PATH} nor {EXTRACT_FEATURES}")


def load_frame_from_extract(min_calls=DEFAULT_MIN_CALLS,
                            horizon=DEFAULT_HORIZON):
    df = pd.read_csv(EXTRACT_FEATURES, dtype={"date": str})
    df = df[df["min_calls"] == min_calls].sort_values(["ticker", "date"])
    calendar = pd.read_csv(EXTRACT_CALENDAR, dtype={"date": str})["date"].tolist()
    return _assemble(df.reset_index(drop=True), calendar, min_calls, horizon)


def load_frame(conn, min_calls=DEFAULT_MIN_CALLS, horizon=DEFAULT_HORIZON):
    """Read model_features once and work out, per row, what is knowable.

    Returns a dict holding the raw feature matrix, the target, and three
    row aligned arrays: the trading calendar position, whether a window may
    end on that row, and the date on which that row's label resolves.
    """
    cols = ", ".join(ALL_COLS)
    tcol = TARGET_COL.get(horizon, "target")
    have = {r[1] for r in conn.execute("PRAGMA table_info(model_features)")}
    if tcol not in have:
        sys.exit(f"model_features has no {tcol} column. "
                 f"rerun build_features.py to add it.")
    df = pd.read_sql_query(
        f"SELECT ticker, date, {cols}, {tcol} FROM model_features "
        "WHERE min_calls=? ORDER BY ticker, date",
        conn, params=(min_calls,))
    if df.empty:
        sys.exit(f"model_features is empty at min_calls {min_calls}. "
                 "run build_features.py first.")

    return _assemble(df, trading_calendar(conn), min_calls, horizon)


def load_sectors(tickers):
    """Row aligned sector name and sector id, from the ticker selection file.

    Sectors come from selected_tickers.csv, the same file the ticker set was
    chosen with, so the grouping is the one already recorded rather than a new
    judgement made here.
    """
    if not SECTOR_MAP.exists():
        sys.exit(f"{SECTOR_MAP} is missing, needed for sector grouping")
    m = pd.read_csv(SECTOR_MAP).set_index("ticker")["sector"]
    missing = sorted(set(tickers) - set(m.index))
    if missing:
        sys.exit(f"no sector for {', '.join(missing)}")
    sector = tickers.map(m).to_numpy()
    codes = {s: i for i, s in enumerate(sorted(set(sector)))}
    return sector, np.array([codes[s] for s in sector], dtype=np.int64)


def _assemble(df, calendar, min_calls, horizon=DEFAULT_HORIZON):
    """Row aligned calendar position, window validity, and resolution date."""
    if horizon not in TARGET_COL:
        sys.exit(f"horizon {horizon} has no target column, known: "
                 f"{sorted(TARGET_COL)}")
    tcol = TARGET_COL[horizon]
    if tcol not in df.columns:
        sys.exit(f"model_features has no {tcol} column. "
                 f"rerun build_features.py to add it.")
    pos = {d: i for i, d in enumerate(calendar)}
    missing = set(df["date"]) - pos.keys()
    if missing:
        sys.exit(f"{len(missing)} feature dates are not trading days, "
                 f"first is {sorted(missing)[0]}")

    cal = df["date"].map(pos).to_numpy(dtype=np.int64)
    tid = df["ticker"].astype("category").cat.codes.to_numpy(dtype=np.int64)
    if not (np.diff(tid) >= 0).all():
        sys.exit("rows are not grouped by ticker, the window check relies on it")

    # the day the label is settled: horizon trading days after this row.
    # This is the only place the horizon enters. Everything downstream that
    # keeps test data out of training compares against res, not against date,
    # so it follows the horizon without being told about it.
    res = np.array(
        [calendar[c + horizon] if c + horizon < len(calendar) else FAR_FUTURE
         for c in cal],
        dtype="<U10")

    # a window may end here only if the twenty rows back are the same ticker
    # and land on twenty consecutive calendar slots
    n = len(df)
    k = WINDOW - 1
    valid = np.zeros(n, dtype=bool)
    if n > k:
        valid[k:] = (tid[k:] == tid[:-k]) & ((cal[k:] - cal[:-k]) == k)

    # and only where the label is actually known. target_3d is absent on the
    # last three rows of each ticker, and an unknown label is not a window end.
    raw = pd.to_numeric(df[tcol], errors="coerce")
    known = raw.notna().to_numpy()

    # Caught here rather than 400 lines later as "empty split". The column can
    # exist while holding nothing: build_features.py --self-test runs the
    # ALTER TABLE migration and then returns before save(), so the column is
    # created and left entirely null. Every row is then unlabelled, no row can
    # end a window, and both splits come out empty for a reason that has
    # nothing to do with the split logic.
    if not known.any():
        sys.exit(f"{tcol} exists in model_features but every value is null, "
                 f"so no row can be labelled at horizon {horizon}.\n"
                 f"Populate it first:\n"
                 f"    python build_features.py\n"
                 f"Note --self-test only checks and writes nothing, so it "
                 f"does not fill the column.")
    if known.mean() < 0.5:
        print(f"warning: {tcol} is null on {100*(1-known.mean()):.1f}% of "
              f"rows. Expected roughly {horizon} row(s) per ticker at the end "
              f"of its history, not more.")

    valid &= known
    y = raw.fillna(-1).to_numpy(dtype=np.int64)

    sector, sid = load_sectors(df["ticker"])

    return {
        "ticker": df["ticker"].to_numpy(),
        "sector": sector,
        "sid": sid,
        "date": df["date"].to_numpy().astype("<U10"),
        "X": df[ALL_COLS].to_numpy(dtype=np.float64),
        "y": y,
        "horizon": horizon,
        "target_col": tcol,
        "cal": cal,
        "tid": tid,
        "valid": valid,
        "res": res,
        "min_calls": min_calls,
    }


def build_round(frame, cutoff, span_end=None, scaler="per_ticker"):
    """Scale on this round's training rows and pick out its window ends.

    The scaler follows the model. Models are fitted per ticker, so by default
    each ticker is scaled by its own training rows and never sees another
    ticker's statistics. Pass scaler="global" for the pooled diagnostic.
    """
    span_end = span_end or SPAN_END[cutoff]
    res, date, valid = frame["res"], frame["date"], frame["valid"]
    tid = frame["tid"]

    # the training period is every row whose label was settled before the cutoff
    train_rows = res < cutoff
    if not train_rows.any():
        sys.exit(f"no training rows before {cutoff}")

    X = frame["X"]
    if scaler == "global":
        mu = X[train_rows].mean(axis=0)
        sd = X[train_rows].std(axis=0)
        flat = sd < 1e-8                   # constant in training, leave it alone
        sd = np.where(flat, 1.0, sd)
        Z = ((X - mu) / sd).astype(np.float32)
    elif scaler in ("per_ticker", "per_sector"):
        key = tid if scaler == "per_ticker" else frame["sid"]
        Z = np.zeros_like(X, dtype=np.float32)
        mu = np.zeros((key.max() + 1, X.shape[1]))
        sd = np.ones_like(mu)
        flat = np.zeros(X.shape[1], dtype=bool)
        for t in np.unique(key):
            rows = key == t
            tr = rows & train_rows
            if not tr.any():               # nothing to fit on, so no model either
                continue
            m = X[tr].mean(axis=0)
            s = X[tr].std(axis=0)
            flat |= s < 1e-8
            s = np.where(s < 1e-8, 1.0, s)
            mu[t], sd[t] = m, s
            Z[rows] = ((X[rows] - m) / s).astype(np.float32)
    else:
        sys.exit(f"unknown scaler {scaler}")

    idx_train = np.flatnonzero(valid & train_rows)
    idx_test = np.flatnonzero(valid & (date >= cutoff) & (date < span_end))

    # windows that end before the cutoff but are labelled on or after it
    held = int((valid & (date < cutoff) & (res >= cutoff)).sum())

    return {
        "cutoff": cutoff,
        "span_end": span_end,
        "scaler": scaler,
        "tid": tid,
        "sid": frame["sid"],
        "sector": frame["sector"],
        "cols": ALL_COLS,
        "Z": Z,
        "y": frame["y"],
        "date": date,
        "ticker": frame["ticker"],
        "idx_train": idx_train,
        "idx_test": idx_test,
        "mu": mu,
        "sd": sd,
        "flat_cols": [ALL_COLS[i] for i in np.flatnonzero(flat)],
        "held_at_boundary": held,
    }


def windows(rnd, idx, arm="trust_technical", feature_set="full"):
    """Gather (n, WINDOW, n_features) for one arm. No copy of Z is made."""
    take = arm_columns(arm, feature_set)
    offsets = np.arange(-(WINDOW - 1), 1)
    return rnd["Z"][np.ix_(np.arange(len(rnd["Z"])), take)][
        idx[:, None] + offsets[None, :]]


def summarise(rnd, idx, arm="trust_technical", feature_set="pruned"):
    """Narrow a twenty day window down to a few numbers per feature.

    Three summaries for a level: today's value, the mean of the last five days,
    and the change across the whole window. One for a flag: the share of days
    it was set.

    The point is the parameter count. The window representation hands a per
    ticker model 300 inputs against about 400 training examples. This hands it
    twelve to twenty seven. The rough rule is ten examples per fitted
    coefficient, which the window form misses by two orders of magnitude and
    this form clears.

    A model reading this cannot see the shape of the twenty days, only three
    numbers about it. This loses real information, and it is the price of being able to
    fit anything at all at this sample size. The window form stays available
    for the units that have the data to support it.
    """
    cols = arm_features(arm, feature_set)
    cont = np.array([COL_INDEX[c] for c in cols if c not in FLAG_COLS],
                    dtype=np.int64)
    flags = np.array([COL_INDEX[c] for c in cols if c in FLAG_COLS],
                     dtype=np.int64)
    off = np.arange(-(WINDOW - 1), 1)
    W = rnd["Z"][idx[:, None] + off[None, :]]          # (n, WINDOW, all cols)

    parts = []
    if len(cont):
        c = W[:, :, cont]
        parts += [c[:, -1, :], c[:, -5:, :].mean(axis=1), c[:, -1, :] - c[:, 0, :]]
    if len(flags):
        parts.append(W[:, :, flags].mean(axis=1))
    return np.concatenate(parts, axis=1).astype(np.float32)


def design(rnd, idx, arm="trust_technical", feature_set="full", form="window"):
    """Inputs for one arm: the full window, or the narrowed summary."""
    if form == "window":
        return windows(rnd, idx, arm, feature_set)
    if form == "summary":
        return summarise(rnd, idx, arm, feature_set)
    sys.exit(f"unknown form {form}, expected window or summary")


def xy(rnd, split, arm="trust_technical"):
    """Inputs and labels for one split of one round. split is train or test."""
    idx = rnd["idx_train"] if split == "train" else rnd["idx_test"]
    return windows(rnd, idx, arm), rnd["y"][idx]


def stats(frame):
    print(f"{'cutoff':<12}{'test ends':<12}{'train':>9}{'test':>8}"
          f"{'train up':>10}{'test up':>9}{'held':>7}")
    for cutoff in CUTOFFS:
        r = build_round(frame, cutoff)
        ytr = frame["y"][r["idx_train"]]
        yte = frame["y"][r["idx_test"]]
        print(f"{cutoff:<12}{r['span_end']:<12}{len(ytr):>9,}{len(yte):>8,}"
              f"{100 * ytr.mean():>9.1f}%{100 * yte.mean():>8.1f}%"
              f"{r['held_at_boundary']:>7}")
    n_valid = int(frame["valid"].sum())
    print(f"\n{n_valid:,} of {len(frame['valid']):,} rows can end a window "
          f"({len(frame['valid']) - n_valid:,} are inside the first {WINDOW - 1} "
          "days of a ticker or sit next to a gap)")
    for name, arms in ARM_SETS.items():
        print(f"\n{name} feature set")
        for a, b in duplicate_arms(name):
            print(f"  NOTE: {a} and {b} have identical columns. They will "
                  f"train the same model twice;\n        use --arm to run one "
                  f"of them.")
        for arm, cols in arms.items():
            n_sum = len(summary_names(arm, name))
            print(f"  {arm:<18}{len(cols):>3} features   "
                  f"window {WINDOW * len(cols):>4} inputs   "
                  f"summary {n_sum:>3} inputs")


def self_test(frame):
    seen_test = []
    for cutoff in CUTOFFS:
        r = build_round(frame, cutoff)
        tr, te = r["idx_train"], r["idx_test"]
        assert len(tr) and len(te), f"{cutoff} has an empty split"

        # nothing in training may be settled on or after the cutoff
        assert (frame["res"][tr] < cutoff).all(), \
            f"{cutoff}: a training label resolves on or after the cutoff"
        assert (r["date"][tr] < cutoff).all(), \
            f"{cutoff}: a training window ends on or after the cutoff"

        # the test quarter is exactly the quarter
        assert (r["date"][te] >= cutoff).all() and \
               (r["date"][te] < r["span_end"]).all(), \
            f"{cutoff}: a test window sits outside its quarter"
        assert not set(tr) & set(te), f"{cutoff}: a window is in both splits"

        # every window is twenty consecutive days of one ticker
        off = np.arange(-(WINDOW - 1), 1)
        for idx in (tr, te):
            grid = idx[:, None] + off[None, :]
            assert (np.diff(frame["cal"][grid], axis=1) == 1).all(), \
                f"{cutoff}: a window skips a trading day"
            assert (frame["tid"][grid] == frame["tid"][idx][:, None]).all(), \
                f"{cutoff}: a window crosses a ticker boundary"

        # the scaler saw training rows of its own unit and nothing else
        tr_rows = frame["res"] < cutoff
        assert np.isfinite(r["Z"]).all(), f"{cutoff}: non-finite value after scaling"
        for t in np.unique(frame["tid"]):
            own = (frame["tid"] == t) & tr_rows
            if not own.any():
                continue
            assert np.allclose(frame["X"][own].mean(axis=0), r["mu"][t]), \
                f"{cutoff}: per ticker scaler mean moved for ticker {t}"
            assert abs(r["Z"][own].mean()) < 1e-4, \
                f"{cutoff}: ticker {t} training rows are not centred"
        sec = build_round(frame, cutoff, scaler="per_sector")
        for k in np.unique(frame["sid"]):
            own = (frame["sid"] == k) & tr_rows
            if not own.any():
                continue
            assert np.allclose(frame["X"][own].mean(axis=0), sec["mu"][k]), \
                f"{cutoff}: per sector scaler mean moved for sector {k}"
            assert abs(sec["Z"][own].mean()) < 1e-4, \
                f"{cutoff}: sector {k} training rows are not centred"
        g = build_round(frame, cutoff, scaler="global")
        assert np.allclose(frame["X"][tr_rows].mean(axis=0), g["mu"]), \
            f"{cutoff}: global scaler mean moved"
        assert abs(g["Z"][tr_rows].mean()) < 1e-4, \
            f"{cutoff}: global training rows are not centred"

        # The boundary drop, checked per ticker rather than against a total.
        #
        # A window ending in the last `horizon` trading days before the cutoff
        # is labelled on or after it, so it cannot be trained on and cannot be
        # tested on either. Per ticker that is at most `horizon` windows, and
        # fewer when the ticker has a gap or no valid window in that span.
        #
        # This used to compare the total against n_tickers_in_training times
        # horizon, and that broke at horizon 20 with "758 windows held back,
        # more than 20 per ticker" at 2021-04-01. 758 over 38 tickers is 19.9,
        # so nothing was actually over the per-ticker bound. The denominator was
        # wrong: a ticker whose every pre-cutoff window resolves after the
        # cutoff contributes to the held count and contributes NOTHING to
        # training, so it was counted in the numerator and not the denominator.
        # At horizon 1 or 3 that ticker cannot exist. At 20 it can, and it did.
        #
        # Measuring per ticker removes the denominator from the question
        # entirely, and it is the property that actually matters.
        hm = frame["valid"] & (frame["date"] < cutoff) & (frame["res"] >= cutoff)
        assert int(hm.sum()) == r["held_at_boundary"], \
            f"{cutoff}: recomputed held count does not match build_round"
        per_ticker = np.bincount(frame["tid"][hm],
                                 minlength=int(frame["tid"].max()) + 1)
        over = np.flatnonzero(per_ticker > frame["horizon"])
        assert over.size == 0, (
            f"{cutoff}: ticker(s) {[frame['ticker'][frame['tid'] == t][0] for t in over]} "
            f"hold back more than {frame['horizon']} windows "
            f"({per_ticker[over].tolist()}), so a window is being held that "
            f"resolves before the cutoff")

        # and the boundary must actually bite: at least one ticker gives up the
        # full horizon. A rule that holds nothing back is not a rule.
        assert per_ticker.max() == frame["horizon"], (
            f"{cutoff}: the most any ticker holds back is {per_ticker.max()} "
            f"at horizon {frame['horizon']}, so the boundary is not being "
            f"enforced")

        # no held window may be in either split
        assert not (set(np.flatnonzero(hm)) & set(tr)), \
            f"{cutoff}: a held back window is in the training split"
        assert not (set(np.flatnonzero(hm)) & set(te)), \
            f"{cutoff}: a held back window is in the test split"

        seen_test.append(set(te))

    # the twelve test quarters must not overlap and must move forward
    for i in range(1, len(seen_test)):
        assert not seen_test[i] & seen_test[i - 1], "test quarters overlap"

    # shapes line up with what each arm asks for, under both feature sets
    r = build_round(frame, CUTOFFS[0])
    for fs, arms in ARM_SETS.items():
        for arm, cols in arms.items():
            Xa = design(r, r["idx_train"], arm, fs, "window")
            assert Xa.shape == (len(r["idx_train"]), WINDOW, len(cols)), \
                f"{fs}/{arm} window shape is wrong"
            assert np.isfinite(Xa).all(), f"{fs}/{arm} has a non-finite value"

            Sa = design(r, r["idx_train"], arm, fs, "summary")
            names = summary_names(arm, fs)
            assert Sa.shape == (len(r["idx_train"]), len(names)), \
                f"{fs}/{arm} summary shape does not match its column names"
            assert np.isfinite(Sa).all(), f"{fs}/{arm} summary is not finite"

    # the pruned set must be a strict subset of what exists, and must carry
    # the feature the whole exercise is about
    for arm, cols in ARMS_PRUNED.items():
        assert set(cols) <= set(ALL_COLS), f"{arm} names a column that does not exist"
        assert len(cols) < len(ARMS[arm]) or arm == "sentiment", \
            f"{arm} pruned is not smaller than full"
    assert "spread_top_bot" in ARMS_PRUNED["trust"], \
        "the pruned trust arm dropped the feature that carries the signal"

    # the summary really is the summary it claims to be
    r2 = build_round(frame, CUTOFFS[0])
    idx = r2["idx_train"][:40]
    S = summarise(r2, idx, "trust", "pruned")
    names = summary_names("trust", "pruned")
    cont = [c for c in ARMS_PRUNED["trust"] if c not in FLAG_COLS]
    for j, i in enumerate(idx):
        win = r2["Z"][i - WINDOW + 1:i + 1]
        for k, c in enumerate(cont):
            col = COL_INDEX[c]
            assert np.isclose(S[j, k], win[-1, col]), f"{c}_last is wrong"
            assert np.isclose(S[j, len(cont) + k], win[-5:, col].mean()), \
                f"{c}_mean5 is wrong"
            assert np.isclose(S[j, 2 * len(cont) + k], win[-1, col] - win[0, col]), \
                f"{c}_delta is wrong"
    assert len(names) == S.shape[1], "summary names and columns disagree"

    # a window really is the rows it claims to be
    idx = r["idx_train"][:50]
    Xa = windows(r, idx, "technical")
    take = arm_columns("technical")
    for j, i in enumerate(idx):
        assert np.array_equal(Xa[j], r["Z"][i - WINDOW + 1:i + 1][:, take]), \
            "window gather does not match a direct slice"

    again = build_round(frame, CUTOFFS[-1])
    last = build_round(frame, CUTOFFS[-1])
    assert np.array_equal(again["Z"], last["Z"]) and \
           np.array_equal(again["idx_test"], last["idx_test"]), "rebuild differs"

    print(f"self-test passed: {len(CUTOFFS)} rounds, window {WINDOW}, "
          f"{len(ALL_COLS)} columns, {len(ARMS)} arms, "
          f"horizon {frame['horizon']} on {frame['target_col']}, "
          f"no label crosses a cutoff")


def main():
    ap = argparse.ArgumentParser(description="build walk forward sequences")
    ap.add_argument("--min-calls", type=int, default=DEFAULT_MIN_CALLS)
    ap.add_argument("--horizon", type=int, default=DEFAULT_HORIZON,
                    choices=sorted(TARGET_COL),
                    help="trading days ahead the target looks (1 primary, "
                         "3 secondary)")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--export", action="store_true",
                    help="write the portable extract for a machine without the db")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.export:
        export_extract()
        return
    frame = open_frame(args.min_calls, args.horizon)
    if args.self_test:
        self_test(frame)
    else:
        stats(frame)


if __name__ == "__main__":
    main()
