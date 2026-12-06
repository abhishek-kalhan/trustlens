"""
p4_tierb_extract.py  (item P4: Tier B feature extract, plus author-level trust
features for P3)

Builds, from the database on the repo machine, one flat extract in the same
shape as artifacts/model_features_fade.csv.gz so that scripts/p3_grid.py can
run the identical model grid on Tier B (2023 to 2026, 8 tickers):

    artifacts/model_features_tierb.csv.gz            all labelled posts
    artifacts/model_features_tierb_preclose.csv.gz   posts before the close only
                                                     (the clean next-day test)

It is self-contained on purpose: it does not import aggregate_pit.py or write
to any table, so Tier A tables (message_labels, trust_pit, daily_signal_pit,
model_features) are never touched. The rules are copied from the registered
scripts and checked by the self-test:

  trust (author, day D) = hits / calls over that author's calls whose outcome
      was known before D. A call is one labelled post; hit = Bullish and the
      next trading day's close is strictly higher than the reference close, or
      Bearish and it is lower or equal (ties count as down, build_labels
      convention). Outcome known on the day of that next close; the score
      comes into force the trading day after. Scored only at 10 or more
      resolved calls (min_calls). No recency weighting.
  daily signal per ticker: crowd bullish share (signal_unweighted);
      exp-weighted share w = exp(10 x (trust - 0.5)) (signal_exp); tercile
      split of the day's posts by author trust with boundaries taken over
      POSTS among scored authors and redrawn every day (signal_top,
      signal_bot, n_top, n_bot, fallback flags); empty-day flag; scored share.
  worst 50 / best 50 (C6): mean call (1 = bullish) of the 50 lowest and 50
      highest trust scored authors posting on that ticker that day, one vote
      per author (their mean call that day); flag_short50 when fewer than 50
      scored authors posted. Same at 25.
  technical: f_ma50, f_ma100, f_volume (20-day mean), f_volatility, f_rsi,
      f_macd, as build_features.py computes them.

New author-level trust features (C9 b and c, the P3 "richer trust" columns):
  trust_ema   exponentially weighted hit rate, half-life 30 calls, so recent
              calls count more (the recency rule the 26 August decision set
              aside, now allowed under the 17 September relaxation)
  trust_mom   hit rate over the author's last 20 resolved calls
  Both are point in time like the base score, and each gives its own tercile
  signals: signal_top_ema, signal_bot_ema, spread_ema, signal_top_mom,
  signal_bot_mom, spread_mom, with the same fallback rules.

Pre-close variant. message_labels_live carries a timestamp per post. Posts on
reference day d made before 16:00 New York time are "pre-close". The pre-close
extract builds the DAILY SIGNAL from pre-close posts only, so a model reading
day d's signal at the close of day d to predict day d+1 has seen nothing
posted after the close. Trust scores use every post in both variants (a
score is about the author, not the day). The column used is detected:
`pre_close` (0/1) if present, else `created_at` (ISO, UTC) converted to New
York time. If neither exists the pre-close extract is not written and the
script says so.

Usage
    python p4_tierb_extract.py --self-test          # synthetic database, no DB
    python p4_tierb_extract.py --dry-run             # counts only
    python p4_tierb_extract.py                       # writes both extracts
    python p4_tierb_extract.py --db path/to/trustlens.db

Runtime on the 1.55 million Tier B labels: a few minutes. Memory: under 2 GB.

Then, in the cloud or on the same machine:
    python p3_grid.py --extract tierb --horizon 1 --models logistic,lgbm
    python p3_grid.py --extract tierb_preclose --horizon 1 --models logistic
"""

import argparse
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
ART = REPO_ROOT / "artifacts"
LABELS = "message_labels_live"
PRICES = "technical_features"
NEUTRAL = 0.5
K_SHARPEN = 10.0
MIN_CALLS = 10
EMA_HALF_LIFE = 30
MOM_WINDOW = 20
VOL_WINDOW = 20
INDICATORS = ["ma_50", "ma_100", "volatility_20d", "rsi_14", "macd_hist", "volume"]
CLOSE_ET = "16:00"


# ------------------------------------------------------------------ loading
def load_prices(conn):
    px = pd.read_sql_query(
        f"SELECT ticker, date, close, volume, ma_50, ma_100, volatility_20d, "
        f"rsi_14, macd_hist FROM {PRICES} ORDER BY ticker, date", conn)
    if px.empty:
        sys.exit(f"{PRICES} is empty")
    g = px.groupby("ticker", sort=False)
    px["vol_base"] = g["volume"].transform(
        lambda v: v.rolling(VOL_WINDOW, min_periods=VOL_WINDOW).mean())
    px["f_ma50"] = px["close"] / px["ma_50"]
    px["f_ma100"] = px["close"] / px["ma_100"]
    px["f_volume"] = px["volume"] / px["vol_base"]
    px["f_volatility"] = px["volatility_20d"]
    px["f_rsi"] = px["rsi_14"] / 100.0
    px["f_macd"] = px["macd_hist"] / px["close"]
    px["next_close"] = g["close"].shift(-1)
    px["next_date"] = g["date"].shift(-1)
    px["target"] = np.where(px.next_close.isna(), np.nan,
                            (px.next_close > px.close).astype(float))
    return px


def label_columns(conn):
    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({LABELS})")]
    if not cols:
        sys.exit(f"{LABELS} does not exist in this database")
    need = {"ticker", "reference_date", "user_id", "sentiment"}
    missing = need - set(cols)
    if missing:
        sys.exit(f"{LABELS} lacks columns {sorted(missing)}")
    pre = None
    if "pre_close" in cols:
        pre = "pre_close"
    elif "created_at" in cols:
        pre = "created_at"
    return cols, pre


def load_labels(conn, pre):
    extra = f", {pre}" if pre else ""
    lab = pd.read_sql_query(
        f"SELECT ticker, reference_date AS date, user_id, sentiment{extra} "
        f"FROM {LABELS} ORDER BY reference_date", conn)
    if lab.empty:
        sys.exit(f"{LABELS} is empty")
    lab["bull"] = (lab.sentiment == "Bullish").astype(float)
    if pre == "pre_close":
        lab["pre"] = lab.pre_close.astype(int).to_numpy()
    elif pre == "created_at":
        ts = pd.to_datetime(lab.created_at, utc=True, errors="coerce")
        et = ts.dt.tz_convert("America/New_York")
        # a post is pre-close for reference day d if it was made on d before
        # the close; posts made after the close, or on a non-trading day, roll
        # to the next trading day (that is what reference_date already does)
        # and count as pre-close for that day
        same_day = et.dt.strftime("%Y-%m-%d") == lab.date
        before = et.dt.strftime("%H:%M") < CLOSE_ET
        lab["pre"] = np.where(ts.isna(), 1, (~same_day | before).astype(int))
    else:
        lab["pre"] = 1
    return lab.drop(columns=[c for c in ("sentiment", "pre_close", "created_at")
                             if c in lab.columns])


# ------------------------------------------------------------- trust (PIT)
def resolve_calls(lab, px):
    """Attach each call's outcome and the day its outcome became known."""
    key = px[["ticker", "date", "close", "next_close", "next_date"]]
    c = lab.merge(key, on=["ticker", "date"], how="left")
    c = c[c.next_close.notna()].copy()             # unresolved calls drop out
    up = c.next_close > c.close
    c["hit"] = np.where(c.bull == 1, up, ~up).astype(np.int8)
    c["resolved"] = c.next_date                     # known at that day's close
    return c[["ticker", "date", "user_id", "bull", "pre", "hit", "resolved"]]


def trust_updates(calls, cal):
    """One row per author per resolution day: running calls, hits, EMA hit
    rate and last-20 hit rate after that day's resolutions. In force from the
    next trading day."""
    c = calls.sort_values(["user_id", "resolved", "date"], kind="stable")
    g = c.groupby("user_id", sort=False)
    c["n_calls"] = g.cumcount() + 1
    c["n_hits"] = g.hit.cumsum()
    lam = 0.5 ** (1.0 / EMA_HALF_LIFE)
    # EMA with unit weights: ema_k = lam*ema_{k-1} + (1-lam)*hit, normalised by
    # the running weight sum so the first calls are not shrunk to zero
    def ema(h):
        out = np.empty(len(h)); acc = 0.0; wsum = 0.0
        for i, v in enumerate(h):
            acc = lam * acc + (1 - lam) * v
            wsum = lam * wsum + (1 - lam)
            out[i] = acc / wsum
        return out
    c["ema"] = g.hit.transform(lambda h: pd.Series(ema(h.to_numpy(float)), index=h.index))
    c["mom"] = g.hit.transform(lambda h: h.rolling(MOM_WINDOW, min_periods=1).mean())
    # keep the last state of each author on each resolution day
    last = c.groupby(["user_id", "resolved"], sort=False).tail(1)
    nxt = pd.Series(np.append(cal[1:], "9999-12-31"), index=cal)
    last = last.assign(effective_from=nxt.reindex(last.resolved).to_numpy())
    return last[["user_id", "effective_from", "n_calls", "n_hits", "ema", "mom"]] \
        .sort_values(["effective_from", "user_id"], kind="stable")


# ------------------------------------------------------------ daily signal
def tier_cuts(trust, weight):
    if trust.size == 0:
        return NEUTRAL, NEUTRAL
    order = np.argsort(trust, kind="stable")
    t, w = trust[order], weight[order]
    cum = np.cumsum(w); total = cum[-1]
    return (float(t[np.searchsorted(cum, total / 3)]),
            float(t[np.searchsorted(cum, 2 * total / 3)]))


def daily_signal(lab, updates, cal, active, pre_only=False):
    """One row per (ticker, day) in `active` (dict day -> list of tickers)."""
    posts = lab[lab.pre == 1] if pre_only else lab
    posts = posts.sort_values("date", kind="stable")
    users = np.array(sorted(set(lab.user_id.astype(int)) | set(updates.user_id.astype(int))))
    u_code = pd.Series(np.arange(len(users)), index=users)
    p_date = posts.date.to_numpy()
    p_u = u_code.reindex(posts.user_id.astype(int)).to_numpy().astype(np.int64)
    p_tk = posts.ticker.to_numpy()
    p_bull = posts.bull.to_numpy(float)
    e_date = updates.effective_from.to_numpy()
    e_u = u_code.reindex(updates.user_id.astype(int)).to_numpy().astype(np.int64)
    e_n = updates.n_calls.to_numpy(np.int64)
    e_h = updates.n_hits.to_numpy(np.int64)
    e_ema = updates.ema.to_numpy(float)
    e_mom = updates.mom.to_numpy(float)

    n_calls = np.zeros(len(users), np.int64)
    n_hits = np.zeros(len(users), np.int64)
    ema = np.full(len(users), NEUTRAL)
    mom = np.full(len(users), NEUTRAL)

    days = sorted(active)
    di = np.append(np.searchsorted(p_date, days), len(p_date))
    ei = np.append(np.searchsorted(e_date, days), len(e_date))
    rows = []
    for k, day in enumerate(days):
        s, e = ei[k], ei[k + 1]
        if e > s:
            n_calls[e_u[s:e]] = e_n[s:e]; n_hits[e_u[s:e]] = e_h[s:e]
            ema[e_u[s:e]] = e_ema[s:e]; mom[e_u[s:e]] = e_mom[s:e]
        scored = n_calls >= MIN_CALLS
        trust = np.full(len(users), NEUTRAL)
        np.divide(n_hits, n_calls, out=trust, where=scored)
        wts = n_calls[scored].astype(float)
        cuts = tier_cuts(trust[scored], wts)
        cuts_ema = tier_cuts(ema[scored], wts)
        cuts_mom = tier_cuts(mom[scored], wts)

        s, e = di[k], di[k + 1]
        d_u, d_tk, d_b = p_u[s:e], p_tk[s:e], p_bull[s:e]
        for tk in active[day]:
            m = d_tk == tk
            n = int(m.sum())
            row = dict(ticker=tk, date=day, min_calls=MIN_CALLS)
            if n == 0:
                row.update(signal_unweighted=NEUTRAL, signal_exp=NEUTRAL,
                           signal_top=NEUTRAL, signal_bot=NEUTRAL,
                           spread_top_bot=0.0, log_posts=0.0, log_n_top=0.0,
                           log_n_bot=0.0, scored_share=0.0, flag_empty_day=1,
                           flag_top_fallback=1, flag_bot_fallback=1,
                           bot25_mean=NEUTRAL, bot50_mean=NEUTRAL,
                           top25_mean=NEUTRAL, top50_mean=NEUTRAL, flag_short50=1,
                           signal_top_ema=NEUTRAL, signal_bot_ema=NEUTRAL, spread_ema=0.0,
                           signal_top_mom=NEUTRAL, signal_bot_mom=NEUTRAL, spread_mom=0.0)
                rows.append(row); continue
            u, b = d_u[m], d_b[m]
            tr, sc = trust[u], scored[u]
            unw = b.mean()
            w = np.exp(K_SHARPEN * (tr - NEUTRAL))
            row.update(signal_unweighted=unw, signal_exp=float((w * b).sum() / w.sum()),
                       log_posts=np.log1p(n), scored_share=float(sc.mean()),
                       flag_empty_day=0)
            for name, score, cc in (("", tr, cuts), ("_ema", ema[u], cuts_ema),
                                    ("_mom", mom[u], cuts_mom)):
                is_top = sc & (score > cc[1]); is_bot = sc & (score < cc[0])
                nt, nb = int(is_top.sum()), int(is_bot.sum())
                top = unw if nt == 0 else float(b[is_top].mean())
                bot = unw if nb == 0 else float(b[is_bot].mean())
                row[f"signal_top{name}"] = top; row[f"signal_bot{name}"] = bot
                if name == "":
                    row.update(spread_top_bot=top - bot, log_n_top=np.log1p(nt),
                               log_n_bot=np.log1p(nb), flag_top_fallback=int(nt == 0),
                               flag_bot_fallback=int(nb == 0))
                else:
                    row[f"spread{name}"] = top - bot
            # worst-K / best-K: one vote per scored author, their mean call today
            if sc.any():
                a = pd.DataFrame(dict(u=u[sc], b=b[sc], t=tr[sc])).groupby("u").agg(b=("b", "mean"), t=("t", "first"))
                a = a.sort_values("t", kind="stable")
                for K in (25, 50):
                    row[f"bot{K}_mean"] = float(a.b.iloc[:K].mean())
                    row[f"top{K}_mean"] = float(a.b.iloc[-K:].mean())
                row["flag_short50"] = int(len(a) < 50)
            else:
                row.update(bot25_mean=unw, bot50_mean=unw, top25_mean=unw,
                           top50_mean=unw, flag_short50=1)
            rows.append(row)
    return pd.DataFrame(rows)


def active_days(px, lab, tickers):
    cond = px[INDICATORS + ["f_volume"]].notna().all(axis=1)
    lo, hi = lab.date.min(), lab.date.max()
    a = px[cond & px.ticker.isin(tickers) & (px.date >= lo) & (px.date <= hi)]
    active = {}
    for tk, d in zip(a.ticker, a.date):
        active.setdefault(d, []).append(tk)
    return active


def build(conn, dry_run=False, out_tag="tierb"):
    t0 = time.time()
    px = load_prices(conn)
    cols, pre = label_columns(conn)
    lab = load_labels(conn, pre)
    tickers = sorted(lab.ticker.unique())
    cal = np.array(sorted(px.date.unique()))
    print(f"{LABELS}: {len(lab):,} labelled posts, {len(tickers)} tickers "
          f"({', '.join(tickers)}), {lab.date.min()} to {lab.date.max()}; "
          f"pre-close column: {pre or 'none'}"
          + (f", pre-close share {lab.pre.mean():.1%}" if pre else ""))
    calls = resolve_calls(lab, px)
    print(f"resolved calls {len(calls):,} ({len(calls) / len(lab):.1%}); "
          f"raw hit rate {calls.hit.mean():.3%}")
    updates = trust_updates(calls, cal)
    scored_authors = updates[updates.n_calls >= MIN_CALLS].user_id.nunique()
    print(f"trust updates {len(updates):,}; authors ever scored (>= {MIN_CALLS} calls) "
          f"{scored_authors:,} of {lab.user_id.nunique():,}  [{time.time() - t0:.0f}s]")
    active = active_days(px, lab, tickers)
    n_rows = sum(len(v) for v in active.values())
    print(f"ticker-days with indicators inside the label span: {n_rows:,}")
    if dry_run:
        return None
    outs = {}
    variants = [("", False)] + ([("_preclose", True)] if pre else [])
    for suffix, pre_only in variants:
        sig = daily_signal(lab, updates, cal, active, pre_only=pre_only)
        feat = sig.merge(px[["ticker", "date", "close", "f_ma50", "f_ma100", "f_volume",
                             "f_volatility", "f_rsi", "f_macd", "target"]],
                         on=["ticker", "date"], how="inner")
        feat = feat.sort_values(["ticker", "date"]).reset_index(drop=True)
        path = ART / f"model_features_{out_tag}{suffix}.csv.gz"
        feat.to_csv(path, index=False)
        outs[suffix] = feat
        print(f"wrote {path}: {len(feat):,} rows, empty days "
              f"{feat.flag_empty_day.mean():.1%}, top fallback "
              f"{feat.flag_top_fallback.mean():.1%}, short50 {feat.flag_short50.mean():.1%}"
              f"  [{time.time() - t0:.0f}s]")
    if not pre:
        print("no pre_close or created_at column found; pre-close extract not written")
    return outs


# --------------------------------------------------------------- self test
def synthetic_db(seed=0):
    """Two tickers, 400 trading days, 60 authors. Author 0 is always right,
    author 1 always wrong, the rest coin flips. Prices are a random walk.
    Posts on odd days are stamped after the close."""
    rng = np.random.default_rng(seed)
    conn = sqlite3.connect(":memory:")
    days = pd.bdate_range("2023-01-02", periods=400).strftime("%Y-%m-%d").tolist()
    conn.execute(f"CREATE TABLE {PRICES} (ticker TEXT, date TEXT, close REAL, volume REAL, "
                 "ma_50 REAL, ma_100 REAL, volatility_20d REAL, rsi_14 REAL, macd_hist REAL)")
    conn.execute(f"CREATE TABLE {LABELS} (ticker TEXT, reference_date TEXT, user_id INTEGER, "
                 "sentiment TEXT, created_at TEXT)")
    closes = {}
    for tk in ("AAA", "BBB"):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, len(days))))
        closes[tk] = c
        s = pd.Series(c)
        rows = [(tk, d, float(c[i]), 1e6, float(s.rolling(50).mean().iloc[i]) if i >= 49 else None,
                 float(s.rolling(100).mean().iloc[i]) if i >= 99 else None,
                 0.02, 50.0, 0.1) for i, d in enumerate(days)]
        conn.executemany(f"INSERT INTO {PRICES} VALUES (?,?,?,?,?,?,?,?,?)", rows)
    posts = []
    for i, d in enumerate(days[:-1]):
        for tk in ("AAA", "BBB"):
            up = closes[tk][i + 1] > closes[tk][i]
            for u in range(60):
                if rng.random() < 0.3:
                    continue
                if u == 0: bull = up
                elif u == 1: bull = not up
                else: bull = rng.random() < 0.6
                hh = "10" if i % 2 == 0 else "18"          # ET hour of posting
                posts.append((tk, d, u, "Bullish" if bull else "Bearish",
                              f"{d}T{int(hh) + 4:02d}:00:00Z"))   # stored in UTC
    conn.executemany(f"INSERT INTO {LABELS} VALUES (?,?,?,?,?)", posts)
    conn.commit()
    return conn, days, closes


def self_test():
    conn, days, closes = synthetic_db()
    px = load_prices(conn)
    cols, pre = label_columns(conn)
    assert pre == "created_at"
    lab = load_labels(conn, pre)
    # pre-close detection: even days posted 10:00 ET -> pre, odd days 18:00 -> post
    even = lab.date.isin(days[0::2]); assert lab.pre[even].all() and not lab.pre[~even].any()
    calls = resolve_calls(lab, px)
    a0 = calls[calls.user_id == 0]; a1 = calls[calls.user_id == 1]
    assert a0.hit.all() and not a1.hit.any(), "hit rule wrong"
    # ties count as down: force a tie and check a bullish call on it misses
    # and a bearish one hits
    px_tie = px.copy()
    i = px_tie.index[(px_tie.ticker == "AAA") & (px_tie.date == days[10])][0]
    px_tie.loc[i, "next_close"] = px_tie.loc[i, "close"]
    tie = resolve_calls(lab[(lab.ticker == "AAA") & (lab.date == days[10])], px_tie)
    assert (tie.hit == (tie.bull == 0)).all(), "tie must count as down"
    upd = trust_updates(calls, np.array(days))
    # point in time: on day D the score of author 0 counts only calls resolved
    # before D. Author 0 posts every day, so calls up to D-2 (resolved D-1)
    # are in and the D-1 call (resolved on D) is out.
    u0 = upd[upd.user_id == 0].set_index("effective_from")
    D = days[50]
    in_force = u0[u0.index <= D].iloc[-1]
    expected = int((a0.resolved < D).sum())
    assert in_force.n_calls == expected, (in_force.n_calls, expected)
    assert in_force.n_hits == expected and abs(in_force.ema - 1.0) < 1e-9 and in_force.mom == 1.0
    u1 = upd[upd.user_id == 1]
    assert (u1.n_hits == 0).all() and (u1.ema < 1e-9).all()
    tickers = ["AAA", "BBB"]
    active = active_days(px, lab, tickers)
    sig = daily_signal(lab, upd, np.array(days), active)
    assert len(sig) == sum(len(v) for v in active.values())
    for c in ("signal_unweighted", "signal_exp", "signal_top", "signal_bot",
              "bot50_mean", "top50_mean", "signal_top_ema", "signal_bot_mom"):
        assert sig[c].between(0, 1).all(), c
    # once scored, author 0 sits in the top tercile and author 1 in the bottom:
    # on a day with posts from both, signal_top leans toward the true move
    late = sig[sig.date > days[200]]
    px_i = px.set_index(["ticker", "date"])
    truth = np.array([px_i.loc[(t, d), "target"] for t, d in zip(late.ticker, late.date)])
    ok = ~np.isnan(truth)
    top_hits = ((late.signal_top.to_numpy()[ok] > 0.5) == (truth[ok] == 1)).mean()
    bot_hits = ((late.signal_bot.to_numpy()[ok] > 0.5) == (truth[ok] == 1)).mean()
    assert top_hits > 0.6 > bot_hits or top_hits > bot_hits + 0.1, (top_hits, bot_hits)
    # the pre-close variant uses fewer posts on odd days and the same on even days
    sigp = daily_signal(lab, upd, np.array(days), active, pre_only=True)
    m = sig.merge(sigp, on=["ticker", "date"], suffixes=("", "_p"))
    odd = m.date.isin(days[1::2])
    assert (m.log_posts_p[odd] == 0).all() and np.allclose(m.log_posts[~odd], m.log_posts_p[~odd])
    # full build writes the columns p3_grid needs
    global ART
    ART = Path("/tmp") if not ART.exists() else ART
    outs = build(conn, out_tag="selftest")
    need = ["ticker", "date", "close", "f_ma50", "f_ma100", "f_volume", "f_volatility",
            "f_rsi", "f_macd", "signal_unweighted", "signal_exp", "signal_top",
            "signal_bot", "spread_top_bot", "log_posts", "log_n_top", "log_n_bot",
            "scored_share", "flag_empty_day", "flag_top_fallback", "flag_bot_fallback",
            "bot25_mean", "bot50_mean", "top25_mean", "top50_mean", "flag_short50",
            "signal_top_ema", "signal_bot_ema", "spread_ema", "signal_top_mom",
            "signal_bot_mom", "spread_mom", "target"]
    for k, f in outs.items():
        miss = [c for c in need if c not in f.columns]
        assert not miss, miss
        assert f[need].drop(columns=["target"]).notna().all().all(), "NaN in features"
    for p in ART.glob("model_features_selftest*.csv.gz"):
        p.unlink()
    print("self-test passed: hit rule, tie-as-down convention, point-in-time "
          "scores (author 0 counts only calls resolved before the day), EMA and "
          "momentum, tercile signals in range, top tier tracks the always-right "
          "author, pre-close detection from created_at, all p3_grid columns present")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(DB_PATH))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test(); return
    if not Path(a.db).exists():
        sys.exit(f"database not found at {a.db}")
    conn = sqlite3.connect(a.db)
    ART.mkdir(exist_ok=True)
    build(conn, dry_run=a.dry_run)


if __name__ == "__main__":
    main()
