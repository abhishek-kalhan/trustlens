"""Exploratory: the spread-minus-crowd AUC gap at 1, 3, 20, 30 and 40 days.

Same method as verify_expansion_spread.py (power300, active days, per-round
AUC, clustered bootstrap over tickers, 1000 draws, seed 0). The recorded gaps
at 1, 3 and 20 days must reproduce within 0.002 before 30 and 40 days are
computed. Rounds with fewer than 30 resolved days at a horizon are excluded.

Output: artifacts/expansion_spread_ci_horizons.csv (marked exploratory)
"""

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "artifacts"
DB = REPO / "trustlens_expansion.db"
CHECK_CUTOFFS = ["2020-04-01", "2021-07-01", "2022-07-01"]
END = {"2020-04-01": "2020-07-01", "2021-07-01": "2021-10-01", "2022-07-01": "2022-10-01"}
TOL = 0.002
BOOT = 1000
HORIZONS = [1, 3, 20, 30, 40]
MIN_DAYS = 30
OUT = ART / "expansion_spread_ci_horizons.csv"


def prices(conn):
    px = pd.read_sql_query(
        "SELECT ticker, date, close FROM technical_features WHERE date >= '2018-06-01'",
        conn, parse_dates=["date"]).sort_values(["ticker", "date"])
    g = px.groupby("ticker", sort=False)
    for h in HORIZONS:
        fut = g.close.shift(-h)
        px[f"up_{h}"] = (fut > px.close).astype(float).where(fut.notna())
    return px


def fresh_round(conn, cutoff, power, px):
    tr = pd.read_sql_query(
        "SELECT user_id, SUM(hit)*1.0/COUNT(*) s, COUNT(*) n FROM message_labels "
        "WHERE target_date < ? GROUP BY user_id HAVING n >= 10", conn, params=[cutoff])
    lo, hi = tr.s.quantile([1 / 3, 2 / 3])
    top, bot = set(tr[tr.s > hi].user_id), set(tr[tr.s <= lo].user_id)
    q = pd.read_sql_query(
        "SELECT ticker, reference_date d, user_id, sentiment FROM message_labels "
        "WHERE reference_date >= ? AND reference_date < ?", conn,
        params=[cutoff, END[cutoff]])
    q = q[q.ticker.isin(power)]
    q["bull"] = (q.sentiment == "Bullish").astype(int)
    ts = q[q.user_id.isin(top)].groupby(["ticker", "d"]).bull.mean()
    bs = q[q.user_id.isin(bot)].groupby(["ticker", "d"]).bull.mean()
    sp = (ts - bs).dropna().rename("spread").reset_index()
    sp["d"] = pd.to_datetime(sp.d)
    m = sp.merge(px.rename(columns={"date": "d"}), on=["ticker", "d"]).dropna(subset=["up_1"])
    return roc_auc_score(m.up_1, m.spread)


def main():
    conn = sqlite3.connect(f"file:{DB}?mode=ro&immutable=1", uri=True)
    power = {t.strip() for t in open(ART / "expansion_power300.txt")}
    px = prices(conn)
    sig = pd.read_csv(ART / "expansion_signals.csv.gz", parse_dates=["d", "cutoff"])
    sig = sig[sig.ticker.isin(power)].copy()
    sig["spread"] = sig.top_share - sig.bot_share
    sig["fade"] = 1 - sig.bot_share
    m = sig.merge(px.rename(columns={"date": "d"}), on=["ticker", "d"])

    print("independent recompute, fresh SQL, no extract:")
    ok = True
    for c in CHECK_CUTOFFS:
        a = fresh_round(conn, c, power, px)
        grp = m[(m.cutoff == c)].dropna(subset=["spread", "up_1"])
        b = roc_auc_score(grp.up_1, grp.spread)
        flag = "ok" if abs(a - b) < TOL else "MISMATCH"
        ok &= abs(a - b) < TOL
        print(f"  {c}: fresh {a:.4f}, extract {b:.4f}  {flag}")
    if not ok:
        sys.exit("verification FAILED: extract does not reproduce independently")

    # ---- resolved-day accounting and round inclusion per horizon -----------
    base = m.dropna(subset=["spread", "bull_share"])
    rounds_all = sorted(base.cutoff.unique())
    included = {}
    print("\nresolved-day accounting (loss = active spread days whose label "
          "has not resolved):")
    for h in HORIZONS:
        keep = []
        losses = {}
        for cutoff, g in base.groupby("cutoff"):
            gg = g.dropna(subset=[f"up_{h}"])
            losses[cutoff] = len(g) - len(gg)
            if len(gg) >= MIN_DAYS and gg[f"up_{h}"].nunique() == 2:
                keep.append(cutoff)
            else:
                print(f"  {h:>2}d: round {pd.Timestamp(cutoff).date()} EXCLUDED "
                      f"({len(gg)} resolved days)")
        included[h] = keep
        total_loss = sum(losses.values())
        q4 = pd.Timestamp("2022-10-01")
        q4_loss = losses.get(q4, 0)
        print(f"  {h:>2}d: {total_loss} stock-days lost across "
              f"{len(rounds_all)} rounds ({q4_loss} in the 2022 Q4 round); "
              f"{len(keep)} of {len(rounds_all)} rounds used")

    # ---- control before anything exploratory is computed -------------------
    recorded = pd.read_csv(ART / "expansion_spread_ci.csv").set_index("horizon")

    def point_gap(h):
        vals = []
        for cutoff, g in base.groupby("cutoff"):
            if cutoff not in included[h]:
                continue
            gg = g.dropna(subset=[f"up_{h}"])
            vals.append(roc_auc_score(gg[f"up_{h}"], gg.spread)
                        - roc_auc_score(gg[f"up_{h}"], gg.bull_share))
        return vals

    print("\ncontrol against the recorded expansion_spread_ci.csv:")
    for h in (1, 3, 20):
        g_now = float(np.mean(point_gap(h)))
        g_rec = float(recorded.loc[h, "gap"])
        flag = "ok" if abs(g_now - g_rec) <= TOL else "MISMATCH"
        print(f"  {h:>2}d: recomputed {g_now:+.4f}, recorded {g_rec:+.4f}  {flag}")
        if abs(g_now - g_rec) > TOL:
            sys.exit("control FAILED; nothing at 30 or 40 days computed, "
                     "no output written")

    # ---- the declared inference, extended ----------------------------------
    print(f"\nclustered bootstrap, spread minus crowd, {BOOT} draws over whole "
          "tickers:")
    rng = np.random.default_rng(0)
    rows = []
    for h in HORIZONS:
        mm = base.dropna(subset=[f"up_{h}"])
        mm = mm[mm.cutoff.isin(included[h])]
        per_round = point_gap(h)
        point = float(np.mean(per_round))
        wins = int(sum(v > 0 for v in per_round))
        tickers = sorted(m.ticker.unique())
        by_t = {t: g for t, g in mm.groupby("ticker")}
        draws = []
        for _ in range(BOOT):
            pick = rng.choice(tickers, len(tickers), replace=True)
            boot = pd.concat([by_t[t] for t in pick if t in by_t],
                             ignore_index=True)
            vals = []
            for _, g in boot.groupby("cutoff"):
                if g[f"up_{h}"].nunique() == 2 and len(g) > 100:
                    vals.append(roc_auc_score(g[f"up_{h}"], g.spread)
                                - roc_auc_score(g[f"up_{h}"], g.bull_share))
            draws.append(np.mean(vals))
        lo_ci, hi_ci = np.percentile(draws, [2.5, 97.5])
        p = max(2 * min((np.array(draws) <= 0).mean(),
                        (np.array(draws) >= 0).mean()), 1 / BOOT)
        print(f"  {h:>2}d: difference {point:+.4f}, 95% CI [{lo_ci:+.4f}, "
              f"{hi_ci:+.4f}], p {p:.3f}, rounds used "
              f"{len(included[h])}, won {wins}", flush=True)
        rows.append(dict(horizon=h, gap=point, ci_lo=lo_ci, ci_hi=hi_ci, p=p,
                         draws=BOOT, cell="power300",
                         method="clustered bootstrap over whole tickers",
                         rounds_used=len(included[h]), wins=wins))

    out = pd.DataFrame(rows)
    with open(OUT, "w", newline="") as f:
        f.write("# EXPLORATORY horizon extension; the declared horizons "
                "remain 1, 3, 20 (see expansion_spread_ci.csv)\n")
        out.to_csv(f, index=False)
    print(f"\nwrote {OUT}")
    print("\nfull table:")
    print(out[["horizon", "gap", "ci_lo", "ci_hi", "p", "rounds_used",
               "wins"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
