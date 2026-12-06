"""Post-hoc intervals for H3 and H4: each raw signal's own AUC level.

Clustered bootstrap (whole tickers, 1000 draws, seed 0) on the spread's and
the crowd's AUC at 1, 3 and 20 days, power300, active days, per-round AUC
averaged over rounds.

Checks before writing: a fresh-SQL recompute of three cutoffs must match the
signal file within 0.002, and the recorded gaps in expansion_spread_ci.csv
must reproduce within 0.002.

Runs in stages (cache in artifacts/.h34_cache, safe to delete):
    python scripts/h34_level_ci.py prep
    python scripts/h34_level_ci.py control 2020-04-01
    python scripts/h34_level_ci.py points
    python scripts/h34_level_ci.py boot <horizon> <from> <to>
    python scripts/h34_level_ci.py finalize
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parent.parent
ART = REPO / "artifacts"
CACHE = ART / ".h34_cache"
DB = REPO / "trustlens_expansion.db"
CHECK_CUTOFFS = ["2020-04-01", "2021-07-01", "2022-07-01"]
END = {"2020-04-01": "2020-07-01", "2021-07-01": "2021-10-01", "2022-07-01": "2022-10-01"}
TOL = 0.002
BOOT = 1000
HORIZONS = [1, 3, 20]
MIN_DAYS = 30
OUT = ART / "h34_level_ci.csv"
CHUNK = 5_000_000
MAX_ROWID = None


def conn_ro():
    return sqlite3.connect(f"file:{DB}?mode=ro&immutable=1", uri=True)


def rank_auc(y, s):
    pos = y > 0.5
    n1 = int(pos.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def prices(conn):
    px = pd.read_sql_query(
        "SELECT ticker, date, close FROM technical_features WHERE date >= '2018-06-01'",
        conn, parse_dates=["date"]).sort_values(["ticker", "date"])
    g = px.groupby("ticker", sort=False)
    for h in HORIZONS:
        fut = g.close.shift(-h)
        px[f"up_{h}"] = (fut > px.close).astype(float).where(fut.notna())
    return px


def base_table():
    return pd.read_parquet(CACHE / "base.parquet")


def stage_prep():
    CACHE.mkdir(exist_ok=True)
    conn = conn_ro()
    power = {t.strip() for t in open(ART / "expansion_power300.txt")}
    px = prices(conn)
    sig = pd.read_csv(ART / "expansion_signals.csv.gz", parse_dates=["d", "cutoff"])
    sig = sig[sig.ticker.isin(power)].copy()
    sig["spread"] = sig.top_share - sig.bot_share
    m = sig.merge(px.rename(columns={"date": "d"}), on=["ticker", "d"])
    base = m.dropna(subset=["spread", "bull_share"]).copy()
    keep = ["ticker", "d", "cutoff", "spread", "bull_share"] + [f"up_{h}" for h in HORIZONS]
    base[keep].to_parquet(CACHE / "base.parquet")
    n = conn.execute("SELECT MAX(rowid) FROM message_labels").fetchone()[0]
    (CACHE / "meta.json").write_text(json.dumps({"max_rowid": n}))
    print("prep done:", len(base), "active stock-day rows;", n, "label rows")


def chunked_trust(conn, cutoff, max_rowid):
    parts = []
    for a in range(0, max_rowid, CHUNK):
        parts.append(pd.read_sql_query(
            "SELECT user_id, SUM(hit) s, COUNT(*) n FROM message_labels "
            "WHERE rowid > ? AND rowid <= ? AND target_date < ? GROUP BY user_id",
            conn, params=[a, a + CHUNK, cutoff]))
    t = pd.concat(parts).groupby("user_id", as_index=False)[["s", "n"]].sum()
    t = t[t.n >= 10].copy()
    t["score"] = t.s / t.n
    return t


def chunked_quarter(conn, cutoff, max_rowid, power):
    parts = []
    for a in range(0, max_rowid, CHUNK):
        parts.append(pd.read_sql_query(
            "SELECT ticker, reference_date d, user_id, sentiment FROM message_labels "
            "WHERE rowid > ? AND rowid <= ? AND reference_date >= ? AND reference_date < ?",
            conn, params=[a, a + CHUNK, cutoff, END[cutoff]]))
    q = pd.concat(parts)
    return q[q.ticker.isin(power)]


def stage_control(cutoff):
    conn = conn_ro()
    power = {t.strip() for t in open(ART / "expansion_power300.txt")}
    max_rowid = json.loads((CACHE / "meta.json").read_text())["max_rowid"]
    tr = chunked_trust(conn, cutoff, max_rowid)
    lo, hi = tr.score.quantile([1 / 3, 2 / 3])
    top = set(tr[tr.score > hi].user_id)
    bot = set(tr[tr.score <= lo].user_id)
    q = chunked_quarter(conn, cutoff, max_rowid, power)
    q["bull"] = (q.sentiment == "Bullish").astype(int)
    ts = q[q.user_id.isin(top)].groupby(["ticker", "d"]).bull.mean()
    bs = q[q.user_id.isin(bot)].groupby(["ticker", "d"]).bull.mean()
    sp = (ts - bs).dropna().rename("spread").reset_index()
    sp["d"] = pd.to_datetime(sp.d)
    px = prices(conn)
    m = sp.merge(px.rename(columns={"date": "d"}), on=["ticker", "d"]).dropna(subset=["up_1"])
    a = roc_auc_score(m.up_1, m.spread)
    base = base_table()
    grp = base[base.cutoff == cutoff].dropna(subset=["up_1"])
    b = roc_auc_score(grp.up_1, grp.spread)
    ok = abs(a - b) < TOL
    print(f"fresh-SQL control {cutoff}: fresh {a:.4f}, extract {b:.4f}, "
          f"{'ok' if ok else 'MISMATCH'}")
    res = json.loads((CACHE / "controls.json").read_text()) if (CACHE / "controls.json").exists() else {}
    res[cutoff] = {"fresh": a, "extract": b, "ok": bool(ok)}
    (CACHE / "controls.json").write_text(json.dumps(res))
    if not ok:
        sys.exit("control FAILED")


def included_rounds(base, h):
    keep = []
    for cutoff, g in base.groupby("cutoff"):
        gg = g.dropna(subset=[f"up_{h}"])
        if len(gg) >= MIN_DAYS and gg[f"up_{h}"].nunique() == 2:
            keep.append(cutoff)
    return keep


def stage_points():
    ctr = json.loads((CACHE / "controls.json").read_text())
    missing = [c for c in CHECK_CUTOFFS if c not in ctr or not ctr[c]["ok"]]
    if missing:
        sys.exit(f"fresh-SQL controls missing or failed: {missing}")
    base = base_table()
    recorded = pd.read_csv(ART / "expansion_spread_ci.csv").set_index("horizon")
    pts = {}
    for h in HORIZONS:
        inc = included_rounds(base, h)
        sp, cr = [], []
        for cutoff, g in base.groupby("cutoff"):
            if cutoff not in inc:
                continue
            gg = g.dropna(subset=[f"up_{h}"])
            a1 = roc_auc_score(gg[f"up_{h}"], gg.spread)
            a2 = roc_auc_score(gg[f"up_{h}"], gg.bull_share)
            r1 = rank_auc(gg[f"up_{h}"].to_numpy(), gg.spread.to_numpy())
            r2 = rank_auc(gg[f"up_{h}"].to_numpy(), gg.bull_share.to_numpy())
            assert abs(a1 - r1) < 1e-9 and abs(a2 - r2) < 1e-9, "rank AUC != sklearn"
            sp.append(a1); cr.append(a2)
        g_now = float(np.mean(sp)) - float(np.mean(cr))
        g_rec = float(recorded.loc[h, "gap"])
        ok = abs(g_now - g_rec) <= TOL
        print(f"gap control {h:>2}d: recomputed {g_now:+.4f}, recorded "
              f"{g_rec:+.4f}, {'ok' if ok else 'MISMATCH'}")
        if not ok:
            sys.exit("gap control FAILED")
        pts[str(h)] = {"spread": float(np.mean(sp)), "crowd": float(np.mean(cr)),
                       "sp_above": int(sum(v > 0.5 for v in sp)),
                       "cr_above": int(sum(v > 0.5 for v in cr)),
                       "rounds": len(sp)}
        print(f"  levels {h:>2}d: spread {np.mean(sp):.4f} "
              f"(above 0.50 in {pts[str(h)]['sp_above']}/{len(sp)}), "
              f"crowd {np.mean(cr):.4f} (above in {pts[str(h)]['cr_above']}/{len(sp)})")
    (CACHE / "points.json").write_text(json.dumps(pts))
    print("points done; rank-AUC equality asserted on every round")


def stage_boot(h, d_from, d_to):
    base = base_table()
    inc = included_rounds(base, h)
    mm = base.dropna(subset=[f"up_{h}"])
    mm = mm[mm.cutoff.isin(inc)].reset_index(drop=True)
    tickers = sorted(base_table().ticker.unique())
    groups = {}
    for (cutoff, ticker), g in mm.groupby(["cutoff", "ticker"]):
        groups.setdefault(cutoff, {})[ticker] = (
            g[f"up_{h}"].to_numpy(), g.spread.to_numpy(), g.bull_share.to_numpy())
    rng = np.random.default_rng(0)
    all_picks = rng.choice(tickers, (BOOT, len(tickers)), replace=True)
    rows = []
    for i in range(d_from, d_to):
        pick = all_picks[i]
        vs, vc = [], []
        for cutoff, by_t in groups.items():
            ys, ss, cs = [], [], []
            for t in pick:
                if t in by_t:
                    y, s, c = by_t[t]
                    ys.append(y); ss.append(s); cs.append(c)
            if not ys:
                continue
            y = np.concatenate(ys)
            if len(y) > 100 and 0 < y.sum() < len(y):
                vs.append(rank_auc(y, np.concatenate(ss)))
                vc.append(rank_auc(y, np.concatenate(cs)))
        rows.append(dict(horizon=h, draw=i, spread=float(np.mean(vs)),
                         crowd=float(np.mean(vc))))
    f = CACHE / f"draws_h{h}.csv"
    pd.DataFrame(rows).to_csv(f, mode="a", header=not f.exists(), index=False)
    print(f"boot h={h}: draws {d_from}..{d_to - 1} appended to {f.name}")


def stage_finalize():
    pts = json.loads((CACHE / "points.json").read_text())
    rows = []
    for h in HORIZONS:
        d = pd.read_csv(CACHE / f"draws_h{h}.csv").drop_duplicates("draw").sort_values("draw")
        assert len(d) == BOOT, f"h={h}: {len(d)} draws, expected {BOOT}"
        p = pts[str(h)]
        for name, col, above in (("spread", "spread", p["sp_above"]),
                                 ("crowd", "crowd", p["cr_above"])):
            arr = d[col].to_numpy()
            lo_ci, hi_ci = np.percentile(arr, [2.5, 97.5])
            pv = max(2 * min((arr <= 0.5).mean(), (arr >= 0.5).mean()), 1 / BOOT)
            print(f"{h:>2}d {name:>6}: level {p[name]:.4f}, 95% CI "
                  f"[{lo_ci:.4f}, {hi_ci:.4f}], p vs 0.50 {pv:.3f}, "
                  f"above 0.50 in {above}/{p['rounds']} rounds")
            rows.append(dict(signal=name, horizon=h, level=p[name], ci_lo=lo_ci,
                             ci_hi=hi_ci, p_vs_half=pv, draws=BOOT,
                             rounds_used=p["rounds"], rounds_above=above,
                             cell="power300",
                             method="clustered bootstrap over whole tickers"))
    out = pd.DataFrame(rows)
    with open(OUT, "w", newline="") as f:
        f.write("# POST-HOC robustness intervals for H3 and H4 signal levels; "
                "the declared gap inference lives in expansion_spread_ci.csv\n")
        out.to_csv(f, index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prep":
        stage_prep()
    elif cmd == "control":
        stage_control(sys.argv[2])
    elif cmd == "points":
        stage_points()
    elif cmd == "boot":
        stage_boot(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == "finalize":
        stage_finalize()
    else:
        sys.exit("unknown stage")
