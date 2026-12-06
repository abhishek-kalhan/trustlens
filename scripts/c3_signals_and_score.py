"""
c3_signals_and_score.py

C3, second half. For each rebuilt trust table from compute_trust_pit_variant.py,
rebuild the daily signal through aggregate_pit.run (write=False, byte for byte
the registered aggregation, only the trust table differs), dump it, and score
crowd / trusted / untrusted / spread at 1, 3 and 20 days on the registered
slice (100+ posts) and all days, with the clustered bootstrap.

The control is the registered table, trust_pit, run through the same path.
Its crowd at 100+ posts, 3 days must reproduce 0.4770 and its spread 0.5225
(comparable_metrics.csv). The crowd is identical across variants by
construction and that is asserted.

The question, per variant: does the untrusted tier get MORE anti-predictive
(the fade signal sharpens), does the trusted tier get further from chance in
the positive direction (a follow signal appears), and does either move the
gap against the crowd. Every cell is reported.

Usage
-----
    python c3_signals_and_score.py --dump            # needs trustlens.db
    python c3_signals_and_score.py --score           # needs the dumps + model_features.csv.gz
    python c3_signals_and_score.py --dump --score
"""

import argparse
import gc
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
DB_PATH = REPO_ROOT / "trustlens.db"
VARIANTS = ["control", "skip1_h1", "skip1_h3", "h20", "skip1_h20", "advisors"]
TABLES = {"control": "trust_pit", **{v: f"trust_pit_{v}" for v in VARIANTS[1:]}}
COLS = ["ticker", "date", "min_calls", "post_count", "scored_count",
        "scored_share", "signal_unweighted", "signal_exp", "signal_top",
        "signal_bot", "n_top", "n_bot", "flag_empty_day",
        "flag_top_fallback", "flag_bot_fallback"]
HORIZONS = [1, 3, 20]
SLICES = {"100+ posts": 100, "all days": 0}
CONTROL = {"crowd": 0.4770, "spread": 0.5225}
TOL = 0.003
OUT = ART / "c3_score.csv"


def sig_path(v):
    return ART / f"c3_signal_{v}.csv.gz"


def dump(conn):
    import aggregate_pit
    conn.execute("PRAGMA temp_store=FILE")
    conn.execute("PRAGMA cache_size=-60000")
    for v in VARIANTS:
        tbl = TABLES[v]
        have = conn.execute(
            "SELECT COUNT(*) FROM sqlite_master WHERE name = ?", (tbl,)).fetchone()[0]
        if not have:
            print(f"  {v}: table {tbl} missing, skipped (run "
                  f"compute_trust_pit_variant.py --rule {v})")
            continue
        print(f"\n== {v}: aggregating from {tbl} ==", flush=True)
        rows = aggregate_pit.run(conn, 10, write=False, trust_table=tbl)
        df = pd.DataFrame(rows, columns=COLS)
        df.to_csv(sig_path(v), index=False)
        print(f"  {len(df):,} ticker-days -> {sig_path(v).name}", flush=True)
        del rows, df
        gc.collect()


def score(n_boot):
    from thin_bin_diagnostic import cluster_boot_auc, cluster_boot_gap, SMOOTH_K, SPLIT
    px = pd.read_csv(ART / "model_features.csv.gz", dtype={"date": str},
                     usecols=["ticker", "date", "close"])
    px = px.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = px.groupby("ticker", sort=False)["close"]
    for h in HORIZONS:
        ret = g.shift(-h) / px["close"] - 1.0
        px[f"up_{h}"] = np.where(ret.isna(), np.nan, (ret > 0).astype(float))

    rows = []
    crowd_ref = None
    for v in VARIANTS:
        if not sig_path(v).exists():
            print(f"  {v}: no dump, skipped")
            continue
        s = pd.read_csv(sig_path(v), dtype={"date": str})
        s = s[s.min_calls == 10].copy()
        s["spread"] = s["signal_top"] - s["signal_bot"]
        d = s.merge(px, on=["ticker", "date"], how="inner")
        d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
        gg = d.groupby("ticker", sort=False)
        for c in ("signal_unweighted", "signal_top", "signal_bot", "spread"):
            d[f"sm_{c}"] = gg[c].transform(
                lambda x: x.rolling(SMOOTH_K, min_periods=max(2, SMOOTH_K // 2)).mean())
        te = d[d["date"] >= SPLIT]

        # the crowd must be identical across variants
        cw = te.set_index(["ticker", "date"])["signal_unweighted"]
        if crowd_ref is None:
            crowd_ref = cw
        else:
            j = pd.concat([crowd_ref, cw], axis=1, join="inner")
            assert (j.iloc[:, 0] - j.iloc[:, 1]).abs().max() < 1e-9, \
                f"{v}: crowd differs from control, the runs are not comparable"

        for sname, mp in SLICES.items():
            for h in HORIZONS:
                up = f"up_{h}"
                sub = te[(te.post_count >= mp) & te[up].notna()].dropna(
                    subset=["sm_signal_unweighted", "sm_signal_top",
                            "sm_signal_bot", "sm_spread"])
                for label, col in (("crowd", "sm_signal_unweighted"),
                                   ("trusted", "sm_signal_top"),
                                   ("untrusted", "sm_signal_bot"),
                                   ("spread", "sm_spread")):
                    r = cluster_boot_auc(sub, col, up, n_boot=n_boot)
                    row = dict(variant=v, slice=sname, horizon=h, arm=label,
                               n=len(sub), auc=r["auc"], lo=r["lo"], hi=r["hi"],
                               p=r["p"])
                    if label != "crowd":
                        gp = cluster_boot_gap(sub, col, "sm_signal_unweighted",
                                              up, n_boot=n_boot)
                        row.update(gap_abs=gp["gap_abs"], gap_p=gp["gap_abs_p"])
                    rows.append(row)
        print(f"  {v} scored", flush=True)
    df = pd.DataFrame(rows)

    # control check
    c = df[(df.variant == "control") & (df.slice == "100+ posts") & (df.horizon == 3)]
    ok = True
    for arm, rec in CONTROL.items():
        got = float(c[c.arm == arm].auc.iloc[0])
        flag = "ok" if abs(got - rec) <= TOL else "FAIL"
        ok &= abs(got - rec) <= TOL
        print(f"CONTROL {arm} 100+ h3: recorded {rec:.4f}, here {got:.4f}  {flag}")
    if not ok:
        sys.exit("control failed")
    df.to_csv(OUT, index=False)

    for sname in SLICES:
        print(f"\n{'=' * 104}\n{sname}, smoothed, test window {SPLIT} onward. "
              f"AUC (p) | gap vs crowd, distance from chance (p)\n{'=' * 104}")
        for h in HORIZONS:
            print(f"\n  {h} day{'s' if h > 1 else ''}")
            print(f"  {'variant':<11}{'crowd':>16}{'trusted':>30}{'untrusted':>30}{'spread':>30}")
            for v in VARIANTS:
                q = df[(df.variant == v) & (df.slice == sname) & (df.horizon == h)]
                if q.empty:
                    continue
                cells = []
                for arm in ("crowd", "trusted", "untrusted", "spread"):
                    r = q[q.arm == arm].iloc[0]
                    if arm == "crowd":
                        cells.append(f"{r.auc:>8.4f} ({r.p:.3f})")
                    else:
                        cells.append(f"{r.auc:>8.4f} ({r.p:.3f}) {r.gap_abs:>+7.4f} ({r.gap_p:.2f})")
                print(f"  {v:<11}" + "".join(f"{c:>30}" if i else f"{c:>16}"
                                              for i, c in enumerate(cells)))
    print(f"\nwrote {OUT}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--boot", type=int, default=800)
    ap.add_argument("--db-path", default=str(DB_PATH))
    a = ap.parse_args()
    if not (a.dump or a.score):
        ap.error("pass --dump and/or --score")
    if a.dump:
        dump(sqlite3.connect(a.db_path))
    if a.score:
        score(a.boot)


if __name__ == "__main__":
    sys.exit(main())
