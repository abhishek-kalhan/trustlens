"""
a3a7_stats.py

A3 and A7, step 3. The statistics, to the reporting standard the advisor asked
for: every arm gets a row whether it helped or not, training and test windows
separately, the signal's own AUC against 0.500 rather than only the gap against
the crowd, a clustered bootstrap interval, a p value, and scored-author coverage
beside every point because both changes trade coverage for score quality.

Arms come from a3a7_signals.py. The bootstrap helpers are imported from
a2_level_vs_spread.py rather than reimplemented, so every result in this
sequence of experiments is produced by identical statistics.

The registered cell is unchanged: 20-day trailing mean of the signal, ticker-days
with 100 or more posts, three day horizon. up_1 is reported alongside.

Control arm first. If the control does not reproduce 0.5224 the run aborts and
nothing else is reported, which is standing practice in this repository.

Two comparisons per arm, and they answer different questions:

    own AUC vs 0.500     is this signal predictive at all
    paired vs control    is it better than what we already have

An arm can move the second without moving the first, and the whole point of the
baseline finding was that only the second is what the literature reports.

Writes artifacts/a3a7_results.csv.

Usage:
    python a3a7_stats.py
    python a3a7_stats.py --self-test
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from a2_level_vs_spread import (cluster_boot_auc, cluster_boot_gap,  # noqa: E402
                                auc_only, CONTROL_RECORDED, CONTROL_TOL)

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
OUT = ART / "a3a7_results.csv"

ARMS = ["control", "deadband", "shrunk", "both"]
NICE = {
    "control":  "registered trust spread            (CONTROL)",
    "deadband": "A7  dead band, +/-0.5% ignored",
    "shrunk":   "A3  empirical Bayes shrinkage",
    "both":     "A3 + A7  combined",
}

SPLIT = "2020-01-01"
SMOOTH_K = 20
MIN_POSTS = 100
TARGETS = ["up_3", "up_1"]
N_BOOT = 2000


def targets_from_close(sig):
    """Forward direction per ticker, built exactly as tune.build does it."""
    close = pd.read_csv(ART / "model_features.csv.gz",
                        usecols=["ticker", "date", "min_calls", "close"],
                        dtype={"date": str})
    close = close[close["min_calls"] == 10][["ticker", "date", "close"]]
    d = sig.merge(close, on=["ticker", "date"], how="inner",
                  validate="one_to_one")
    d = d.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = d.groupby("ticker", sort=False)["close"]
    for h in (1, 3):
        fwd = g.shift(-h)
        d[f"up_{h}"] = np.where(fwd.isna(), np.nan,
                                (fwd > d["close"]).astype(float))
    return d


def load_arm(arm):
    p = ART / f"a3a7_signal_{arm}.csv.gz"
    if not p.exists():
        sys.exit(f"{p.name} not found. run a3a7_signals.py first.")
    sig = pd.read_csv(p, dtype={"date": str})
    sig = sig[sig["min_calls"] == 10].copy()
    sig["spread"] = sig["signal_top"] - sig["signal_bot"]
    d = targets_from_close(sig)
    # trailing per-ticker mean, today included, identical to tune.smoothed
    d["sm_spread"] = d.groupby("ticker", sort=False)["spread"].transform(
        lambda s: s.rolling(SMOOTH_K,
                            min_periods=max(2, SMOOTH_K // 2)).mean())
    return d[d["post_count"] >= MIN_POSTS].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--boot", type=int, default=N_BOOT)
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    arms = {k: load_arm(k) for k in ARMS}

    # ---- control arm reproduces, or nothing below is believed
    c = arms["control"]
    m = (c["date"] >= SPLIT) & c["up_3"].notna()
    got = auc_only(c.loc[m, "sm_spread"], c.loc[m, "up_3"])
    delta = abs(got - CONTROL_RECORDED)
    print(f"control arm: test window, up_3 -> {got:.4f} "
          f"(recorded {CONTROL_RECORDED:.4f}, delta {delta:+.4f})  "
          f"{'OK' if delta <= CONTROL_TOL else 'FAILED'}")
    if delta > CONTROL_TOL:
        sys.exit("control arm did not reproduce. Nothing below is trustworthy.")

    print("\ncoverage, the cost side of both changes")
    print(f"  {'arm':<44}{'rows':>8}{'scored share':>14}{'med n_top':>11}"
          f"{'top fallback':>14}")
    for k in ARMS:
        d = arms[k]
        print(f"  {NICE[k]:<44}{len(d):>8,}{d['scored_share'].mean():>14.4f}"
              f"{d['n_top'].median():>11.0f}"
              f"{d['flag_top_fallback'].mean():>13.2%}")

    rows = []
    for tgt in TARGETS:
        print("\n" + "=" * 92)
        print(f"TARGET {tgt}" + ("   (registered)" if tgt == "up_3" else ""))
        print("=" * 92)
        for win, lo_hi in (("training", True), ("test", False)):
            print(f"\n  {win} window")
            print(f"  {'arm':<44}{'AUC':>8}{'95% interval':>21}"
                  f"{'p vs .500':>11}   verdict")
            subs = {}
            for k in ARMS:
                d = arms[k]
                mask = (d["date"] < SPLIT) if lo_hi else (d["date"] >= SPLIT)
                sub = d.loc[mask & d[tgt].notna()].copy()
                subs[k] = sub
                r = cluster_boot_auc(sub, "sm_spread", tgt, n_boot=a.boot)
                sig = not (r["lo"] <= 0.5 <= r["hi"])
                verdict = ("predictive" if sig and r["auc"] > .5
                           else "ANTI-predictive" if sig else "chance")
                print(f"  {NICE[k]:<44}{r['auc']:>8.4f}"
                      f"   [{r['lo']:.4f}, {r['hi']:.4f}]"
                      f"{r['p']:>11.3f}   {verdict}")
                rows.append(dict(target=tgt, window=win, kind="own_auc",
                                 arm=k, n=len(sub),
                                 scored_share=sub["scored_share"].mean(), **r))

            print(f"\n  {'paired against the control':<44}{'gap':>8}"
                  f"{'95% interval':>21}{'p vs 0':>11}   verdict")
            base = subs["control"][["ticker", "date", "sm_spread", tgt]].rename(
                columns={"sm_spread": "ctrl"})
            for k in ARMS[1:]:
                j = subs[k][["ticker", "date", "sm_spread", tgt]].merge(
                    base[["ticker", "date", "ctrl"]], on=["ticker", "date"],
                    how="inner")
                g = cluster_boot_gap(j, "sm_spread", "ctrl", tgt, n_boot=a.boot)
                v = "not proven" if g["lo"] <= 0 <= g["hi"] else "SIGNIFICANT"
                print(f"  {NICE[k]:<44}{g['gap']:>+8.4f}"
                      f"   [{g['lo']:+.4f}, {g['hi']:+.4f}]"
                      f"{g['p']:>11.3f}   {v}")
                rows.append(dict(target=tgt, window=win, kind="gap_vs_control",
                                 arm=k, n=len(j), **g))

    ART.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")


def self_test():
    """The arms must be genuinely different signals measured on the same days.

    A silent failure mode here is an arm that is accidentally identical to the
    control, for instance if aggregate_pit fell back to trust_pit. That would
    produce a gap of exactly zero and read as 'no effect' rather than as a bug.
    """
    arms = {k: load_arm(k) for k in ARMS}
    base = arms["control"]
    print(f"{'arm':<12}{'rows':>9}{'shared days':>13}"
          f"{'corr w/ control':>17}{'identical?':>12}")
    for k in ARMS:
        d = arms[k]
        j = d[["ticker", "date", "sm_spread"]].merge(
            base[["ticker", "date", "sm_spread"]],
            on=["ticker", "date"], suffixes=("", "_c"))
        ok = j["sm_spread"].notna() & j["sm_spread_c"].notna()
        r = j.loc[ok, "sm_spread"].corr(j.loc[ok, "sm_spread_c"])
        same = bool(np.allclose(j.loc[ok, "sm_spread"],
                                j.loc[ok, "sm_spread_c"]))
        print(f"{k:<12}{len(d):>9,}{len(j):>13,}{r:>17.4f}{str(same):>12}")
        if k == "control":
            assert same, "control is not identical to itself"
        else:
            assert not same, \
                f"arm {k} is identical to the control, so it did not use its " \
                f"own trust table"
    print("\nPASS: every arm is a distinct signal, and they overlap on the "
          "same ticker-days so the paired tests are valid")


if __name__ == "__main__":
    sys.exit(main())
