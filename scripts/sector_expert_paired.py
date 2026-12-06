"""
sector_expert_paired.py

Correction and follow-up to sector_expert_test.py.

The mistake in the first version
---------------------------------
sector_expert_test.py reported a separate bootstrap interval for each arm, then
compared point estimates by eye. That is the wrong test for two reasons, and it
is wrong in the CONSERVATIVE direction, so the first run understated whatever is
there.

  1. The arms overlap. Experts are a subset of everyone, so the base rate and
     the expert rate move together across resamples. Comparing two marginal
     intervals throws that shared movement away.
  2. The two intervals were drawn from different random numbers, so they were
     not even paired.

The right test resamples tickers ONCE per replication and computes the
DIFFERENCE inside that same resample, which is what h2_test.paired_boot does
everywhere else in this project. This file redoes it that way.

It also adds two things the first run should have had.

  PER QUARTER SIGN TEST. 12 walk-forward quarters. Counting how many come out
  positive is a robust check that does not care about the size of the gap, only
  its direction, and it cannot be driven by one unusual quarter.

  BASE RATE AGAINST GAP, ACROSS SECTORS. The by-sector table from the first run
  has a visible pattern: the sectors where selection helps most are the sectors
  where the crowd is most wrong. If that holds, it is the project's central
  finding appearing a fourth time, from an independent direction: selection
  corrects a biased baseline rather than adding prediction.

Reads artifacts/sector_expert_calls.csv.gz, written by sector_expert_test.py
under the tercile rule. No database needed.

Usage:
    python sector_expert_paired.py --self-test
    python sector_expert_paired.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
CALLS = ART / "sector_expert_calls.csv.gz"
OUT = ART / "sector_expert_paired.csv"

N_BOOT = 4000
SEED = 77
ARMS = ["is_pooled", "is_sector", "is_sector_only"]
LABEL = {"is_pooled": "pooled experts", "is_sector": "SECTOR experts",
         "is_sector_only": "sector-only experts"}


def paired_gaps(df, arms, n_boot=N_BOOT, seed=SEED):
    """Gap against the base rate, with a PAIRED clustered bootstrap.

    One resample of whole tickers per replication. Base rate and every arm's
    rate are computed on that same resample, so the difference keeps the
    shared movement instead of discarding it.
    """
    rng = np.random.default_rng(seed)
    per_ticker = []
    for _, g in df.groupby("ticker", sort=True):
        row = dict(n_base=len(g), h_base=int(g["hit"].sum()))
        for a in arms:
            e = g[g[a]]
            row[f"n_{a}"] = len(e)
            row[f"h_{a}"] = int(e["hit"].sum())
        per_ticker.append(row)
    T = pd.DataFrame(per_ticker)
    k = len(T)

    def rates(idx):
        s = T.iloc[idx].sum()
        base = s["h_base"] / s["n_base"] if s["n_base"] else np.nan
        out = {}
        for a in arms:
            out[a] = (s[f"h_{a}"] / s[f"n_{a}"]) if s[f"n_{a}"] else np.nan
        return base, out

    base_pt, arm_pt = rates(np.arange(k))
    draws = {a: np.empty(n_boot) for a in arms}
    base_draws = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, k, k)
        b, r = rates(idx)
        base_draws[i] = b
        for a in arms:
            draws[a][i] = r[a] - b

    res = {}
    for a in arms:
        d = draws[a]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        p = 2 * min(np.nanmean(d <= 0), np.nanmean(d >= 0))
        res[a] = dict(rate=arm_pt[a], gap=arm_pt[a] - base_pt,
                      lo=lo, hi=hi, p=min(p, 1.0))
    return base_pt, res


def per_quarter(df, arm):
    """Gap in each walk-forward quarter. Direction only, no sizes."""
    rows = []
    for q, g in df.groupby("cutoff", sort=True):
        e = g[g[arm]]
        if len(e) == 0:
            continue
        rows.append(dict(cutoff=q, base=g["hit"].mean(), arm=e["hit"].mean(),
                         gap=e["hit"].mean() - g["hit"].mean(), calls=len(e)))
    return pd.DataFrame(rows)


def sign_p(pos, n):
    """Two-sided binomial p for `pos` successes out of `n` at p=0.5.

    Exact, by enumeration. No scipy in this repository.
    """
    from math import comb
    tail = sum(comb(n, i) for i in range(n + 1)
               if abs(i - n / 2) >= abs(pos - n / 2))
    return min(1.0, tail / 2 ** n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    if not CALLS.exists():
        sys.exit(f"{CALLS} not found. Run sector_expert_test.py first.")
    df = pd.read_csv(CALLS)
    print(f"{len(df):,} calls, {df.ticker.nunique()} tickers, "
          f"{df.cutoff.nunique()} quarters, {df.sector.nunique()} sectors")

    base, res = paired_gaps(df, ARMS)
    print(f"\n{'=' * 78}")
    print("PAIRED TEST, the correct one. Gap against the base rate.")
    print(f"{'=' * 78}")
    print(f"  base rate (every call): {base:.4f}\n")
    print(f"  {'arm':<22}{'hit rate':>10}{'gap':>9}{'95% interval':>22}"
          f"{'p':>8}")
    rows = []
    for a in ARMS:
        r = res[a]
        star = " *" if r["p"] < 0.05 else ""
        print(f"  {LABEL[a]:<22}{r['rate']:>10.4f}{r['gap']:>+9.4f}"
              f"   [{r['lo']:+.4f}, {r['hi']:+.4f}]{r['p']:>8.4f}{star}")
        rows.append(dict(test="paired", arm=a, label=LABEL[a], base=base,
                         **r))
    print("\n  * the interval excludes zero")

    print(f"\n{'=' * 78}")
    print("PER QUARTER, direction only. 12 walk-forward quarters.")
    print(f"{'=' * 78}")
    for a in ARMS:
        q = per_quarter(df, a)
        pos = int((q["gap"] > 0).sum())
        p = sign_p(pos, len(q))
        star = " *" if p < 0.05 else ""
        print(f"  {LABEL[a]:<22}positive in {pos:>2} of {len(q)}   "
              f"sign test p = {p:.4f}{star}")
        rows.append(dict(test="sign", arm=a, label=LABEL[a],
                         gap=float(q["gap"].mean()), p=p,
                         lo=pos, hi=len(q), base=base, rate=np.nan))

    print(f"\n{'=' * 78}")
    print("THE PATTERN ACROSS SECTORS")
    print(f"{'=' * 78}")
    sec = []
    for s, g in df.groupby("sector", sort=True):
        e = g[g["is_sector"]]
        if len(e) == 0:
            continue
        sec.append(dict(sector=s, base=g["hit"].mean(), exp=e["hit"].mean(),
                        gap=e["hit"].mean() - g["hit"].mean(), calls=len(e)))
    S = pd.DataFrame(sec).sort_values("base")
    print(f"  {'sector':<24}{'base':>9}{'experts':>10}{'gap':>9}"
          f"{'expert calls':>14}")
    for _, r in S.iterrows():
        print(f"  {r['sector']:<24}{r['base']:>9.4f}{r['exp']:>10.4f}"
              f"{r['gap']:>+9.4f}{int(r['calls']):>14,}")

    r_pearson = float(np.corrcoef(S["base"], S["gap"])[0, 1])
    ranks = lambda x: pd.Series(x).rank().to_numpy()
    r_spear = float(np.corrcoef(ranks(S["base"]), ranks(S["gap"]))[0, 1])
    print(f"\n  correlation between the base rate and the gap:")
    print(f"    Pearson  {r_pearson:+.3f}")
    print(f"    Spearman {r_spear:+.3f}   (8 sectors, so this is indicative "
          f"and not a test)")
    if r_pearson < -0.4:
        print("\n  NEGATIVE. Selection helps MOST where the crowd is MOST "
              "wrong,")
        print("  and least where the crowd is already right. That is "
              "correcting a")
        print("  biased baseline, not adding prediction. Same mechanism as "
              "the")
        print("  broken-baseline finding, reached independently.")
    rows.append(dict(test="sector_corr", arm="is_sector",
                     label="base vs gap, Pearson", gap=r_pearson,
                     p=np.nan, lo=r_spear, hi=len(S), base=base,
                     rate=np.nan))

    ART.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")


def self_test():
    """The paired bootstrap must be tighter than the unpaired one on
    overlapping groups, and must not invent a gap where there is none.
    """
    rng = np.random.default_rng(5)
    rows = []
    for t in range(38):
        tilt = rng.normal(0, 0.03)        # ticker level shift in the base rate
        for i in range(2000):
            is_exp = rng.random() < 0.15
            p = 0.50 + tilt               # experts have NO edge here
            rows.append((f"T{t:02d}", int(rng.random() < p), is_exp,
                         "2020-01-01", "S0"))
    d = pd.DataFrame(rows, columns=["ticker", "hit", "is_sector", "cutoff",
                                    "sector"])
    d["is_pooled"] = d["is_sector"]
    d["is_sector_only"] = d["is_sector"]

    base, res = paired_gaps(d, ["is_sector"], n_boot=1500)
    r = res["is_sector"]
    width_paired = r["hi"] - r["lo"]
    print(f"   CASE 1, experts have NO edge, but tickers differ from each other")
    print(f"     gap {r['gap']:+.4f}   interval [{r['lo']:+.4f}, "
          f"{r['hi']:+.4f}]   p {r['p']:.3f}")
    assert r["p"] > 0.05, \
        f"the paired test found a gap (p={r['p']:.3f}) where none was planted"
    print("     PASS: no false gap")

    # the same data, tested the WRONG way: two separate marginal intervals
    rng2 = np.random.default_rng(5)
    groups = [g for _, g in d.groupby("ticker", sort=True)]
    k = len(groups)

    def marginal(mask_col):
        draws = np.empty(1500)
        for i in range(1500):
            idx = rng2.integers(0, k, k)
            sel = [groups[j] for j in idx]
            if mask_col:
                sel = [x[x[mask_col]] for x in sel]
            h = sum(x["hit"].sum() for x in sel)
            c = sum(len(x) for x in sel)
            draws[i] = h / c
        return np.nanpercentile(draws, [2.5, 97.5])

    lo_b, hi_b = marginal(None)
    lo_e, hi_e = marginal("is_sector")
    width_unpaired = (hi_e - lo_e) + (hi_b - lo_b)
    print(f"\n   CASE 2, the mistake the first run made")
    print(f"     base interval   [{lo_b:.4f}, {hi_b:.4f}]  width "
          f"{hi_b - lo_b:.4f}")
    print(f"     expert interval [{lo_e:.4f}, {hi_e:.4f}]  width "
          f"{hi_e - lo_e:.4f}")
    print(f"     paired interval on the DIFFERENCE      width "
          f"{width_paired:.4f}")
    assert width_paired < (hi_b - lo_b), (
        "the paired interval on the difference is not tighter than the "
        "marginal interval on the base rate. Pairing is doing nothing, which "
        "means the correction in this file is pointless.")
    print(f"     PASS: pairing is {(hi_b - lo_b) / width_paired:.1f}x tighter, "
          f"which is why the first run understated things")

    # and it must still FIND a real gap
    d2 = d.copy()
    flip = d2["is_sector"] & (rng.random(len(d2)) < 0.06)
    d2.loc[flip, "hit"] = 1
    _, res2 = paired_gaps(d2, ["is_sector"], n_boot=1500)
    r2 = res2["is_sector"]
    print(f"\n   CASE 3, a real edge planted for experts")
    print(f"     gap {r2['gap']:+.4f}   p {r2['p']:.4f}")
    assert r2["p"] < 0.05, "a planted edge was not detected"
    print("     PASS")

    # sign test arithmetic
    assert abs(sign_p(12, 12) - 2 / 4096) < 1e-9, "sign test wrong at 12 of 12"
    assert abs(sign_p(6, 12) - 1.0) < 1e-9, "sign test wrong at 6 of 12"
    assert sign_p(10, 12) < 0.05, "sign test wrong at 10 of 12"
    print("\n   sign test matches hand-computed binomial values")

    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
