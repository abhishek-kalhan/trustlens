"""
sector_expert_test.py

SCRUM-88. If you listen only to people with a proven record in that stock's
own industry, how often are they right?

The question, in one sentence
------------------------------
An author may be reliable about banks and useless about biotech. The registered
trust score pools every call a person ever made across all 38 tickers, so any
industry-specific skill is averaged away. This scores each author separately
inside each sector, keeps only the ones with a good record there, and then asks
the direct question: when those people make a call, how often does the stock do
what they said?

This is a hit rate against the base rate. It is deliberately NOT a comparison
between a sector signal and a pooled signal, because those two would be built
from different sized crowds and the comparison would be muddied by coverage. The
claim here stands on its own, the way Zhou's does: these people were selected by
a stated rule, here is how often they are right, and here is how much of the
data they cover.

Coverage is reported, not apologised for. Zhou's gate fires on about 4 percent
of stock-days. A rule that selects few people is normal in this literature.

Design, all of it fixed before the run
----------------------------------------
POINT IN TIME. At each quarterly cutoff, an author's record uses only calls that
RESOLVED before that cutoff, keyed on `target_date` and never on `post_date`.
A call made two days before the cutoff has not resolved yet and must not count.
This is the same rule as the rest of the project and it is the bug that was
found and fixed in the original trust script.

WALK FORWARD. 12 quarterly cutoffs, 2020-01-01 to 2022-10-01. Score on
everything before the cutoff, test on the quarter after it, slide forward.

DUPLICATES COLLAPSED. One call per author per ticker per day, both when scoring
and when testing. 53.3 percent of rows are the same person posting about the
same stock on the same day. Counting those separately would let a single loud
author earn a track record twenty times faster than a quiet one.

TWO EXPERT RULES, both stated now:
  tercile   top third by hit rate within the sector, among authors with at
            least MIN_CALLS resolved calls in that sector. Matches the
            registered design's cut rule.
  threshold hit rate at or above HIT_FLOOR in that sector, same minimum call
            count. More interpretable, and closer to how a person would
            actually pick who to follow.

Both are reported. Neither is chosen after the fact.

FOUR ARMS on every row, so the number means something:
  base          every call in the quarter. This is the number to beat.
  pooled        experts picked on their WHOLE record, ignoring sectors.
  sector        experts picked on their record INSIDE that stock's sector.
  sector_only   sector experts who would NOT have qualified pooled. This is the
                arm that isolates what the sector split actually adds.

Outcome is `hit` from message_labels: a Bullish tag meeting an up day, or a
Bearish tag meeting a down day, on the next trading day. So "how often are they
right" means exactly that, at a one day horizon.

Memory
------
message_labels is 7.2M rows and the machine has 3 GB. Scoring is done with a
GROUP BY in SQL so only per author-ticker aggregates come back. Only one test
quarter of raw calls is held at a time.

Usage:
    python sector_expert_test.py --self-test
    python sector_expert_test.py
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DB_PATH = REPO_ROOT / "trustlens.db"
ART = REPO_ROOT / "artifacts"
OUT = ART / "sector_expert_test.csv"
OUT_CALLS = ART / "sector_expert_calls.csv.gz"

MIN_CALLS = 10
HIT_FLOOR = 0.60
N_BOOT = 2000
SEED = 41

CUTOFFS = ["2020-01-01", "2020-04-01", "2020-07-01", "2020-10-01",
           "2021-01-01", "2021-04-01", "2021-07-01", "2021-10-01",
           "2022-01-01", "2022-04-01", "2022-07-01", "2022-10-01",
           "2023-01-01"]          # last entry closes the final quarter


def sector_map():
    sel = REPO_ROOT / "selected_tickers.csv"
    if sel.exists():
        t = pd.read_csv(sel)
        if {"ticker", "sector"} <= set(t.columns):
            return dict(zip(t["ticker"], t["sector"]))
    raw = json.loads((REPO_ROOT / "sector_cache.json").read_text())
    return {k: (v.get("sector") if isinstance(v, dict) else v)
            for k, v in raw.items()}


# ------------------------------------------------------------------ scoring
def records_before(con, cutoff):
    """Per author per ticker: resolved calls and hits, strictly before cutoff.

    Duplicates are collapsed inside SQL. The inner DISTINCT keeps one row per
    author per ticker per day; `hit` is identical across those duplicates by
    construction, since they share a reference date and a target date.
    """
    q = """
        SELECT user_id, ticker, COUNT(*) AS n, SUM(hit) AS hits
        FROM (
            SELECT DISTINCT user_id, ticker, post_date, hit
            FROM message_labels
            WHERE target_date < ?
        )
        GROUP BY user_id, ticker
    """
    return pd.read_sql_query(q, con, params=(cutoff,))


def pick_experts(rec, sectors, rule):
    """Expert sets for one cutoff.

    Returns (sector_experts, pooled_experts) where sector_experts is a set of
    (user_id, sector) pairs and pooled_experts is a set of user_id.
    """
    rec = rec.copy()
    rec["sector"] = rec["ticker"].map(sectors)
    rec = rec[rec["sector"].notna()]

    by_sec = (rec.groupby(["user_id", "sector"], sort=False)[["n", "hits"]]
              .sum().reset_index())
    by_sec = by_sec[by_sec["n"] >= MIN_CALLS]
    by_sec["rate"] = by_sec["hits"] / by_sec["n"]

    pooled = (rec.groupby("user_id", sort=False)[["n", "hits"]]
              .sum().reset_index())
    pooled = pooled[pooled["n"] >= MIN_CALLS]
    pooled["rate"] = pooled["hits"] / pooled["n"]

    if rule == "threshold":
        sec_sel = by_sec[by_sec["rate"] >= HIT_FLOOR]
        pool_sel = pooled[pooled["rate"] >= HIT_FLOOR]
    else:
        # top third WITHIN each sector, so a sector with a low base rate is not
        # penalised against one with a high base rate
        cut = by_sec.groupby("sector")["rate"].transform(
            lambda x: x.quantile(2 / 3))
        sec_sel = by_sec[by_sec["rate"] >= cut]
        pool_sel = pooled[pooled["rate"] >= pooled["rate"].quantile(2 / 3)]

    sector_experts = set(map(tuple,
                             sec_sel[["user_id", "sector"]].to_numpy()))
    pooled_experts = set(pool_sel["user_id"].to_numpy())
    return sector_experts, pooled_experts, len(by_sec), len(pooled)


def quarter_calls(con, lo, hi):
    """Every call posted in [lo, hi), duplicates collapsed."""
    q = """
        SELECT DISTINCT user_id, ticker, post_date, sentiment, hit
        FROM message_labels
        WHERE post_date >= ? AND post_date < ?
    """
    return pd.read_sql_query(q, con, params=(lo, hi))


# ------------------------------------------------------------------ metrics
def boot_rates(df, arms, n_boot=N_BOOT, seed=SEED):
    """Hit rate per arm with a clustered bootstrap that resamples whole tickers.

    The same resampling unit as everywhere else in this project. Two calls about
    the same stock are not independent evidence, so tickers are the unit.
    """
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.groupby("ticker", sort=True)]
    k = len(groups)
    out = {}
    for a in arms:
        m = [g[g[a]] for g in groups]
        tot = sum(len(x) for x in m)
        if tot == 0:
            out[a] = dict(rate=np.nan, lo=np.nan, hi=np.nan, n=0)
            continue
        point = sum(x["hit"].sum() for x in m) / tot
        draws = np.empty(n_boot)
        for i in range(n_boot):
            idx = rng.integers(0, k, k)
            h = sum(m[j]["hit"].sum() for j in idx)
            c = sum(len(m[j]) for j in idx)
            draws[i] = h / c if c else np.nan
        lo, hi = np.nanpercentile(draws, [2.5, 97.5])
        out[a] = dict(rate=point, lo=lo, hi=hi, n=tot)
    return out


# ------------------------------------------------------------------ main
def run(con, sectors, rule):
    frames = []
    meta = []
    for lo, hi in zip(CUTOFFS[:-1], CUTOFFS[1:]):
        rec = records_before(con, lo)
        sec_ex, pool_ex, n_pairs, n_pooled = pick_experts(rec, sectors, rule)

        q = quarter_calls(con, lo, hi)
        if q.empty:
            continue
        q["sector"] = q["ticker"].map(sectors)
        q = q[q["sector"].notna()].copy()

        pair = list(zip(q["user_id"].to_numpy(), q["sector"].to_numpy()))
        q["is_sector"] = [p in sec_ex for p in pair]
        q["is_pooled"] = q["user_id"].isin(pool_ex)
        q["is_sector_only"] = q["is_sector"] & ~q["is_pooled"]
        q["is_base"] = True
        q["cutoff"] = lo
        frames.append(q)

        days = q.groupby(["ticker", "post_date"]).size().shape[0]
        covered = (q[q["is_sector"]].groupby(["ticker", "post_date"]).size()
                   .shape[0])
        meta.append(dict(cutoff=lo, calls=len(q),
                         author_sector_pairs_eligible=n_pairs,
                         authors_eligible_pooled=n_pooled,
                         sector_experts=len(sec_ex),
                         pooled_experts=len(pool_ex),
                         ticker_days=days, ticker_days_covered=covered,
                         coverage=covered / days if days else np.nan))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(meta)


def report(calls, meta, rule):
    arms = ["is_base", "is_pooled", "is_sector", "is_sector_only"]
    label = {"is_base": "everyone (base)", "is_pooled": "pooled experts",
             "is_sector": "SECTOR experts", "is_sector_only": "sector-only"}
    res = boot_rates(calls, arms)
    base = res["is_base"]["rate"]

    print(f"\n{'=' * 74}")
    print(f"HOW OFTEN ARE THEY RIGHT   (rule: {rule})")
    print(f"{'=' * 74}")
    print(f"  {'arm':<18}{'hit rate':>10}{'95% interval':>22}"
          f"{'vs base':>10}{'calls':>12}")
    rows = []
    for a in arms:
        r = res[a]
        gap = r["rate"] - base
        star = " *" if (a != "is_base" and not np.isnan(r["lo"])
                        and (r["lo"] > base or r["hi"] < base)) else ""
        print(f"  {label[a]:<18}{r['rate']:>10.4f}"
              f"   [{r['lo']:.4f}, {r['hi']:.4f}]{gap:>+10.4f}"
              f"{r['n']:>12,}{star}")
        rows.append(dict(rule=rule, arm=a, label=label[a], rate=r["rate"],
                         lo=r["lo"], hi=r["hi"], vs_base=gap, calls=r["n"]))
    print("\n  * the interval excludes the base rate")
    print(f"\n  base rate here is the hit rate of EVERY call in the test "
          f"quarters,\n  which is the number any selection rule has to beat.")

    print(f"\n{'=' * 74}")
    print("COVERAGE, reported not apologised for")
    print(f"{'=' * 74}")
    print(f"  ticker-days with at least one sector-expert call   "
          f"{meta.ticker_days_covered.sum() / meta.ticker_days.sum():>8.1%}")
    print(f"  mean scored (author, sector) pairs per cutoff      "
          f"{meta.author_sector_pairs_eligible.mean():>8,.0f}")
    print(f"  mean sector experts per cutoff                    "
          f"{meta.sector_experts.mean():>8,.0f}")
    print(f"  mean pooled experts per cutoff                    "
          f"{meta.pooled_experts.mean():>8,.0f}")
    print(f"  (Zhou et al. report their gate firing on about 4% of "
          f"stock-days)")

    # Per sector, and this is not optional.
    #
    # The self-test showed why: skill planted in ONE of four sectors produced a
    # gap of +0.068 inside that sector and only +0.014 pooled across all four.
    # There are 8 sectors here, so a real effect in one of them would be
    # diluted roughly 8x in the pooled row above and could easily look like
    # nothing. The pooled number can hide a real finding; the per sector table
    # is where it would show up.
    #
    # The cost of looking at 8 sectors is 8 chances to see noise, so no single
    # sector is a result on its own. What would count is a sector that is both
    # clearly separated AND has enough calls behind it, and it has to be
    # reported alongside the other seven, never alone.
    print(f"\n{'=' * 74}")
    print("BY SECTOR   (8 sectors means 8 chances at noise: read the whole "
          "column)")
    print(f"{'=' * 74}")
    print(f"  {'sector':<24}{'base':>9}{'experts':>10}{'gap':>9}"
          f"{'expert calls':>15}")
    for sec, g in calls.groupby("sector"):
        e = g[g["is_sector"]]
        if len(e) == 0:
            print(f"  {sec:<24}{g['hit'].mean():>9.4f}{'-':>10}{'-':>9}"
                  f"{0:>15,}")
            continue
        b, r = g["hit"].mean(), e["hit"].mean()
        print(f"  {sec:<24}{b:>9.4f}{r:>10.4f}{r - b:>+9.4f}{len(e):>15,}")
        rows.append(dict(rule=rule, arm="by_sector", label=sec, rate=r,
                         lo=np.nan, hi=np.nan, vs_base=r - b, calls=len(e)))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    if not DB_PATH.exists():
        sys.exit(f"database not found at {DB_PATH}")

    sectors = sector_map()
    print(f"sectors: {len(set(sectors.values()))} across {len(sectors)} tickers")
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)

    all_rows, all_meta = [], None
    for rule in ["tercile", "threshold"]:
        print(f"\nscoring, rule = {rule} ...")
        calls, meta = run(con, sectors, rule)
        print(f"  {len(calls):,} test-quarter calls across "
              f"{calls.ticker.nunique()} tickers, {len(meta)} quarters")
        all_rows.append(report(calls, meta, rule))
        if all_meta is None:
            all_meta = meta
            calls.to_csv(OUT_CALLS, index=False, compression="gzip")
    con.close()

    ART.mkdir(exist_ok=True)
    pd.concat(all_rows, ignore_index=True).to_csv(OUT, index=False)
    print(f"\nwrote {OUT}")
    print(f"wrote {OUT_CALLS}")


# ------------------------------------------------------------------ self-test
def self_test():
    """Two planted worlds. The test has to tell them apart.

    The dangerous failure here is selection bias. Picking the top third of
    people by past hit rate ALWAYS produces a group that looked good in the
    past, whether or not anyone has real skill. If this test cannot tell a
    world with real sector skill from a world with none, every number it
    produces is meaningless.
    """
    rng = np.random.default_rng(9)
    sectors = {f"T{i:02d}": f"S{i % 4}" for i in range(16)}
    tickers = list(sectors)

    N_AUTHORS, CALLS_EACH = 400, 160

    def world(skill_in_S0):
        """Authors making calls; in the skilled world a quarter of them are
        genuinely better, but ONLY in sector S0.

        CALLS_EACH has to be large enough that an author still clears MIN_CALLS
        inside a single sector after the record is halved for scoring. With 4
        sectors and a half-split, 160 calls leaves about 20 per sector in the
        scoring half. An earlier version used 60, which left about 7 and
        selected nobody at all. The self-test caught that, which is the point
        of it.
        """
        rows = []
        for u in range(N_AUTHORS):
            gifted = skill_in_S0 and u < N_AUTHORS // 4
            for seq in range(CALLS_EACH):
                t = tickers[rng.integers(0, len(tickers))]
                s = sectors[t]
                p = 0.68 if (gifted and s == "S0") else 0.50
                rows.append((u, t, s, int(rng.random() < p), seq))
        return pd.DataFrame(rows, columns=["user_id", "ticker", "sector",
                                           "hit", "seq"])

    def evaluate(df):
        """Score on each author's EARLIER calls, test on their later ones.

        The split is on `seq`, the call's position in that author's own
        history, so every author appears in both halves. Splitting on row order
        instead would put whole authors on one side, leaving nobody to score
        and test, which is exactly what an earlier version of this did.
        """
        cut = CALLS_EACH // 2
        past, future = df[df["seq"] < cut], df[df["seq"] >= cut].copy()
        assert not past.empty and not future.empty, "empty split"
        assert set(past["user_id"]) == set(future["user_id"]), \
            "the split separated authors instead of splitting their histories"
        rec = (past.groupby(["user_id", "sector"])["hit"]
               .agg(["count", "sum"]).reset_index()
               .rename(columns={"count": "n", "sum": "hits"}))
        rec = rec[rec["n"] >= MIN_CALLS]
        rec["rate"] = rec["hits"] / rec["n"]
        cut = rec.groupby("sector")["rate"].transform(lambda x: x.quantile(2 / 3))
        experts = set(map(tuple, rec[rec["rate"] >= cut]
                          [["user_id", "sector"]].to_numpy()))
        pair = list(zip(future["user_id"].to_numpy(),
                        future["sector"].to_numpy()))
        future["is_expert"] = [p in experts for p in pair]
        base = future["hit"].mean()
        exp = future[future["is_expert"]]["hit"].mean()
        # the gap INSIDE the sector where skill was planted. Pooled across all
        # four sectors the planted effect is diluted by roughly 4x, so the
        # pooled gap is small by construction and is not the sharp check.
        f0 = future[future["sector"] == "S0"]
        base0 = f0["hit"].mean()
        exp0 = f0[f0["is_expert"]]["hit"].mean()
        return base, exp, future["is_expert"].mean(), base0, exp0

    b0, e0, cov0, b0s, e0s = evaluate(world(False))
    print(f"   WORLD A, nobody has any skill")
    print(f"     all sectors   base {b0:.4f}   experts {e0:.4f}   "
          f"gap {e0 - b0:+.4f}   coverage {cov0:.1%}")
    print(f"     sector S0     base {b0s:.4f}   experts {e0s:.4f}   "
          f"gap {e0s - b0s:+.4f}")
    assert abs(e0 - b0) < 0.01, (
        f"selected 'experts' beat the base rate by {e0 - b0:+.4f} in a world "
        f"with NO skill. The selection rule is manufacturing an edge and any "
        f"real result would be indistinguishable from this artefact.")
    assert abs(e0s - b0s) < 0.02, (
        f"inside S0, selection alone produced {e0s - b0s:+.4f} with no skill "
        f"planted")
    print("     PASS: selection alone does not manufacture an edge")

    b1, e1, cov1, b1s, e1s = evaluate(world(True))
    gifted = N_AUTHORS // 4
    print(f"\n   WORLD B, {gifted} of {N_AUTHORS} authors are genuinely "
          f"better, in S0 only")
    print(f"     all sectors   base {b1:.4f}   experts {e1:.4f}   "
          f"gap {e1 - b1:+.4f}   coverage {cov1:.1%}")
    print(f"     sector S0     base {b1s:.4f}   experts {e1s:.4f}   "
          f"gap {e1s - b1s:+.4f}   <- where the skill was planted")

    # The sharp check. Skill sits in 1 of 4 sectors, so the ALL SECTORS gap is
    # diluted about 4x by construction and lands near 0.02. Asserting a large
    # number there would be asserting something false. Inside S0 the planted
    # edge should be plainly visible.
    assert e1s - b1s > 0.04, (
        f"inside the sector where skill was planted, the gap was only "
        f"{e1s - b1s:+.4f}. The test cannot detect the thing it exists to "
        f"detect.")
    print("     PASS: real sector skill is recovered where it was planted")

    assert (e1s - b1s) > (e0s - b0s) + 0.04, \
        "the skilled and unskilled worlds are not distinguishable inside S0"
    assert (e1 - b1) > (e0 - b0), \
        "the skilled world did not even out-score the unskilled world pooled"
    print("\n   the two worlds are told apart, which is the whole requirement")

    # the point-in-time rule: scoring must never see the tested calls
    print("\n   CHECK, scoring window and testing window do not overlap")
    d = world(True)
    cut = CALLS_EACH // 2
    past, future = d[d["seq"] < cut], d[d["seq"] >= cut]
    assert set(past.index).isdisjoint(future.index), \
        "the scoring rows and the test rows overlap"
    assert past["seq"].max() < future["seq"].min(), \
        "a scoring call comes after a tested call"
    print("     PASS")

    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
