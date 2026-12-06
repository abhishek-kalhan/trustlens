"""
sector_trust_feasibility.py

SCRUM-88, step one. Can sector level trust be tested at all on this data?

The idea being tested
----------------------
An author may be reliable about banks and useless about biotech. The current
trust score pools every call an author has ever made across all 38 tickers, so
a person who is genuinely good in one sector has that skill averaged away
against their guesses everywhere else. Scoring each author separately per
sector should recover it.

That is a reasonable idea. It is also the last untested item on the committee's
list. Before building it, two things have to be checked, because either one can
make the whole test meaningless, and they pull in OPPOSITE directions.

The dilemma, written down before the query runs
------------------------------------------------
Splitting one pooled track record into 8 sector records can fail two ways.

  TOO THIN.  The trust score needs a minimum number of calls per author, which
             is 10 in the registered design. Split across 8 sectors, most
             authors will not reach 10 in ANY sector and drop out of scoring
             entirely. The signal then comes from a much smaller crowd, and any
             difference is confounded with the coverage loss instead of being
             about sectors.

  TOO SAME.  If authors already concentrate on one sector, then their sector
             record IS their pooled record, and sector trust is the existing
             trust score with a different label on it. The test would then be
             incapable of showing a difference, whatever the truth is.

There is a narrow band between those where the test is informative: authors
spread across enough sectors for the split to mean something, while still
having enough calls inside a sector to be scored.

**This script measures where the data actually sits.** It fits no model and
produces no result about prediction.

Decision rule, fixed now, before the numbers are seen
------------------------------------------------------
  scored share falls below 0.40          -> the signal is being rebuilt from a
  (currently 0.6413 post-weighted)          much thinner crowd. Do not proceed
                                            without a coverage-matched control
                                            arm, otherwise the comparison is
                                            about coverage and not sectors.

  over 80% of scored calls come from       -> sector trust is the pooled score
  effectively single-sector authors           relabelled. Report that and stop.
  (top sector holds 90%+ of their calls)      It is a real finding about the
                                              platform and it costs a day, not
                                              a week.

  otherwise                                -> build it, per the design in the
                                              doc, pooled evaluation across all
                                              38 tickers.

Why the evaluation must stay pooled, which is the part that is easy to get
wrong
--------------------------------------------------------------------------
The obvious design is to evaluate inside each sector: score authors in Energy,
then test the signal on Energy tickers. **That design cannot work here and must
not be attempted.**

There are 8 sectors holding 3 to 6 tickers each. `power_by_tickers.py` measured
what the interval looks like at small ticker counts: at 6 tickers the 95 percent
interval on an AUC is 0.0985 wide, a half width of 0.049. A sector with 4 or 5
tickers is worse than that. Even a large true effect could not be distinguished
from zero inside one sector.

The correct design keeps all 38 tickers in the evaluation. Only the SCORE
changes: the daily signal for a ticker is built using each author's trust within
THAT TICKER'S sector, rather than their pooled trust. The panel stays 38 tickers
wide, so the measurement has exactly the power the existing tests have, and the
comparison against the registered arm is like for like.

Usage:
    python sector_trust_feasibility.py --self-test
    python sector_trust_feasibility.py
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
OUT = ART / "sector_trust_feasibility.csv"

MIN_CALLS = 10            # the registered scoring threshold
TRAIN_END = "2020-01-01"  # feasibility is judged on the training window only
CONCENTRATED = 0.90       # top sector share at or above this is single-sector

# decision thresholds, fixed above
SCORED_SHARE_FLOOR = 0.40
SINGLE_SECTOR_CEILING = 0.80
CURRENT_SCORED_SHARE = 0.6413    # pooled, min_calls 10, from scored_share.csv


def sector_map():
    """ticker -> sector, from the selection file, falling back to the cache."""
    sel = REPO_ROOT / "selected_tickers.csv"
    if sel.exists():
        t = pd.read_csv(sel)
        if {"ticker", "sector"} <= set(t.columns):
            return dict(zip(t["ticker"], t["sector"]))
    cache = REPO_ROOT / "sector_cache.json"
    raw = json.loads(cache.read_text())
    return {k: (v.get("sector") if isinstance(v, dict) else v)
            for k, v in raw.items()}


def load_calls(db=DB_PATH):
    """One row per call in the training window: author, ticker, date.

    Duplicates are collapsed to one call per author per ticker per day, matching
    the decision made in r5_kakhbod.py. 53.3% of rows are the same author
    posting about the same ticker on the same day, and counting those as
    separate evidence inflates every author's call count. Feasibility measured
    on the inflated count would be wrong in the optimistic direction, which is
    the direction that matters here.
    """
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    df = pd.read_sql_query(
        "SELECT DISTINCT user_id, ticker, post_date FROM message_labels "
        "WHERE post_date < ?", con, params=(TRAIN_END,))
    con.close()
    return df


def analyse(calls, sectors):
    """Everything the decision needs, from one table of calls."""
    calls = calls.copy()
    calls["sector"] = calls["ticker"].map(sectors)
    unmapped = calls["sector"].isna().sum()
    calls = calls[calls["sector"].notna()]

    per_author = calls.groupby("user_id").size().rename("calls_pooled")
    per_pair = (calls.groupby(["user_id", "sector"]).size()
                .rename("calls_sector").reset_index())

    # pooled eligibility, the current design
    elig_pooled = set(per_author[per_author >= MIN_CALLS].index)

    # sector eligibility: an (author, sector) pair with enough calls
    elig_pairs = per_pair[per_pair["calls_sector"] >= MIN_CALLS]
    authors_with_any_sector = set(elig_pairs["user_id"])

    # coverage: share of CALLS made by a scored author, under each scheme
    total_calls = len(calls)
    covered_pooled = calls["user_id"].isin(elig_pooled).sum()
    key = set(map(tuple, elig_pairs[["user_id", "sector"]].to_numpy()))
    covered_sector = sum(
        1 for u, s in zip(calls["user_id"].to_numpy(), calls["sector"].to_numpy())
        if (u, s) in key)

    # concentration: for each pooled-eligible author, what share of their calls
    # sits in their single biggest sector
    top = (per_pair[per_pair["user_id"].isin(elig_pooled)]
           .sort_values("calls_sector", ascending=False)
           .drop_duplicates("user_id")
           .set_index("user_id")["calls_sector"])
    conc = (top / per_author[per_author.index.isin(elig_pooled)]).dropna()
    single = conc[conc >= CONCENTRATED].index
    calls_from_single = calls[calls["user_id"].isin(single)].shape[0]
    covered_calls = max(covered_pooled, 1)

    return dict(
        unmapped_rows=int(unmapped),
        total_calls=int(total_calls),
        authors_total=int(per_author.shape[0]),
        authors_eligible_pooled=len(elig_pooled),
        authors_eligible_any_sector=len(authors_with_any_sector),
        author_sector_pairs_eligible=int(len(elig_pairs)),
        scored_share_pooled=covered_pooled / total_calls,
        scored_share_sector=covered_sector / total_calls,
        median_sectors_per_eligible_author=float(
            per_pair[per_pair["user_id"].isin(elig_pooled)]
            .groupby("user_id").size().median()),
        mean_top_sector_share=float(conc.mean()),
        median_top_sector_share=float(conc.median()),
        single_sector_authors=int(len(single)),
        single_sector_call_share=calls_from_single / covered_calls,
    )


def verdict(r):
    lines = []
    thin = r["scored_share_sector"] < SCORED_SHARE_FLOOR
    same = r["single_sector_call_share"] > SINGLE_SECTOR_CEILING
    if thin:
        lines.append(
            f"TOO THIN. Scored share falls to {r['scored_share_sector']:.3f} "
            f"from {r['scored_share_pooled']:.3f}, below the {SCORED_SHARE_FLOOR} "
            f"floor.\n  Any difference would be confounded with coverage loss. "
            f"A coverage-matched\n  control arm is required before this is "
            f"interpretable.")
    if same:
        lines.append(
            f"TOO SAME. {r['single_sector_call_share']:.1%} of scored calls "
            f"come from authors whose\n  top sector holds "
            f"{CONCENTRATED:.0%}+ of their record. Sector trust would be the "
            f"pooled\n  score relabelled, and the test cannot show a difference "
            f"either way.\n  Report this and stop.")
    if not thin and not same:
        lines.append(
            "PROCEED. Enough authors are spread across sectors for the split to "
            "mean\n  something, and enough survive the call threshold to keep "
            "the signal.\n  Build it with POOLED evaluation across all 38 "
            "tickers.")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()

    if not DB_PATH.exists():
        sys.exit(f"database not found at {DB_PATH}. This script needs "
                 f"message_labels and cannot run off the CSV extracts.")

    sectors = sector_map()
    print(f"sector map: {len(sectors)} tickers, "
          f"{len(set(sectors.values()))} sectors")
    calls = load_calls()
    print(f"training window calls, duplicates collapsed: {len(calls):,}")

    r = analyse(calls, sectors)

    print(f"\n{'=' * 70}")
    print("AUTHOR COVERAGE")
    print(f"{'=' * 70}")
    print(f"  authors in the window                  {r['authors_total']:>10,}")
    print(f"  eligible pooled (>= {MIN_CALLS} calls)          "
          f"{r['authors_eligible_pooled']:>10,}")
    print(f"  eligible in at least one sector        "
          f"{r['authors_eligible_any_sector']:>10,}")
    print(f"  scored (author, sector) pairs          "
          f"{r['author_sector_pairs_eligible']:>10,}")
    print(f"\n  share of CALLS made by a scored author")
    print(f"    pooled, the current design           "
          f"{r['scored_share_pooled']:>10.4f}")
    print(f"    sector split                         "
          f"{r['scored_share_sector']:>10.4f}")
    print(f"    recorded elsewhere for pooled        "
          f"{CURRENT_SCORED_SHARE:>10.4f}   (scored_share.csv)")

    print(f"\n{'=' * 70}")
    print("HOW SPREAD OUT ARE AUTHORS")
    print(f"{'=' * 70}")
    print(f"  median sectors per eligible author     "
          f"{r['median_sectors_per_eligible_author']:>10.1f}")
    print(f"  median share in their top sector       "
          f"{r['median_top_sector_share']:>10.3f}")
    print(f"  authors at {CONCENTRATED:.0%}+ in one sector        "
          f"{r['single_sector_authors']:>10,}")
    print(f"  their share of scored calls            "
          f"{r['single_sector_call_share']:>10.1%}")

    print(f"\n{'=' * 70}")
    print("VERDICT")
    print(f"{'=' * 70}")
    for line in verdict(r):
        print(f"  {line}\n")

    ART.mkdir(exist_ok=True)
    pd.DataFrame([r]).to_csv(OUT, index=False)
    print(f"wrote {OUT}")


def self_test():
    """The decision rule has to fire correctly on data built to trigger each
    branch. Without this the script could print PROCEED on anything.
    """
    sectors = {f"T{i:02d}": f"S{i % 8}" for i in range(38)}
    rng = np.random.default_rng(23)

    def make(n_authors, calls_each, sectors_each):
        """Authors who spread `calls_each` calls over `sectors_each` sectors."""
        rows = []
        secs = sorted(set(sectors.values()))
        tick_by_sec = {}
        for t, s in sectors.items():
            tick_by_sec.setdefault(s, []).append(t)
        for u in range(n_authors):
            chosen = rng.choice(secs, size=sectors_each, replace=False)
            for i in range(calls_each):
                s = chosen[i % sectors_each]
                t = tick_by_sec[s][rng.integers(0, len(tick_by_sec[s]))]
                rows.append((u, t, f"2019-{1 + (i % 12):02d}-{1 + (i % 27):02d}"))
        return pd.DataFrame(rows, columns=["user_id", "ticker", "post_date"])

    # ---- TOO SAME: everyone lives in one sector
    d = make(400, 40, 1)
    r = analyse(d, sectors)
    v = " ".join(verdict(r))
    print(f"   CASE 'too same', every author in a single sector")
    print(f"     single-sector call share {r['single_sector_call_share']:.1%}, "
          f"scored share {r['scored_share_sector']:.3f}")
    print(f"     -> {v.splitlines()[0]}")
    assert "TOO SAME" in v, "failed to flag a population that is all one sector"
    assert "TOO THIN" not in v, "wrongly flagged thin when coverage is full"

    # ---- TOO THIN: spread wide, few calls each, nobody reaches 10 per sector
    d = make(400, 16, 8)
    r = analyse(d, sectors)
    v = " ".join(verdict(r))
    print(f"\n   CASE 'too thin', 16 calls spread over all 8 sectors")
    print(f"     scored share pooled {r['scored_share_pooled']:.3f} -> "
          f"sector {r['scored_share_sector']:.3f}")
    print(f"     -> {v.splitlines()[0]}")
    assert "TOO THIN" in v, \
        "failed to flag a split that drops almost every author from scoring"

    # ---- PROCEED: two sectors, plenty of calls in each
    d = make(400, 60, 2)
    r = analyse(d, sectors)
    v = " ".join(verdict(r))
    print(f"\n   CASE 'proceed', 60 calls over 2 sectors")
    print(f"     scored share {r['scored_share_sector']:.3f}, "
          f"single-sector call share {r['single_sector_call_share']:.1%}")
    print(f"     -> {v.splitlines()[0]}")
    assert "PROCEED" in v, "failed to pass a population the test could work on"

    # ---- the sector-eligible count can never exceed the pooled count
    assert r["authors_eligible_any_sector"] <= r["authors_eligible_pooled"], \
        "more authors qualify after splitting than before, which is impossible"
    print("\n   splitting never increases eligibility: checked")

    print("\n   all three branches fire on data built to trigger them")
    print("\nself-test passed")


if __name__ == "__main__":
    sys.exit(main())
