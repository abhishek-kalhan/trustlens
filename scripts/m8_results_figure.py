#!/usr/bin/env python3
"""Build the one results exhibit the Milestone 8 screencast points at.

Why this exists
---------------
The screencast script says "ON SCREEN: the results table" twice, and there is no
such table. The seven trust constructions are spread across `t1_1_results.csv`,
`t2_results.csv`, `t1_4_results.csv`, `shrinkage_test.csv` and `tier_sweep.csv`,
each with a different schema. The nicest rendering of them is the README, and
the README can no longer be shown on camera for a Milestone 8 video because it
has since been updated with Milestone 9 material.

So this assembles one figure and one CSV, from the existing artifacts, scoped to
what Milestone 8 actually delivered. No new measurement happens here. Every
number is read from a file that already exists.

What it shows
-------------
Each trust construction's out-of-sample AUC with its 95% interval, against the
0.500 line, with the plain crowd underneath for contrast. That one picture
carries both of the beats it is needed for:

  1:10 to 2:05   every trust construction's interval crosses 0.500
  2:50 to 3:20   the plain crowd's interval does not, and sits below it

Design: emphasis, not categorical. The constructions are the context and are
drawn in a de-emphasis gray; the crowd is the one mark that is the point and
carries the single accent hue. Two visual groups, each directly labelled, so
identity never rests on colour alone.

Usage
-----
    python scripts/m8_results_figure.py --self-test
    python scripts/m8_results_figure.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
ART = REPO_ROOT / "artifacts"
OUT_PNG = ART / "m8_trust_constructions.png"
OUT_CSV = ART / "m8_trust_constructions.csv"

# The Milestone 8 slice: three day horizon, test window, 100+ post days.
TARGET = "up_3"
WINDOW = "test"

# Chart chrome, from the project's chosen palette.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
ACCENT = "#2a78d6"      # categorical slot 1, the one mark that is the point
CONTEXT = "#9a9892"     # de-emphasis gray for the constructions

# Display names. The artifacts use short internal labels.
NAMES = {
    "spread (registered)":  "Tercile spread (registered)",
    "cov, rank version":    "Rank covariance, all authors",
    "twosided":             "Two-sided authors only",
    "cov(trust, bullish)":  "Covariance of trust and bullishness",
    "exp weighted - crowd": "Exponential weighting, minus crowd",
    "skill":                "Peirce skill score, two-sided",
}

# The plain crowd on the same slice. Recorded in `RESULT - T1.4 Continuous
# Weighting` and in the README's key results table, both Milestone 8 era.
CROWD = dict(name="Plain crowd, every author counted equally",
             auc=0.4765, lo=0.4594, hi=0.4913, p=0.0005)


def collect():
    """Read the constructions out of the artifacts they already live in."""
    rows = []
    missing = []

    f = ART / "t1_4_results.csv"
    if f.exists():
        d = pd.read_csv(f)
        d = d[(d["target"] == TARGET) & (d["window"] == WINDOW)]
        for _, r in d.iterrows():
            rows.append(dict(signal=r["signal"], auc=r["auc"], lo=r["lo"],
                             hi=r["hi"], p=r["p"], n=r["n"],
                             tickers=r["tickers"], source=f.name))
    else:
        missing.append(f.name)

    f = ART / "t2_results.csv"
    if f.exists():
        d = pd.read_csv(f)
        d = d[(d["target"] == TARGET) & (d["window"] == WINDOW)]
        for _, r in d.iterrows():
            # `control` here is the same registered spread already taken above
            if r["arm"] == "control":
                continue
            rows.append(dict(signal=r["arm"], auc=r["auc"], lo=r["lo"],
                             hi=r["hi"], p=r["p"], n=r["n"],
                             tickers=r["tickers"], source=f.name))
    else:
        missing.append(f.name)

    if missing:
        sys.exit(f"missing artifacts: {', '.join(missing)}")
    if not rows:
        sys.exit(f"no rows at target={TARGET} window={WINDOW}")

    d = pd.DataFrame(rows)
    d["name"] = d["signal"].map(NAMES).fillna(d["signal"])
    d = d.sort_values("auc", ascending=False).reset_index(drop=True)

    # The claim the figure makes. Assert it rather than trust it, because the
    # whole beat rests on every interval containing 0.500.
    crosses = ((d["lo"] <= 0.5) & (d["hi"] >= 0.5))
    assert crosses.all(), (
        "a construction's interval does NOT contain 0.500, so the figure's "
        f"claim is wrong for: {d.loc[~crosses, 'name'].tolist()}")
    assert not (CROWD["lo"] <= 0.5 <= CROWD["hi"]), (
        "the crowd's interval contains 0.500, so the contrast the figure is "
        "built on does not hold")
    return d


def draw(d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(d["name"]) + [CROWD["name"]]
    auc = list(d["auc"]) + [CROWD["auc"]]
    lo = list(d["lo"]) + [CROWD["lo"]]
    hi = list(d["hi"]) + [CROWD["hi"]]
    is_crowd = [False] * len(d) + [True]

    n = len(labels)
    fig, ax = plt.subplots(figsize=(10.5, 0.62 * n + 2.0), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    y = np.arange(n)[::-1]

    # the 0.500 line is the subject of the chart, so it is drawn first and
    # reads as structure rather than as another series
    ax.axvline(0.5, color=INK_2, lw=1.4, zorder=2)
    # offset so the text does not sit on top of the line it names
    ax.text(0.4985, n - 0.28, "0.500, a coin flip", color=INK_2, fontsize=9.5,
            ha="right", va="bottom", fontweight="bold")

    for i, (yy, a, l, h, c) in enumerate(zip(y, auc, lo, hi, is_crowd)):
        col = ACCENT if c else CONTEXT
        ax.plot([l, h], [yy, yy], color=col, lw=2.4, solid_capstyle="round",
                zorder=3)
        ax.plot([a], [yy], "o", color=col, ms=9, zorder=4,
                markeredgecolor=SURFACE, markeredgewidth=2)
        ax.text(h + 0.0035, yy, f"{a:.4f}", va="center", ha="left",
                fontsize=9.5, color=INK if c else INK_2,
                fontweight="bold" if c else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.5, color=INK)
    for t, c in zip(ax.get_yticklabels(), is_crowd):
        if c:
            t.set_fontweight("bold")
            t.set_color(INK)

    ax.set_xlim(0.44, 0.585)
    ax.set_ylim(-0.9, n - 0.1)
    ax.set_xlabel("AUC out of sample, with 95% interval",
                  fontsize=10.5, color=INK_2, labelpad=9)
    ax.xaxis.set_ticks(np.arange(0.45, 0.58, 0.025))
    ax.tick_params(axis="x", colors=MUTED, labelsize=9.5, length=0)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(BASELINE)

    # The "every construction crosses 0.500" point was an annotation with a
    # leader line. It collided with the value labels at every position tried,
    # so it is a subtitle instead: it is a statement about the whole chart
    # rather than about one row, and a subtitle is the honest place for that.
    ax.annotate("the plain crowd:\ninterval clears it, and points the wrong way",
                xy=(CROWD["auc"], y[-1]), xytext=(0.487, y[-1] - 0.72),
                fontsize=9.5, color=ACCENT, ha="center", fontweight="bold",
                arrowprops=dict(arrowstyle="-", color=ACCENT, lw=1))

    ax.set_title("Milestone 8: six trust constructions, tested out of sample",
                 fontsize=14, color=INK, fontweight="bold", loc="left", pad=34)
    ax.text(0, 1.028,
            "Every construction's interval crosses 0.500. The plain crowd's "
            "does not.",
            transform=ax.transAxes, fontsize=10.5, color=INK_2,
            ha="left", va="bottom")
    fig.text(0.005, 0.012,
             f"Three day horizon, days with 100 or more posts, test window "
             f"2020 to 2022. n = {int(d['n'].iloc[0]):,} ticker-days across "
             f"{int(d['tickers'].iloc[0])} tickers. "
             f"Clustered bootstrap over whole tickers.",
             fontsize=8.5, color=MUTED)

    fig.tight_layout(rect=[0, 0.035, 1, 1])
    ART.mkdir(exist_ok=True)
    fig.savefig(OUT_PNG, facecolor=SURFACE)
    print(f"figure written to {OUT_PNG.relative_to(REPO_ROOT)}")


def run():
    d = collect()
    out = d[["name", "auc", "lo", "hi", "p", "n", "tickers", "source"]].copy()
    out = pd.concat([out, pd.DataFrame([dict(
        name=CROWD["name"], auc=CROWD["auc"], lo=CROWD["lo"], hi=CROWD["hi"],
        p=CROWD["p"], n=d["n"].iloc[0], tickers=d["tickers"].iloc[0],
        source="RESULT - T1.4 / README key results")])], ignore_index=True)
    out.to_csv(OUT_CSV, index=False)
    print(f"{len(out)} rows written to {OUT_CSV.relative_to(REPO_ROOT)}\n")
    print(out[["name", "auc", "lo", "hi", "p"]].to_string(index=False))
    print()
    draw(d)


def self_test():
    """Check the two assertions the figure's claim rests on, both ways."""
    print("self-test\n")

    good = pd.DataFrame([dict(name="a", auc=0.52, lo=0.49, hi=0.55),
                         dict(name="b", auc=0.51, lo=0.48, hi=0.54)])
    crosses = ((good["lo"] <= 0.5) & (good["hi"] >= 0.5))
    assert crosses.all()
    print("  1 intervals that contain 0.500 pass the check")

    bad = pd.DataFrame([dict(name="a", auc=0.52, lo=0.505, hi=0.55)])
    crosses = ((bad["lo"] <= 0.5) & (bad["hi"] >= 0.5))
    assert not crosses.all(), (
        "an interval clear of 0.500 was NOT caught, so the check cannot "
        "detect a construction that actually worked")
    print("  2 an interval clear of 0.500 is caught, so the check has teeth")

    assert not (CROWD["lo"] <= 0.5 <= CROWD["hi"]), \
        "the crowd's stored interval contains 0.500"
    assert CROWD["hi"] < 0.5, \
        "the crowd's interval should sit entirely BELOW 0.500"
    print(f"  3 the crowd's interval [{CROWD['lo']}, {CROWD['hi']}] sits "
          f"entirely below 0.500")

    # the figure must never silently draw a different slice than it claims
    assert TARGET == "up_3" and WINDOW == "test", \
        "the figure's caption says three day, test window. Change both together"
    print("  4 the slice constants match the caption")

    print("\nself-test passed")


def main():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    self_test() if a.self_test else run()


if __name__ == "__main__":
    main()
