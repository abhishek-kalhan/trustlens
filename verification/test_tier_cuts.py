"""Regression test for the tier cut generalisation.

Milestone 8. Synthetic data only, so it needs no database and runs anywhere.

What it protects. The robustness sweep declared on 6 September needs author
tiers at counts other than three. The cut rule was generalised to any count.
The one thing that must not change is the registered three tier split, so this
pins it against an independent copy of the original formula, and checks the
general rule actually does what it claims: cuts in order, and each tier holding
its fair share of POSTS rather than of authors.

Usage:
    python verification/test_tier_cuts.py
"""
import sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent/"scripts"))
from aggregate_pit import post_weighted_tier_cuts, post_weighted_cuts
from aggregate import NEUTRAL

fails = []
def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond: fails.append(msg)

def original_tercile_rule(trust, weight):
    """Verbatim copy of the pre-Milestone-8 formula, kept here on purpose so
    the registered split is compared against something this change cannot
    have touched."""
    order = np.argsort(trust, kind="stable")
    t, w = trust[order], weight[order]
    cum = np.cumsum(w); total = cum[-1]
    return (float(t[np.searchsorted(cum, total / 3.0)]),
            float(t[np.searchsorted(cum, 2.0 * total / 3.0)]))

rng = np.random.default_rng(11)
# authors with wildly different post counts, which is the whole reason the cut
# is weighted by posts: prolific authors sit near chance and dominate the mass
N = 4000
trust = rng.beta(2, 2, N)
weight = rng.integers(1, 400, N).astype(float)

print("--- the registered three tier split is unchanged ---")
old_lo, old_hi = original_tercile_rule(trust, weight)
new_lo, new_hi = post_weighted_cuts(trust, weight)
check(old_lo == new_lo and old_hi == new_hi,
      f"wrapper matches the original formula exactly ({new_lo:.6f}, {new_hi:.6f})")
gen = post_weighted_tier_cuts(trust, weight, 3)
check(float(gen[0]) == old_lo and float(gen[1]) == old_hi,
      "the general rule at n_tiers=3 matches the original formula exactly")

print("\n--- the general rule ---")
for n in (2, 3, 4, 5, 10):
    cuts = post_weighted_tier_cuts(trust, weight, n)
    ok_len = len(cuts) == n - 1
    ok_sorted = bool(np.all(np.diff(cuts) >= 0))
    # share of POSTS below the lowest cut should be about 1/n
    share_bot = weight[trust < cuts[0]].sum() / weight.sum()
    share_top = weight[trust > cuts[-1]].sum() / weight.sum()
    ok_share = abs(share_bot - 1/n) < 0.02 and abs(share_top - 1/n) < 0.02
    check(ok_len and ok_sorted and ok_share,
          f"n={n:<3} {len(cuts)} cut(s), in order, bottom {100*share_bot:.1f}% "
          f"and top {100*share_top:.1f}% of posts (target {100/n:.1f}%)")

print("\n--- edge cases ---")
empty = post_weighted_tier_cuts(np.array([]), np.array([]), 5)
check(len(empty) == 4 and np.all(empty == NEUTRAL),
      "no scored authors gives neutral cuts of the right length")
try:
    post_weighted_tier_cuts(trust, weight, 1)
    check(False, "n_tiers=1 should be rejected")
except ValueError:
    check(True, "n_tiers=1 is rejected rather than silently producing no cuts")

# tiers must not overlap: nobody is both top and bottom, at any count
for n in (2, 3, 5, 10):
    cuts = post_weighted_tier_cuts(trust, weight, n)
    overlap = int(((trust > cuts[-1]) & (trust < cuts[0])).sum())
    check(overlap == 0, f"n={n:<3} no author is in both the top and bottom tier")

print("\n" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: {fails}"))
sys.exit(1 if fails else 0)
