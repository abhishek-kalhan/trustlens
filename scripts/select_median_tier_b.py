import argparse
import csv
from collections import defaultdict

COMPLETE = {"WMT", "BAC", "XOM", "MRNA", "BA"}


def main(path, tiebreak, out, exclude):
    by_sector = defaultdict(list)
    with open(path) as f:
        for r in csv.DictReader(f):
            if r["ticker"] in exclude:
                print(f"excluding {r['ticker']}")
                continue
            by_sector[r["sector"]].append({
                "ticker": r["ticker"],
                "name": r["name"],
                "density": float(r["med_per_weekday"]),
                "stability": float(r["stability"]),
                "sector": r["sector"],
            })

    selected = []
    for sector in sorted(by_sector):
        pool = sorted(by_sector[sector], key=lambda x: (-x["density"], -x["stability"]))
        n = len(pool)
        if n % 2:
            picks = [n // 2]
        else:
            picks = [n // 2 - 1, n // 2]
        chosen = picks[0] if tiebreak == "denser" else picks[-1]

        print(f"{sector}  ({n} tickers)")
        for i, t in enumerate(pool):
            mark = ""
            if i == chosen:
                mark = "  <- median pick"
            elif i in picks:
                mark = "  (other central candidate)"
            done = " [backfill done]" if t["ticker"] in COMPLETE else ""
            print(f"  {i+1:2d}. {t['ticker']:6s} {t['density']:8.0f}/weekday  stab {t['stability']:.2f}{mark}{done}")
        selected.append(pool[chosen])
        print()

    print("selected:")
    for t in selected:
        done = " [already backfilled]" if t["ticker"] in COMPLETE else ""
        print(f"  {t['sector']:24s} {t['ticker']:6s} {t['density']:8.0f}/weekday{done}")

    reuse = [t["ticker"] for t in selected if t["ticker"] in COMPLETE]
    print(f"{len(reuse)} of {len(selected)} already backfilled: {' '.join(reuse) if reuse else 'none'}")
    total = sum(t["density"] for t in selected)
    print(f"combined density {total:.0f}/weekday")

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sector", "ticker", "name", "density", "stability"])
        w.writeheader()
        for t in selected:
            w.writerow(t)
    print(f"written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="selected_tickers.csv")
    parser.add_argument("--tiebreak", choices=["denser", "sparser"], default="sparser",
                        help="for even-sized sectors, which of the two central tickers to take")
    parser.add_argument("--out", default="tier_b_median.csv")
    parser.add_argument("--exclude", default="RIOT",
                        help="comma-separated tickers to drop, defaults to RIOT for the sector-mislabeling exclusion")
    args = parser.parse_args()
    exclude = {t.strip().upper() for t in args.exclude.split(",") if t.strip()}
    main(args.input, args.tiebreak, args.out, exclude)