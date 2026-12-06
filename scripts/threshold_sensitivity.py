import argparse
import csv
import json

OTC = {"PNK", "OTC", "OTCB", "OTCQ", "OQB", "OQX", "OID", "OEM", "PINX", "GREY"}


def load(universe, cache_path):
    cache = json.load(open(cache_path))
    rows = []
    with open(universe) as f:
        for r in csv.DictReader(f):
            meta = cache.get(r["ticker"], {})
            med = float(r["med_per_weekday"])
            rows.append({
                "ticker": r["ticker"],
                "med": med,
                "worst": float(r["worst_quarter"]),
                "stability": float(r["worst_quarter"]) / med if med else 0.0,
                "sector": meta.get("sector"),
                "quote_type": meta.get("quote_type"),
                "exchange": (meta.get("exchange") or "").upper(),
                "cap": meta.get("market_cap"),
                "name": meta.get("name"),
            })
    return rows


def eligible(rows):
    out = []
    for r in rows:
        if not r["sector"] or r["quote_type"] != "EQUITY":
            continue
        if r["exchange"] in OTC:
            continue
        out.append(r)
    return out


def distribution(rows, out):
    vals = sorted(r["stability"] for r in rows)
    n = len(vals)
    print(f"stability ratio across {n} equity tickers")
    print("  min {:.3f}  p10 {:.3f}  p25 {:.3f}  median {:.3f}  p75 {:.3f}  max {:.3f}".format(
        vals[0], vals[n // 10], vals[n // 4], vals[n // 2], vals[3 * n // 4], vals[-1]))

    print("histogram, bin width 0.05")
    bins = {}
    for v in vals:
        b = min(int(v / 0.05), 19)
        bins[b] = bins.get(b, 0) + 1
    for b in range(20):
        lo = b * 0.05
        c = bins.get(b, 0)
        bar = "#" * c
        print(f"  {lo:.2f}-{lo + 0.05:.2f} {c:4d} {bar}")

    print("largest gaps in the sorted ratios, a real gap would justify a cut point")
    gaps = []
    for i in range(1, n):
        gaps.append((vals[i] - vals[i - 1], vals[i - 1], vals[i]))
    gaps.sort(reverse=True)
    for g, a, b in gaps[:8]:
        print(f"  gap {g:.4f} between {a:.3f} and {b:.3f}")

    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ticker", "sector", "med_per_weekday", "worst_quarter", "stability", "market_cap"])
        for r in sorted(rows, key=lambda x: x["stability"]):
            w.writerow([r["ticker"], r["sector"], r["med"], r["worst"],
                        round(r["stability"], 4), r["cap"]])
    print(f"full ratio table written to {out}")


def sweep(rows, caps, stabs, min_pool, out):
    print(f"sensitivity, sector pool minimum {min_pool}")
    header = "  cap".ljust(10) + "".join(f"stab {s:.2f}".rjust(14) for s in stabs)
    print(header)

    table = []
    for cap in caps:
        cells = []
        for st in stabs:
            keep = [r for r in rows
                    if r["stability"] >= st and r["cap"] and r["cap"] >= cap]
            pools = {}
            for r in keep:
                pools.setdefault(r["sector"], []).append(r)
            ok = {s: v for s, v in pools.items() if len(v) >= min_pool}
            cells.append((len(keep), len(ok), sum(len(v) for v in ok.values())))
            table.append({
                "min_cap_bn": cap / 1e9, "min_stability": st,
                "eligible": len(keep), "sectors": len(ok),
                "in_sectors": sum(len(v) for v in ok.values()),
                "sector_names": " ".join(sorted(ok)),
            })
        label = f"{cap / 1e9:.0f}B".ljust(10)
        print(label + "".join(f"{c[0]:3d}t {c[1]}s {c[2]:3d}".rjust(14) for c in cells))

    print("cell format: eligible tickers, sectors clearing the pool minimum, tickers inside those sectors")

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
        w.writeheader()
        for row in table:
            w.writerow(row)
    print(f"sweep written to {out}")


def sector_detail(rows, cap, stab, min_pool):
    keep = [r for r in rows if r["stability"] >= stab and r["cap"] and r["cap"] >= cap]
    pools = {}
    for r in keep:
        pools.setdefault(r["sector"], []).append(r)
    print(f"sector pools at cap {cap / 1e9:.0f}B and stability {stab}")
    for s in sorted(pools, key=lambda k: -len(pools[k])):
        v = sorted(pools[s], key=lambda x: -x["med"])
        mark = "" if len(v) >= min_pool else "  below pool minimum"
        names = " ".join(x["ticker"] for x in v[:12])
        print(f"  {s:24s} {len(v):3d}{mark}")
        print(f"      {names}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", default="universe_r10.csv")
    parser.add_argument("--cache", default="sector_cache.json")
    parser.add_argument("--dist-out", default="stability_distribution.csv")
    parser.add_argument("--sweep-out", default="threshold_sensitivity.csv")
    parser.add_argument("--min-pool", type=int, default=3)
    parser.add_argument("--detail-cap", type=float, default=2e9)
    parser.add_argument("--detail-stab", type=float, default=0.3)
    args = parser.parse_args()

    rows = eligible(load(args.universe, args.cache))
    print(f"{len(rows)} tickers after equity and exchange filters")

    distribution(rows, args.dist_out)
    sweep(rows, [1e9, 2e9, 5e9, 1e10], [0.20, 0.25, 0.30, 0.35, 0.40, 0.50],
          args.min_pool, args.sweep_out)
    sector_detail(rows, args.detail_cap, args.detail_stab, args.min_pool)