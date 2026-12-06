import argparse
import csv
import json
import os
import time

import yfinance as yf


def load_universe(path):
    rows = []
    with open(path) as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        coverage_format = "med_posts" in cols
        if coverage_format:
            print("reading coverage universe, density is med_posts and "
                  "stability is worst_coverage")
        for r in reader:
            if coverage_format:
                med = float(r["med_posts"])
                worst_cov = float(r["worst_coverage"])
                rows.append({
                    "ticker": r["ticker"],
                    "med_per_weekday": med,
                    "worst_quarter": worst_cov * med,
                    "stability": worst_cov,
                    "scored_share": float(r["scored_share"]),
                    "scored_authors": float(r["med_scored_authors"]),
                    "posts": int(float(r["med_posts"])),
                    "authors": int(float(r["med_scored_authors"])),
                })
            else:
                med = float(r["med_per_weekday"])
                worst = float(r["worst_quarter"])
                rows.append({
                    "ticker": r["ticker"],
                    "med_per_weekday": med,
                    "worst_quarter": worst,
                    "stability": worst / med if med else 0.0,
                    "scored_share": None,
                    "scored_authors": None,
                    "posts": int(r["posts"]),
                    "authors": int(r["authors"]),
                })
    return rows


def lookup_sectors(tickers, cache_path, pause, refetch=False):
    cache = {}
    if os.path.exists(cache_path):
        cache = json.load(open(cache_path))

    def incomplete(t):
        m = cache.get(t)
        if m is None:
            return True
        if not refetch:
            return False
        return m.get("quote_type") == "EQUITY" and not m.get("market_cap")

    todo = [t for t in tickers if incomplete(t)]
    print(f"{len(cache)} cached, {len(todo)} to look up")

    fails = 0
    for i, t in enumerate(todo, 1):
        try:
            tk = yf.Ticker(t)
            info = tk.info
            cap = info.get("marketCap")
            if not cap:
                try:
                    cap = tk.fast_info.get("marketCap")
                except Exception:
                    cap = None
            cache[t] = {
                "sector": info.get("sector"),
                "industry": info.get("industry"),
                "name": info.get("shortName"),
                "quote_type": info.get("quoteType"),
                "exchange": info.get("exchange"),
                "market_cap": cap,
            }
            if cache[t]["quote_type"] == "EQUITY" and not cache[t]["market_cap"]:
                fails += 1
            else:
                fails = 0
        except Exception as e:
            cache[t] = {"sector": None, "industry": None, "name": None,
                        "quote_type": None, "exchange": None, "market_cap": None,
                        "error": type(e).__name__}
            fails += 1

        if fails >= 3:
            print(f"  {fails} incomplete responses in a row, pausing 60s")
            json.dump(cache, open(cache_path, "w"))
            time.sleep(60)
            fails = 0

        if i % 25 == 0:
            json.dump(cache, open(cache_path, "w"))
            print(f"  {i}/{len(todo)}")
        time.sleep(pause)

    json.dump(cache, open(cache_path, "w"))
    return cache


def select(rows, cache, per_sector, min_sector_pool, min_stability, min_cap, out, exclude=None):
    exclude = exclude or set()
    tradeable, dropped, unstable, otc, small, nocap, excluded = [], [], [], [], [], [], []
    for r in rows:
        if r["ticker"] in exclude:
            excluded.append(r["ticker"])
            continue

        meta = cache.get(r["ticker"], {})
        sector = meta.get("sector")
        qt = meta.get("quote_type")
        exch = (meta.get("exchange") or "").upper()
        cap = meta.get("market_cap")

        if not sector or qt != "EQUITY":
            dropped.append((r["ticker"], qt or "no data", sector or "none"))
            continue
        if exch in ("PNK", "OTC", "OTCB", "OTCQ", "OQB", "OQX", "OID", "OEM", "PINX", "GREY"):
            otc.append((r["ticker"], exch, meta.get("name")))
            continue
        if min_cap and not cap:
            nocap.append((r["ticker"], meta.get("name")))
            continue
        if min_cap and cap < min_cap:
            small.append((r["ticker"], cap, meta.get("name")))
            continue

        ratio = r.get("stability", 0.0)
        if ratio < min_stability:
            unstable.append((r["ticker"], r["med_per_weekday"], r["worst_quarter"], ratio))
            continue

        r["sector"] = sector
        r["name"] = meta.get("name")
        r["market_cap"] = cap
        tradeable.append(r)

    if excluded:
        print(f"{len(excluded)} dropped, manually excluded")
        for t in excluded:
            print(f"  {t:8s} manual exclusion (see --exclude)")

    print(f"{len(dropped)} dropped, not equity or no sector")
    for t, qt, s in dropped[:12]:
        print(f"  {t:8s} {qt:12s} {s}")

    print(f"{len(otc)} dropped, trading over the counter")
    for t, e, nm in otc[:12]:
        print(f"  {t:8s} {e:6s} {nm}")

    if min_cap:
        if nocap:
            print(f"{len(nocap)} EXCLUDED WITH NO CAP DATA, likely rate limited, rerun with --refetch")
            for t, nm in nocap[:25]:
                print(f"  {t:8s} {nm}")
        print(f"{len(small)} dropped, market cap below {min_cap / 1e9:.1f}B")
        small.sort(key=lambda x: x[1] or 0)
        for t, c, nm in small[:20]:
            print(f"  {t:8s} {c / 1e9:6.2f}B  {nm}")

    print(f"{len(unstable)} dropped, quarterly volume below stability floor of {min_stability}")
    unstable.sort(key=lambda x: x[3])
    for t, med, worst, ratio in unstable[:20]:
        print(f"  {t:8s} med {med:7.0f}  worst {worst:6.0f}  ratio {ratio:.3f}")

    print(f"{len(tradeable)} tickers remain")

    exchanges = {}
    for r in tradeable:
        e = (cache.get(r["ticker"], {}).get("exchange") or "?").upper()
        exchanges.setdefault(e, []).append(r["ticker"])
    print("exchanges among survivors, check for anything not a major venue")
    for e in sorted(exchanges, key=lambda k: -len(exchanges[k])):
        sample = " ".join(exchanges[e][:6])
        print(f"  {e:6s} {len(exchanges[e]):3d}  {sample}")

    seen, deduped, dupes = {}, [], []
    for r in sorted(tradeable, key=lambda x: -x["med_per_weekday"]):
        key = (r.get("name") or r["ticker"]).lower().strip()
        if key in seen:
            dupes.append((r["ticker"], seen[key], r.get("name")))
            continue
        seen[key] = r["ticker"]
        deduped.append(r)
    if dupes:
        print(f"{len(dupes)} dropped, second share class of a company already included")
        for t, kept, nm in dupes:
            print(f"  {t:8s} duplicate of {kept:8s} {nm}")
    tradeable = deduped

    by_sector = {}
    for r in tradeable:
        by_sector.setdefault(r["sector"], []).append(r)

    print("sector pools")
    for s in sorted(by_sector, key=lambda k: -len(by_sector[k])):
        print(f"  {s:34s} {len(by_sector[s]):4d}")

    selected = []
    for s, pool in sorted(by_sector.items()):
        if len(pool) < min_sector_pool:
            print(f"skipping {s}, only {len(pool)} tickers clear the floor")
            continue
        pool.sort(key=lambda r: -r["med_per_weekday"])
        n = min(per_sector, len(pool))
        if n == 1:
            idx = [0]
        else:
            idx = sorted({round(i * (len(pool) - 1) / (n - 1)) for i in range(n)})
        for pos, i in enumerate(idx):
            r = dict(pool[i])
            r["arm"] = f"{pos + 1}/{len(idx)}"
            r["pool_size"] = len(pool)
            r["pool_rank"] = i + 1
            selected.append(r)

    sectors = len({r["sector"] for r in selected})
    print(f"selected {len(selected)} tickers across {sectors} sectors")
    cur = None
    for r in selected:
        if r["sector"] != cur:
            cur = r["sector"]
            print(f" {cur}  (pool of {r['pool_size']})")
        cap = r.get("market_cap")
        cs = f"{cap / 1e9:7.1f}B" if cap else "      ?"
        sh = r.get("scored_share")
        shs = f"share {sh:.2f}  " if sh is not None else ""
        print(f"  {r['arm']:6s} {r['ticker']:8s} med {r['med_per_weekday']:7.0f}  "
              f"{shs}stab {r['stability']:.2f}  cap {cs}  "
              f"rank {r['pool_rank']:2d}/{r['pool_size']:2d}  {r['name']}")

    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "sector", "arm", "ticker", "name", "med_per_weekday", "worst_quarter",
            "stability", "scored_share", "market_cap", "posts", "authors",
            "pool_rank", "pool_size"], extrasaction="ignore")
        w.writeheader()
        for r in selected:
            w.writerow({k: r[k] for k in w.fieldnames})
    print(f"written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--universe", default="ticker_universe.csv")
    parser.add_argument("--cache", default="sector_cache.json")
    parser.add_argument("--out", default="selected_tickers.csv")
    parser.add_argument("--per-sector", type=int, default=3)
    parser.add_argument("--min-sector-pool", type=int, default=6)
    parser.add_argument("--min-stability", type=float, default=0.4)
    parser.add_argument("--min-cap", type=float, default=2e9)
    parser.add_argument("--pause", type=float, default=0.4)
    parser.add_argument("--refetch", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--exclude", default="",
                        help="comma-separated tickers to drop before selection, "
                             "e.g. RIOT for the sector-mislabeling exclusion")
    args = parser.parse_args()

    rows = load_universe(args.universe)
    if args.limit:
        rows = rows[:args.limit]
    print(f"{len(rows)} tickers in universe")

    exclude_set = {t.strip().upper() for t in args.exclude.split(",") if t.strip()}

    cache = lookup_sectors([r["ticker"] for r in rows], args.cache,
                           args.pause, args.refetch)
    select(rows, cache, args.per_sector, args.min_sector_pool,
           args.min_stability, args.min_cap, args.out, exclude=exclude_set)