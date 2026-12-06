"""
Usage:
    python depth_probe.py AAPL
    python depth_probe.py AAPL --stop-year 2022
"""
from pathlib import Path
DATA_ROOT = Path(__file__).resolve().parent.parent / "data"

import argparse
import json
import os
from datetime import datetime, timezone

from stocktwits_client import StockTwitsClient


def parse_ts(ts):
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def run_probe(ticker, stop_year=2021, max_jumps=40):
    ticker = ticker.upper()
    out_dir = DATA_ROOT / "probe" / ticker
    os.makedirs(out_dir, exist_ok=True)

    client = StockTwitsClient()

    print(f"Probing depth for {ticker}\n")

    # Step 1: fetch the newest page to establish a starting rate estimate
    data = client.fetch_page(ticker)
    if data is None or not data.get("messages"):
        print("Could not fetch an initial page. Stopping.")
        return

    messages = data["messages"]
    newest = max(messages, key=lambda m: m["id"])
    oldest_in_page = min(messages, key=lambda m: m["id"])

    current_id = oldest_in_page["id"]
    current_ts = parse_ts(oldest_in_page["created_at"])

    id_span = newest["id"] - oldest_in_page["id"]
    time_span_sec = (parse_ts(newest["created_at"]) - current_ts).total_seconds()
    # ids per day, guarding against a too-narrow first page
    rate_per_day = (id_span / time_span_sec) * 86400 if time_span_sec > 0 else 5000

    print(f"Newest message:  {newest['created_at']}")
    print(f"Initial rate estimate: ~{rate_per_day:.0f} IDs/day\n")

    jump_days = 1
    jump_num = 0

    while jump_num < max_jumps:
        jump_num += 1
        id_delta = max(int(rate_per_day * jump_days), 1)
        candidate = max(current_id - id_delta, 1)

        print(f"Jump {jump_num}: trying ~{jump_days} days back (max={candidate}) ...")
        data = client.fetch_page(ticker, max_id=candidate)

        if data is None or not data.get("messages"):
            if jump_days <= 1:
                print("No data at smallest jump size. Reached the edge. Stopping.\n")
                break
            # overshot into empty territory, back off and try a smaller jump
            jump_days = max(jump_days // 2, 1)
            print(f"  empty/failed, backing off to {jump_days} days\n")
            continue

        page_messages = data["messages"]
        got_oldest = min(page_messages, key=lambda m: m["id"])
        got_ts = parse_ts(got_oldest["created_at"])

        # save this probe page for the record
        with open(os.path.join(out_dir, f"probe_{jump_num:03d}.json"), "w") as f:
            json.dump(data, f)

        if got_ts >= current_ts:
            # didn't actually move backward, jump was too small or endpoint looped
            print(f"  no progress ({got_ts.date()}), doubling jump size\n")
            jump_days *= 2
            continue

        print(f"  landed on {got_ts.date()} (id {got_oldest['id']})\n")

        # refine the rate estimate using what we just observed
        actual_time_delta_days = (current_ts - got_ts).total_seconds() / 86400
        actual_id_delta = current_id - got_oldest["id"]
        if actual_time_delta_days > 0:
            rate_per_day = actual_id_delta / actual_time_delta_days

        current_id = got_oldest["id"]
        current_ts = got_ts

        if got_ts.year <= stop_year:
            print(f"Reached year {got_ts.year}, at or past your target of {stop_year}.")
            break

        jump_days *= 2  # accelerate further back each time

    print("--- Summary ---")
    print(f"Ticker:            {ticker}")
    print(f"Furthest reached:  {current_ts.date()}")
    print(f"Requests used:     {jump_num}")
    print(f"Probe pages saved: {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quickly probe how far back StockTwits data reaches")
    parser.add_argument("ticker", help="Ticker symbol, e.g. AAPL")
    parser.add_argument("--stop-year", type=int, default=2021,
                         help="Stop once we land on a message from this year or earlier (default 2021)")
    parser.add_argument("--max-jumps", type=int, default=40,
                         help="Safety cap on number of jump requests (default 40)")
    args = parser.parse_args()

    run_probe(args.ticker, stop_year=args.stop_year, max_jumps=args.max_jumps)