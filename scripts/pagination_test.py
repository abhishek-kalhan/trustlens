"""
Backward pagination depth test.
"""
from pathlib import Path
DATA_ROOT = Path(__file__).resolve().parent.parent / "data"

import argparse
import json
import os
import sys
from datetime import datetime

from stocktwits_client import StockTwitsClient


def run_pagination_test(ticker, max_pages=500):
    ticker = ticker.upper()
    out_dir = DATA_ROOT / "raw" / ticker
    os.makedirs(out_dir, exist_ok=True)

    client = StockTwitsClient()

    seen_ids = set()
    oldest_id = None
    oldest_ts = None
    newest_ts = None
    total_messages = 0
    page_num = 0
    stop_reason = None

    print(f"Starting pagination test for {ticker}\n")

    while page_num < max_pages:
        page_num += 1
        print(f"Page {page_num} (max={oldest_id}) ...")

        data = client.fetch_page(ticker, max_id=oldest_id)

        if data is None:
            stop_reason = "request failed after retries"
            break

        messages = data.get("messages", [])

        if not messages:
            stop_reason = "empty page (no more messages)"
            break

        # Save raw page for later parsing / reuse
        page_path = os.path.join(out_dir, f"page_{page_num:05d}.json")
        with open(page_path, "w") as f:
            json.dump(data, f)

        # Track new vs repeated IDs. If a page is all IDs we've already
        # seen, the API is looping and we should stop.
        new_ids = [m["id"] for m in messages if m["id"] not in seen_ids]
        if not new_ids:
            stop_reason = "page repeated (no new message IDs)"
            break

        for m in messages:
            seen_ids.add(m["id"])

        total_messages += len(new_ids)

        page_oldest = min(messages, key=lambda m: m["id"])
        page_newest = max(messages, key=lambda m: m["id"])

        if newest_ts is None:
            newest_ts = page_newest["created_at"]

        # Detect timestamps that stopped moving backward (another loop signal)
        if oldest_ts is not None and page_oldest["created_at"] >= oldest_ts:
            stop_reason = "timestamps stopped decreasing"
            break

        oldest_id = page_oldest["id"]
        oldest_ts = page_oldest["created_at"]

        print(f"  {len(new_ids)} new messages, oldest so far: {oldest_ts}")

    else:
        stop_reason = f"hit max_pages limit ({max_pages})"

    print("\n--- Summary ---")
    print(f"Ticker:          {ticker}")
    print(f"Pages fetched:   {page_num}")
    print(f"Total messages:  {total_messages}")
    print(f"Newest message:  {newest_ts}")
    print(f"Oldest message:  {oldest_ts}")
    print(f"Stopped because: {stop_reason}")
    print(f"Raw pages saved to: {out_dir}/")

    if oldest_ts:
        try:
            oldest_dt = datetime.fromisoformat(oldest_ts.replace("Z", "+00:00"))
            print(f"\n=> Reaches back to {oldest_dt.date()}")
            if oldest_dt.year <= 2022:
                print("=> Overlaps with the JQD archive already. Good sanity check.")
            elif oldest_dt.year <= 2025:
                print("=> Reaches into your 2023-2026 gap. This is useful data.")
            else:
                print("=> Only covers very recent messages. Gap remains open.")
        except ValueError:
            pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Test backward pagination depth on StockTwits")
    parser.add_argument("ticker", help="Ticker symbol, e.g. AAPL")
    parser.add_argument("--max-pages", type=int, default=500,
                         help="Safety cap on number of pages to fetch (default 500)")
    args = parser.parse_args()

    run_pagination_test(args.ticker, max_pages=args.max_pages)