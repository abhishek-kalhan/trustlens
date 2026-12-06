"""
Shared client for the public StockTwits stream endpoint.

Endpoint used: https://api.stocktwits.com/api/2/streams/symbol/{ticker}.json
"""

import time
import requests

BASE_URL = "https://api.stocktwits.com/api/2/streams/symbol/{ticker}.json"

DEFAULT_DELAY = 2.0

MAX_RETRIES = 5


class StockTwitsClient:
    def __init__(self, delay=DEFAULT_DELAY):
        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "research-collector/1.0 (academic capstone project)"
        })

    def fetch_page(self, ticker, max_id=None):
        """
        Fetch one page of messages for a ticker.
        If max_id is given, fetches messages older than that message ID
        (this is how backward pagination works on this endpoint).

        Returns the parsed JSON dict, or None if the request ultimately
        failed after retries.
        """
        url = BASE_URL.format(ticker=ticker)
        params = {}
        if max_id is not None:
            params["max"] = max_id

        backoff = self.delay
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                resp = self.session.get(url, params=params, timeout=15)
            except requests.RequestException as e:
                print(f"  [request error] {e} (attempt {attempt}/{MAX_RETRIES})")
                time.sleep(backoff)
                backoff *= 2
                continue

            if resp.status_code == 200:
                time.sleep(self.delay)  # always pace ourselves, even on success
                return resp.json()

            if resp.status_code == 429:
                print(f"  [rate limited] backing off {backoff:.0f}s "
                      f"(attempt {attempt}/{MAX_RETRIES})")
                time.sleep(backoff)
                backoff *= 2
                continue

            if resp.status_code == 404:
                print(f"  [404] ticker {ticker} not found or no more pages")
                return None

            print(f"  [http {resp.status_code}] {resp.text[:200]}")
            time.sleep(backoff)
            backoff *= 2

        print(f"  [giving up] {ticker} after {MAX_RETRIES} attempts")
        return None