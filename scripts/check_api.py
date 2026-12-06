import json
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

URL = "https://api.stocktwits.com/api/2/streams/symbol/{}.json"
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"

ticker = sys.argv[1] if len(sys.argv) > 1 else "MRNA"
req = Request(URL.format(ticker), headers={"User-Agent": UA, "Accept": "application/json"})

try:
    with urlopen(req, timeout=30) as r:
        data = json.loads(r.read().decode())
        messages = data.get("messages") or []
        print(f"200 OK, {len(messages)} messages returned")
        if messages:
            print(f"newest {messages[0].get('created_at')}")
        print("rate limit is clear, safe to start the backfill")
except HTTPError as e:
    print(f"http {e.code}")
    if e.code == 429:
        print("still rate limited, wait longer before restarting")
    elif e.code == 403:
        print("blocked, not a quota issue")
except (URLError, TimeoutError) as e:
    print(f"network error: {type(e).__name__}")