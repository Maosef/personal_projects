#!/usr/bin/env python3
"""Poll a vLLM server's /health endpoint until it responds 200 or times out."""

import argparse
import sys
import time
import urllib.error
import urllib.request


def wait_for_server(url: str, timeout: int, interval: int = 5) -> bool:
    health_url = f"{url.rstrip('/')}/health"
    deadline = time.monotonic() + timeout
    attempt = 0

    while time.monotonic() < deadline:
        attempt += 1
        try:
            with urllib.request.urlopen(health_url, timeout=5) as r:
                if r.status == 200:
                    print(f"  [{attempt}] {health_url} → {r.status} OK", flush=True)
                    return True
        except urllib.error.HTTPError as e:
            print(f"  [{attempt}] HTTP {e.code} — still loading ...", flush=True)
        except Exception as e:
            print(f"  [{attempt}] {type(e).__name__} — waiting ...", flush=True)

        time.sleep(interval)

    return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url",     default="http://localhost:8000")
    parser.add_argument("--timeout", type=int, default=360)
    parser.add_argument("--interval", type=int, default=5)
    args = parser.parse_args()

    print(f"Waiting up to {args.timeout}s for {args.url} ...", flush=True)
    if wait_for_server(args.url, args.timeout, args.interval):
        print("Server is ready.")
        sys.exit(0)
    else:
        print(f"ERROR: Server did not become ready within {args.timeout}s.")
        sys.exit(1)
