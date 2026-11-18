"""Sends N requests at the same moment to the public pay-band endpoint.  Usage: python load_test.py http://127.0.0.1:8000 100"""
import asyncio
import statistics
import sys
import time

import httpx

BASE = sys.argv[1].rstrip("/")
N = int(sys.argv[2]) if len(sys.argv) > 2 else 100


async def one(c):
    t = time.time()
    try:
        r = await c.post("/v1/payband", json={"role_id": "R003", "prior_experience_years": 4})
        return r.status_code, time.time() - t
    except Exception as e:
        return repr(e)[:30], time.time() - t


async def main():
    async with httpx.AsyncClient(base_url=BASE, timeout=120) as c:
        await c.get("/v1/health")                    # wake the service first
        t0 = time.time()
        res = await asyncio.gather(*[one(c) for _ in range(N)])
        total = time.time() - t0
    lat = sorted(x[1] for x in res)
    codes = {}
    for code, _ in res:
        codes[code] = codes.get(code, 0) + 1
    print(f"{N} requests at once, finished in {total:.1f} s | status counts: {codes}")
    print(f"latency: median {statistics.median(lat):.2f} s, 95th {lat[int(0.95 * len(lat)) - 1]:.2f} s, slowest {lat[-1]:.2f} s")


asyncio.run(main())