#!/usr/bin/env python3
"""
Download S&P 500 daily close (1990-01-01 -> 2025-12-31) for the
semi-Markov NIG asset-allocation paper.

Data source priority (all reachable natively from China, no proxy):
  1. Eastmoney US index endpoint (secid=100.SPX)  -> primary
  2. Stooq CSV                                    -> fallback
  3. FRED SP500                                    -> last resort

Output: data/sp500_daily.csv  (columns: date, close)
"""
import time
import sys
import json
import urllib.request

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36")


def fetch_eastmoney_spx(beg="19900101", end="20251231", max_retries=8):
    url = (
        "https://push2his.eastmoney.com/api/qt/stock/kline/get"
        "?secid=100.SPX"
        "&fields1=f1,f2,f3,f4,f5,f6"
        "&fields2=f51,f52,f53,f54,f55,f56"
        "&klt=101&fqt=1"
        "&beg=%s&end=%s&lmt=20000" % (beg, end)
    )
    for attempt in range(max_retries):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": UA,
                "Referer": "https://quote.eastmoney.com/",
            })
            with urllib.request.urlopen(req, timeout=25) as r:
                raw = r.read().decode()
            d = json.loads(raw)
            if d.get("data") and d["data"].get("klines"):
                return d["data"]["klines"], d["data"].get("name")
            time.sleep(3)
        except Exception as e:  # noqa: BLE001
            print(f"  eastmoney attempt {attempt+1}: {type(e).__name__} {e}")
            time.sleep(3 + attempt)
    return None, None


def fetch_stooq_spx():
    url = "https://stooq.com/q/d/l/?s=^spx&d1=19900101&d2=20251231&i=d"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=25) as r:
            return r.read().decode()
    except Exception as e:  # noqa: BLE001
        print(f"  stooq: {type(e).__name__} {e}")
        return None


def main():
    out = "/home/xiaoping/Regime Aging and Tail Crashes/data/sp500_daily.csv"
    print("[1] trying Eastmoney S&P 500 index ...")
    klines, name = fetch_eastmoney_spx()
    rows = []
    if klines:
        print(f"  got {len(klines)} klines (name={name})")
        for line in klines:
            parts = line.split(",")   # date,open,close,high,low,vol,amt,...
            rows.append((parts[0], parts[2]))
    else:
        print("[2] Eastmoney failed, trying Stooq ...")
        csv = fetch_stooq_spx()
        if csv:
            lines = csv.strip().split("\n")[1:]  # skip header
            rows = [(ln.split(",")[0], ln.split(",")[4]) for ln in lines if ln]
            print(f"  stooq got {len(rows)} rows")
        else:
            print("[3] Stooq failed too. Check network / proxy.")
            sys.exit(1)

    rows.sort()
    with open(out, "w") as f:
        f.write("date,close\n")
        for d, c in rows:
            f.write(f"{d},{c}\n")
    print(f"  wrote {len(rows)} rows to {out}")
    print(f"  first: {rows[0]}, last: {rows[-1]}")


if __name__ == "__main__":
    main()
