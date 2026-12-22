#!/usr/bin/env python3
"""
S&P 500 daily close downloader for the semi-Markov NIG asset-allocation paper.

Primary: Sina Finance US index endpoint (native from China, reliable),
         returns S&P 500 (.INX) daily OHLC 2004-01-02 -> present.
Fallback: Eastmoney US index (secid=100.SPX) for a longer 1990+ range.

Output: data/sp500_daily.csv  (date,close), sorted ascending.
"""
import time, json, csv, os, re, sys
import requests

OUT = "/home/xiaoping/Regime Aging and Tail Crashes/data/sp500_daily.csv"
UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")


def sina_spx():
    s = requests.Session(); s.trust_env = False
    h = {"User-Agent": UA, "Referer": "https://finance.sina.com.cn/"}
    url = ("https://stock.finance.sina.com.cn/usstock/api/jsonp.php/"
           "IO.XSRV2.CallbackList/US_MinKService.getDailyK")
    for attempt in range(6):
        try:
            r = s.get(url, params={"symbol": ".INX"}, headers=h, timeout=50)
            if r.status_code == 200:
                m = re.search(r"CallbackList\((.*)\)", r.text, re.S)
                data = json.loads(m.group(1))
                rows = [(d["d"], d["c"]) for d in data]
                print(f"  sina OK: {len(rows)} rows")
                return rows
        except Exception as e:
            print(f"  sina attempt {attempt+1}: {type(e).__name__}")
        time.sleep(5)
    return None


def eastmoney_spx():
    s = requests.Session(); s.trust_env = False
    url = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    p = {"secid": "100.SPX", "fields1": "f1,f2,f3,f4,f5,f6",
         "fields2": "f51,f52,f53,f54,f55,f56", "klt": "101", "fqt": "1",
         "beg": "19900101", "end": "20251231", "lmt": "20000"}
    h = {"User-Agent": UA, "Referer": "https://quote.eastmoney.com/"}
    for attempt in range(10):
        try:
            r = s.get(url, params=p, headers=h, timeout=30)
            if r.status_code == 200:
                d = r.json()
                if d.get("data") and d["data"].get("klines"):
                    kl = d["data"]["klines"]
                    rows = [(ln.split(",")[0], ln.split(",")[2]) for ln in kl]
                    print(f"  eastmoney OK: {len(rows)} rows")
                    return rows
        except Exception as e:
            print(f"  eastmoney attempt {attempt+1}: {type(e).__name__}")
        time.sleep(12 + attempt * 4)
    return None


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    rows = None
    print("[1] trying Sina S&P 500 ...")
    rows = sina_spx()
    if not rows:
        print("[2] Sina failed; trying Eastmoney ...")
        rows = eastmoney_spx()
    if not rows:
        print("ALL SOURCES FAILED.")
        sys.exit(1)
    rows.sort()
    seen, out = set(), []
    for d, c in rows:
        if d not in seen:
            seen.add(d); out.append((d, c))
    with open(OUT, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["date", "close"]); w.writerows(out)
    print(f"written {len(out)} rows to {OUT}")
    print(f"first={out[0]} last={out[-1]}")


if __name__ == "__main__":
    main()
