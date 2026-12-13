"""Download index constituents and daily OHLCV for the five markets.

Universes (current constituents, snapshot at download time -> survivorship bias):
  kospi200  : Naver mobile API  index/KPI200/enrollStocks
  kosdaq150 : KODEX KOSDAQ150 ETF (229200) PDF from wisereport, names mapped to codes via Naver
  sp500     : Wikipedia "List of S&P 500 companies"
  ndx100    : Nasdaq API list-type/nasdaq100
  sox       : Nasdaq GIW index weighting (PHLX Semiconductor, SOX)

Prices:
  Korea : Naver siseJson (split-adjusted OHLCV)
  US    : Yahoo chart API (OHLC adjusted for splits+dividends via adjclose/close)

Usage:  python -m cdexp.data_fetch --markets all --start 20110601 --end 20261211
"""
import argparse
import io
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
UA = {"User-Agent": "Mozilla/5.0"}
MARKETS = ["kospi200", "kosdaq150", "sp500", "ndx100", "sox"]


def _get(url, method="GET", retries=4, **kw):
    for i in range(retries):
        try:
            r = requests.request(method, url, headers=UA, timeout=30, **kw)
            if r.status_code == 200:
                return r
            if r.status_code in (404, 410):
                return r
        except requests.RequestException:
            pass
        time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"failed: {url}")


# ----------------------------------------------------------------------------- universes
def naver_index_members(code):
    out = []
    for p in range(1, 40):
        r = _get(f"https://m.stock.naver.com/api/index/{code}/enrollStocks?page={p}&pageSize=50")
        try:
            d = r.json()
        except ValueError:
            break
        if not d:
            break
        out += [(x["itemCode"], x["stockName"]) for x in d]
    return pd.DataFrame(out, columns=["code", "name"]).drop_duplicates("code")


def uni_kospi200():
    df = naver_index_members("KPI200")
    df["symbol"] = df["code"]
    return df


def uni_kosdaq150():
    html = _get("https://navercomp.wisereport.co.kr/v2/ETF/index.aspx?cmp_cd=229200").content.decode("utf-8", "ignore")
    m = re.search(r"var CU_data = (\{.*?\});", html)
    names = [x["STK_NM_KOR"] for x in json.loads(m.group(1))["grid_data"] if x["ETF_WEIGHT"] is not None]
    allkq = naver_index_members("KOSDAQ")
    name2code = dict(zip(allkq["name"], allkq["code"]))
    norm = lambda s: re.sub(r"[\s\.\-]", "", s).lower()
    name2code_n = {norm(k): v for k, v in name2code.items()}
    rows, miss = [], []
    for n in names:
        c = name2code.get(n) or name2code_n.get(norm(n))
        (rows.append((c, n)) if c else miss.append(n))
    if miss:
        print("[kosdaq150] unmatched names:", miss)
    df = pd.DataFrame(rows, columns=["code", "name"]).drop_duplicates("code")
    df["symbol"] = df["code"]
    return df


def uni_sp500():
    html = _get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies").text
    t = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})[0]
    df = pd.DataFrame({"code": t["Symbol"].astype(str), "name": t["Security"].astype(str)})
    df["symbol"] = df["code"].str.replace(".", "-", regex=False)
    return df


def uni_ndx100():
    d = _get("https://api.nasdaq.com/api/quote/list-type/nasdaq100").json()
    rows = d["data"]["data"]["rows"]
    df = pd.DataFrame([(r["symbol"], r["companyName"]) for r in rows], columns=["code", "name"])
    df["symbol"] = df["code"].str.replace(".", "-", regex=False)
    return df


def uni_sox(trade_date="2026-12-11"):
    r = _get("https://indexes.nasdaqomx.com/Index/WeightingData", method="POST",
             data={"id": "SOX", "tradeDate": f"{trade_date}T00:00:00.000", "timeOfDay": "SOD"})
    rows = r.json()["aaData"]
    df = pd.DataFrame([(x["Symbol"], x["Name"]) for x in rows], columns=["code", "name"])
    df["symbol"] = df["code"].str.replace(".", "-", regex=False)
    return df


UNIVERSE_FN = dict(kospi200=uni_kospi200, kosdaq150=uni_kosdaq150, sp500=uni_sp500, ndx100=uni_ndx100, sox=uni_sox)


# ----------------------------------------------------------------------------- prices
def px_naver(code, start, end):
    r = _get(f"https://api.finance.naver.com/siseJson.naver?symbol={code}&requestType=1"
             f"&startTime={start}&endTime={end}&timeframe=day")
    rows = re.findall(r'\["(\d{8})",\s*([\d\.]+),\s*([\d\.]+),\s*([\d\.]+),\s*([\d\.]+),\s*([\d\.]+)', r.text)
    if not rows:
        return None
    df = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"])
    df[["open", "high", "low", "close", "volume"]] = df[["open", "high", "low", "close", "volume"]].astype(float)
    # Naver reports open/high/low = 0 on days with no trade (trading halt); treat as missing
    df.loc[(df["volume"] <= 0) | (df["open"] <= 0), ["open", "high", "low", "close", "volume"]] = np.nan
    return df.set_index("date")


def px_yahoo(sym, start, end):
    p1 = int(pd.Timestamp(start).timestamp())
    p2 = int((pd.Timestamp(end) + pd.Timedelta(days=1)).timestamp())
    r = _get(f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?period1={p1}&period2={p2}"
             f"&interval=1d&events=div%2Csplit&includeAdjustedClose=true")
    if r.status_code != 200:
        return None
    res = r.json()["chart"]["result"]
    if not res or "timestamp" not in res[0]:
        return None
    res = res[0]
    q = res["indicators"]["quote"][0]
    adj = res["indicators"]["adjclose"][0]["adjclose"]
    idx = pd.to_datetime(res["timestamp"], unit="s").tz_localize("UTC").tz_convert(res["meta"]["exchangeTimezoneName"]).normalize().tz_localize(None)
    df = pd.DataFrame({k: q[k] for k in ["open", "high", "low", "close", "volume"]}, index=idx, dtype=float)
    f = np.asarray(adj, dtype=float) / df["close"].values
    for k in ["open", "high", "low", "close"]:
        df[k] = df[k] * f
    df["volume"] = df["volume"] / f  # keep dollar volume consistent after adjustment
    df.index.name = "date"
    df = df[~df.index.duplicated(keep="last")]
    df.loc[(df["volume"] <= 0) | df["close"].isna(), :] = np.nan
    return df


def fetch_market(market, start, end, sleep=0.15):
    udir = DATA / "universe"
    udir.mkdir(parents=True, exist_ok=True)
    ufile = udir / f"{market}.csv"
    if ufile.exists():
        uni = pd.read_csv(ufile, dtype=str)
    else:
        uni = UNIVERSE_FN[market]()
        uni.to_csv(ufile, index=False)
    print(f"[{market}] {len(uni)} constituents")
    rdir = DATA / "raw" / market
    rdir.mkdir(parents=True, exist_ok=True)
    kr = market in ("kospi200", "kosdaq150")
    fails = []
    for i, row in uni.iterrows():
        f = rdir / f"{row['code']}.csv"
        if f.exists():
            continue
        try:
            df = px_naver(row["symbol"], start, end) if kr else px_yahoo(row["symbol"], start, end)
        except Exception as e:  # noqa
            df = None
            print("  error", row["code"], e)
        if df is None or df.dropna().empty:
            fails.append(row["code"])
            continue
        df.to_csv(f)
        time.sleep(sleep)
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(uni)}", flush=True)
    print(f"[{market}] done; failed: {fails}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--markets", default="all")
    ap.add_argument("--start", default="20110601")
    ap.add_argument("--end", default="20261211")
    a = ap.parse_args()
    ms = MARKETS if a.markets == "all" else a.markets.split(",")
    for m in ms:
        fetch_market(m, a.start, a.end)
