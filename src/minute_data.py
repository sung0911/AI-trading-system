"""
=====================================================================
 minute_data.py : 미국 주식 1분봉 받기 + 저장 (야후 무료 데이터)
=====================================================================
  - 야후 무료 1분봉은 최근 30일까지만, 한 번에 7일씩 → 나눠 받아 이어 붙인다
  - 받은 데이터는 data/cache/us_1m/종목.parquet 에 저장, 다음 실행 때 재사용
  - 시간은 뉴욕 시간, 정규장(9:30~16:00)만
"""
from __future__ import annotations

from datetime import datetime, timedelta
from io import StringIO
from pathlib import Path

import pandas as pd

COLS = ["open", "high", "low", "close", "volume"]


def wiki_symbols(kind: str = "ndx") -> list[str]:
    """위키백과에서 Nasdaq-100(ndx) 또는 S&P 500(sp500) 종목 목록을 읽는다."""
    import requests
    url = {"ndx": "https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies",
           "sp500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"}[kind]
    html = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20).text
    for t in pd.read_html(StringIO(html)):
        for col in ("Ticker", "Symbol"):
            if col in t.columns and len(t) > 90:
                return [s.replace(".", "-") for s in t[col].astype(str)]
    raise RuntimeError("종목 표를 찾지 못했습니다")


def download_minutes(syms: list[str], days: int = 30) -> dict[str, pd.DataFrame]:
    import yfinance as yf
    end = datetime.now()
    start = end - timedelta(days=min(days, 29))          # 야후는 최근 30일까지만 허용
    parts: dict[str, list[pd.DataFrame]] = {s: [] for s in syms}
    s0 = start
    while s0 < end:
        e0 = min(s0 + timedelta(days=7), end)
        print(f"  1분봉 {s0:%m-%d} ~ {e0:%m-%d} 받는 중...")
        raw = yf.download(syms, start=s0, end=e0, interval="1m", auto_adjust=True, group_by="ticker",
                          threads=True, progress=False, prepost=False)
        for s in syms:
            try:
                m = raw[s].rename(columns=str.lower)[COLS].dropna()
            except Exception:  # noqa: BLE001 - 데이터 없는 구간/종목은 건너뜀
                continue
            if len(m):
                parts[s].append(m)
        s0 = e0
    out = {}
    for s, ps in parts.items():
        if ps:
            m = pd.concat(ps)
            m = m[~m.index.duplicated()].sort_index()
            m.index = m.index.tz_convert("America/New_York")
            out[s] = m
    return out


def load_5m(syms: list[str], cache: Path, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """미국 5분봉 (야후 무료는 최근 60일까지). 정규장만, 뉴욕 시간. data/cache/us_5m/종목.parquet 에 저장."""
    import yfinance as yf
    cache.mkdir(parents=True, exist_ok=True)
    missing = syms if refresh else [s for s in syms if not (cache / f"{s}.parquet").exists()]
    for k in range(0, len(missing), 50):                  # 50종목씩 나눠 받기
        part = missing[k:k + 50]
        print(f"  5분봉 받는 중 {k + len(part)}/{len(missing)}")
        raw = yf.download(part, period="60d", interval="5m", auto_adjust=True, group_by="ticker",
                          threads=True, progress=False, prepost=False)
        for s in part:
            try:
                m = raw[s].rename(columns=str.lower)[COLS].dropna()
            except Exception:  # noqa: BLE001 - 데이터 없는 종목은 건너뜀
                continue
            if len(m):
                m.index = m.index.tz_convert("America/New_York")
                m.to_parquet(cache / f"{s}.parquet")
    return {s: pd.read_parquet(cache / f"{s}.parquet") for s in syms if (cache / f"{s}.parquet").exists()}


def load_minutes(syms: list[str], cache: Path, days: int = 30, refresh: bool = False) -> dict[str, pd.DataFrame]:
    """저장본이 있는 종목은 읽고, 없는 종목만 받아서 저장 (refresh면 전부 새로)."""
    cache.mkdir(parents=True, exist_ok=True)
    missing = syms if refresh else [s for s in syms if not (cache / f"{s}.parquet").exists()]
    data = {}
    if missing:
        print(f"  1분봉 새로 받을 종목 {len(missing)}개")
        data = download_minutes(missing, days)
        for s, m in data.items():
            m.to_parquet(cache / f"{s}.parquet")
    for s in syms:
        if s not in data and (cache / f"{s}.parquet").exists():
            data[s] = pd.read_parquet(cache / f"{s}.parquet")
    return data
