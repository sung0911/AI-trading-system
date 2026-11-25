"""
=====================================================================
 crypto_data.py : 바이낸스 코인 1분봉 받기 + 저장 (무료 공개 API, 키 필요 없음)
=====================================================================
  - 바이낸스 1분봉에는 "테이커 매수량"(시장가로 산 양)이 들어 있다
      → 델타 = 시장가 매수량 − 시장가 매도량 = 2 × 테이커매수량 − 전체거래량
      → 주식(추정치)과 달리 CVD를 진짜에 가깝게 만들 수 있다
  - 가격은 USDT 현물 기준 (선물 가격과 거의 같음)
  - 저장 위치: data/cache/crypto_1m/코인.parquet  (시간은 UTC)
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

API = "https://api.binance.com/api/v3"
STABLE = {"USDC", "FDUSD", "TUSD", "USDP", "DAI", "BUSD", "EUR", "USD1", "XUSD", "USDE", "RLUSD", "PYUSD"}


def top_symbols(n: int = 30) -> list[str]:
    """지금 24시간 거래대금(USDT) 상위 n개 코인. 스테이블코인·레버리지 토큰은 뺀다."""
    import requests
    rows = requests.get(f"{API}/ticker/24hr", timeout=20).json()
    rows = [r for r in rows if r["symbol"].endswith("USDT")]
    rows = [r for r in rows if r["symbol"][:-4] not in STABLE
            and not r["symbol"][:-4].endswith(("UP", "DOWN", "BULL", "BEAR"))]
    rows.sort(key=lambda r: float(r["quoteVolume"]), reverse=True)
    return [r["symbol"] for r in rows[:n]]


def fetch_klines(symbol: str, days: int) -> pd.DataFrame:
    import requests
    end = int(datetime.now(timezone.utc).timestamp() * 1000)
    cur = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp() * 1000)
    rows = []
    while cur < end:
        r = requests.get(f"{API}/klines", params={"symbol": symbol, "interval": "1m", "startTime": cur,
                                                  "limit": 1000}, timeout=20)
        r.raise_for_status()
        part = r.json()
        if not part:
            break
        rows += part
        cur = part[-1][0] + 60_000
        time.sleep(0.05)                                  # 요청 제한 배려
    df = pd.DataFrame(rows, columns=["t", "open", "high", "low", "close", "volume", "ct", "quote_volume",
                                     "trades", "taker_buy", "taker_buy_quote", "x"])
    df.index = pd.to_datetime(df["t"], unit="ms", utc=True)
    df = df[["open", "high", "low", "close", "volume", "quote_volume", "taker_buy"]].astype(float)
    df["delta"] = 2 * df["taker_buy"] - df["volume"]      # 시장가 매수 − 시장가 매도
    return df[~df.index.duplicated()].drop(columns="taker_buy")


VISION = "https://data.binance.vision/data/spot/monthly/klines"


def fetch_month(symbol: str, ym: str, cache: Path) -> pd.DataFrame | None:
    """바이낸스 공개 자료실의 월별 1분봉 파일 (예: ym='2024-11'). 없으면 None (그때 상장 전 등).
    받은 건 data/cache/crypto_1m_monthly/코인/2024-11.parquet 에 저장해서 재사용."""
    import io
    import zipfile

    import requests
    p = cache / symbol / f"{ym}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    r = requests.get(f"{VISION}/{symbol}/1m/{symbol}-1m-{ym}.zip", timeout=120)
    if r.status_code != 200:
        return None
    z = zipfile.ZipFile(io.BytesIO(r.content))
    df = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=range(10))
    t = df[0].astype("int64")
    unit = "us" if t.iloc[0] > 1e14 else "ms"             # 2025년부터 파일 시간 단위가 마이크로초
    df.index = pd.to_datetime(t, unit=unit, utc=True)
    df = df.rename(columns={1: "open", 2: "high", 3: "low", 4: "close", 5: "volume", 7: "quote_volume", 9: "taker_buy"})
    df = df[["open", "high", "low", "close", "volume", "quote_volume", "taker_buy"]].astype(float)
    df["delta"] = 2 * df["taker_buy"] - df["volume"]
    df = df[~df.index.duplicated()].drop(columns="taker_buy")
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p)
    return df


def load_crypto(symbols: list[str], cache: Path, days: int = 30, refresh: bool = False) -> dict[str, pd.DataFrame]:
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for i, s in enumerate(symbols, 1):
        p = cache / f"{s}.parquet"
        if p.exists() and not refresh:
            out[s] = pd.read_parquet(p)
            continue
        print(f"  [{i}/{len(symbols)}] {s} 1분봉 {days}일 받는 중...")
        try:
            df = fetch_klines(s, days)
        except Exception as e:  # noqa: BLE001
            print(f"    실패: {e}")
            continue
        df.to_parquet(p)
        out[s] = df
    return out
