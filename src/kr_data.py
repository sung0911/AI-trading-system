"""
=====================================================================
 kr_data.py : 한국 주식(코스피·코스닥) 전 종목 일봉 받기 + 저장 (FinanceDataReader)
=====================================================================
  - 종목 목록: KRX 현재 상장 종목 중 코스피·코스닥 보통주
      (우선주 = 종목코드 끝자리가 0이 아님, 스팩, 코넥스는 제외)
  - ※ 지금 상장된 종목만 있어서, 그동안 상장폐지된 종목은 빠진다 (생존 편향)
  - 저장 위치: data/cache/kr_all/종목코드.parquet  (3일 안에 받은 건 다시 안 받음)
  - 여러 개를 동시에 받아서 빠르게 (기본 6개씩)
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd


def kr_universe() -> pd.DataFrame:
    import FinanceDataReader as fdr
    k = fdr.StockListing("KRX")
    k = k[k["Market"].isin(["KOSPI", "KOSDAQ", "KOSDAQ GLOBAL"])]
    k = k[k["Code"].str.endswith("0")]                     # 우선주 제외
    k = k[~k["Name"].str.contains("스팩")]                  # 스팩 제외
    return k[["Code", "Name", "Market"]].reset_index(drop=True)


def _fetch(code: str, start: str) -> pd.DataFrame:
    import FinanceDataReader as fdr
    for attempt in range(3):
        try:
            d = fdr.DataReader(code, start)
            d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
            return d[(d[["open", "high", "low", "close"]] > 0).all(axis=1)].astype(float)
        except Exception:  # noqa: BLE001
            time.sleep(1 + attempt)
    return pd.DataFrame()


def load_kr_all(codes: list[str], cache: Path, start: str = "2015-01-01", workers: int = 6) -> dict[str, pd.DataFrame]:
    cache.mkdir(parents=True, exist_ok=True)
    fresh = time.time() - 3 * 86400
    todo = [c for c in codes if not ((cache / f"{c}.parquet").exists()
                                     and (cache / f"{c}.parquet").stat().st_mtime > fresh)]
    if todo:
        print(f"  일봉 새로 받을 종목 {len(todo)}개 (동시 {workers}개)...")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_fetch, c, start): c for c in todo}
            for i, f in enumerate(as_completed(futs), 1):
                d = f.result()
                if len(d):
                    d.to_parquet(cache / f"{futs[f]}.parquet")
                if i % 300 == 0:
                    print(f"    {i}/{len(todo)}")
    out = {}
    for c in codes:
        p = cache / f"{c}.parquet"
        if p.exists():
            out[c] = pd.read_parquet(p)
    return out
