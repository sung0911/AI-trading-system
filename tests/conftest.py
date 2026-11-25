"""
=====================================================================
 tests/conftest.py : 테스트들이 같이 쓰는 "준비물" 모음
=====================================================================
테스트는 실제 주가가 아니라 "일부러 만든 가짜 주가(합성 데이터)"로 한다.
  → 정답을 미리 알고 있는 모양을 만들어 두고, 프로그램이 정답대로 반응하는지 확인하기 위해.

  path_from_points : 꼭짓점 몇 개로 종가 흐름을 만든다  예) [(0, 100), (10, 100), (30, 112)]
  make_ohlc        : 종가로 시가·고가·저가·거래량까지 채운 일봉 표를 만든다

  pytest가 이 파일을 자동으로 읽는다. (@pytest.fixture = 테스트 함수에 자동으로 넣어주는 준비물)
"""
import numpy as np
import pandas as pd


def path_from_points(points: list[tuple[int, float]]) -> np.ndarray:
    """(봉 번호, 종가) 꼭짓점을 직선으로 이은 종가 배열."""
    xs, ys = zip(*points)
    return np.interp(np.arange(xs[-1] + 1), xs, ys)


def make_ohlc(closes, spread: float = 0.005, start: str = "2020-01-01") -> pd.DataFrame:
    closes = np.asarray(closes, dtype=float)
    opens = np.r_[closes[0], closes[:-1]]
    high = np.maximum(opens, closes) * (1 + spread)
    low = np.minimum(opens, closes) * (1 - spread)
    idx = pd.bdate_range(start, periods=len(closes))
    return pd.DataFrame({"open": opens, "high": high, "low": low, "close": closes,
                         "volume": 1_000_000.0}, index=idx)
