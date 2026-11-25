"""
tests/test_fabio.py : 파비오식 스캘핑 검사
  - 미래 정보 사용 없음: t봉 신호는 t봉까지 자른 데이터로 만들어도 똑같아야 한다
  - 추정 CVD 계산, 5R 익절·손절 계산
"""
import numpy as np
import pandas as pd
import pytest

from src.strategies.fabio import proxy_cvd, run_trades, signals


@pytest.fixture
def minute_df():
    rng = np.random.default_rng(3)
    idx = []
    for d in pd.bdate_range("2026-11-02", periods=3):
        idx += list(pd.date_range(d + pd.Timedelta("9h30min"), periods=390, freq="1min"))
    n = len(idx)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.0015, n)) + 0.02 * np.sin(np.arange(n) / 40))
    opn = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, 0.0008, n)) * close
    vol = rng.integers(1000, 5000, n).astype(float)
    return pd.DataFrame({"open": opn, "high": np.maximum(opn, close) + spread,
                         "low": np.minimum(opn, close) - spread, "close": close, "volume": vol},
                        index=pd.DatetimeIndex(idx))


def test_no_lookahead(minute_df):
    full = signals(minute_df)
    assert full, "합성 데이터에서 신호가 하나도 없음"
    for t, d, stop, g in full[:15]:
        part = [x for x in signals(minute_df.iloc[: t + 1]) if x[0] == t]
        assert part and part[0][1] == d and part[0][2] == pytest.approx(stop) and part[0][3] == g


def test_proxy_cvd():
    idx = pd.date_range("2026-11-02 09:30", periods=3, freq="1min")
    df = pd.DataFrame({"open": [10, 10, 10], "high": [11, 11, 11], "low": [9, 9, 9],
                       "close": [11, 9, 10], "volume": [100, 50, 80]}, index=idx)
    delta, cvd = proxy_cvd(df)
    assert list(delta) == [100, -50, 0]          # 고가 마감 = 전부 매수, 저가 마감 = 전부 매도, 중간 = 0
    assert list(cvd) == [100, 50, 50]


def test_trade_exits_5r_and_stop():
    idx = pd.date_range("2026-11-02 09:30", periods=60, freq="1min")
    c = np.full(60, 100.0)
    c[31:] = 106.0                               # 진입(100) 뒤 위로 → 5R(105)에서 익절
    df = pd.DataFrame({"open": c, "high": c + 0.1, "low": c - 0.1, "close": c, "volume": 1.0}, index=idx)
    tr = run_trades(df, [(30, 1, 99.0, "A")])[0]
    assert tr["reason"] == "tp" and tr["exit"] == pytest.approx(105.0) and tr["r_mult"] == pytest.approx(5)
    assert tr["grade"] == "A"
    tr = run_trades(df, [(30, -1, 101.0, "C")])[0]
    assert tr["reason"] == "stop" and tr["exit"] == pytest.approx(106.0)   # 시가가 손절가 위 → 시가에 손절
