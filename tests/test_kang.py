"""
tests/test_kang.py : 강이사 상한가 다음날 단타 — 신호 조건과 청산 계산 검사
"""
import numpy as np
import pandas as pd
import pytest

from src.strategies.kang import next_day_trade, signals


def make(closes, last_high=None, last_low=None, value=1e6):
    closes = np.asarray(closes, float)
    idx = pd.bdate_range("2020-01-01", periods=len(closes))
    df = pd.DataFrame({"open": closes, "high": closes * 1.01, "low": closes * 0.99, "close": closes,
                       "volume": value}, index=idx)
    if last_high is not None:
        df.iloc[-1, df.columns.get_loc("high")] = last_high
    if last_low is not None:
        df.iloc[-1, df.columns.get_loc("low")] = last_low
    return df


def test_signal_on_breakout_limit_up():
    # 1년 동안 10,000원 근처 → 마지막 날 +29% 최고가 마감 (12,900), 거래대금 충분
    df = make([10000] * 260 + [12900], last_high=12900, last_low=10000, value=1e6)
    s = signals(df)
    assert s["signal"].iloc[-1]
    assert s["ret"].iloc[-1] == pytest.approx(0.29)


def test_no_signal_when_below_old_high():
    # 예전에 20,000원까지 갔던 종목이 바닥에서 상한가 → 위에 물린 매물 → 제외 (영상의 나쁜 예)
    closes = [20000] * 20 + [10000] * 240 + [12900]
    df = make(closes, last_high=12900, last_low=10000)
    assert not signals(df)["signal"].iloc[-1]
    assert signals(df, need_breakout=False)["signal"].iloc[-1]


def test_no_signal_with_upper_wick_or_small_value_or_too_big_jump():
    df = make([10000] * 260 + [12900], last_high=14000, last_low=10000)     # 윗꼬리 길다
    assert not signals(df)["signal"].iloc[-1]
    df = make([10000] * 260 + [12900], last_high=12900, last_low=10000, value=100)   # 거래대금 작음
    assert not signals(df)["signal"].iloc[-1]
    df = make([10000] * 260 + [20000], last_high=20000, last_low=10000)     # +100% = 데이터 왜곡
    assert not signals(df)["signal"].iloc[-1]


def test_next_day_trade():
    assert next_day_trade(100, 112, 99, 105, 0.10, 0.05) == (0.10, "tp")
    assert next_day_trade(100, 112, 94, 105, 0.10, 0.05) == (-0.05, "stop")   # 둘 다 닿음 → 손절 먼저
    r, why = next_day_trade(100, 104, 98, 102, 0.10, 0.05)
    assert why == "close" and r == pytest.approx(0.02)
