"""
=====================================================================
 strategies/kang.py : "주식하는강이사" 상한가(+25% 이상) 다음날 단타 (유튜브 IM-E-nBM5Iw)
=====================================================================

영상의 규칙 (한국 주식, 일봉)
  ① 전날(D일) 상한가 또는 +25% 이상 급등한 종목
  ② 윗꼬리 없이 최고가 근처에서 마감한 장대양봉
  ③ 과거의 모든 저항(이전 고점)을 뚫음  ← 핵심. 저점에서 상한가 간 종목(위에 물린 매물 많음)은 제외
  ④ 다음날(D+1) 당일 단타. 못 먹으면 반드시 손절, 다음날까지 들고 가지 않음

영상에 숫자가 없어 제가 정한 값 (아래 상수 / 함수 인자로 바꿀 수 있음)
  - "윗꼬리 없음"   : (고가 − 종가) ÷ (고가 − 저가) ≤ 10%
  - "모든 저항 돌파" : 종가가 직전 250거래일(약 1년) 최고가보다 높음 = 1년 신고가
  - 거래대금        : D일 거래대금 50억 원 이상 (너무 작은 종목은 실제로 사고팔기 어려움)
  - +30.5%보다 많이 오른 날은 제외 (한국은 하루 최대 +30%라, 그보다 크면 액면병합 등 데이터 왜곡)
  - D+1 매매 방법은 영상에 없음 → 시가에 사서 여러 청산 방식을 비교 (scripts/sim_kang_kr.py)

  미래 정보 없음: 신호는 D일 종가까지의 정보만 쓰고, 매매는 D+1일에 한다.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_RET = 0.25          # ① +25% 이상
MAX_RET = 0.305         # 한국 상한가(+30%)를 넘는 값은 데이터 왜곡으로 보고 제외
MAX_UPPER_WICK = 0.10   # ② 윗꼬리 ≤ 당일 변동폭의 10%
HIGH_LOOKBACK = 250     # ③ 1년 신고가
MIN_VALUE = 5e9         # 거래대금 50억 원


def signals(df: pd.DataFrame, need_breakout: bool = True, need_no_wick: bool = True) -> pd.DataFrame:
    """D일 신호 표 (D일 종가까지 정보로 계산). 열: ret, upper_wick, prev_high, value, signal.
    need_breakout=False / need_no_wick=False 로 영상 조건을 하나씩 빼서 비교할 수 있다."""
    c, h, l = df["close"], df["high"], df["low"]
    out = pd.DataFrame(index=df.index)
    out["ret"] = c / c.shift(1) - 1
    rng = (h - l).replace(0, np.nan)
    out["upper_wick"] = ((h - c) / rng).fillna(0)
    out["prev_high"] = h.shift(1).rolling(HIGH_LOOKBACK, min_periods=HIGH_LOOKBACK).max()
    out["value"] = c * df["volume"]
    sig = (out["ret"] >= MIN_RET) & (out["ret"] <= MAX_RET) & (out["value"] >= MIN_VALUE)
    sig &= out["prev_high"].notna()                       # 상장 1년 미만은 제외 (비교할 과거가 없음)
    if need_no_wick:
        sig &= out["upper_wick"] <= MAX_UPPER_WICK
    if need_breakout:
        sig &= c > out["prev_high"]
    out["signal"] = sig
    return out


def next_day_trade(o: float, h: float, l: float, c: float, tp: float | None, sl: float | None) -> tuple[float, str]:
    """D+1일: 시가에 사서 그날 안에 판다. (수익률, 사유)
    tp/sl 이 둘 다 닿았으면 어느 게 먼저인지 일봉으로 모름 → 손절이 먼저라고 가정 (보수적)."""
    if sl is not None and l <= o * (1 - sl):
        return -sl, "stop"
    if tp is not None and h >= o * (1 + tp):
        return tp, "tp"
    return c / o - 1, "close"
