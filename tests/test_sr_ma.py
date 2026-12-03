"""
sr_ma (지지·저항 + 이평선) 테스트
  1) 미래 정보 금지 : 데이터를 중간에서 잘라도, 자른 날 전에 일어난 매매는 똑같아야 한다.
  2) 박스 바닥 매수 : 저점 2번이 모인 바닥에 세 번째로 내려오면 바닥 가격에 사고, 직전 고점 근처에서 판다.
  3) 손절          : 바닥(지지선) -3% 에 닿으면 장중에 판다.
"""
import numpy as np
import pandas as pd

from src.strategies.sr_ma import Params, find_trades
from tests.conftest import make_ohlc, path_from_points

BOX = [(0, 130), (20, 100), (35, 115), (50, 100), (65, 115), (80, 100.0)]


def _key(t):
    return (t.entry_date, round(t.entry_price, 6), t.kind, t.buy_line)


def test_no_future_information():
    rng = np.random.default_rng(7)
    closes = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.02, 1500)))
    df = make_ohlc(closes, spread=0.01)
    df["open"] = df["open"] * (1 + rng.normal(0, 0.005, len(df)))
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    full = find_trades(df)
    assert len(full) > 10
    for cut in (600, 900, 1200):
        part = find_trades(df.iloc[:cut])
        cut_date = df.index[cut - 1]
        done_full = [(_key(t), t.exit_date, round(t.exit_price, 6)) for t in full if t.exit_date < cut_date]
        done_part = [(_key(t), t.exit_date, round(t.exit_price, 6)) for t in part if t.exit_date < cut_date]
        assert done_full == done_part
        assert [_key(t) for t in full if t.entry_date <= cut_date] == [_key(t) for t in part]


def test_box_bottom_buy_and_target():
    closes = path_from_points(BOX + [(95, 120)])
    trades = find_trades(make_ohlc(closes))
    box = [t for t in trades if t.kind == "box"]
    assert box, trades
    t = box[0]
    bottom = t.support
    assert abs(bottom / 100 - 1) < 0.01            # 바닥 ≈ 100
    assert t.entry_price <= bottom + 1e-9          # 바닥 가격(또는 그 아래 시작가)에 삼
    prev_high = 115 * 1.005                         # 직전 고점 = 65일째 봉의 고가 (115 + 0.5%)
    assert t.reason == "target"
    assert abs(t.exit_price - prev_high * (1 - Params().sell_near)) < 0.05


def test_stop_3pct_below_support():
    closes = path_from_points(BOX + [(84, 99), (95, 75)])
    trades = find_trades(make_ohlc(closes))
    t = [t for t in trades if t.kind == "box"][0]
    assert t.reason == "stop"
    assert abs(t.exit_price - t.support * (1 - Params().stop)) < 1e-9
    assert -0.033 < t.ret < -0.03
