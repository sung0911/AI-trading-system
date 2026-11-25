"""
=====================================================================
 tests/test_engine.py : 매매 엔진과 돈 계산이 정확한지 검사
=====================================================================
  - 매수 → 매도 후 현금·수수료·세금·손익이 손으로 계산한 값과 정확히 같은가
  - 현금이 부족하면 매수를 거부하는가
  - ★ 체결 규칙: 신호 다음날 시가에 체결되는가 (같은 날 체결 금지)
  - 손절/익절 신호가 다음날 시가에 체결되는가
  - 최대 보유 종목 수 제한이 지켜지는가
  - 성적 지표(승률, MDD 등)가 정상 범위로 계산되는가

  예전 박스 전략 대신, 테스트 전용의 아주 단순한 전략(PlanStrategy)을 쓴다:
    정해 둔 날에 매수 신호 → 종가가 +5% 이상이면 익절, −5% 미만이면 손절

  테스트용 비용은 일부러 크게 잡았다 (수수료 0.1%, 슬리피지 0.2%, 세금 0.3%)
  → 비용 계산이 틀리면 결과 차이가 커서 바로 드러나도록.
"""
import numpy as np
import pandas as pd
import pytest

from src.engine import Account, run_backtest
from src.report import compute_metrics
from src.strategies.base import Strategy
from tests.conftest import make_ohlc, path_from_points


class PlanStrategy(Strategy):
    """테스트 전용: buy_day번째 봉에 매수 신호, 산 가격 대비 ±5%에서 익절/손절."""
    name = "plan"

    def __init__(self, buy_day: int):
        self.buy_day = buy_day

    def generate_signals(self, df):
        out = pd.DataFrame(index=df.index)
        out["entry"] = np.arange(len(df)) == self.buy_day
        out["score"] = 1.0
        out["reason"] = "plan"
        return out

    def entry_meta(self, row):
        return {"plan": 1}

    def exit_reason(self, meta, bar):
        c = float(bar["close"])
        if c < meta["entry_price"] * 0.95:
            return "stop"
        if c >= meta["entry_price"] * 1.05:
            return "take_profit"
        return None


UP = make_ohlc(path_from_points([(0, 100), (10, 100), (30, 112), (40, 112)]))     # 10일째 매수 → 상승 → 익절
DOWN = make_ohlc(path_from_points([(0, 100), (10, 100), (30, 88), (40, 88)]))     # 10일째 매수 → 하락 → 손절

MARKET = {"initial_cash": 1_000_000, "costs": {"commission": 0.001, "slippage": 0.002,
                                               "sell_tax": 0.003}}
RISK = {"max_weight": 0.10, "max_positions": 10, "max_hold_days": 60}


def test_account_buy_sell_accounting():
    acct = Account(cash=10_000.0, commission=0.001, slippage=0.002, sell_tax=0.003)
    d1, d2 = pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-10")
    acct.buy("X", d1, 100.0, 10, d1, {"plan": 1})
    buy_px = 100.0 * 1.002                       # 100.2
    buy_fee = buy_px * 10 * 0.001                # 1.002
    assert acct.cash == pytest.approx(10_000 - 1002.0 - buy_fee)

    tr = acct.sell("X", d2, 110.0, d2, "test")
    sell_px = 110.0 * 0.998                      # 109.78
    gross = sell_px * 10                         # 1097.8
    sell_fee, tax = gross * 0.001, gross * 0.003
    expected_cash = 10_000 - 1002.0 - buy_fee + gross - sell_fee - tax
    assert acct.cash == pytest.approx(expected_cash)
    assert tr["pnl"] == pytest.approx(gross - sell_fee - tax - (1002.0 + buy_fee))
    assert tr["fees"] == pytest.approx(buy_fee + sell_fee)
    assert tr["tax"] == pytest.approx(tax)
    assert acct.cash - 10_000 == pytest.approx(tr["pnl"])
    assert not acct.positions


def test_buy_rejects_insufficient_cash():
    acct = Account(cash=100.0, commission=0.0, slippage=0.0, sell_tax=0.0)
    with pytest.raises(ValueError):
        acct.buy("X", pd.Timestamp("2024-01-02"), 50.0, 3, pd.Timestamp("2024-01-02"), {})
    assert acct.max_buy_shares(50.0, 1e9) == 2


def test_entry_fills_next_open_and_take_profit():
    df = UP
    res = run_backtest({"X": df}, PlanStrategy(10), MARKET, RISK)
    assert len(res.trades) == 1
    tr = res.trades.iloc[0]
    i_sig = df.index.get_loc(tr["entry_signal_date"])
    assert i_sig == 10
    # 체결은 신호 다음 봉 시가 (+슬리피지)
    assert tr["entry_date"] == df.index[i_sig + 1]
    assert tr["entry_price"] == pytest.approx(df["open"].iloc[i_sig + 1] * 1.002)
    assert tr["exit_reason"] == "take_profit"
    i_exit_sig = df.index.get_loc(tr["exit_signal_date"])
    assert df["close"].iloc[i_exit_sig] >= tr["entry_price"] * 1.05
    assert tr["exit_date"] == df.index[i_exit_sig + 1]
    assert tr["exit_price"] == pytest.approx(df["open"].iloc[i_exit_sig + 1] * 0.998)
    assert tr["pnl"] > 0
    assert tr["entry_price"] * tr["shares"] <= 1_000_000 * 0.10      # 비중 상한 10%
    assert res.equity.iloc[-1] == pytest.approx(1_000_000 + tr["pnl"])


def test_stop_loss_next_open():
    df = DOWN
    res = run_backtest({"X": df}, PlanStrategy(10), MARKET, RISK)
    tr = res.trades.iloc[0]
    assert tr["exit_reason"] == "stop"
    i_exit_sig = df.index.get_loc(tr["exit_signal_date"])
    assert df["close"].iloc[i_exit_sig] < tr["entry_price"] * 0.95
    assert df["close"].iloc[i_exit_sig - 1] >= tr["entry_price"] * 0.95
    assert tr["exit_date"] == df.index[i_exit_sig + 1]
    assert tr["pnl"] < 0


def test_max_positions_limit():
    data = {f"S{i}": UP for i in range(5)}
    res = run_backtest(data, PlanStrategy(10), MARKET, dict(RISK, max_positions=2))
    assert len(res.trades) == 2


def test_metrics():
    res = run_backtest({"A": UP, "B": DOWN}, PlanStrategy(10), MARKET, RISK)
    m = compute_metrics(res, bench=UP["close"])
    assert m["num_trades"] == len(res.trades) == 2
    assert m["win_rate"] == pytest.approx(0.5)
    assert m["mdd"] <= 0
    assert "bench_total_return" in m
