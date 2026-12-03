"""
sim_sr_ma.py : 사용자 매매법 "지지·저항 + 이평선"을 미국 여러 종목에 가짜 돈으로 돌려 본다.

  python scripts/sim_sr_ma.py            # 결과는 reports/sr_ma_trades.csv 에도 저장

계산 방법
  - 데이터: 야후 일봉(수정주가), 2015년부터. data/cache 에 저장해 두고 다시 쓴다.
  - 종목마다 규칙대로 매매를 찾는다 (src/strategies/sr_ma.py).
  - 계좌: 가짜 돈 10만 달러. 한 거래에 그때 계좌의 10%, 동시에 최대 10종목 (사용자가 정한 값).
    자리가 꽉 차면 그 신호는 건너뛴다. 계좌 가치는 판 거래만 반영 (보유 중 평가손익은 안 셈).
  - 나스닥 랠리 구간: 관세 충격 바닥(2025-04-08) 다음 날부터 산 매매만 따로 모아 나스닥 지수와 비교.
    A) 첫 랠리 2025-04-09 ~ 2025-10-31,  B) 2025-04-09 ~ 지금. (구간 끝은 제가 정한 값)
  - 비교: ① S&P500(SPY)을 그냥 들고 있었을 때
          ② 같은 종목을 '아무 날에나' 사서 같은 기간 들고 있었을 때 (규칙이 정말 도움이 되나?)
  - 종목 목록은 지금 살아 있는 종목 위주라, 상장폐지된 종목이 빠져 결과가 실제보다 좋게 나올 수 있다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config, resolve  # noqa: E402
from src.data_loader import DataStore  # noqa: E402
from src.strategies.sr_ma import Params, find_trades  # noqa: E402

UNIVERSE = """
AAPL MSFT NVDA AMZN GOOGL META AVGO TSLA JPM COST BRK-B LLY V MA UNH XOM JNJ WMT PG HD ORCL CVX
MRK ABBV KO PEP BAC ADBE CRM NFLX AMD TMO MCD CSCO ACN ABT LIN DHR WFC TXN DIS PM INTU VZ IBM QCOM
CAT AMGN GE NEE CMCSA PFE AMAT UNP NOW LOW HON SPGI ISRG RTX BKNG GS COP T ELV PLD UPS MS BLK SBUX
DE MDT AXP LMT GILD SYK TJX ADP MDLZ C CVS MMC BA ADI CI VRTX SCHW MO LRCX REGN ZTS SO DUK
MU INTC PYPL NKE MMM F GM WBA VFC AAL CCL UAL DAL KHC WDC MRNA BIIB EL TGT DG DLTR KSS M ETSY ZM
DOCU PTON SNAP RXRX PLTR UBER SHOP ROKU TWLO LYFT CRWD SNOW COIN RIVN SMCI ON ENPH FSLR SEDG
NCLH WYNN LVS MGM X CLF FCX AA OXY DVN HAL SLB APA
""".split()

START_CASH, WEIGHT, MAX_POS = 100_000.0, 0.10, 10


def load_data() -> dict[str, pd.DataFrame]:
    cfg = load_config()
    store = DataStore(cfg["data"], resolve(cfg["data"]["cache_dir"]))
    data, failed = store.update_many("us", UNIVERSE + ["SPY", "^IXIC"])
    if failed:
        print("못 받은 종목:", failed)
    return data


def portfolio(trades: list) -> tuple[float, pd.Series, int]:
    """계좌 10% 씩, 최대 10종목. 반환: 최종 계좌, 연말 계좌, 실제로 한 거래 수."""
    cash, open_pos, taken, curve = START_CASH, [], 0, {}
    for t in sorted(trades, key=lambda t: (t.entry_date, t.symbol)):
        for pos in [x for x in open_pos if x[0].exit_date <= t.entry_date]:
            cash += pos[1] * (1 + pos[0].ret)
            curve[pos[0].exit_date] = cash + sum(x[1] for x in open_pos if x is not pos)
            open_pos.remove(pos)
        if len(open_pos) >= MAX_POS:
            continue
        equity = cash + sum(x[1] for x in open_pos)
        size = equity * WEIGHT
        cash -= size
        open_pos.append((t, size))
        taken += 1
    for t, size in sorted(open_pos, key=lambda x: x[0].exit_date):
        cash += size * (1 + t.ret)
        curve[t.exit_date] = cash
    s = pd.Series(curve).sort_index()
    return cash, s.groupby(s.index.year).last(), taken


def random_baseline(trades, data, seed=0, reps=20) -> float:
    """같은 종목·같은 보유 일수로 아무 날에나 샀을 때 평균 수익 (비용 포함)."""
    rng = np.random.default_rng(seed)
    cost = Params().cost_side
    rets = []
    for t in trades:
        c = data[t.symbol]["close"].to_numpy()
        hold = max(t.days, 1)
        lo, hi = 300, len(c) - hold - 1
        if hi <= lo:
            continue
        for s in rng.integers(lo, hi, reps):
            rets.append(c[s + hold] * (1 - cost) / (c[s] * (1 + cost)) - 1)
    return float(np.mean(rets))


def summarize(name: str, trades: list, data) -> None:
    r = np.array([t.ret for t in trades])
    final, yearly, taken = portfolio(trades)
    years = (max(t.exit_date for t in trades) - min(t.entry_date for t in trades)).days / 365.25
    print(f"\n=== {name} ===")
    print(f"거래 {len(r)}건 | 이긴 비율 {np.mean(r > 0):.1%} | 한 번 평균 {r.mean():+.2%} | "
          f"중간값 {np.median(r):+.2%} | 평균 보유 {np.mean([t.days for t in trades]):.1f}일")
    print(f"아무 날에나 같은 기간 들고 있었을 때 평균: {random_baseline(trades, data):+.2%}")
    print(f"계좌(10%씩, 최대 10종목): 10만 → {final:,.0f}달러 ({final / START_CASH - 1:+.1%}, "
          f"연 {((final / START_CASH) ** (1 / years) - 1):+.1%}), 실제 거래 {taken}건")
    print("팔린 이유:", pd.Series([t.reason for t in trades]).value_counts().to_dict())
    for kind in ("box", "retest"):
        k = np.array([t.ret for t in trades if t.kind == kind])
        if len(k):
            print(f"  {kind:6s}: {len(k)}건, 이긴 비율 {np.mean(k > 0):.1%}, 평균 {k.mean():+.2%}")
    yr = pd.Series(r, index=[t.entry_date.year for t in trades])
    print("연도별 한 번 평균:", {y: f"{v:+.2%}" for y, v in yr.groupby(level=0).mean().items()})
    print("연말 계좌:", {y: f"{v:,.0f}" for y, v in yearly.items()})


RALLY = {"A) 첫 랠리 2025-04-09 ~ 2025-10-31": ("2025-04-09", "2025-10-31"),
         "B) 2025-04-09 ~ 지금": ("2025-04-09", None)}


def rally_compare(all_trades, ixic) -> None:
    """랠리 구간에 산 매매만으로 계좌를 돌려 나스닥 지수 보유와 비교."""
    for name, (a, b) in RALLY.items():
        tr = [t for t in all_trades if t.entry_date >= pd.Timestamp(a) and (b is None or t.entry_date <= pd.Timestamp(b))]
        if not tr:
            continue
        r = np.array([t.ret for t in tr])
        final, _, taken = portfolio(tr)
        end = max(t.exit_date for t in tr)
        n0 = ixic.loc[:pd.Timestamp(a), "close"].iloc[-2]      # 구간 시작 전날(관세 바닥) 종가
        n1 = ixic.loc[:end, "close"].iloc[-1]
        print(f"\n--- 나스닥 랠리 구간 {name} (마지막 매도 {end.date()}) ---")
        print(f"매매 {len(r)}건 | 이긴 비율 {np.mean(r > 0):.1%} | 한 번 평균 {r.mean():+.2%} | "
              f"팔린 이유 {pd.Series([t.reason for t in tr]).value_counts().to_dict()}")
        print(f"계좌(10%씩, 최대 10종목): 10만 → {final:,.0f}달러 ({final / START_CASH - 1:+.1%}), 실제 거래 {taken}건")
        print(f"나스닥 지수 그냥 보유: {n0:,.0f} → {n1:,.0f} ({n1 / n0 - 1:+.1%})")


def main() -> None:
    data = load_data()
    spy = data.pop("SPY")
    ixic = data.pop("^IXIC")
    all_trades = []
    for sym, df in data.items():
        all_trades += find_trades(df, sym)
    summarize("사용자 규칙 (지지·저항 + 이평선)", all_trades, data)

    start = min(t.entry_date for t in all_trades)
    s = spy.loc[start:, "close"]
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    print(f"\n비교: 같은 기간 SPY 그냥 보유 {s.iloc[-1] / s.iloc[0] - 1:+.1%} "
          f"(연 {(s.iloc[-1] / s.iloc[0]) ** (1 / yrs) - 1:+.1%}), {s.index[0].date()} ~ {s.index[-1].date()}")

    rally_compare(all_trades, ixic)

    out = resolve("reports")
    out.mkdir(exist_ok=True)
    pd.DataFrame([t.__dict__ for t in all_trades]).to_csv(out / "sr_ma_trades.csv", index=False)
    print(f"\n거래 목록: {out / 'sr_ma_trades.csv'}")


if __name__ == "__main__":
    main()
