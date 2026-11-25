"""
=====================================================================
 scripts/sim_fabio_crypto.py : 파비오식 스캘핑을 코인 1분봉으로 시뮬레이션 (바이낸스)
=====================================================================
  주식 버전(sim_fabio.py)과 다른 점
    - CVD: 바이낸스 "테이커 매수량"으로 만든 진짜에 가까운 값 (주식은 추정치)
    - 24시간 시장: 진입 시간 제한 없음, 장 마감이 없어서 진입 후 240분 지나면 청산
    - 비용: 바이낸스 선물 테이커 수수료 0.05% + 슬리피지 0.01% (사고팔 때 각각 → 왕복 0.12%)
      (영상의 매수·매도 양방향은 선물로 하는 것이라 선물 수수료 기준. 가격 데이터는 현물)
    - 종목: 지금 24시간 거래대금 상위 30개 코인을 후보로,
            날마다 "전날(UTC) 거래대금" 상위 --top 개에서 난 거래만 센다

  ※ 가짜 돈 시뮬레이션. 주문은 절대 내지 않는다.

사용법
  python scripts/sim_fabio_crypto.py               # 후보 30개, 전날 거래대금 TOP 20
  python scripts/sim_fabio_crypto.py --top 10
  python scripts/sim_fabio_crypto.py --refresh     # 1분봉 새로 받기
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import resolve  # noqa: E402
from src.crypto_data import load_crypto, top_symbols  # noqa: E402
from src.strategies.fabio import GRADE_SIZE, TP_R, run_trades, signals  # noqa: E402

FEE, SLIP = 0.0005, 0.0001
MAX_BARS = 240


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--pool", type=int, default=30)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    cost_rt = 2 * (FEE + SLIP)

    syms = top_symbols(args.pool)
    print(f"후보 코인 {len(syms)}개: {', '.join(s[:-4] for s in syms)}")
    data = load_crypto(syms, resolve("data/cache/crypto_1m"), args.days, args.refresh)
    btc = data.get("BTCUSDT")
    if btc is not None:
        print(f"\n기간: {btc.index[0]:%Y-%m-%d} ~ {btc.index[-1]:%Y-%m-%d} (UTC), "
              f"BTC {btc['close'].iloc[-1] / btc['open'].iloc[0] - 1:+.2%}")

    rows = []
    for s, df in data.items():
        rows += [dict(symbol=s, **t) for t in run_trades(df, signals(df, session=False), max_bars=MAX_BARS)]
    tr = pd.DataFrame(rows)
    if tr.empty:
        print("거래 없음")
        return
    tr["net"] = tr["gross"] - cost_rt
    tr["win"] = tr["net"] > 0
    tr["size"] = tr["grade"].map(GRADE_SIZE)
    tr["pnl_usd"] = tr["net"] * tr["size"]
    tr["day"] = pd.to_datetime(tr["entry_time"]).dt.date

    # 날짜별 거래대금(USDT) 순위 → 전날 TOP N
    val = pd.DataFrame({s: df["quote_volume"].groupby(df.index.date).sum() for s, df in data.items()})
    rank = val.rank(axis=1, ascending=False)
    days = list(rank.index)
    top_prev = {(s, d) for i, d in enumerate(days) if i > 0 for s in rank.columns
                if rank.at[days[i - 1], s] <= args.top}
    sub = tr[[k in top_prev for k in zip(tr["symbol"], tr["day"])]]

    def summary(g: pd.DataFrame) -> pd.Series:
        return pd.Series({"거래수": len(g), "승률": g["win"].mean(), f"익절({TP_R:.0f}R)": (g["reason"] == "tp").mean(),
                          "손절": (g["reason"] == "stop").mean(), "거래당평균": g["net"].mean(),
                          "평균R": g["r_mult"].mean(), "손익(달러)": g["pnl_usd"].sum()})

    fmt = {"거래수": "{:.0f}".format, "승률": "{:.1%}".format, f"익절({TP_R:.0f}R)": "{:.0%}".format,
           "손절": "{:.0%}".format, "거래당평균": "{:+.3%}".format, "평균R": "{:+.2f}".format,
           "손익(달러)": "{:+,.0f}".format}
    pd.set_option("display.width", 200)
    for title, g0 in [("BTC만", sub[sub["symbol"] == "BTCUSDT"]),
                      (f"전날 거래대금 TOP {args.top} 코인 전체", sub)]:
        print(f"\n===== {title} =====")
        if not len(g0):
            print("거래 없음")
            continue
        t = g0.groupby(["grade", "side"]).apply(summary, include_groups=False)
        a = g0.groupby("grade").apply(summary, include_groups=False)
        a.index = pd.MultiIndex.from_arrays([a.index, ["합계"] * len(a)])
        print(pd.concat([t, a]).sort_index().to_string(formatters=fmt))
        print(f"  → 등급별 비중 총손익 {g0['pnl_usd'].sum():+,.0f}달러  vs  모두 2,000달러로 같게 "
              f"{(g0['net'] * 2000).sum():+,.0f}달러")

    out = resolve("reports") / f"sim_fabio_crypto_{datetime.now():%Y%m%d_%H%M}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tr.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n승률 = 비용({cost_rt:.2%}) 빼고도 플러스로 끝난 거래 비율. 전체 거래: {out}")


if __name__ == "__main__":
    main()
