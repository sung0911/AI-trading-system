"""
=====================================================================
 scripts/sim_fabio.py : 파비오식 스캘핑을 최근 30일 1분봉으로 시뮬레이션
=====================================================================
  - 대상: QQQ(나스닥100 지수 ETF) + Nasdaq-100 종목
  - 신호마다 한 건의 거래로 끝까지 따라가서 등급(A/B/C)별 승률·손익을 비교
  - 비용: config.yaml 미국 수수료 + 슬리피지 (사고팔 때 각각 → 왕복)
  - "등급별 비중" 효과: 거래당 금액을 A 3,000 / B 2,000 / C 1,500달러로 했을 때의 총 손익도 계산

  ※ 가짜 돈 시뮬레이션. 주문은 절대 내지 않는다.

  거래대금 TOP N 필터 (--top 100)
    - 후보: S&P 500 + Nasdaq-100 (약 520종목)
    - 거래대금 = 그날 1분봉마다 (종가 × 거래량) 을 다 더한 값
    - 두 가지로 나눠서 보여 준다
        당일 기준 : 그날의 TOP 100 종목에서 난 거래만  ← 장이 끝나야 알 수 있는 정보라 "미래 정보" 포함
        전날 기준 : 전날의 TOP 100 종목에서 난 거래만  ← 실제로 아침에 알 수 있는 목록 (현실적)

사용법
  python scripts/sim_fabio.py              # QQQ + Nasdaq-100 전체 (저장된 1분봉 사용, 없으면 받음)
  python scripts/sim_fabio.py --top 100    # 거래대금 TOP 100만 (당일 기준 / 전날 기준 비교)
  python scripts/sim_fabio.py --refresh    # 1분봉 새로 받기
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import load_config, resolve  # noqa: E402
from src.minute_data import load_minutes, wiki_symbols  # noqa: E402
from src.strategies.fabio import GRADE_SIZE, TP_R, run_trades, signals  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--top", type=int, default=0, help="거래대금 상위 N개만 (0 = 필터 없음)")
    args = ap.parse_args()

    cfg = load_config()
    costs = cfg["markets"]["us"]["costs"]
    cost_rt = 2 * (float(costs["commission"]) + float(costs["slippage"]))

    syms = ["QQQ"] + wiki_symbols("ndx")
    if args.top:
        syms = list(dict.fromkeys(syms + wiki_symbols("sp500")))      # 후보를 S&P 500까지 넓힘 (중복 제거)
    data = load_minutes(syms, resolve("data/cache/us_1m"), args.days, args.refresh)
    q = data["QQQ"]
    days = sorted(set(q.index.date))
    print(f"\n기간: {days[0]} ~ {days[-1]} ({len(days)}거래일), 종목 {len(data)}개")
    print(f"QQQ: {q['close'].iloc[-1] / q['open'].iloc[0] - 1:+.2%}")

    rows = []
    for s, df in data.items():
        if len(df) > 300:
            rows += [dict(symbol=s, **t) for t in run_trades(df, signals(df))]
    tr = pd.DataFrame(rows)
    if tr.empty:
        print("거래 없음")
        return
    tr["net"] = tr["gross"] - cost_rt
    tr["win"] = tr["net"] > 0
    tr["size"] = tr["grade"].map(GRADE_SIZE)
    tr["pnl_usd"] = tr["net"] * tr["size"]
    tr["day"] = pd.to_datetime(tr["entry_time"]).dt.date

    groups = [("QQQ (나스닥100 지수)", tr[tr["symbol"] == "QQQ"]),
              ("Nasdaq-100 종목 전체", tr[tr["symbol"] != "QQQ"])]
    if args.top:
        # 종목·날짜별 거래대금 → 날짜마다 상위 N개 (QQQ 같은 ETF는 순위에서 뺌)
        val = pd.DataFrame({s: (df["close"] * df["volume"]).groupby(df.index.date).sum()
                            for s, df in data.items() if s != "QQQ"})
        rank = val.rank(axis=1, ascending=False)
        top_same = {(s, d) for d, row in rank.iterrows() for s, r in row.items() if r <= args.top}
        days_sorted = list(rank.index)
        prev_of = {d: days_sorted[i - 1] for i, d in enumerate(days_sorted) if i > 0}
        top_prev = {(s, d) for d, p in prev_of.items() for s in rank.columns if rank.at[p, s] <= args.top}
        key = list(zip(tr["symbol"], tr["day"]))
        first = days_sorted[0]
        groups = [(f"당일 거래대금 TOP {args.top} (미래 정보 포함 - 참고용)",
                   tr[pd.Series([k in top_same for k in key], index=tr.index) & (tr["day"] != first)]),
                  (f"전날 거래대금 TOP {args.top} (현실적)",
                   tr[pd.Series([k in top_prev for k in key], index=tr.index)])]
        print(f"후보 {val.shape[1]}종목 중 날마다 TOP {args.top}. 첫날({first})은 전날 순위가 없어 둘 다 제외")

    def summary(g: pd.DataFrame) -> pd.Series:
        return pd.Series({"거래수": len(g), "승률": g["win"].mean(), f"익절({TP_R:.0f}R)": (g["reason"] == "tp").mean(),
                          "손절": (g["reason"] == "stop").mean(), "거래당평균": g["net"].mean(),
                          "평균R": g["r_mult"].mean(), "손익(달러)": g["pnl_usd"].sum()})

    fmt = {"거래수": "{:.0f}".format, "승률": "{:.1%}".format, f"익절({TP_R:.0f}R)": "{:.0%}".format,
           "손절": "{:.0%}".format, "거래당평균": "{:+.3%}".format, "평균R": "{:+.2f}".format,
           "손익(달러)": "{:+,.0f}".format}
    pd.set_option("display.width", 200)
    for title, sub in groups:
        print(f"\n===== {title} =====")
        if not len(sub):
            print("거래 없음")
            continue
        t = sub.groupby(["grade", "side"]).apply(summary, include_groups=False)
        a = sub.groupby("grade").apply(summary, include_groups=False)
        a.index = pd.MultiIndex.from_arrays([a.index, ["합계"] * len(a)])
        print(pd.concat([t, a]).sort_index().to_string(formatters=fmt))
        same = (sub["net"] * 2000).sum()
        print(f"  → 등급별 비중(A 3,000/B 2,000/C 1,500) 총손익 {sub['pnl_usd'].sum():+,.0f}달러"
              f"  vs  모두 2,000달러로 같게 {same:+,.0f}달러")

    out = resolve(cfg["report"]["out_dir"]) / f"sim_fabio_{datetime.now():%Y%m%d_%H%M}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    tr.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n승률 = 비용({cost_rt:.1%}) 빼고도 플러스로 끝난 거래 비율. 전체 거래: {out}")


if __name__ == "__main__":
    main()
