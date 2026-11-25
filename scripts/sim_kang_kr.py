"""
=====================================================================
 scripts/sim_kang_kr.py : 강이사 "상한가 다음날 단타" — 한국 주식 2016년~ 일봉 검증
=====================================================================
  1) 코스피·코스닥 보통주 전 종목 일봉 (2015년부터, 신호는 1년치 과거가 필요해 2016년부터)
  2) D일 신호: +25% 이상(상한가 포함) / 윗꼬리 없음 / 1년 신고가 돌파 / 거래대금 50억 이상
  3) D+1일 시가에 사서 당일 청산. 영상에 매도 방법이 없어서 여러 방식으로 비교
       - 종가에 팔기
       - 익절 +5/10/15/20% × 손절 −3/5/10% 조합 (둘 다 닿은 날은 손절 먼저로 가정)
       - (참고) 시가→고가: 그날 가장 비싸게 팔았을 때. 현실에선 불가능한 "최대치"
  4) 영상 핵심 주장 확인: 조건을 빼면 결과가 나빠지나?
       - 신고가 조건 없이 (= 저점에서 상한가 간 종목도 포함)
       - 윗꼬리 조건 없이
  5) 비용: 수수료 0.015% ×2 + 슬리피지 0.1% ×2 + 매도세금 0.2% (config.yaml kr 값) ≈ 왕복 0.43%

  ※ 지금 상장된 종목만 써서 상장폐지 종목이 빠짐 → 결과가 실제보다 조금 좋게 나올 수 있음

사용법
  python scripts/sim_kang_kr.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.kr_data import kr_universe, load_kr_all  # noqa: E402
from src.strategies.kang import next_day_trade, signals  # noqa: E402

TPS = [None, 0.05, 0.10, 0.15, 0.20]
SLS = [None, 0.03, 0.05, 0.10]


def collect(data: dict, names: dict, **kw) -> pd.DataFrame:
    """조건에 맞는 D일 + 그 다음 날 시가·고가·저가·종가."""
    rows = []
    for code, df in data.items():
        if len(df) < 260:
            continue
        s = signals(df, **kw)
        idx = np.flatnonzero(s["signal"].to_numpy())
        for i in idx:
            if i + 1 >= len(df) or df.index[i] < pd.Timestamp("2016-01-01"):
                continue
            n = df.iloc[i + 1]
            rows.append(dict(code=code, name=names.get(code, ""), date=df.index[i], ret=s["ret"].iloc[i],
                             upper_wick=s["upper_wick"].iloc[i], value=s["value"].iloc[i],
                             close=df["close"].iloc[i], o=n["open"], h=n["high"], l=n["low"], c=n["close"]))
    t = pd.DataFrame(rows)
    if len(t):
        t["gap"] = t["o"] / t["close"] - 1            # 다음날 시가 갭
        t["o2h"] = t["h"] / t["o"] - 1                # 시가 → 고가 (최대치)
        t["o2c"] = t["c"] / t["o"] - 1                # 시가 → 종가
        t["year"] = t["date"].dt.year
    return t


def exits(t: pd.DataFrame, cost: float) -> pd.DataFrame:
    res = []
    for tp in TPS:
        for sl in SLS:
            r = np.array([next_day_trade(o, h, l, c, tp, sl)[0] for o, h, l, c in zip(t.o, t.h, t.l, t.c)]) - cost
            res.append(dict(익절=f"+{tp:.0%}" if tp else "없음", 손절=f"-{sl:.0%}" if sl else "없음",
                            거래수=len(r), 승률=(r > 0).mean(), 거래당평균=r.mean(), 합계=r.sum()))
    return pd.DataFrame(res).sort_values("거래당평균", ascending=False)


def main() -> None:
    cfg = load_config()
    k = cfg["markets"]["kr"]["costs"]
    cost = 2 * (float(k["commission"]) + float(k["slippage"])) + float(k["sell_tax"])

    uni = kr_universe()
    names = dict(zip(uni["Code"], uni["Name"]))
    print(f"코스피·코스닥 보통주 {len(uni)}개")
    data = load_kr_all(list(uni["Code"]), ROOT / "data" / "cache" / "kr_all")
    print(f"일봉 받은 종목 {len(data)}개")

    base = collect(data, names)
    pd.set_option("display.width", 220)
    pct = lambda v: f"{v:+.2%}"
    print(f"\n===== 영상 조건 그대로: 신호 {len(base)}건 (2016년~) =====")
    if base.empty:
        return
    print(f"다음날 평균: 시가 갭 {base.gap.mean():+.2%} | 시가→고가(최대치) {base.o2h.mean():+.2%} "
          f"| 시가→종가 {base.o2c.mean():+.2%} | 비용 {cost:.2%}")
    print(f"시가→고가가 +5% 이상인 날 {(base.o2h >= .05).mean():.0%}, +10% 이상 {(base.o2h >= .10).mean():.0%}")

    ex = exits(base, cost)
    print("\n----- 청산 방식별 (D+1 시가 매수, 당일 청산) -----")
    print(ex.head(10).to_string(index=False, formatters={"승률": "{:.1%}".format, "거래당평균": pct, "합계": pct}))
    print("  ...  (가장 나쁜 3개)")
    print(ex.tail(3).to_string(index=False, header=False, formatters={"승률": "{:.1%}".format, "거래당평균": pct, "합계": pct}))

    best = ex.iloc[0]
    tp = None if best["익절"] == "없음" else float(best["익절"].strip("+%")) / 100
    sl = None if best["손절"] == "없음" else float(best["손절"].strip("-%")) / 100
    base["net_best"] = [next_day_trade(o, h, l, c, tp, sl)[0] - cost for o, h, l, c in zip(base.o, base.h, base.l, base.c)]
    base["net_close"] = base["o2c"] - cost
    print(f"\n----- 연도별 (종가 청산 / 가장 좋은 조합: 익절 {best['익절']}, 손절 {best['손절']}) -----")
    import FinanceDataReader as fdr
    ks = fdr.DataReader("KS11", "2015-12-01")["Close"]
    kq = fdr.DataReader("KQ11", "2015-12-01")["Close"]
    yr = lambda s: s.groupby(s.index.year).last().pct_change()
    y = base.groupby("year").agg(신호=("code", "size"), 승률_종가=("net_close", lambda x: (x > 0).mean()),
                                 평균_종가=("net_close", "mean"), 승률_최적=("net_best", lambda x: (x > 0).mean()),
                                 평균_최적=("net_best", "mean"))
    y["코스피"] = yr(ks).reindex(y.index)
    y["코스닥"] = yr(kq).reindex(y.index)
    print(y.to_string(formatters={c: ("{:.0%}".format if "승률" in c else pct) for c in y.columns if c != "신호"}))

    print("\n----- 영상 핵심 주장 확인: 조건을 빼면? (종가 청산 기준) -----")
    for label, kw in [("영상 조건 그대로", {}), ("신고가 조건 빼기 (저점 상한가도 포함)", {"need_breakout": False}),
                      ("윗꼬리 조건 빼기", {"need_no_wick": False}),
                      ("둘 다 빼기 (+25%만)", {"need_breakout": False, "need_no_wick": False})]:
        t = base if not kw else collect(data, names, **kw)
        r = t["o2c"] - cost
        print(f"  {label:<26} 신호 {len(t):>5}건 | 시가갭 {t.gap.mean():+.2%} | 시가→고가 {t.o2h.mean():+.2%} "
              f"| 종가청산 승률 {(r > 0).mean():.0%}, 평균 {r.mean():+.2%}")
    if kw:
        nb = collect(data, names, need_breakout=False)
        low = nb[~nb.set_index(["code", "date"]).index.isin(base.set_index(["code", "date"]).index)]
        r = low["o2c"] - cost
        print(f"  {'(참고) 신고가 아닌 것만':<26} 신호 {len(low):>5}건 | 시가갭 {low.gap.mean():+.2%} | "
              f"시가→고가 {low.o2h.mean():+.2%} | 종가청산 승률 {(r > 0).mean():.0%}, 평균 {r.mean():+.2%}")

    out = ROOT / "reports" / f"kang_kr_signals_{datetime.now():%Y%m%d_%H%M}.csv"
    out.parent.mkdir(exist_ok=True)
    base.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n신호 전체 저장: {out}")
    print("※ 일봉이라 하루 안에서 익절·손절 중 뭐가 먼저였는지 모름 → 둘 다 닿은 날은 손절로 계산 (보수적)")
    print("※ 지금 상장된 종목만 사용 (상장폐지 종목 빠짐)")


if __name__ == "__main__":
    main()
