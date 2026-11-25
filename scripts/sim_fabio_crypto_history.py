"""
=====================================================================
 scripts/sim_fabio_crypto_history.py : 파비오식 스캘핑 — 코인 2년치 1분봉, 월별 결과
=====================================================================
  - 데이터: 바이낸스 공개 자료실 월별 1분봉 (테이커 매수량 포함 → 진짜에 가까운 CVD)
  - 기간: 최근 완성된 24개월 (기본 2024-11 ~ 2026-10)
  - 종목: 지금 거래대금 상위 30개 코인이 후보, 날마다 "전날 거래대금" 상위 20개에서 난 거래만 셈
          (2년 전에 없던 코인은 상장 이후부터)
  - 규칙/비용은 sim_fabio_crypto.py 와 같음 (선물 수수료 0.05% + 슬리피지 0.01%, 240분 뒤 청산)
  - 월별로: 나스닥 종합지수 등락, 비트코인 등락, 거래 수, 승률, 등급별 승률, 손익(등급별 비중)

  계산이 오래 걸려서 코인별로 나눠 여러 CPU에서 동시에 돌린다.

사용법
  python scripts/sim_fabio_crypto_history.py
  python scripts/sim_fabio_crypto_history.py --start 2024-11 --end 2026-10 --pool 30 --top 20
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.crypto_data import fetch_month, top_symbols  # noqa: E402
from src.strategies.fabio import GRADE_SIZE, run_trades, signals  # noqa: E402

FEE, SLIP, MAX_BARS = 0.0005, 0.0001, 240
CACHE = ROOT / "data" / "cache" / "crypto_1m_monthly"


def one_coin(symbol: str, months: list[str]):
    """코인 하나: 월별 파일 받기 → 이어 붙이기 → 신호 → 거래. (거래표, 날짜별 거래대금) 반환."""
    parts = [m for m in (fetch_month(symbol, ym, CACHE) for ym in months) if m is not None]
    if not parts:
        return symbol, pd.DataFrame(), pd.Series(dtype=float)
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    tr = pd.DataFrame(run_trades(df, signals(df, session=False), max_bars=MAX_BARS))
    if len(tr):
        tr.insert(0, "symbol", symbol)
    daily_val = df["quote_volume"].groupby(df.index.date).sum()
    return symbol, tr, daily_val


def month_list(start: str, end: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-11")
    ap.add_argument("--end", default="2026-10")
    ap.add_argument("--pool", type=int, default=30)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    months = month_list(args.start, args.end)
    cost_rt = 2 * (FEE + SLIP)

    syms = top_symbols(args.pool)
    print(f"후보 코인 {len(syms)}개, 기간 {months[0]} ~ {months[-1]} ({len(months)}개월)")
    trades, vals = [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one_coin, s, months) for s in syms]
        for i, f in enumerate(as_completed(futs), 1):
            s, tr, v = f.result()
            print(f"  [{i}/{len(syms)}] {s} 완료: 거래 {len(tr)}건")
            if len(tr):
                trades.append(tr)
            if len(v):
                vals[s] = v
    tr = pd.concat(trades, ignore_index=True)

    # 전날 거래대금 TOP N 필터
    val = pd.DataFrame(vals).sort_index()
    rank = val.rank(axis=1, ascending=False)
    days = list(rank.index)
    prev_top = {}
    for i in range(1, len(days)):
        r = rank.iloc[i - 1]
        prev_top[days[i]] = set(r[r <= args.top].index)
    tr["day"] = pd.to_datetime(tr["entry_time"]).dt.date
    tr = tr[[s in prev_top.get(d, ()) for s, d in zip(tr["symbol"], tr["day"])]].copy()
    tr["net"] = tr["gross"] - cost_rt
    tr["win"] = tr["net"] > 0
    tr["pnl_usd"] = tr["net"] * tr["grade"].map(GRADE_SIZE)
    tr["month"] = pd.to_datetime(tr["entry_time"]).dt.strftime("%Y-%m")

    # 월별 나스닥 종합지수, 비트코인 등락
    import yfinance as yf
    ixic = yf.Ticker("^IXIC").history(start=f"{months[0]}-01", end=(pd.Period(months[-1]) + 1).strftime("%Y-%m-01"),
                                      auto_adjust=True)["Close"]
    ixic.index = ixic.index.tz_localize(None)
    nas = {m: g.iloc[-1] / g.iloc[0] - 1 for m, g in ixic.groupby(ixic.index.strftime("%Y-%m"))}
    # 월 등락 = 그달 마지막 종가 ÷ 전달 마지막 종가 − 1 (첫 달은 그달 첫 종가 기준)
    last = ixic.groupby(ixic.index.strftime("%Y-%m")).last()
    nas = {m: (last[m] / last.iloc[i - 1] - 1) if i else nas[m] for i, m in enumerate(last.index)}
    btc = pd.concat([fetch_month("BTCUSDT", ym, CACHE) for ym in months])["close"]
    btc_m = {m: g.iloc[-1] / g.iloc[0] - 1 for m, g in btc.groupby(btc.index.strftime("%Y-%m"))}

    rows = []
    for m in months:
        g = tr[tr["month"] == m]
        row = {"월": m, "나스닥": nas.get(m), "비트코인": btc_m.get(m), "거래수": len(g),
               "승률": g["win"].mean() if len(g) else None,
               "거래당평균": g["net"].mean() if len(g) else None}
        for gr in "ABC":
            gg = g[g["grade"] == gr]
            row[f"{gr}승률"] = gg["win"].mean() if len(gg) else None
            row[f"{gr}수"] = len(gg)
        row["롱손익"] = g.loc[g["side"] == "long", "pnl_usd"].sum()
        row["숏손익"] = g.loc[g["side"] == "short", "pnl_usd"].sum()
        row["손익(달러)"] = g["pnl_usd"].sum()
        rows.append(row)
    out = pd.DataFrame(rows)
    pct = lambda v: "" if v is None or pd.isna(v) else f"{v:+.1%}"
    win = lambda v: "" if v is None or pd.isna(v) else f"{v:.0%}"
    usd = lambda v: f"{v:+,.0f}"
    fmt = {"나스닥": pct, "비트코인": pct, "승률": win, "거래당평균": lambda v: "" if pd.isna(v) else f"{v:+.3%}",
           "A승률": win, "B승률": win, "C승률": win, "롱손익": usd, "숏손익": usd, "손익(달러)": usd}
    pd.set_option("display.width", 250)
    print("\n" + out.to_string(index=False, formatters=fmt))

    print("\n===== 2년 전체 등급별 =====")
    for gr in "ABC":
        g = tr[tr["grade"] == gr]
        print(f"  {gr}급: {len(g):,}건, 승률 {g['win'].mean():.1%}, 거래당 {g['net'].mean():+.3%}, "
              f"5배 익절 {(g['reason'] == 'tp').mean():.0%}, 손익 {g['pnl_usd'].sum():+,.0f}달러")
    print(f"  합계: {len(tr):,}건, 승률 {tr['win'].mean():.1%}, 손익 {tr['pnl_usd'].sum():+,.0f}달러 "
          f"(롱 {tr.loc[tr['side'] == 'long', 'pnl_usd'].sum():+,.0f} / 숏 {tr.loc[tr['side'] == 'short', 'pnl_usd'].sum():+,.0f})")

    rep = ROOT / "reports"
    rep.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    out.to_csv(rep / f"fabio_crypto_monthly_{stamp}.csv", index=False, encoding="utf-8-sig")
    tr.to_csv(rep / f"fabio_crypto_trades_{stamp}.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장: reports/fabio_crypto_monthly_{stamp}.csv, reports/fabio_crypto_trades_{stamp}.csv")
    print(f"승률 = 비용({cost_rt:.2%}) 빼고도 플러스로 끝난 거래 비율. 손익은 등급별 비중(A 3,000/B 2,000/C 1,500달러) 기준")


if __name__ == "__main__":
    main()
