"""
=====================================================================
 scripts/fabio_feature_study.py : 파비오식 진입에서 "어떤 근거가 진짜 승률을 올리나" 데이터로 확인
=====================================================================
  1) 코인 2년치 1분봉에서 "가격이 POC를 종가로 뚫는 모든 순간"을 모은다 (등급 상관없이)
  2) 각 순간마다 근거 후보 11가지 값을 기록 (fabio.signal_events 설명 참고)
  3) 각 순간을 실제 거래처럼 끝까지 따라가 결과(승/패, 손익)를 붙인다
  4) ★ 과최적화 방지: 앞 16개월(학습)과 뒤 8개월(검증)을 나눠서
       근거 값을 5단계(하위 20% ~ 상위 20%)로 나눴을 때 승률이 어떻게 변하는지 둘 다 보여준다
       → 학습·검증 양쪽에서 같은 방향으로 좋아지는 근거만 "진짜 근거" 후보
  5) 진짜 근거 후보로 새 A/B/C 등급을 만들고, 검증 기간에서만 성적을 확인

  - 코인 후보: 지금 거래대금 상위 30개 중 금·주식·래핑 토큰 제외, 날마다 전날 거래대금 상위 20개만
  - 비용: 선물 수수료 0.05% + 슬리피지 0.01% (왕복 0.12%), 손절 = 직전 10봉, 익절 5R, 240분 뒤 청산

사용법
  python scripts/fabio_feature_study.py
"""
from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.crypto_data import fetch_month, top_symbols  # noqa: E402
from src.strategies.fabio import signal_events  # noqa: E402

FEE, SLIP, MAX_BARS = 0.0005, 0.0001, 240
CACHE = ROOT / "data" / "cache" / "crypto_1m_monthly"
# 일반 코인이 아닌 것 (금 토큰, 래핑 BTC, 바이낸스 주식 토큰)
NOT_COIN = {"XAUTUSDT", "PAXGUSDT", "WBTCUSDT", "RWUSDUSDT", "SOXSBUSDT", "SPCXBUSDT", "MUBUSDT", "SNDKBUSDT",
            "GOOGLBUSDT", "SOXLBUSDT", "NVDABUSDT", "CRCLBUSDT", "ANTBUSDT", "KORUBUSDT"}
FEATURES = ["trend", "absorb", "hold", "bar_delta", "rel_vol", "risk_atr", "day_move", "htf_move", "cvd60",
            "vp_len", "hour"]


def follow(o, h, l, c, t: int, d: int, stop: float, tp_r: float = 5.0):
    """run_trades와 같은 규칙으로 거래 하나를 따라감 (빠른 버전). 손절 폭이 이상하면 (nan, nan, None)."""
    entry = c[t]
    risk = (entry - stop) * d
    if not (0.0005 * entry <= risk <= 0.03 * entry):
        return np.nan, np.nan, None
    tp = entry + tp_r * risk * d
    end = min(len(c) - 1, t + MAX_BARS)
    for j in range(t + 1, end + 1):
        if d > 0:
            if o[j] <= stop: px, why = o[j], "stop"; break
            if l[j] <= stop: px, why = stop, "stop"; break
            if h[j] >= tp:   px, why = tp, "tp"; break
        else:
            if o[j] >= stop: px, why = o[j], "stop"; break
            if h[j] >= stop: px, why = stop, "stop"; break
            if l[j] <= tp:   px, why = tp, "tp"; break
    else:
        px, why = c[end], "time_exit"
    return (px / entry - 1) * d, (px - entry) * d / risk, why


def one_coin(symbol: str, months: list[str]):
    parts = [m for m in (fetch_month(symbol, ym, CACHE) for ym in months) if m is not None]
    if not parts:
        return symbol, pd.DataFrame(), pd.Series(dtype=float)
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated()]
    ev = signal_events(df, session=False)
    if ev.empty:
        return symbol, ev, df["quote_volume"].groupby(df.index.date).sum()
    # 각 순간을 독립된 거래로 따라감 (겹쳐도 각자 계산 → 근거별 비교가 공정해짐)
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    gross, rmult, reason = [], [], []
    for t, d, stop in zip(ev["t"].to_numpy(), ev["d"].to_numpy(), ev["stop"].to_numpy()):
        g, rm, why = follow(o, h, l, c, int(t), int(d), float(stop))
        gross.append(g); rmult.append(rm); reason.append(why)
    ev["entry_time"] = df.index[ev["t"].to_numpy()]
    ev["gross"], ev["r_mult"], ev["reason"] = gross, rmult, reason
    ev.insert(0, "symbol", symbol)
    return symbol, ev.dropna(subset=["gross"]), df["quote_volume"].groupby(df.index.date).sum()


def bucket_table(ev: pd.DataFrame, f: str) -> pd.DataFrame:
    """근거 f 값을 5단계로 나눠 단계별 승률·평균 (학습 기간 기준 구간을 검증 기간에도 그대로 적용)."""
    tr = ev[ev["part"] == "학습"]
    if f in ("trend", "hour"):
        edges = None
    else:
        edges = np.unique(np.nanquantile(tr[f], [0, .2, .4, .6, .8, 1]))
        edges[0], edges[-1] = -np.inf, np.inf
    out = []
    for part in ("학습", "검증"):
        g = ev[ev["part"] == part]
        key = g[f] if edges is None else pd.cut(g[f], edges, labels=[f"{i + 1}단계" for i in range(len(edges) - 1)])
        s = g.groupby(key, observed=True).agg(n=("net", "size"), win=("win", "mean"), avg=("net", "mean"))
        s.columns = pd.MultiIndex.from_product([[part], ["건수", "승률", "평균"]])
        out.append(s)
    return pd.concat(out, axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2024-11")
    ap.add_argument("--end", default="2026-10")
    ap.add_argument("--split", default="2026-03", help="이 달부터 검증 기간")
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    months = [p.strftime("%Y-%m") for p in pd.period_range(args.start, args.end, freq="M")]
    syms = [s for s in top_symbols(40) if s not in NOT_COIN][:30]
    print(f"코인 {len(syms)}개: {', '.join(s[:-4] for s in syms)}")

    evs, vals = [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(one_coin, s, months) for s in syms]
        for i, f in enumerate(as_completed(futs), 1):
            s, ev, v = f.result()
            print(f"  [{i}/{len(syms)}] {s}: 진입 후보 {len(ev):,}개")
            if len(ev):
                evs.append(ev)
            if len(v):
                vals[s] = v
    ev = pd.concat(evs, ignore_index=True)

    rank = pd.DataFrame(vals).sort_index().rank(axis=1, ascending=False)
    days = list(rank.index)
    prev_top = {days[i]: set(rank.columns[rank.iloc[i - 1] <= args.top]) for i in range(1, len(days))}
    ev["day"] = pd.to_datetime(ev["entry_time"]).dt.date
    ev = ev[[s in prev_top.get(d, ()) for s, d in zip(ev["symbol"], ev["day"])]].copy()
    ev["net"] = ev["gross"] - 2 * (FEE + SLIP)
    ev["win"] = ev["net"] > 0
    ev["month"] = pd.to_datetime(ev["entry_time"]).dt.strftime("%Y-%m")
    ev["part"] = np.where(ev["month"] < args.split, "학습", "검증")

    pd.set_option("display.width", 220)
    fmt = lambda x: f"{x:.1%}" if isinstance(x, float) and abs(x) < 1 else f"{x:,.0f}"
    base = ev.groupby("part").agg(n=("net", "size"), win=("win", "mean"), avg=("net", "mean"))
    print(f"\n전체 기준선 (아무 근거 없이 POC 돌파 전부):\n{base.to_string(formatters={'win': '{:.1%}'.format, 'avg': '{:+.3%}'.format})}")

    report = []
    for f in FEATURES:
        t = bucket_table(ev, f)
        print(f"\n----- 근거: {f} -----")
        print(t.to_string(float_format=lambda x: f"{x:.3f}"))
        report.append((f, t))

    out = ROOT / "reports" / "fabio_feature_events.parquet"
    ev.to_parquet(out)
    print(f"\n진입 후보 전체 저장: {out}")


if __name__ == "__main__":
    main()
