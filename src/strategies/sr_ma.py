"""
=====================================================================
 sr_ma.py : 사용자 매매법 "박스권 + 돌파 뒤 옛 천장 되돌림" (일봉 데이터, 장중 매매)
=====================================================================

사용자가 정한 규칙 (2026-12-03 대화. 예시: 마이크론·인텔·리커전 차트)
  [박스권]  바닥에 2번 이상, 천장(저항)에 2번 이상 닿은 구간.
  [매수 ①] 박스권이 생긴 뒤 바닥에 다시 닿으면 바닥 가격에 산다.            (kind = "box")
  [매수 ②] 박스 천장보다 +5% 위로 가면 '뚫었다'고 보고, 나중에 처음 옛 천장 가격으로
            돌아오면 그 가격에 산다.                                           (kind = "retest")
            이평선은 보지 않는다 (2026-12-03 사용자: "이평선도 없애자, 천장만 고려해").
  [매도]    직전 고점 근처에서 장중에 판다.
  [손절]    지지선(산 가격) 기준 -3% 에 닿으면 실패로 보고 장중에 판다.
  한 종목은 한 번에 하나만 보유. 손절 뒤 다시 사도 된다.

"제가 정한 값" (사용자가 '추천대로' 한 것 포함, Params 기본값)
  - 고점·저점    : 앞뒤 5일 중 가장 높은/낮은 날 (swing_k=5). 뒤 5일이 지나야 확정.
  - 같은 선      : 서로 3% 이내인 고점끼리, 저점끼리 (line_tol=0.03). 선 가격 = 그 점들의 평균.
                   같은 날 근처(5일 안)에서 생긴 점은 1번으로 센다.
  - 박스 크기    : 천장이 바닥보다 5% 이상 높아야 박스 (min_height=0.05)
  - 유효기간     : 고점·저점이 생긴 뒤 250거래일 (lookback=250)
  - 돌파         : 천장 +5% 위에서 마감 (breakout=0.05). 그 천장이 한 번이라도 박스의 천장이었어야 함
                   (바닥이 먼저 깨졌어도 됨. 예: 마이크론 2025년 4월 바닥 깨짐 → 6월 천장 돌파).
  - 박스 깨짐    : 바닥보다 3% 넘게 아래에서 마감 (box_break=0.03)
  - 직전 고점    : 산 날 전 60거래일 최고가, 그 1% 아래에서 매도
  - 갭 하락 매수 금지: 시작가가 이미 매수 가격보다 5% 넘게 아래면 안 산다
  - 비용         : 살 때·팔 때 각각 0.1% (config.yaml 미국 수수료+슬리피지)

일봉으로 장중 매매를 계산하는 방법 (미래 정보 금지)
  - 고점·저점과 박스는 '어제까지' 확정된 것만 쓴다.
  - 오늘 저가가 매수 가격 아래까지 내려갔으면 그 가격에 샀다고 본다 (시작가가 이미 아래면 시작가).
  - 같은 날 손절선과 목표가에 둘 다 닿을 수 있으면 손절 먼저 (불리한 쪽).
  - 산 날 저가가 손절선 아래면 그날 손절, 시작가가 이미 손절선 아래면 시작가에 판 것으로 본다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MA_LIST = (5, 10, 20, 50, 100, 125, 150, 200, 250, 300)   # 차트에 그리는 이평선 (매매에는 안 씀)


@dataclass
class Params:
    swing_k: int = 5
    lookback: int = 250
    line_tol: float = 0.03
    min_height: float = 0.05
    breakout: float = 0.05
    box_break: float = 0.03
    gap_guard: float = 0.05
    prev_high_days: int = 60
    sell_near: float = 0.01
    stop: float = 0.03
    cost_side: float = 0.001


@dataclass
class Trade:
    symbol: str
    kind: str                    # box(박스 바닥) / retest(돌파 뒤 옛 천장)
    support: float
    buy_line: str
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: pd.Timestamp
    exit_price: float
    reason: str                  # target(직전 고점) / stop(지지선 -3%) / open(아직 보유) / signal
    days: int
    ret: float                   # 비용 뺀 수익률
    support_from: pd.Timestamp | None = None   # 그 선이 처음 생긴 날 (차트에 선을 긋는 시작점)


@dataclass
class _Line:
    """같은 가격대(3% 이내)에 여러 번 닿은 고점들 또는 저점들."""
    members: list = field(default_factory=list)   # [(날짜 번호, 가격)]
    broken: bool = False         # 저점선: 아래로 깨짐 / 고점선: 위로 돌파됨
    box_top: bool = False        # 고점선: 돌파될 때 박스의 천장이었음
    used: bool = False           # 고점선: 돌파 뒤 첫 되돌림 매수를 했음(또는 기회 없음)

    @property
    def level(self) -> float:
        return float(np.mean([m[1] for m in self.members]))

    @property
    def first(self) -> int:
        return self.members[0][0]

    @property
    def last(self) -> int:
        return self.members[-1][0]


def _add_point(lines: list[_Line], j: int, price: float, p: Params) -> None:
    for ln in lines:
        if not ln.broken and abs(price / ln.level - 1) <= p.line_tol:
            if j - ln.last > p.swing_k:            # 다른 출렁임에서 생긴 점만 '한 번 더'로 센다
                ln.members.append((j, price))
            return
    lines.append(_Line([(j, price)]))


def _boxes(lows: list[_Line], highs: list[_Line], p: Params) -> list[tuple[_Line, _Line]]:
    """바닥 2번 이상 + 천장 2번 이상 + 천장이 바닥보다 5% 이상 높은 (바닥, 천장) 쌍."""
    out = []
    for lo in lows:
        if lo.broken or len(lo.members) < 2:
            continue
        for hi in highs:
            if not hi.broken and len(hi.members) >= 2 and hi.level >= lo.level * (1 + p.min_height):
                out.append((lo, hi))
    return out


def find_trades(df: pd.DataFrame, symbol: str = "", p: Params | None = None,
                signals_only: bool = False) -> list[Trade]:
    """signals_only=True: 팔지 않는다고 보고 매수 신호만 전부 모은다 (reason='signal')."""
    p = p or Params()
    o, h, l, c = (df[x].to_numpy(dtype=float) for x in ("open", "high", "low", "close"))
    dates, n_days, k = df.index, len(df), p.swing_k
    lows: list[_Line] = []
    highs: list[_Line] = []
    trades: list[Trade] = []
    pos: dict | None = None

    for i in range(1, n_days):
        # ---- [1] 어제 확정된 고점·저점을 선에 추가 (j 일의 점은 j+k 일 마감 뒤 확정) ----
        j = i - 1 - k
        if j >= k:
            if h[j] >= h[j - k: j + k + 1].max():
                _add_point(highs, j, h[j], p)
            if l[j] <= l[j - k: j + k + 1].min():
                _add_point(lows, j, l[j], p)
        for lines in (lows, highs):
            for ln in lines:
                ln.members = [m for m in ln.members if i - m[0] <= p.lookback]
        lows = [x for x in lows if x.members]
        highs = [x for x in highs if x.members and not (x.broken and x.used)]

        # ---- [2] 보유 중이면 팔지 확인 / 아니면 매수 확인 ----
        if pos is not None:
            px, why = _check_exit(pos, i, o, h, l)
            if px is not None:
                trades.append(_close(symbol, pos, dates, i, px, why, p))
                pos = None
        else:
            pos = _check_entry(i, o, h, l, c, lows, highs, p)
            if pos is not None and signals_only:
                trades.append(_close(symbol, pos, dates, i, pos["entry"], "signal", p))
                pos = None
            if pos is not None and l[i] <= pos["stop"]:      # 산 날 손절선까지 내려감 (불리하게 가정)
                trades.append(_close(symbol, pos, dates, i, pos["stop"], "stop", p))
                pos = None

        # ---- [3] 오늘 마감으로 선 상태 갱신 (박스 깨짐, 천장 돌파) ----
        for _, hi in _boxes(lows, highs, p):
            hi.box_top = True                                 # 한 번이라도 박스의 천장이었던 선
        for hi in highs:
            if not hi.broken and hi.last + k < i and c[i] > hi.level * (1 + p.breakout):
                hi.broken = True
                hi.used = not hi.box_top                      # 박스 천장이 아니었으면 되돌림 매수 없음
        for lo in lows:
            if not lo.broken and lo.last + k < i and c[i] < lo.level * (1 - p.box_break):
                lo.broken = True

    if pos is not None:
        trades.append(_close(symbol, pos, dates, n_days - 1, c[-1], "open", p))
    return trades


def _check_entry(i, o, h, l, c, lows, highs, p: Params):
    cands = []
    for lo, hi in _boxes(lows, highs, p):                   # 매수 ① 박스 바닥
        if lo.level < c[i - 1] < hi.level * (1 + p.breakout):
            cands.append((lo.level, "box", lo))
    for hi in highs:                                        # 매수 ② 돌파 뒤 처음 옛 천장으로 돌아옴
        if hi.broken and hi.box_top and not hi.used and c[i - 1] > hi.level:
            cands.append((hi.level, "retest", hi))
    best = None
    for v, kind, ln in cands:
        if l[i] <= v and o[i] >= v * (1 - p.gap_guard) and (best is None or v > best[0]):
            best = (v, kind, ln)
    if best is None:
        return None
    v, kind, ln = best
    if kind == "retest":
        ln.used = True
    entry = min(o[i], v)
    prev_high = h[max(0, i - p.prev_high_days): i].max()
    target = prev_high * (1 - p.sell_near)
    return {"entry": entry, "i": i, "line": "bottom" if kind == "box" else "old_top", "support": v,
            "kind": kind, "from": ln.first, "stop": v * (1 - p.stop),
            "target": target if target > entry else None}


def _check_exit(pos, i, o, h, l):
    """손절선(지지선 -3%)과 목표가(직전 고점 근처)를 장중에 확인. 둘 다 가능하면 손절 먼저."""
    stop, tgt = pos["stop"], pos["target"]
    if o[i] <= stop:
        return o[i], "stop"
    if tgt is not None and o[i] >= tgt:
        return o[i], "target"
    if l[i] <= stop:
        return stop, "stop"
    if tgt is not None and h[i] >= tgt:
        return tgt, "target"
    return None, None


def _close(symbol, pos, dates, i, px, reason, p: Params) -> Trade:
    ret = (px * (1 - p.cost_side)) / (pos["entry"] * (1 + p.cost_side)) - 1
    return Trade(symbol, pos["kind"], pos["support"], pos["line"], dates[pos["i"]], pos["entry"],
                 dates[i], px, reason, i - pos["i"], ret, dates[pos["from"]])


def prev_mas(close: pd.Series) -> dict[int, np.ndarray]:
    """어제까지의 종가로 만든 이평선 (참고용, 매매 규칙에는 안 씀)."""
    return {n: close.rolling(n).mean().shift(1).to_numpy() for n in MA_LIST}
