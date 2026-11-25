"""
=====================================================================
 strategies/fabio.py : 파비오 발렌티니식 스캘핑 (유튜브 "슈퍼트레이더" 영상 5Dw6uOojxDQ)
=====================================================================

영상의 핵심 (1분봉에 적용)
  ① 시장 구조로 추세 판단 : 고점·저점이 같이 높아지면 상승, 같이 낮아지면 하락
  ② 볼륨 프로파일의 최대 거래량선(POC) : 추세가 바뀐 뒤로 거래가 가장 많이 된 가격
  ③ 유동성 흡수 : CVD(시장가 매수 − 매도 누적)는 내려가는데 가격은 버팀 → 아래서 받아줌 (매수 근거)
                  CVD는 올라가는데 가격은 막힘 → 위에서 받아줌 (매도 근거)
  ④ 진입 : 가격이 POC를 뚫는 캔들 종가 (매수=위로, 매도=아래로)
  ⑤ 손절 : 직전 저점 바로 아래 (매도는 직전 고점 바로 위)
  ⑥ 익절 : 손익비 5배 (영상의 A급 예시)
  ⑦ 등급 : 근거가 많이 겹칠수록 A급 → 비중 크게 (A 3,000 / B 2,000 / C 1,500달러)
           추세를 거스르는 매매는 무조건 C급

  ★ 근거 3가지 (매수 기준, 매도는 반대)
      (a) 추세가 상승       (b) 직전 15분 동안 유동성 흡수       (c) 진입 봉에서 CVD가 고개를 듦
      3개 = A급, 2개 = B급, 1개 = C급, 추세 반대 = C급

★ 우리 데이터로는 똑같이 못 하는 부분 (근사치로 대신함)
  - CVD : 진짜 CVD는 체결 하나하나가 "시장가 매수냐 매도냐"를 알아야 한다.
          1분봉엔 거래량 합계만 있어서 "종가가 봉의 어디서 끝났나"로 추정한다.
          추정 델타 = 거래량 × (2×종가 − 고가 − 저가) ÷ (고가 − 저가)
          (종가가 고가 근처 → 대부분 매수, 저가 근처 → 대부분 매도로 봄)
  - 호가창(지정가 매도벽) : 데이터에 없음 → 사용 안 함
  - 볼륨 프로파일 구간 : 영상 지표처럼 "추세가 바뀐 시점부터 지금까지" (최대 390분)
                         각 1분봉 거래량을 그 봉의 평균가격(고·저·종 평균) 칸에 쌓아 30칸으로 계산

영상에 숫자가 없어 제가 정한 값 (아래 상수)
  - 고점·저점 : 앞뒤 10개 봉보다 높은/낮은 봉 (10분 뒤 확정)
  - 직전 저점/고점(손절) : 최근 10개 봉의 최저가/최고가
  - 흡수 : 직전 15개 봉에서 CVD가 그 기간 거래량의 15% 이상 반대로 움직였는데
           가격은 ATR의 0.5배보다 덜 밀림
  - B·C급 익절 : 영상에 없음 → A급과 같은 5배
  - 진입 시간 9:35~15:30, 장 마감 전 무조건 청산
  - 미래 정보 사용 없음: 모든 판단은 그 봉 종가까지의 정보로만
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PIVOT_K = 10        # 시장 구조용 고점/저점: 앞뒤 10개 봉
SWING_N = 10        # 손절용 직전 저점/고점: 최근 10개 봉
ABS_WIN = 15        # 유동성 흡수 확인 구간: 직전 15개 봉
ABS_FRAC = 0.15     # 흡수: CVD가 구간 거래량의 15% 이상 반대로 움직임
HOLD_ATR = 0.5      # 흡수: 가격은 ATR×0.5보다 덜 밀림
VP_BINS = 30        # 볼륨 프로파일 칸 수
VP_MAX = 390        # 볼륨 프로파일 최대 길이 (하루치)
TP_R = 5.0          # 익절 = 손절 폭 × 5
GRADE_SIZE = {"A": 3000, "B": 2000, "C": 1500}   # 등급별 진입 금액 (영상 예시, 달러)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def confirmed_pivots(df: pd.DataFrame, k: int):
    """t 시점에 "확정된" 고점/저점: t-k 봉이 앞뒤 k개보다 높으면/낮으면 고점/저점 (t에야 앎)."""
    w = 2 * k + 1
    ph = (df["high"] == df["high"].rolling(w, center=True).max()).shift(k, fill_value=False)
    pl = (df["low"] == df["low"].rolling(w, center=True).min()).shift(k, fill_value=False)
    return ph.to_numpy(bool), pl.to_numpy(bool)


def proxy_cvd(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """델타(봉별)와 CVD(하루마다 0에서 다시 시작).
    df에 "delta" 열이 있으면 그걸 쓴다 (코인: 바이낸스 테이커 매수량으로 만든 진짜에 가까운 델타).
    없으면 종가 위치로 추정한다 (주식)."""
    if "delta" in df.columns:
        delta = df["delta"].to_numpy(float)
        cvd = pd.Series(delta, index=df.index).groupby(df.index.date).cumsum().to_numpy()
        return delta, cvd
    h, l, c, v = (df[k].to_numpy(float) for k in ("high", "low", "close", "volume"))
    rng = h - l
    clv = np.where(rng > 0, (2 * c - h - l) / np.where(rng > 0, rng, 1), 0.0)
    delta = v * clv
    cvd = pd.Series(delta, index=df.index).groupby(df.index.date).cumsum().to_numpy()
    return delta, cvd


def structure_and_poc(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """봉마다 (시장 구조 추세 +1/0/-1, 그 시점의 최대 거래량선 POC)."""
    h, l, c, v = (df[k].to_numpy(float) for k in ("high", "low", "close", "volume"))
    tp = (h + l + c) / 3
    ph, pl = confirmed_pivots(df, PIVOT_K)
    n = len(df)
    trend = np.zeros(n, dtype=int)
    poc = np.full(n, np.nan)
    highs: list[float] = []
    lows: list[float] = []
    cur, start = 0, 0
    for t in range(n):
        if ph[t]:
            highs = (highs + [h[t - PIVOT_K]])[-2:]
        if pl[t]:
            lows = (lows + [l[t - PIVOT_K]])[-2:]
        new = 0
        if len(highs) == 2 and len(lows) == 2:
            if highs[1] > highs[0] and lows[1] > lows[0]:
                new = 1
            elif highs[1] < highs[0] and lows[1] < lows[0]:
                new = -1
        if new != cur:                                  # 추세가 바뀜 → 볼륨 프로파일 새로 시작
            cur, start = new, t
        trend[t] = cur
        s = max(start, t - VP_MAX + 1)
        if t - s + 1 < 10:                              # 너무 짧으면 직전 하루치로
            s = max(0, t - 60)
        lo, hi = l[s:t + 1].min(), h[s:t + 1].max()
        if hi <= lo:
            poc[t] = c[t]
            continue
        idx = np.clip(((tp[s:t + 1] - lo) / (hi - lo) * VP_BINS).astype(int), 0, VP_BINS - 1)
        k = int(np.argmax(np.bincount(idx, weights=v[s:t + 1], minlength=VP_BINS)))
        poc[t] = lo + (k + 0.5) * (hi - lo) / VP_BINS
    return trend, poc


def signals(df: pd.DataFrame, session: bool = True) -> list[tuple[int, int, float, str]]:
    """[(봉 번호, +1 매수/-1 매도, 손절가, 등급)]. POC를 종가로 뚫는 봉만 후보.
    session=True : 미국 주식 (9:35~15:30에만 진입)
    session=False: 코인 (24시간)"""
    h, l, c, v = (df[k].to_numpy(float) for k in ("high", "low", "close", "volume"))
    delta, cvd = proxy_cvd(df)
    trend, poc = structure_and_poc(df)
    a = atr(df).to_numpy()
    lo10 = df["low"].rolling(SWING_N).min().to_numpy()
    hi10 = df["high"].rolling(SWING_N).max().to_numpy()
    tod = df.index.hour * 60 + df.index.minute
    day = np.asarray(df.index.date)
    out = []
    for t in range(ABS_WIN + 2, len(df)):
        if session and (tod[t] < 9 * 60 + 35 or tod[t] > 15 * 60 + 30):
            continue
        up = c[t] > poc[t] and c[t - 1] <= poc[t - 1]
        dn = c[t] < poc[t] and c[t - 1] >= poc[t - 1]
        if not (up or dn):
            continue
        d = 1 if up else -1
        w0, w1 = t - 1 - ABS_WIN, t - 1
        same_day = day[w0] == day[t]                     # CVD는 하루 단위라 전날과 비교하지 않음
        vol_w = v[w0 + 1:w1 + 1].sum()
        dcvd = cvd[w1] - cvd[w0] if same_day else 0.0
        dpx = c[w1] - c[w0]
        absorbed = same_day and vol_w > 0 and (
            (d > 0 and dcvd <= -ABS_FRAC * vol_w and dpx >= -HOLD_ATR * a[t]) or
            (d < 0 and dcvd >= ABS_FRAC * vol_w and dpx <= HOLD_ATR * a[t]))
        cvd_turn = delta[t] * d > 0                       # 진입 봉의 델타가 진입 방향
        with_trend = trend[t] == d
        if trend[t] == -d:
            grade = "C"                                   # 추세를 거스르는 매매 = C급
        else:
            n_ok = int(with_trend) + int(absorbed) + int(cvd_turn)
            if n_ok == 0:
                continue
            grade = {3: "A", 2: "B", 1: "C"}[n_ok]
        out.append((t, d, lo10[t] if d > 0 else hi10[t], grade))
    return out


def signal_events(df: pd.DataFrame, session: bool = True) -> pd.DataFrame:
    """POC를 종가로 뚫는 모든 순간(등급 상관없이) + 그 순간의 여러 "근거 후보" 값.
    어떤 근거가 진짜로 승률을 올리는지 데이터로 확인하려고 만든 표. 모든 값은 그 봉 종가까지의 정보만 사용.

    열 (d = +1 매수 / -1 매도, 값은 모두 "진입 방향 기준"으로 맞춤 → 클수록 진입 방향에 유리)
      trend      : 시장 구조 추세 × d            (+1 순행, 0 횡보, -1 역행)
      absorb     : 직전 15봉 흡수 세기            (CVD가 반대로 움직인 양 ÷ 그동안 거래량)
      hold       : 직전 15봉 가격 변화 ÷ ATR × d   (가격이 진입 방향으로 버텼나/갔나)
      bar_delta  : 진입 봉 델타 ÷ 진입 봉 거래량 × d (그 순간 시장가 매수·매도 쏠림)
      rel_vol    : 진입 봉 거래량 ÷ 직전 20봉 평균 (거래량이 터졌나)
      risk_atr   : 손절 폭 ÷ ATR                  (손절이 넓은가 좁은가)
      day_move   : 그날 시가 대비 위치 × d         (그날 흐름과 같은 방향인가)
      htf_move   : 60봉 전 대비 변화 × d           (큰 흐름 = 1시간 추세)
      cvd60      : 60봉 CVD 변화 ÷ 60봉 거래량 × d  (1시간 동안 시장가 쏠림)
      vp_len     : 볼륨 프로파일 길이(분)           (추세가 바뀐 지 얼마나 됐나)
      hour       : 시각 (주식은 뉴욕, 코인은 UTC)
    """
    o, h, l, c, v = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    delta, cvd = proxy_cvd(df)
    trend, poc = structure_and_poc(df)
    a = atr(df).to_numpy()
    lo10 = df["low"].rolling(SWING_N).min().to_numpy()
    hi10 = df["high"].rolling(SWING_N).max().to_numpy()
    vol20 = df["volume"].rolling(20).mean().shift(1).to_numpy()
    day_open = df.groupby(df.index.date)["open"].transform("first").to_numpy()
    # 볼륨 프로파일 길이: 추세가 바뀐 뒤 몇 봉째인가
    chg = np.r_[True, trend[1:] != trend[:-1]]
    seg = np.cumsum(chg)
    vp_len = pd.Series(1, index=df.index).groupby(seg).cumsum().to_numpy()
    tod = df.index.hour * 60 + df.index.minute
    day = np.asarray(df.index.date)
    rows = []
    for t in range(max(ABS_WIN + 2, 61), len(df)):
        if session and (tod[t] < 9 * 60 + 35 or tod[t] > 15 * 60 + 30):
            continue
        up = c[t] > poc[t] and c[t - 1] <= poc[t - 1]
        dn = c[t] < poc[t] and c[t - 1] >= poc[t - 1]
        if not (up or dn) or a[t] <= 0:
            continue
        d = 1 if up else -1
        w0, w1 = t - 1 - ABS_WIN, t - 1
        same = day[w0] == day[t]
        vol_w = v[w0 + 1:w1 + 1].sum()
        stop = lo10[t] if d > 0 else hi10[t]
        v60 = v[t - 59:t + 1].sum()
        rows.append(dict(
            t=t, d=d, stop=stop,
            trend=int(trend[t] * d),
            absorb=(-(cvd[w1] - cvd[w0]) * d / vol_w) if same and vol_w > 0 else 0.0,
            hold=(c[w1] - c[w0]) / a[t] * d,
            bar_delta=delta[t] / v[t] * d if v[t] > 0 else 0.0,
            rel_vol=v[t] / vol20[t] if vol20[t] > 0 else np.nan,
            risk_atr=(c[t] - stop) * d / a[t],
            day_move=(c[t] / day_open[t] - 1) * d,
            htf_move=(c[t] / c[t - 60] - 1) * d,
            cvd60=((cvd[t] - cvd[t - 60]) / v60 * d) if day[t - 60] == day[t] and v60 > 0 else np.nan,
            vp_len=int(vp_len[t]),
            hour=int(df.index[t].hour),
        ))
    return pd.DataFrame(rows)


def run_trades(df: pd.DataFrame, sigs, min_risk: float = 0.0005, max_risk: float = 0.03,
               max_bars: int | None = None) -> list[dict]:
    """신호 → 거래. 그 봉 종가에 진입, 손절 / 5R 익절 / 청산. 한 종목은 한 번에 한 거래.
    max_bars=None : 장 마감에 청산 (주식)
    max_bars=240  : 진입 후 240분이 지나면 청산 (코인은 장 마감이 없어서)"""
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    day = np.asarray(df.index.date) if max_bars is None else None   # 코인(시간 청산)은 날짜가 필요 없음
    trades, busy_until = [], -1
    for t, d, stop, grade in sigs:
        if t <= busy_until or np.isnan(stop):
            continue
        entry = c[t]
        risk = (entry - stop) * d
        if not (min_risk * entry <= risk <= max_risk * entry):
            continue                                     # 손절 폭이 0에 가깝거나 너무 크면 건너뜀
        tp = entry + TP_R * risk * d
        j, px, why = t, c[t], "day_close" if max_bars is None else "time_exit"
        while j + 1 < len(df) and (day[j + 1] == day[t] if max_bars is None else j + 1 - t <= max_bars):
            j += 1
            if d > 0:
                if o[j] <= stop: px, why = o[j], "stop"; break
                if l[j] <= stop: px, why = stop, "stop"; break
                if h[j] >= tp:   px, why = tp, "tp"; break
            else:
                if o[j] >= stop: px, why = o[j], "stop"; break
                if h[j] >= stop: px, why = stop, "stop"; break
                if l[j] <= tp:   px, why = tp, "tp"; break
            px = c[j]
        busy_until = j
        trades.append(dict(entry_time=df.index[t], exit_time=df.index[j], side="long" if d > 0 else "short",
                           grade=grade, entry=entry, stop=stop, tp=tp, exit=px, reason=why,
                           gross=(px / entry - 1) * d, r_mult=(px - entry) * d / risk))
    return trades
