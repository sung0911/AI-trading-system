from .base import Strategy

# 일봉 백테스트 엔진(engine.py)용 전략 등록표: {"이름": 전략 클래스}
# 지금은 비어 있음 (박스권·지지선 전략은 2026-11-25 삭제).
# 1분봉 스캘핑(파비오식)은 src/strategies/fabio.py + scripts/sim_fabio.py 로 따로 돌린다.
STRATEGIES: dict[str, type[Strategy]] = {}

__all__ = ["Strategy", "STRATEGIES"]
