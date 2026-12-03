from .base import Strategy

# 일봉 백테스트 엔진(engine.py)용 전략 등록표: {"이름": 전략 클래스}
# 지금은 비어 있음 (이전 전략은 2026-12-03 모두 삭제, git 기록에 남아 있음).
STRATEGIES: dict[str, type[Strategy]] = {}

__all__ = ["Strategy", "STRATEGIES"]
