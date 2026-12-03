"""토스증권 Open API에서 '시세만' 받아 오는 부품.

주문·계좌 기능은 일부러 넣지 않았다 (CLAUDE.md 절대 규칙: 실제 주문 코드 금지).
키는 .env 파일의 TOSS_API_KEY, TOSS_API_SECRET 에서 읽고, 화면에 출력하지 않는다.

접속 시험:  python -m src.toss_data 005930
"""
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BASE_URL = "https://openapi.tossinvest.com"
ENV_PATH = Path(__file__).resolve().parent.parent / ".env"


def _read_env() -> dict:
    """.env 파일을 '이름=값' 목록으로 읽는다."""
    values = {}
    for line in ENV_PATH.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            values[name.strip()] = value.strip().strip('"').strip("'")
    return values


def _send(request: urllib.request.Request) -> dict:
    """요청을 보내고 답(JSON)을 받는다. 실패하면 토스가 알려 준 이유를 보여 준다."""
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"토스 접속 실패 (HTTP {error.code}): {body}") from None


def get_token() -> str:
    """키로 '출입증(access token)'을 발급받는다. 이후 요청에는 이 출입증을 쓴다."""
    env = _read_env()
    form = urllib.parse.urlencode({
        "grant_type": "client_credentials",
        "client_id": env["TOSS_API_KEY"],
        "client_secret": env["TOSS_API_SECRET"],
    }).encode()
    request = urllib.request.Request(
        f"{BASE_URL}/oauth2/token",
        data=form,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    return _send(request)["access_token"]


def _get(token: str, path: str, params: dict) -> dict:
    url = f"{BASE_URL}{path}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    return _send(request)["result"]


def get_prices(token: str, symbols: list) -> list:
    """현재가. 예: get_prices(token, ["005930"])"""
    return _get(token, "/api/v1/prices", {"symbols": ",".join(symbols)})


def get_candles(token: str, symbol: str, interval: str = "1m", count: int = 200,
                before: str = None) -> dict:
    """봉 데이터. interval 은 "1m"(1분봉) 또는 "1d"(일봉), 한 번에 최대 200개.

    더 옛날 것은 결과의 nextBefore 값을 before 에 넣어 다시 요청한다.
    """
    params = {"symbol": symbol, "interval": interval, "count": count}
    if before:
        params["before"] = before
    return _get(token, "/api/v1/candles", params)


if __name__ == "__main__":
    code = sys.argv[1] if len(sys.argv) > 1 else "005930"
    try:
        price = get_prices(get_token(), [code])
    except RuntimeError as error:
        sys.exit(str(error))
    print(json.dumps(price, ensure_ascii=False, indent=2))
