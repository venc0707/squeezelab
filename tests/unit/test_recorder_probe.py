"""Тесты проб для рекордера (P01-T04, P01-T05): REST-кандидаты и поток сделок WebSocket."""

from __future__ import annotations

import asyncio
import gzip
import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx
import pytest
from websockets.asyncio.server import ServerConnection, serve

from squeezelab.app.cli import main
from squeezelab.data.bingx_rest import BingXPublicClient
from squeezelab.data.recorder_probe import (
    WsProbeResult,
    build_rest_candidates,
    decode_message,
    probe_rest,
    probe_ws,
    render_rest,
    render_ws,
)

REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"
SYMBOL = "BNB-USDT"
NOW = 1_795_000_000_000
H = 3_600_000


def envelope(data: object, code: int = 0, msg: str = "") -> dict[str, object]:
    return {"code": code, "msg": msg, "data": data}


V2 = "/openApi/swap/v2/"
V3 = "/openApi/swap/v3/"


def exchange(routes: dict[str, httpx.Response]) -> httpx.MockTransport:
    """Фальшивый REST: путь -> ответ; незнакомые пути дают 404."""

    def handler(request: httpx.Request) -> httpx.Response:
        return routes.get(request.url.path, httpx.Response(404, text="Not Found"))

    return httpx.MockTransport(handler)


def ok(data: object) -> httpx.Response:
    return httpx.Response(200, json=envelope(data))


def run_rest(routes: dict[str, httpx.Response]):  # type: ignore[no-untyped-def]
    with BingXPublicClient(transport=exchange(routes), sleep=lambda _s: None) as client:
        return probe_rest(client, SYMBOL, now_ms=lambda: NOW, sleep=lambda _s: None)


# ------------------------------------------------------------------------ REST


def test_candidates_cover_everything_the_recorder_and_funding_need() -> None:
    names = [c.name for c in build_rest_candidates(SYMBOL)]
    assert names == [
        "server_time",
        "open_interest",
        "premium_index",
        "price",
        "ticker",
        "funding_history",
        "contracts",
    ]
    for candidate in build_rest_candidates(SYMBOL):
        assert len(candidate.paths) == 2  # v2 и запасной v3
        assert all(p.startswith("/openApi/swap/") for p in candidate.paths)


def test_probe_uses_the_first_path_that_answers_and_remembers_failures() -> None:
    results = run_rest(
        {
            V2 + "quote/openInterest": httpx.Response(404, text="Not Found"),
            V3 + "quote/openInterest": ok(
                {"symbol": SYMBOL, "openInterest": "1234.5", "time": NOW}
            ),
        }
    )
    oi = next(r for r in results if r.name == "open_interest")
    assert oi.ok
    assert oi.path == V3 + "quote/openInterest"
    assert oi.tried == [V2 + "quote/openInterest: HTTP 404"]
    assert oi.highlights["поля"] == f"symbol={SYMBOL}, openInterest=1234.5, time={NOW}"
    assert '"openInterest":"1234.5"' in oi.excerpt  # сырой ответ биржи, без пробелов


def test_server_time_offset_is_reported() -> None:
    results = run_rest({V2 + "server/time": ok({"serverTime": NOW + 250})})
    t = next(r for r in results if r.name == "server_time")
    assert t.highlights["часы биржи минус часы этой машины, мс"] == "250"
    assert t.highlights["поле времени"] == "serverTime"


def test_premium_index_picks_the_symbol_out_of_a_list() -> None:
    data = [
        {"symbol": "ETH-USDT", "markPrice": "3000"},
        {
            "symbol": SYMBOL,
            "markPrice": "636.1",
            "lastFundingRate": "0.0001",
            "nextFundingTime": NOW + H,
        },
    ]
    r = next(
        x for x in run_rest({V2 + "quote/premiumIndex": ok(data)}) if x.name == "premium_index"
    )
    assert "markPrice=636.1" in r.highlights["поля"]
    assert "ETH" not in r.highlights["поля"]


def test_funding_history_interval_is_measured_from_the_data() -> None:
    times = [NOW - 8 * H * k for k in range(5)]
    data = [{"symbol": SYMBOL, "fundingTime": t, "fundingRate": "0.0001"} for t in times]
    mixed = [*data[:2], {"symbol": SYMBOL, "fundingTime": times[1] - 4 * H, "fundingRate": "0"}]
    r = next(
        x for x in run_rest({V2 + "quote/fundingRate": ok(data)}) if x.name == "funding_history"
    )
    assert r.highlights["интервалы между расчётами, ч"] == "8"
    assert r.highlights["записей"] == "5"
    assert r.highlights["поля записи"] == "symbol, fundingTime, fundingRate"
    r2 = next(
        x for x in run_rest({V2 + "quote/fundingRate": ok(mixed)}) if x.name == "funding_history"
    )
    assert r2.highlights["интервалы между расчётами, ч"] == "4, 8"


def test_contract_entry_of_the_symbol_is_shown() -> None:
    data = [
        {"symbol": "BTC-USDT", "size": "0.0001"},
        {"symbol": SYMBOL, "size": "0.01", "tradeMinUSDT": "2"},
    ]
    r = next(x for x in run_rest({V2 + "quote/contracts": ok(data)}) if x.name == "contracts")
    assert r.highlights["контрактов в ответе"] == "2"
    assert '"size": "0.01"' in r.highlights[f"запись {SYMBOL}"]
    assert "BTC" not in r.highlights[f"запись {SYMBOL}"]


def test_failures_are_explained_and_do_not_stop_the_rest() -> None:
    routes = {
        V2 + "quote/price": httpx.Response(200, json=envelope(None, code=100400, msg="bad symbol")),
        V3 + "quote/price": httpx.Response(200, text="<html>не JSON</html>"),
        V2 + "quote/ticker": httpx.Response(200, json={"hello": "world"}),
        V3 + "quote/ticker": ok({"symbol": SYMBOL, "lastPrice": "636"}),
        V2 + "quote/openInterest": ok({"symbol": SYMBOL, "openInterest": "1"}),
    }
    results = {r.name: r for r in run_rest(routes)}
    price = results["price"]
    assert not price.ok
    assert price.error is not None
    assert any("code=100400" in t and "bad symbol" in t for t in price.tried)
    assert any("ответ не JSON" in t for t in price.tried)
    ticker = results["ticker"]
    assert ticker.ok
    assert ticker.path == V3 + "quote/ticker"
    assert any("не конверт BingX" in t for t in ticker.tried)
    assert results["open_interest"].ok


def test_render_rest_lists_answers_and_silent_candidates() -> None:
    results = run_rest({V2 + "quote/openInterest": ok({"symbol": SYMBOL, "openInterest": "7"})})
    text = "\n".join(render_rest(results))
    assert "[open_interest] OI" in text
    assert f"адрес: {V2}quote/openInterest (HTTP 200)" in text
    assert "[price] последняя цена" in text
    assert "НЕТ ОТВЕТА: ни один из адресов-кандидатов не ответил с code=0" in text
    assert f"пробовали: {V2}quote/price: HTTP 404" in text


def test_http_errors_that_the_client_gives_up_on_are_recorded() -> None:
    results = run_rest({V2 + "server/time": httpx.Response(500, text="boom")})
    t = next(r for r in results if r.name == "server_time")
    assert not t.ok
    assert any("BingXHTTPError" in x or "HTTP" in x for x in t.tried)


# --------------------------------------------------------------------- decode


def test_decode_message_handles_gzip_plain_and_garbage() -> None:
    assert decode_message(gzip.compress("привет".encode())) == "привет"
    assert decode_message("Ping") == "Ping"
    assert decode_message(b"plain bytes") == "plain bytes"
    assert decode_message(b"\xff\xfe\x00") != ""  # не падает на мусоре


# ------------------------------------------------------------------- WebSocket

TRADE_1 = {
    "code": 0,
    "dataType": f"{SYMBOL}@trade",
    "data": [
        {"q": "0.10", "p": "636.10", "T": NOW, "m": False, "s": SYMBOL},
        {"q": "0.20", "p": "636.11", "T": NOW + 5, "m": True, "s": SYMBOL},
    ],
}
TRADE_2 = {
    "code": 0,
    "dataType": f"{SYMBOL}@trade",
    "data": {"q": "1", "p": "636.2", "T": NOW + 9, "m": False},
}
ACK = {"id": "squeezelab-probe", "code": 0, "msg": "SUCCESS", "dataType": "", "data": None}


def gz(obj: object) -> bytes:
    text = obj if isinstance(obj, str) else json.dumps(obj)
    return gzip.compress(text.encode("utf-8"))


async def serve_and_probe(
    handler: Callable[[ServerConnection], Awaitable[None]], seconds: float = 0.6
) -> WsProbeResult:
    async with serve(handler, "127.0.0.1", 0) as server:
        port = next(iter(server.sockets)).getsockname()[1]
        return await probe_ws(
            f"ws://127.0.0.1:{port}", SYMBOL, seconds, clock=lambda: (NOW + 120) / 1000
        )


def test_ws_probe_reads_gzip_messages_answers_ping_and_counts_trades() -> None:
    received: list[str] = []

    async def handler(ws: ServerConnection) -> None:
        received.append(str(await ws.recv()))  # подписка
        await ws.send(gz(ACK))
        await ws.send(gz("Ping"))
        received.append(str(await ws.recv()))  # ответ на Ping
        await ws.send(gz(TRADE_1))
        await ws.send(gz(TRADE_2))
        await ws.send(json.dumps(TRADE_2))  # обычный текст: тоже сообщение
        await ws.wait_closed()

    result = asyncio.run(serve_and_probe(handler))
    assert json.loads(received[0]) == {
        "id": "squeezelab-probe",
        "reqType": "sub",
        "dataType": f"{SYMBOL}@trade",
    }
    assert received[1] == "Pong"
    assert result.ok
    assert (result.messages, result.binary, result.text) == (5, 4, 1)
    assert result.pings == 1
    assert result.trades == 4  # 2 + 1 + 1
    assert result.trade_keys == ["q", "p", "T", "m", "s"]
    assert result.data_types == {"", f"{SYMBOL}@trade"}
    assert result.first_trade_lag_ms == 120
    assert result.ack is not None
    assert '"code": 0' in result.ack
    assert len(result.samples) == 4  # образцов не больше четырёх
    lines = "\n".join(render_ws(result))
    assert "сообщений: 5 (сжатых бинарных 4, текстовых 1); Ping от биржи: 1; сделок: 4" in lines
    assert "поля сделки: q, p, T, m, s" in lines
    assert "часы этой машины минус время первой сделки: 120 мс" in lines
    assert "сделок не пришло" not in lines


def test_ws_probe_with_a_silent_server_reports_no_trades() -> None:
    async def handler(ws: ServerConnection) -> None:
        await ws.recv()
        await ws.wait_closed()

    result = asyncio.run(serve_and_probe(handler, seconds=0.4))
    assert result.connected
    assert result.error is None
    assert result.messages == 0
    assert "сделок не пришло" in "\n".join(render_ws(result))


def test_ws_probe_records_a_dropped_connection() -> None:
    async def handler(ws: ServerConnection) -> None:
        await ws.recv()
        await ws.send(gz(TRADE_1))
        await ws.close()

    result = asyncio.run(serve_and_probe(handler, seconds=2))
    assert result.connected
    assert result.trades == 2
    assert result.error is not None
    assert "ConnectionClosed" in result.error
    assert not result.ok
    assert "ОБРЫВ" in "\n".join(render_ws(result))


def test_ws_probe_reports_a_refused_connection() -> None:
    async def scenario() -> WsProbeResult:
        async with serve(lambda ws: asyncio.sleep(0), "127.0.0.1", 0) as server:
            port = next(iter(server.sockets)).getsockname()[1]
        return await probe_ws(f"ws://127.0.0.1:{port}", SYMBOL, 1, connect_timeout=2)  # порт закрыт

    result = asyncio.run(scenario())
    assert not result.connected
    assert result.error is not None
    assert "НЕТ СОЕДИНЕНИЯ" in "\n".join(render_ws(result))


def test_ws_probe_ignores_proxy_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "WS_PROXY",
        "WSS_PROXY",
        "http_proxy",
        "https_proxy",
        "all_proxy",
    ):
        monkeypatch.setenv(name, "http://127.0.0.1:9")  # недостижимый прокси
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)

    async def handler(ws: ServerConnection) -> None:
        await ws.recv()
        await ws.send(gz(TRADE_1))
        await ws.wait_closed()

    result = asyncio.run(serve_and_probe(handler, seconds=0.5))
    assert result.ok
    assert result.trades == 2


# ------------------------------------------------------------------------------ CLI


def patch_client(monkeypatch: pytest.MonkeyPatch, transport: httpx.MockTransport) -> None:
    original = BingXPublicClient.__init__

    def patched(self: BingXPublicClient, base_url: str, **_kwargs: object) -> None:
        original(self, base_url, transport=transport, sleep=lambda _s: None)

    monkeypatch.setattr(BingXPublicClient, "__init__", patched)
    monkeypatch.setattr(time, "sleep", lambda _s: None)


def test_cli_rest_only(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    patch_client(
        monkeypatch,
        exchange({V2 + "quote/openInterest": ok({"symbol": SYMBOL, "openInterest": "5"})}),
    )
    code = main(["bingx-probe-recorder", "--skip-ws", "--config-dir", str(REPO_CONFIG)])
    out = capsys.readouterr().out
    assert code == 0
    assert "Проба API рекордера: символ BNB-USDT" in out
    assert "REST ответили: open_interest; не ответили: server_time, premium_index" in out
    assert "Слушаю поток сделок" not in out


def test_cli_fails_when_nothing_answers(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    patch_client(monkeypatch, exchange({}))
    assert main(["bingx-probe-recorder", "--skip-ws", "--config-dir", str(REPO_CONFIG)]) == 1
    assert "REST ответили: ни один" in capsys.readouterr().out


def test_cli_ws_only_uses_the_probe(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[tuple[str, str, float]] = []

    def fake(url: str, symbol: str, seconds: float) -> WsProbeResult:
        seen.append((url, symbol, seconds))
        result = WsProbeResult(url, symbol, seconds, connected=True, messages=2, trades=3)
        result.trade_keys = ["q", "p"]
        return result

    monkeypatch.setattr("squeezelab.app.cli.run_ws_probe", fake)
    argv = ["bingx-probe-recorder", "--skip-rest", "--ws-seconds", "5", "--symbol", "ETH-USDT"]
    assert main([*argv, "--config-dir", str(REPO_CONFIG)]) == 0
    out = capsys.readouterr().out
    assert seen == [("wss://open-api-swap.bingx.com/swap-market", "ETH-USDT", 5.0)]
    assert "поля сделки: q, p" in out


@pytest.mark.parametrize(
    ("extra", "fragment"),
    [
        (["--skip-rest", "--skip-ws"], "проверять нечего"),
        (["--ws-seconds", "0"], "--ws-seconds"),
        (["--ws-seconds", "301"], "--ws-seconds"),
    ],
)
def test_cli_rejects_bad_arguments(
    capsys: pytest.CaptureFixture[str], extra: list[str], fragment: str
) -> None:
    assert main(["bingx-probe-recorder", *extra, "--config-dir", str(REPO_CONFIG)]) == 2
    assert fragment in capsys.readouterr().err
