"""Тесты P01-T05: рантайм рекордера на поддельной бирже с управляемыми часами."""

from __future__ import annotations

import asyncio
import contextlib
import gzip
import json
import threading
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from squeezelab.app.cli import main
from squeezelab.app.settings import RecorderConfig
from squeezelab.data.bingx_rest import BingXPublicClient
from squeezelab.data.recorder_core import MINUTE_MS
from squeezelab.data.recorder_runtime import SUBSCRIBE_ID, Alerts, Recorder, RecorderTiming
from squeezelab.data.recorder_store import (
    InstanceLock,
    RecorderBusyError,
    RecorderState,
    load_state,
    read_events,
    read_funding,
    read_oi,
    read_trade_bars,
    save_state,
)

SYMBOL = "BNB-USDT"
M0 = 1_795_896_600_000  # граница минуты
REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"


class Clock:
    def __init__(self, ms: int) -> None:
        self.ms = ms

    def __call__(self) -> float:
        return self.ms / 1000


class FakeSocket:
    def __init__(self) -> None:
        self.inbox: asyncio.Queue[Any] = asyncio.Queue()
        self.sent: list[str] = []

    async def send(self, text: str) -> None:
        self.sent.append(text)
        if text.startswith("{"):
            self.inbox.put_nowait(json.dumps({"id": SUBSCRIBE_ID, "code": 0}))

    async def recv(self) -> Any:
        item = await self.inbox.get()
        if isinstance(item, Exception):
            raise item
        return item


class Exchange:
    """WebSocket и REST поддельной биржи. `skew_ms`: насколько часы машины спешат."""

    def __init__(self, clock: Clock, skew_ms: int = 0) -> None:
        self.clock = clock
        self.skew_ms = skew_ms
        self.down = False
        self.slow_time_ms = 0  # задержка ответа о времени (повторы внутри клиента)
        self.failing: set[str] = set()
        self.hold: threading.Event | None = None  # задерживает ответ об OI
        self.held = False
        self.sockets: list[FakeSocket] = []

    def connect(self, _url: str, **_kwargs: Any) -> contextlib.AbstractAsyncContextManager[Any]:
        @contextlib.asynccontextmanager
        async def session() -> AsyncIterator[FakeSocket]:
            if self.down:
                raise OSError("сеть недоступна")
            socket = FakeSocket()
            self.sockets.append(socket)
            yield socket

        return session()

    def rest(self, request: httpx.Request) -> httpx.Response:
        name = request.url.path.rsplit("/", 1)[1]
        if name == "openInterest" and self.hold is not None:
            self.held = True
            self.hold.wait(timeout=5)
        if name in self.failing:
            return httpx.Response(200, json={"code": 100410, "msg": "busy", "data": None})
        if name == "time":
            self.clock.ms += self.slow_time_ms
        responses: dict[str, Any] = {
            "time": {"serverTime": self.clock.ms - self.skew_ms},
            "openInterest": {"openInterest": "1000000", "time": self.clock.ms},
            "premiumIndex": {"symbol": SYMBOL, "markPrice": "500", "lastFundingRate": "0.0001"},
            "price": {"price": "500"},
        }
        return httpx.Response(200, json={"code": 0, "data": responses[name]})


class Harness:
    def __init__(
        self,
        data_dir: Path,
        start_ms: int,
        skew_ms: int = 0,
        connections: int = 1,
        **timing: float,
    ) -> None:
        self.data_dir = data_dir
        self.clock = Clock(start_ms)
        self.exchange = Exchange(self.clock, skew_ms)
        self.alerts: list[str] = []
        self.trade_id = 0
        values: dict[str, float] = {
            "tick_s": 0.005,
            "heartbeat_s": 0.01,
            "flush_s": 1000,
            "oi_s": 0.01,
            "funding_s": 0.01,
            "clock_s": 1000,
            "disk_s": 1000,
            "backoff_start_s": 0.01,
            "backoff_max_s": 0.02,
            "restart_s": 0.01,
            "stagger_s": 0.05,
        }
        values.update(timing)
        self.client = BingXPublicClient(
            "https://exchange.invalid",
            transport=httpx.MockTransport(self.exchange.rest),
            max_retries=0,
        )
        self.recorder = Recorder(
            RecorderConfig(disk_alert_percent=99, ws_connections=connections),
            data_dir,
            rest=self.client,
            timing=RecorderTiming(**values),
            clock=self.clock,
            alerts=Alerts(self.alerts.append, clock=self.clock),
            connect_fn=self.exchange.connect,
        )
        self.stop = asyncio.Event()

    @property
    def state(self) -> Any:
        return self.recorder.symbols[SYMBOL]

    @property
    def socket(self) -> FakeSocket:
        return self.exchange.sockets[-1]

    @property
    def bars(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = self.state.pending["trades_1m"]
        return rows

    async def __aenter__(self) -> Harness:
        self.task = asyncio.create_task(self.recorder.run(self.stop))
        await until(lambda: SYMBOL in self.recorder.symbols and self.state.ws_up)
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self.stop.set()
        await asyncio.wait_for(self.task, timeout=10)
        self.client.close()

    async def trade(self, ts_ms: int, qty: float = 1.0, *, maker_buyer: bool = False) -> None:
        self.trade_id += 1
        item = {"t": str(self.trade_id), "q": str(qty), "p": "500", "T": ts_ms, "m": maker_buyer}
        body = {"code": 0, "dataType": f"{SYMBOL}@trade", "data": [item]}
        seen = self.state.aggregator.stats.trades + self.state.aggregator.stats.late
        self.socket.inbox.put_nowait(gzip.compress(json.dumps(body).encode()))
        await until(
            lambda: self.state.aggregator.stats.trades + self.state.aggregator.stats.late > seen
        )

    async def live(self, until_ms: int, sockets: list[FakeSocket] | None = None) -> None:
        """Двигает часы шагами по 10 с; биржа всё это время шлёт Ping (в `sockets`)."""
        while self.clock.ms < until_ms:
            self.clock.ms = min(until_ms, self.clock.ms + 10_000)
            targets = sockets or [self.socket]
            pongs = [s.sent.count("Pong") for s in targets]
            for target in targets:
                target.inbox.put_nowait("Ping")
            await until(
                lambda: all(s.sent.count("Pong") > n for s, n in zip(targets, pongs, strict=True))  # noqa: B023
            )

    async def deliver(self, sockets: list[FakeSocket], trade_id: int, ts_ms: int) -> None:
        """Одна и та же сделка по нескольким соединениям."""
        item = {"t": str(trade_id), "q": "1", "p": "500", "T": ts_ms, "m": False}
        body = {"code": 0, "dataType": f"{SYMBOL}@trade", "data": [item]}
        stats = self.state.aggregator.stats
        expected = stats.trades + stats.late + stats.duplicates + len(sockets)
        for socket in sockets:
            socket.inbox.put_nowait(json.dumps(body))
        await until(lambda: stats.trades + stats.late + stats.duplicates == expected)

    async def linked(self, sockets: int) -> None:
        """Ждёт, пока создано `sockets` соединений и все линии пары подняты."""
        await until(
            lambda: (
                len(self.exchange.sockets) == sockets and all(link.up for link in self.state.links)
            )
        )


async def until(predicate: Callable[[], object], timeout: float = 5.0) -> None:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    while not predicate():
        assert loop.time() < deadline, "условие не наступило"
        await asyncio.sleep(0.005)


async def settle() -> None:
    await asyncio.sleep(0.05)


def gaps(data_dir: Path, stream: str) -> list[dict[str, Any]]:
    return [e for e in read_events(data_dir, types={"gap"}) if e["stream"] == stream]


def test_full_minute_oi_funding_and_clean_stop(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with Harness(tmp_path, M0 - 10_000) as h:
            await h.live(M0 + 1_000)
            await h.trade(M0 + 500, 2)
            await h.trade(M0 + 900, 1, maker_buyer=True)
            await h.live(M0 + 66_000)
            await h.trade(M0 + 60_500)
            await until(lambda: h.bars)
            await until(lambda: h.state.pending["oi"] and h.state.pending["funding"])

    asyncio.run(scenario())
    first, last = read_trade_bars(tmp_path, SYMBOL)
    assert (first["ts_min"], first["complete"]) == (M0, True)
    assert (first["buy_qty"], first["sell_qty"], first["buy_n"], first["sell_n"]) == (2, 1, 1, 1)
    assert (first["buy_notional"], first["sell_notional"]) == (1000, 500)
    assert (last["ts_min"], last["complete"]) == (M0 + MINUTE_MS, False)  # остановка в середине
    oi = read_oi(tmp_path, SYMBOL)[-1]
    assert (oi["oi_raw"], oi["oi_unit"], oi["oi_qty"]) == (1_000_000, "usdt", 2000)
    assert read_funding(tmp_path, SYMBOL)[-1]["mark_price"] == 500
    state = load_state(tmp_path)
    assert state is not None
    assert state.stopped_cleanly
    assert [e["type"] for e in read_events(tmp_path)] == ["start", "stop"]


def test_stalled_connection_never_yields_a_complete_minute(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with Harness(tmp_path, M0 - 10_000) as h:
            await h.live(M0 + 1_000)
            await h.trade(M0 + 500)
            await h.live(M0 + 50_000)
            h.clock.ms = M0 + 70_000  # минута кончилась, а тишина ещё короче порога
            await settle()
            assert h.bars == []
            h.clock.ms = M0 + 85_000
            await until(lambda: len(h.exchange.sockets) == 2 and h.state.ws_up)
            await until(lambda: h.bars)
            assert h.bars[0]["complete"] is False

    asyncio.run(scenario())
    (gap,) = gaps(tmp_path, "trades")
    assert (gap["reason"], gap["start_ms"], gap["end_ms"]) == (
        "ws_disconnect",
        M0 + 1_000,
        M0 + 85_000,
    )


def test_dead_subscription_with_live_pings_is_reconnected(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with Harness(tmp_path, M0) as h:
            first = h.socket
            h.clock.ms = M0 + 10_000
            while h.socket is first and h.clock.ms < M0 + 200_000:
                h.socket.inbox.put_nowait("Ping")
                await asyncio.sleep(0.02)
                h.clock.ms += 10_000
            await until(lambda: len(h.exchange.sockets) == 2 and h.state.ws_up)

    asyncio.run(scenario())
    (gap,) = gaps(tmp_path, "trades")
    assert gap["start_ms"] == M0
    assert "нет сделок" in gap["detail"]
    assert all(not bar["complete"] for bar in read_trade_bars(tmp_path, SYMBOL))


def test_one_frozen_connection_loses_nothing(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with Harness(tmp_path, M0 - 10_000, connections=2) as h:
            await h.linked(2)
            first, second = h.exchange.sockets
            await h.live(M0 + 1_000, [first, second])
            await h.deliver([first, second], 1, M0 + 500)
            await h.live(M0 + 40_000, [second])  # первое замерло
            await h.linked(3)
            third = h.socket
            await h.deliver([second, third], 2, M0 + 40_000)
            await h.live(M0 + 66_000, [second, third])
            await h.deliver([second, third], 3, M0 + 60_500)
            await until(lambda: h.bars)
            bar = h.bars[0]
            assert (bar["ts_min"], bar["complete"], bar["buy_n"]) == (M0, True, 2)

    asyncio.run(scenario())
    assert gaps(tmp_path, "trades") == []
    (lost,) = read_events(tmp_path, types={"ws_reconnect"})
    assert lost["connection"] == 1


def test_all_connections_frozen_is_one_gap(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with Harness(tmp_path, M0, connections=2) as h:
            await h.linked(2)
            await h.deliver(h.exchange.sockets, 1, M0 + 100)
            h.clock.ms = M0 + 40_000
            await h.linked(4)

    asyncio.run(scenario())
    (gap,) = gaps(tmp_path, "trades")
    assert (gap["start_ms"], gap["end_ms"]) == (M0, M0 + 40_000)
    assert len(read_events(tmp_path, types={"ws_reconnect"})) == 2


def test_trades_lost_between_connections_make_the_minute_incomplete(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with Harness(tmp_path, M0 - 10_000, connections=2) as h:
            await h.linked(2)
            first, second = h.exchange.sockets
            await h.live(M0 + 1_000, [first, second])
            await h.deliver([first, second], 1, M0 + 500)
            second.inbox.put_nowait(ConnectionError("обрыв"))  # а первое замерло молча
            await h.linked(3)
            await h.deliver([h.socket], 5, M0 + 2_000)  # сделки 2..4 не получены
            await h.live(M0 + 66_000, [first, h.socket])
            await h.deliver([first, h.socket], 6, M0 + 60_500)
            await until(lambda: h.bars)
            assert h.bars[0]["complete"] is False

    asyncio.run(scenario())
    (lost,) = read_events(tmp_path, types={"trade_id_gap"})
    assert lost["missing_ids"] == 3


def test_late_trade_ids_keep_the_minute_complete(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with Harness(tmp_path, M0 - 10_000) as h:
            await h.live(M0 + 1_000)
            for trade_id in (1, 3, 2):
                await h.deliver([h.socket], trade_id, M0 + 500)
            await h.live(M0 + 66_000)
            await h.deliver([h.socket], 4, M0 + 60_500)
            await until(lambda: h.bars)
            assert (h.bars[0]["complete"], h.bars[0]["buy_n"]) == (True, 3)

    asyncio.run(scenario())
    assert read_events(tmp_path, types={"trade_id_gap"}) == []


def test_ongoing_outage_alerts_before_recovery_and_survives_stop(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with Harness(tmp_path, M0) as h:
            h.exchange.down = True
            h.socket.inbox.put_nowait(ConnectionError("обрыв"))
            await until(lambda: h.state.ws_gap is not None)
            h.clock.ms = M0 + 400_000
            await until(lambda: any("идёт уже" in text for text in h.alerts))

            def saved_gap_start() -> int | None:
                with contextlib.suppress(PermissionError):  # Windows: файл в этот миг заменяют
                    state = load_state(tmp_path)
                    if state is not None and state.open_gaps:
                        return int(state.open_gaps[0]["start_ms"])
                return None

            await until(lambda: saved_gap_start() == M0)

    asyncio.run(scenario())
    (gap,) = gaps(tmp_path, "trades")
    assert (gap["start_ms"], gap["end_ms"]) == (M0, M0 + 400_000)


def test_unclean_restart_gap_starts_at_the_last_flush(tmp_path: Path) -> None:
    open_gap = {
        "stream": "oi",
        "symbol": SYMBOL,
        "start_ms": M0 - 400_000,
        "reason": "rest_error",
        "detail": "busy",
    }
    save_state(
        tmp_path,
        RecorderState(M0 - 100_000, False, None, M0 - 270_000, (open_gap,)),
    )

    async def scenario() -> None:
        async with Harness(tmp_path, M0):
            pass

    asyncio.run(scenario())
    (lost,) = gaps(tmp_path, "recorder")
    assert (lost["reason"], lost["start_ms"], lost["end_ms"]) == ("start", M0 - 300_000, M0)
    (before,) = gaps(tmp_path, "oi")
    assert (before["start_ms"], before["end_ms"]) == (M0 - 400_000, M0 - 300_000)


def test_fast_machine_clock_does_not_throw_trades_away(tmp_path: Path) -> None:
    skew = 3_600_000

    async def scenario() -> None:
        async with Harness(tmp_path, M0 - 10_000 + skew, skew) as h:
            await h.live(M0 + 1_000 + skew)
            await h.trade(M0 + 500)
            await h.live(M0 + 66_000 + skew)
            await h.trade(M0 + 60_500)
            await until(lambda: h.bars)
            assert h.state.aggregator.stats.late == 0
            assert (h.bars[0]["ts_min"], h.bars[0]["complete"]) == (M0, False)
            await until(lambda: h.alerts)

    asyncio.run(scenario())
    assert read_events(tmp_path, types={"clock"})[0]["state"] == "bad"


def test_slow_server_time_answer_is_not_a_clock_problem(tmp_path: Path) -> None:
    async def scenario() -> None:
        h = Harness(tmp_path, M0)
        h.exchange.slow_time_ms = 5_800  # середина запроса дала бы «-2900 мс»
        async with h:
            await settle()
            assert h.alerts == []

    asyncio.run(scenario())
    assert read_events(tmp_path, types={"clock"}) == []


def test_bad_clock_is_rechecked_soon_not_in_an_hour(tmp_path: Path) -> None:
    async def scenario() -> None:
        h = Harness(tmp_path, M0, skew_ms=5_000, clock_retry_s=0.02)
        async with h:
            await until(lambda: h.alerts)
            h.exchange.skew_ms = 0
            await until(lambda: len(read_events(tmp_path, types={"clock"})) == 2)

    asyncio.run(scenario())
    assert [e["state"] for e in read_events(tmp_path, types={"clock"})] == ["bad", "ok"]
    assert [g["reason"] for g in gaps(tmp_path, "trades")] == ["clock"]


def test_rest_failures_become_one_gap_after_recovery(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with Harness(tmp_path, M0) as h:
            await until(lambda: h.state.pending["oi"])
            h.exchange.failing.add("openInterest")
            await until(lambda: h.state.rest["oi"].first_fail_ms is not None)
            await h.live(M0 + 120_000)
            h.exchange.failing.clear()
            await until(lambda: gaps(tmp_path, "oi"))

    asyncio.run(scenario())
    (gap,) = gaps(tmp_path, "oi")
    assert gap["reason"] == "rest_error"
    assert "100410" in gap["detail"]
    assert gap["end_ms"] == M0 + 120_000


def test_rest_gap_ends_when_data_arrives_not_when_it_was_requested(tmp_path: Path) -> None:
    release = threading.Event()

    async def scenario() -> None:
        async with Harness(tmp_path, M0) as h:
            await until(lambda: h.state.pending["oi"])
            h.exchange.failing.add("openInterest")
            await until(lambda: h.state.rest["oi"].first_fail_ms is not None)
            h.exchange.hold = release
            await until(lambda: h.exchange.held)  # запрос отправлен в M0, ответа ещё нет
            await h.live(M0 + 120_000)
            h.exchange.failing.clear()
            release.set()
            await until(lambda: gaps(tmp_path, "oi"))

    asyncio.run(scenario())
    (gap,) = gaps(tmp_path, "oi")
    assert gap["end_ms"] == M0 + 120_000


def test_failed_flush_keeps_rows_and_alerts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        h = Harness(tmp_path, M0, flush_s=0.02)

        def broken(_symbol: str, _rows: list[dict[str, Any]]) -> int:
            raise OSError("диск отключён")

        with monkeypatch.context() as patch:
            patch.setattr(h.recorder.stores["funding"], "append", broken)
            async with h:
                await until(lambda: any("не пишутся" in text for text in h.alerts))
                assert read_funding(tmp_path, SYMBOL) == []
                patch.undo()
                await until(lambda: read_funding(tmp_path, SYMBOL))

    asyncio.run(scenario())


def test_second_recorder_on_the_same_directory_is_refused(tmp_path: Path) -> None:
    async def scenario() -> None:
        async with Harness(tmp_path, M0):
            other = Harness(tmp_path, M0)
            with pytest.raises(RecorderBusyError):
                await other.recorder.run(other.stop)
            other.client.close()

    asyncio.run(scenario())
    with InstanceLock(tmp_path):  # после остановки замок свободен
        pass


def test_cli_record_reports_busy_directory_and_bad_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SQUEEZELAB_DATA_DIR", str(tmp_path))
    common = ["--config-dir", str(REPO_CONFIG), "--env-file", str(tmp_path / "no.env")]
    assert main(["record", *common, "--max-seconds", "0"]) == 2
    with InstanceLock(tmp_path):
        assert main(["record", *common]) == 1
    assert "другой рекордер" in capsys.readouterr().err
