"""Тесты P01-T04: история funding, хранилище, сверка смысла lastFundingRate, проба."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest

from squeezelab.app.cli import main
from squeezelab.data.bingx_rest import BingXPublicClient
from squeezelab.data.funding import (
    FundingError,
    FundingRecord,
    FundingStore,
    download_funding,
    find_gaps,
    interval_hours,
    parse_funding,
    render_report,
)
from squeezelab.data.funding_compare import compare_funding
from squeezelab.data.funding_probe import probe_funding

SYMBOL = "BNB-USDT"
HOUR = 3_600_000
INTERVAL = 8 * HOUR
T0 = int(datetime(2026, 1, 1, tzinfo=UTC).timestamp() * 1000)  # расчёт ровно на границе
REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"


def settlements(count: int, first: int = T0) -> list[FundingRecord]:
    return [FundingRecord(first + i * INTERVAL, 0.0001 + i * 1e-7, 500.0 + i) for i in range(count)]


class FakeExchange:
    """Эндпоинт fundingRate: записи новыми первыми, границы включительные, предел ответа `cap`."""

    def __init__(
        self, records: list[FundingRecord], cap: int = 1000, ignore_filters: bool = False
    ) -> None:
        self.records = records
        self.cap = cap
        self.ignore_filters = ignore_filters
        self.requests: list[dict[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        self.requests.append(params)
        limit = min(int(params.get("limit", 100)), self.cap)
        start = int(params.get("startTime", 0))
        end = int(params.get("endTime", 2**62))
        chosen = [r for r in self.records if self.ignore_filters or (start <= r.ts <= end)]
        newest_first = sorted(chosen, key=lambda r: -r.ts)[:limit]
        data = [
            {
                "symbol": SYMBOL,
                "fundingRate": f"{r.rate:.8f}",
                "fundingTime": r.ts,
                "markPrice": f"{r.mark_price:.2f}" if r.mark_price is not None else "",
            }
            for r in newest_first
        ]
        return httpx.Response(200, json={"code": 0, "msg": "", "data": data})


def client_for(exchange: FakeExchange) -> BingXPublicClient:
    return BingXPublicClient(
        "https://exchange.invalid", transport=httpx.MockTransport(exchange), max_retries=0
    )


def test_parse_funding_accepts_the_real_shape_and_rejects_garbage() -> None:
    data = [
        {
            "symbol": SYMBOL,
            "fundingRate": "0.00010000",
            "fundingTime": 1795881600000,
            "markPrice": "552.48",
        },
        {"symbol": "ETH-USDT", "fundingRate": "0.0002", "fundingTime": 1795881600000},
        {"symbol": SYMBOL, "fundingRate": "0.00006400", "fundingTime": "1795852800000"},
    ]
    records = parse_funding(data, SYMBOL)
    assert [r.ts for r in records] == [1795881600000, 1795852800000]  # порядок ответа
    assert records[0].mark_price == 552.48
    assert records[1].mark_price is None
    with pytest.raises(FundingError):
        parse_funding({"x": 1}, SYMBOL)
    with pytest.raises(FundingError):
        parse_funding([{"symbol": SYMBOL, "fundingRate": "abc", "fundingTime": 1}], SYMBOL)


def test_store_is_monthly_atomic_and_idempotent(tmp_path: Path) -> None:
    store = FundingStore(tmp_path)
    records = settlements(120)  # около 40 суток: два месяца
    first = store.write(SYMBOL, records)
    assert first.added == 120
    assert first.files_written == 2
    again = store.write(SYMBOL, records)
    assert (again.added, again.updated, again.unchanged, again.files_written) == (0, 0, 120, 0)
    assert [p.name for p in store.files(SYMBOL)] == ["2026-01.parquet", "2026-02.parquet"]
    changed = [FundingRecord(records[0].ts, 0.5, None)]
    assert store.write(SYMBOL, changed).updated == 1
    assert store.read(SYMBOL)[0].rate == 0.5
    assert not list((tmp_path / "funding").rglob("*.tmp-*"))
    assert len(store.read(SYMBOL, records[10].ts, records[20].ts)) == 10


def test_download_pages_by_windows_and_rerun_changes_nothing(tmp_path: Path) -> None:
    records = settlements(400)  # больше пяти окон по 75 расчётов
    exchange = FakeExchange(records)
    store = FundingStore(tmp_path)
    end = records[-1].ts
    with client_for(exchange) as client:
        report = download_funding(client, store, SYMBOL, T0, end)
        assert report.windows >= 5
        assert len(store.read(SYMBOL)) == 400
        assert report.gaps == []
        assert dict(report.intervals) == {8.0: 399}
        text = "\n".join(render_report(report))
        assert "8 ч: 399" in text
        assert "пропусков нет" in text
        rerun = download_funding(client, store, SYMBOL, T0, end)
    assert rerun.write.added == 0
    assert rerun.write.files_written == 0
    assert rerun.write.unchanged == 400


def test_boundary_records_are_not_lost_with_either_boundary_style(tmp_path: Path) -> None:
    # запрошенное окно начинается и кончается ровно на расчёте
    records = settlements(76)
    exchange = FakeExchange(records)
    store = FundingStore(tmp_path)
    with client_for(exchange) as client:
        download_funding(client, store, SYMBOL, T0, records[-1].ts, window_slots=75)
    assert len(store.read(SYMBOL)) == 76


def test_truncated_answers_are_healed_by_follow_up_requests(tmp_path: Path) -> None:
    records = settlements(200)
    exchange = FakeExchange(records, cap=50)  # биржа молча отдаёт не больше 50 новых записей
    store = FundingStore(tmp_path)
    with client_for(exchange) as client:
        report = download_funding(client, store, SYMBOL, T0, records[-1].ts, window_slots=150)
    assert len(store.read(SYMBOL)) == 200
    assert report.gaps == []
    assert report.heal_requests > 0
    assert "докачка краёв и пропусков" in "\n".join(render_report(report))


def test_a_real_hole_stays_in_the_report_and_does_not_loop(tmp_path: Path) -> None:
    records = [r for i, r in enumerate(settlements(100)) if not 40 <= i <= 45]  # нет у биржи
    exchange = FakeExchange(records)
    store = FundingStore(tmp_path)
    with client_for(exchange) as client:
        report = download_funding(client, store, SYMBOL, T0, records[-1].ts)
    assert len(report.gaps) == 1
    assert "ПРОПУСКИ: 1" in "\n".join(render_report(report))
    assert report.heal_requests < 10


def test_exchange_ignoring_time_filters_is_an_error_not_silent_garbage(tmp_path: Path) -> None:
    records = settlements(400)
    exchange = FakeExchange(records, ignore_filters=True)
    with client_for(exchange) as client, pytest.raises(FundingError, match="не применяет"):
        download_funding(client, FundingStore(tmp_path), SYMBOL, T0, records[100].ts)


def test_find_gaps_and_intervals() -> None:
    records = [r for i, r in enumerate(settlements(10)) if i != 4]
    assert find_gaps(records, INTERVAL) == [(records[3].ts, records[4].ts)]
    assert dict(interval_hours(records)) == {8.0: 7, 16.0: 1}


def rows_for(history: list[FundingRecord], rate_at: Any, step_s: int = 60) -> list[dict[str, Any]]:
    """Опросы рекордера раз в `step_s` секунд на всём периоде истории (кроме краёв)."""
    rows = []
    start = history[0].ts + 10 * 60_000
    end = history[-1].ts + 30 * 60_000
    ts = start
    while ts <= end:
        grid = [r for r in history if r.ts <= ts]
        nxt = grid[-1].ts + INTERVAL
        rows.append(
            {
                "ts_local": ts,
                "ts_update": grid[-1].ts,
                "mark_price": 500.0,
                "index_price": 500.1,
                "last_funding_rate": rate_at(ts, history),
                "next_funding_time": nxt,
                "funding_interval_h": 8.0,
            }
        )
        ts += step_s * 1000
    return rows


def last_paid(ts: int, history: list[FundingRecord]) -> float:
    return [r for r in history if r.ts <= ts][-1].rate


def forecast(ts: int, history: list[FundingRecord]) -> float:
    paid = [r for r in history if r.ts <= ts][-1]
    nxt = next((r for r in history if r.ts > ts), None)
    if nxt is None:
        return paid.rate
    progress = (ts - paid.ts) / INTERVAL  # прогноз плавно сходится к выплате следующего расчёта
    return paid.rate + (nxt.rate - paid.rate) * progress


def test_compare_recognises_last_paid_rate() -> None:
    history = settlements(8)
    text = "\n".join(compare_funding(history, rows_for(history, last_paid, step_s=300)))
    assert "последняя выплаченная ставка" in text
    assert "ПОСЛЕ расчёта равен выплате этого расчёта: 6/6" in text or "7/7" in text


def test_compare_recognises_a_forecast_rate() -> None:
    history = settlements(8)
    rows = rows_for(history, forecast, step_s=300)
    for row in rows:  # точность как у биржи: 8 знаков
        row["last_funding_rate"] = round(row["last_funding_rate"], 8)
    text = "\n".join(compare_funding(history, rows))
    assert "текущая прогнозная ставка" in text


def test_compare_with_too_little_data_says_so() -> None:
    history = settlements(2)
    text = "\n".join(compare_funding(history, rows_for(history, last_paid, step_s=300)[:5]))
    assert "мало данных" in text


def test_probe_reports_how_limit_and_boundaries_behave() -> None:
    records = settlements(300)
    exchange = FakeExchange(records, cap=1000)
    with client_for(exchange) as client:
        lines = probe_funding(client, SYMBOL, now_ms=records[-1].ts + HOUR, sleep=lambda _s: None)
    text = "\n".join(lines)
    assert "limit=1: 1 запись" in text
    assert "limit=1000: 300 записей, по убыванию времени" in text
    assert "[S, S]: 1 запись" in text
    assert "[S+1, S+интервал-1]: 0 записей" in text
    assert "интервалы между расчётами в ответе: 8 ч: 299" in text


def test_cli_download_and_compare(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SQUEEZELAB_DATA_DIR", str(tmp_path))
    history = settlements(40)
    exchange = FakeExchange(history)
    real_init = BingXPublicClient.__init__

    def patched(self: BingXPublicClient, base_url: str, **kwargs: Any) -> None:
        real_init(self, base_url, transport=httpx.MockTransport(exchange), max_retries=0)

    monkeypatch.setattr(BingXPublicClient, "__init__", patched)
    common = ["--config-dir", str(REPO_CONFIG)]
    assert (
        main(
            [
                "data",
                "download-funding",
                *common,
                "--start",
                "2026-01-01T00:00",
                "--end",
                "2026-01-14T00:00",
            ]
        )
        == 0
    )
    out = capsys.readouterr().out
    assert "интервалы между расчётами по данным: 8 ч" in out
    assert len(FundingStore(tmp_path).read(SYMBOL)) == 40
    assert main(["data", "funding-compare", *common]) == 1  # рекордер ещё ничего не писал
    assert main(["data", "download-funding", *common, "--start", "вчера"]) == 2
    assert json.loads(json.dumps({"ok": True}))["ok"]
