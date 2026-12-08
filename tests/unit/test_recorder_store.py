"""Тесты P01-T05: хранилище рекордера (сегменты, компактация, чтение, события, состояние)."""

from __future__ import annotations

import os
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from squeezelab.data.recorder_store import (
    STREAMS,
    EventLog,
    RecorderState,
    RecorderStoreError,
    SegmentStore,
    day_of,
    load_state,
    read_events,
    read_funding,
    read_oi,
    read_trade_bars,
    save_state,
)

SYMBOL = "BNB-USDT"


def ms(year: int, month: int, day: int, hour: int = 0, minute: int = 0) -> int:
    return int(datetime(year, month, day, hour, minute, tzinfo=UTC).timestamp() * 1000)


D1 = date(2026, 11, 20)
D2 = date(2026, 11, 21)


def bar(ts: int, buy: float = 1.0, complete: bool = True) -> dict[str, Any]:
    return {
        "ts_min": ts,
        "buy_qty": buy,
        "sell_qty": 0.5,
        "buy_notional": buy * 500,
        "sell_notional": 250.0,
        "buy_n": 3,
        "sell_n": 1,
        "complete": complete,
        "ts_recv_last_ms": ts + 61_000,
    }


def oi_row(ts: int, raw: float = 100.0) -> dict[str, Any]:
    return {
        "ts_local": ts,
        "ts_exchange": ts - 5,
        "oi_raw": raw,
        "oi_unit": "usdt",
        "oi_qty": raw / 550,
        "oi_notional": raw,
        "oi_qty_derived": True,
        "oi_notional_derived": False,
        "price": 550.0,
        "price_kind": "mark",
    }


@pytest.fixture
def store(tmp_path: Path) -> SegmentStore:
    return SegmentStore(tmp_path / "data", "trades_1m")


# ----------------------------------------------------------------- запись и чтение


def test_append_then_read_returns_rows_sorted_by_key(store: SegmentStore) -> None:
    base = ms(2026, 11, 20, 10)
    store.append(SYMBOL, [bar(base + 2 * 60_000), bar(base)])
    store.append(SYMBOL, [bar(base + 60_000)])
    rows = store.read(SYMBOL)
    assert [r["ts_min"] for r in rows] == [base, base + 60_000, base + 2 * 60_000]
    assert rows[0] == bar(base)


def test_segments_live_in_per_day_directories(store: SegmentStore) -> None:
    base = ms(2026, 11, 20, 10)
    store.append(SYMBOL, [bar(base)])
    (segment,) = store.segments(SYMBOL, D1)
    assert segment.parent == store.root / SYMBOL / "_segments" / "2026-11-20"
    assert f"-{base:013d}-" in segment.name  # в имени есть первый ключ сегмента
    assert store.pending_days(SYMBOL) == [D1]


def test_rows_across_midnight_go_to_two_days(store: SegmentStore) -> None:
    store.append(SYMBOL, [bar(ms(2026, 11, 20, 23, 59)), bar(ms(2026, 11, 21, 0, 0))])
    assert store.pending_days(SYMBOL) == [D1, D2]
    assert len(store.read(SYMBOL)) == 2


def test_empty_append_writes_nothing(store: SegmentStore) -> None:
    assert store.append(SYMBOL, []) == 0
    assert not store.root.exists()


def test_later_row_with_the_same_key_wins(store: SegmentStore) -> None:
    ts = ms(2026, 11, 20, 10)
    store.append(SYMBOL, [bar(ts, buy=1.0)])
    store.append(SYMBOL, [bar(ts, buy=9.0)])
    (row,) = store.read(SYMBOL)
    assert row["buy_qty"] == 9.0  # победила более поздняя запись
    store.append(SYMBOL, [bar(ts, buy=3.0), bar(ts - 60_000)])  # у нового сегмента ключ раньше
    assert store.read(SYMBOL, ts, ts + 1)[0]["buy_qty"] == 3.0
    store.compact(SYMBOL, D1)
    assert store.read(SYMBOL, ts, ts + 1)[0]["buy_qty"] == 3.0  # слияние сохраняет тот же итог


def test_read_range_is_start_inclusive_end_exclusive(store: SegmentStore) -> None:
    base = ms(2026, 11, 20, 10)
    store.append(SYMBOL, [bar(base + i * 60_000) for i in range(5)])
    got = store.read(SYMBOL, base + 60_000, base + 3 * 60_000)
    assert [r["ts_min"] for r in got] == [base + 60_000, base + 2 * 60_000]
    assert store.read(SYMBOL, end_ms=base) == []
    assert store.read("ETH-USDT") == []


def test_none_values_are_kept_as_null(tmp_path: Path) -> None:
    oi = SegmentStore(tmp_path, "oi")
    row = oi_row(ms(2026, 11, 20, 10))
    row.update({"ts_exchange": None, "oi_qty": None, "price": None, "price_kind": "none"})
    oi.append(SYMBOL, [row])
    (back,) = oi.read(SYMBOL)
    assert back["ts_exchange"] is None
    assert back["oi_qty"] is None
    assert back["price"] is None
    assert back["price_kind"] == "none"


def test_bad_stream_and_symbol_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="поток"):
        SegmentStore(tmp_path, "trades")
    with pytest.raises(ValueError, match="символ"):
        SegmentStore(tmp_path, "oi").append("bnb", [oi_row(1)])
    assert set(STREAMS) == {"trades_1m", "oi", "funding"}


# -------------------------------------------------------------------- компактация


def test_compact_merges_segments_into_the_day_file_and_removes_them(store: SegmentStore) -> None:
    base = ms(2026, 11, 20, 10)
    store.append(SYMBOL, [bar(base), bar(base + 60_000)])
    store.append(SYMBOL, [bar(base + 120_000)])
    stats = store.compact(SYMBOL, D1)
    assert (stats.segments, stats.rows) == (2, 3)
    assert store.segments(SYMBOL, D1) == []
    assert store.pending_days(SYMBOL) == []
    assert not store.segment_dir(SYMBOL, D1).exists()
    assert store.day_path(SYMBOL, D1).is_file()
    assert [r["ts_min"] for r in store.read(SYMBOL)] == [base, base + 60_000, base + 120_000]


def test_compact_merges_with_an_existing_day_file(store: SegmentStore) -> None:
    base = ms(2026, 11, 20, 10)
    store.append(SYMBOL, [bar(base)])
    store.compact(SYMBOL, D1)
    store.append(SYMBOL, [bar(base + 60_000)])
    stats = store.compact(SYMBOL, D1)
    assert stats.rows == 2
    assert len(store.read(SYMBOL)) == 2


def test_compact_without_data_is_harmless_and_idempotent(store: SegmentStore) -> None:
    assert store.compact(SYMBOL, D1).rows == 0
    store.append(SYMBOL, [bar(ms(2026, 11, 20, 10))])
    store.compact(SYMBOL, D1)
    again = store.compact(SYMBOL, D1)
    assert (again.segments, again.rows) == (0, 1)


def test_compact_before_touches_only_past_days(store: SegmentStore) -> None:
    store.append(SYMBOL, [bar(ms(2026, 11, 20, 10)), bar(ms(2026, 11, 21, 10))])
    done = store.compact_before(SYMBOL, D2)
    assert [s.day for s in done] == [D1]
    assert store.pending_days(SYMBOL) == [D2]
    assert len(store.read(SYMBOL)) == 2  # чтение видит и файл дня, и сегмент


def test_failed_compaction_keeps_segments_and_leaves_no_temp_files(
    store: SegmentStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = ms(2026, 11, 20, 10)
    store.append(SYMBOL, [bar(base)])

    def boom(*_a: object, **_k: object) -> None:
        raise OSError("диск отвалился")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="диск отвалился"):
        store.compact(SYMBOL, D1)
    monkeypatch.undo()
    assert len(store.segments(SYMBOL, D1)) == 1
    assert not store.day_path(SYMBOL, D1).exists()
    assert not [p for p in (store.root / SYMBOL).rglob("*") if ".tmp-" in p.name]
    assert len(store.read(SYMBOL)) == 1  # данные целы


def test_failed_segment_write_leaves_no_file(
    store: SegmentStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*_a: object, **_k: object) -> None:
        raise OSError("нет места")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError, match="нет места"):
        store.append(SYMBOL, [bar(ms(2026, 11, 20, 10))])
    assert not [p for p in store.root.rglob("*.parquet*") if p.is_file()]


def test_corrupted_and_foreign_files_raise_store_error(store: SegmentStore) -> None:
    store.append(SYMBOL, [bar(ms(2026, 11, 20, 10))])
    (segment,) = store.segments(SYMBOL, D1)
    segment.write_bytes("мусор".encode())
    with pytest.raises(RecorderStoreError, match="не удалось прочитать"):
        store.read(SYMBOL)
    with pytest.raises(RecorderStoreError):
        store.compact(SYMBOL, D1)
    assert segment.read_bytes() == "мусор".encode()  # повреждённое не затирается

    pq.write_table(pa.table({"ts_min": pa.array([1], type=pa.int64())}), segment)
    with pytest.raises(RecorderStoreError, match="схема"):
        store.read(SYMBOL)


def test_temp_files_are_ignored_by_readers(store: SegmentStore) -> None:
    store.append(SYMBOL, [bar(ms(2026, 11, 20, 10))])
    (segment,) = store.segments(SYMBOL, D1)
    (segment.parent / "0000000000001-aaaa.parquet.tmp-1-ab").write_bytes(b"x")
    assert len(store.read(SYMBOL)) == 1
    assert len(store.segments(SYMBOL, D1)) == 1


# ----------------------------------------------------------------------- read_*


def test_read_helpers_cover_every_stream(tmp_path: Path) -> None:
    base = ms(2026, 11, 20, 10)
    SegmentStore(tmp_path, "trades_1m").append(SYMBOL, [bar(base)])
    SegmentStore(tmp_path, "oi").append(SYMBOL, [oi_row(base, raw=7.0)])
    SegmentStore(tmp_path, "funding").append(
        SYMBOL,
        [
            {
                "ts_local": base,
                "ts_update": base - 1,
                "mark_price": 550.0,
                "index_price": 550.4,
                "last_funding_rate": 0.0001,
                "next_funding_time": base + 3_600_000,
                "funding_interval_h": 8.0,
            }
        ],
    )
    assert read_trade_bars(tmp_path, SYMBOL)[0]["buy_qty"] == 1.0
    assert read_oi(tmp_path, SYMBOL, base, base + 1)[0]["oi_raw"] == 7.0
    assert read_funding(tmp_path, SYMBOL)[0]["funding_interval_h"] == 8.0
    assert read_oi(tmp_path, SYMBOL, base + 1) == []
    assert day_of(base) == D1


# ------------------------------------------------------------------------ события


def test_events_roundtrip_and_filters(tmp_path: Path) -> None:
    log = EventLog(tmp_path)
    log.append({"type": "start", "ts_ms": 1000})
    log.append(
        {
            "type": "gap",
            "stream": "trades",
            "start_ms": 2000,
            "end_ms": 5000,
            "reason": "ws_disconnect",
        }
    )
    log.append({"type": "stop", "ts_ms": 9000})
    assert [e["type"] for e in read_events(tmp_path)] == ["start", "gap", "stop"]
    assert [e["type"] for e in read_events(tmp_path, types={"gap"})] == ["gap"]
    assert [e["type"] for e in read_events(tmp_path, 4000, 6000)] == [
        "gap"
    ]  # разрыв пересекает диапазон
    assert [e["type"] for e in read_events(tmp_path, 6000, 8000)] == []
    assert [e["type"] for e in read_events(tmp_path, 9000)] == ["stop"]


def test_events_survive_a_torn_last_line(tmp_path: Path) -> None:
    log = EventLog(tmp_path)
    log.append({"type": "start", "ts_ms": 1})
    with log.path.open("a", encoding="utf-8") as handle:
        handle.write('{"type": "gap", "start_ms": 5')  # оборвано при падении
    log.append({"type": "stop", "ts_ms": 3})
    assert [e["type"] for e in read_events(tmp_path)] == ["start", "stop"]


def test_events_keep_unicode_and_missing_file_reads_as_empty(tmp_path: Path) -> None:
    assert read_events(tmp_path) == []
    EventLog(tmp_path).append({"type": "gap", "detail": "тишина 31 с", "start_ms": 1, "end_ms": 2})
    assert "тишина" in EventLog(tmp_path).path.read_text(encoding="utf-8")
    assert read_events(tmp_path)[0]["detail"] == "тишина 31 с"


# ---------------------------------------------------------------------- состояние


def test_state_roundtrip_and_corruption(tmp_path: Path) -> None:
    assert load_state(tmp_path) is None
    save_state(tmp_path, RecorderState(5000, False, None))
    assert load_state(tmp_path) == RecorderState(5000, False, None)
    save_state(tmp_path, RecorderState(7000, True, 7000))
    assert load_state(tmp_path) == RecorderState(7000, True, 7000)
    (tmp_path / "recorder" / "recorder_state.json").write_text("{не json", encoding="utf-8")
    assert load_state(tmp_path) is None  # повреждённое состояние = «неизвестно»
