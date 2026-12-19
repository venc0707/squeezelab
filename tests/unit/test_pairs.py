"""Тесты P01-T06: отбор пар (контракты, оборот, глубина истории, предложение)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fake_bingx import Behaviour, FakeBingX, fast_adaptive

from squeezelab.app.cli import main
from squeezelab.data.bingx_rest import BingXPublicClient
from squeezelab.data.pairs import (
    CONTRACTS_PATH,
    TICKER_PATH,
    Contract,
    is_crypto_candidate,
    parse_contracts,
    render_proposal,
    required_depth_days,
    select_pairs,
)
from squeezelab.data.ratelimit import AdaptiveRateLimiter

DAY = 86_400_000
NOW = int(time.time() * 1000)
REPO_CONFIG = Path(__file__).resolve().parents[2] / "config"


def contract(symbol: str, age_days: int, status: int = 1) -> dict[str, Any]:
    return {
        "symbol": symbol,
        "status": status,
        "apiStateOpen": "true",
        "currency": "USDT",
        "launchTime": NOW - age_days * DAY,
    }


class Market:
    """Контракты, оборот и свечи: по одной поддельной бирже на пару."""

    def __init__(self, bulk: bool = True, rate_limit_first: int = 0) -> None:
        self.bulk = bulk
        self.rate_limit_first = rate_limit_first
        self.contracts = [
            contract("BTC-USDT", 2000),
            contract("NEWCOIN-USDT", 20),
            contract("ETH-USDT", 1500),
            contract("BNB-USDT", 400),
            contract("DEAD-USDT", 900, status=0),
            contract("NCSKTSLA2USD-USDT", 800),
        ]
        self.turnover = {
            "BTC-USDT": 5e9,
            "NEWCOIN-USDT": 3e9,
            "ETH-USDT": 2e9,
            "BNB-USDT": 1e9,
            "NCSKTSLA2USD-USDT": 9e9,
            "DEAD-USDT": 4e9,
        }
        ages = {"BTC-USDT": 2000, "NEWCOIN-USDT": 20, "ETH-USDT": 1500, "BNB-USDT": 400}
        self.klines = {
            symbol: FakeBingX(Behaviour(history_start=NOW - age * DAY), now_ms=NOW)
            for symbol, age in ages.items()
        }
        self.contract_calls = 0
        self.kline_requests = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        if request.url.path == CONTRACTS_PATH:
            self.contract_calls += 1
            if self.contract_calls <= self.rate_limit_first:
                return httpx.Response(200, json={"code": 100410, "msg": "busy"})
            return httpx.Response(200, json={"code": 0, "data": self.contracts})
        if request.url.path == TICKER_PATH:
            if "symbol" not in params:
                if not self.bulk:
                    return httpx.Response(200, json={"code": 0, "data": []})
                rows = [{"symbol": s, "quoteVolume": str(v)} for s, v in self.turnover.items()]
                rows += [{"symbol": f"X{i}-USDT", "quoteVolume": "1000"} for i in range(30)]
                return httpx.Response(200, json={"code": 0, "data": rows})
            volume = self.turnover.get(params["symbol"])
            return httpx.Response(
                200, json={"code": 0, "data": {"symbol": params["symbol"], "quoteVolume": volume}}
            )
        self.kline_requests += 1
        return self.klines[params["symbol"]]._handle(request)

    def client(self) -> BingXPublicClient:
        return BingXPublicClient(
            "https://exchange.invalid", transport=httpx.MockTransport(self), max_retries=0
        )


def fast() -> AdaptiveRateLimiter:
    return fast_adaptive(4.0)


def run_select(market: Market, tmp_path: Path, **kwargs: Any) -> Any:
    with market.client() as client:
        return select_pairs(
            client,
            fast(),
            tmp_path,
            top=kwargs.pop("top", 3),
            max_candidates=10,
            now_ms=NOW,
            sleep=lambda _s: None,
            **kwargs,
        )


def test_parse_contracts_and_crypto_filter() -> None:
    contracts = parse_contracts(
        [contract("BTC-USDT", 100), contract("NCCOGOLD2USD-USDT", 10), {"nope": 1}]
    )
    assert [c.symbol for c in contracts] == ["BTC-USDT", "NCCOGOLD2USD-USDT"]
    assert is_crypto_candidate(contracts[0]) == (True, "")
    assert is_crypto_candidate(contracts[1])[0] is False
    assert is_crypto_candidate(Contract("A-USDT", 0, 0, True, "USDT"))[1] == "не торгуется"
    assert is_crypto_candidate(Contract("A-USD", 0, 1, True, "USD"))[1] == "не USDT-M"


def test_selection_by_turnover_and_depth(tmp_path: Path) -> None:
    run = run_select(Market(), tmp_path)
    assert [p.symbol for p in run.accepted] == ["BTC-USDT", "ETH-USDT", "BNB-USDT"]
    young = next(p for p in run.measured if p.symbol == "NEWCOIN-USDT")
    assert not young.accepted
    assert "меньше нужных" in young.reason
    assert young.depth["15m"].first_ts is None  # дальше минутной истории не мерили
    btc = run.accepted[0]
    assert btc.depth["1m"].at_limit  # глубже границы поиска: «не менее»
    bnb = run.accepted[2]
    assert not bnb.depth["1d"].at_limit
    assert [s for s, _, _ in run.excluded] == ["NCSKTSLA2USD-USDT"]
    assert run.turnover_mode == "одним запросом на все пары"


def test_turnover_falls_back_to_per_pair_requests(tmp_path: Path) -> None:
    run = run_select(Market(bulk=False), tmp_path)
    assert run.turnover_mode == "по каждой паре отдельно"
    assert [p.symbol for p in run.accepted] == ["BTC-USDT", "ETH-USDT", "BNB-USDT"]


def test_rate_limit_errors_are_retried(tmp_path: Path) -> None:
    run = run_select(Market(rate_limit_first=2), tmp_path)
    assert run.retries == 2
    assert len(run.accepted) == 3


def test_depth_is_cached_and_refresh_remeasures(tmp_path: Path) -> None:
    market = Market()
    run_select(market, tmp_path)
    first = market.kline_requests
    assert first > 0
    messages: list[str] = []
    with market.client() as client:
        select_pairs(
            client,
            fast(),
            tmp_path,
            top=3,
            max_candidates=10,
            now_ms=NOW,
            sleep=lambda _s: None,
            progress=messages.append,
        )
    assert market.kline_requests == first
    assert any("из кэша" in m for m in messages)
    run_select(market, tmp_path, refresh=True)
    assert market.kline_requests == first * 2


def test_proposal_has_the_mandatory_caveats_and_all_tables(tmp_path: Path) -> None:
    text = render_proposal(run_select(Market(), tmp_path))
    assert "Survivorship bias" in text
    assert "Принято пар: 3 из запрошенных 3" in text
    assert "| 1 | BTC-USDT |" in text
    assert "не менее" in text
    assert "## Из верхней части по обороту, но не вошли" in text
    assert "NEWCOIN-USDT" in text
    assert "NCSKTSLA2USD-USDT" in text
    assert "D-06" in text
    assert required_depth_days(183) == pytest.approx(188.2, abs=0.1)


def test_cli_writes_the_proposal_and_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("SQUEEZELAB_DATA_DIR", str(tmp_path))
    market = Market()
    real_init = BingXPublicClient.__init__

    def patched(self: BingXPublicClient, base_url: str, **kwargs: Any) -> None:
        real_init(self, base_url, transport=httpx.MockTransport(market), max_retries=0)

    monkeypatch.setattr(BingXPublicClient, "__init__", patched)
    monkeypatch.setattr("squeezelab.app.cli.AdaptiveRateLimiter", fast_adaptive)
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    common = ["--config-dir", str(REPO_CONFIG)]
    assert main(["data", "pairs", *common, "--top", "3", "--candidates", "10"]) == 0
    out = capsys.readouterr().out
    assert "Принято пар: 3 из 3" in out
    proposal = (tmp_path / "reports" / "pairs_proposal.md").read_text(encoding="utf-8")
    assert "BTC-USDT" in proposal
    assert json.loads((tmp_path / "reports" / "pairs_depth_cache.json").read_text())["depth"]
    assert main(["data", "pairs", *common, "--top", "5", "--candidates", "2"]) == 2
    symbols = (REPO_CONFIG / "symbols.yaml").read_text(encoding="utf-8")
    assert "BTC-USDT" not in symbols  # список пар конфигом не менялся
