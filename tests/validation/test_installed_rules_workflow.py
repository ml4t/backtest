"""Check the installed offline example against an independent seven-session ledger."""

import asyncio
import json
import socket
import sys
from pathlib import Path
from runpy import run_path

import polars as pl
import pytest
from bs4 import BeautifulSoup

from ml4t.backtest.analytics.equity import EquityCurve

EXAMPLE = Path(__file__).parents[2] / "examples" / "rules_workflow.py"
# The optional Live dependency imports Alpaca's legacy websocket client at startup.
pytestmark = pytest.mark.filterwarnings(
    r"ignore:websockets\.legacy is deprecated:DeprecationWarning:websockets\.legacy"
)


@pytest.mark.parametrize("signal", ["threshold", "mean"])
def test_installed_rules_workflow(tmp_path, monkeypatch, capsys, signal):
    def offline(*args, **kwargs):
        pytest.fail("The example attempted network access")

    output = tmp_path / signal
    argv = [str(EXAMPLE), str(output)]
    if signal == "mean":
        argv.append("--engineer")
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    run_path(str(EXAMPLE), run_name="__main__")

    review = json.loads((output / "review.json").read_text())
    assert review["signal"] == signal
    assert review["versions"].keys() == {
        "data",
        "engineer",
        "specs",
        "backtest",
        "live",
        "diagnostic",
    }
    assert review["target"]["bindings"][0]["instrument_id"] == "equity-001"
    comparison = review["comparison"]
    assert comparison["first_differing_stage_compared"] is None
    for engine in ("backtest", "live"):
        trace = comparison[engine]
        (order,) = trace["orders"]
        (fill,) = trace["fills"]
        (event,) = trace["reconciliations"]
        assert trace["target"]["information_cutoff"] == "2026-09-11T13:30:00+00:00"
        assert trace["child"]["child_intent_id"] == event["child_intent_id"] == "opening-demo:DEMO"
        assert order["order_id"] == fill["order_id"] == event["order_id"]
        assert order["status"] == "cancelled" and event["outcome"] == "partial"
        assert event["event_time"] == "2026-09-14T13:30:00+00:00"
        assert (
            event["requested_quantity"],
            event["filled_quantity"],
            event["remaining_quantity"],
        ) == (100, 60, 40)
        assert (fill["side"], fill["quantity"], fill["price"], fill["fee"]) == ("buy", 60, 100, 6)
        assert trace["account"]["cash"] == 93_994
        assert trace["account"]["equity"] == 100_594

    (shadow_fill,) = comparison["live"]["fills"]
    assert shadow_fill["execution_id"].startswith("shadow-journal-")
    assert shadow_fill["venue_order_id"] is shadow_fill["executed_at"] is None
    assert comparison["backtest"]["account"]["positions"] == {"DEMO": 60}
    assert comparison["live"]["account"]["shares"] == 60

    # The 60 shares cost $6,000 plus $6. The last three prints mark them at $115, $92 and $110.
    accounts = review["accounts"]
    nav = [100_000, 100_000, 100_000, 99_994, 100_894, 99_514, 100_594]
    assert [row["equity"] for row in accounts] == nav
    assert [row["shares"] for row in accounts] == [0] * 3 + [60] * 4
    assert [row["cash"] for row in accounts] == [100_000] * 3 + [93_994] * 4
    report = output / review["report"]
    assert report.resolve().as_uri() in capsys.readouterr().out
    metadata = json.loads(report.with_suffix(".json").read_text())
    curve = EquityCurve(values=nav, initial_capital=100_000)
    assert metadata["dates"] == [f"2026-09-{day:02}" for day in (9, 10, 11, 14, 15, 16, 17)]
    assert metadata["periods_per_year"] == 252
    assert metadata["returns"] == pytest.approx(curve.returns, abs=1e-14)
    assert metadata["total_return"] == pytest.approx(curve.total_return, abs=1e-14)
    assert metadata["max_drawdown"] == pytest.approx(abs(curve.max_dd), abs=1e-14)
    page = BeautifulSoup(report.read_bytes(), "html.parser")
    index = BeautifulSoup((report.parent / "index.html").read_bytes(), "html.parser")
    assert index.find("a", href=report.name) and page.find("a", href="index.html")
    text = page.get_text(" ", strip=True)
    for label in (
        "252 periods per year",
        "Total Return 0.6%",
        "Max Drawdown 1.4%",
        "Total Cost $6",
    ):
        assert label in text


def test_engineer_signal_uses_the_available_mean_instead_of_the_fixed_threshold():
    example = run_path(str(EXAMPLE))
    prices = example["observations"]().with_columns(
        close=pl.when(pl.col("timestamp") == example["DECISION"])
        .then(103.0)
        .otherwise(pl.col("close"))
    )
    prices = prices.with_columns(open=pl.col("close"))
    decide = example["opening_target"]
    assert decide(prices, False).intent.targets[0].value == 0
    assert decide(prices, True).intent.targets[0].value == 100


def test_early_feed_end_stops_shadow_without_publishing_a_partial_comparison(tmp_path):
    example = run_path(str(EXAMPLE))

    class InterruptedReplay(example["Replay"]):
        async def __aiter__(self):
            yield next(iter(self.feed))

    prices = example["observations"]()
    rule = example["OpeningRule"](example["opening_target"](prices, False))
    feed = example["DataFeed"](prices_df=prices, feed_spec=example["FEED"])
    shadow = example["shadow"](tmp_path, InterruptedReplay(feed), rule)
    with pytest.raises(RuntimeError, match="ended early"):
        asyncio.run(asyncio.wait_for(shadow, timeout=10))
    assert len(rule.accounts) == 1
