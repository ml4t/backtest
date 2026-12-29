"""Review one synthetic equity order in Backtest, Live shadow and Diagnostic."""

import argparse
import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import UTC, date, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import ml4t.specs as specs
import polars as pl
from ml4t.data.adjustments import prepare_adjusted_history
from ml4t.diagnostic import inspect_backtest
from ml4t.diagnostic.integration import compare_order_traces
from ml4t.live import LiveEngine, LiveRiskConfig, SafeBroker, default_live_execution_policy

from ml4t.backtest import BacktestConfig, ContractSpec, DataFeed, Engine, Strategy
from ml4t.backtest.config import CommissionType

DECISION = datetime(2026, 9, 11, 13, 30, tzinfo=UTC)
SESSION = date(2026, 9, 14)
FEED = specs.FeedSpec(
    time_contract_version=2,
    calendar="NYSE",
    timezone="UTC",
    entity_col="asset",
    data_frequency="daily",
    timestamp_semantics="event_time",
    ask_size_col="ask_size",
)
CATALOG = {
    "DEMO": specs.InstrumentBinding(
        asset="DEMO",
        instrument_id="equity-001",
        instrument_type="equity",
        exchange="XNYS",
        currency="USD",
        multiplier=1,
        tick_size=0.01,
        quantity_increment=1,
        available_at=datetime(2026, 9, 8, tzinfo=UTC),
    )
}
POLICY = replace(
    default_live_execution_policy(opening_auction=specs.ExecutionBehavior.CLIENT),
    fee_bps=10,
    liquidity_fraction=0.25,
)


def observations() -> pl.DataFrame:
    # Each observation is an opening print. The close field carries that same mark.
    prices = [100.0, 101.0, 105.0, 100.0, 115.0, 92.0, 110.0]
    return pl.DataFrame(
        {
            "timestamp": [DECISION.replace(day=day) for day in (9, 10, 11, 14, 15, 16, 17)],
            "asset": "DEMO",
            "open": prices,
            "close": prices,
            "ask_size": 240.0,
            "source": "synthetic",
            "revision_id": "1",
        }
    ).with_columns(available_at=pl.col("timestamp"))


def opening_target(prices: pl.DataFrame, engineer: bool) -> specs.BoundTargetIntent:
    known = prepare_adjusted_history(
        prices,
        None,
        as_of=DECISION,
        feed_spec=FEED,
        basis="raw",
        action_coverage="complete",
    ).prices
    if (
        known.height != 3
        or known["timestamp"][-1] != DECISION
        or not known["close"].is_finite().fill_null(False).all()
    ):
        raise ValueError("Expected three available opening prints through the decision")
    threshold = 104.0
    if engineer:
        from ml4t.engineer.features.rolling import finite_mean

        threshold = known.select(finite_mean("close", period=3)).item(-1, 0)
    quantity = 100 if known["close"][-1] > threshold else 0
    intent = specs.CanonicalTargetIntent(
        intent_id="opening-demo",
        idempotency_key="opening-demo-20260914",
        decision_time=DECISION,
        information_cutoff=DECISION,
        effective_session=SESSION,
        effective_phase="pre_open",
        targets=(specs.AssetTarget("DEMO", specs.TargetMeasure.QUANTITY, quantity),),
        measure=specs.TargetMeasure.QUANTITY,
        cash_buffer=0,
        rounding="toward_zero",
        residual="keep_cash",
        reason="signal",
    )
    return specs.BoundTargetIntent(intent, (CATALOG["DEMO"],))


class OpeningRule(Strategy):
    def __init__(self, target: specs.BoundTargetIntent) -> None:
        self.target = target
        self.accounts = []

    def on_data(self, timestamp, data, context, broker) -> None:
        if timestamp == DECISION:
            broker.register_target_intent(self.target)
        position = broker.get_position("DEMO")
        self.accounts.append(
            {
                "time": timestamp.isoformat(),
                "shares": position.quantity if position else 0,
                "cash": broker.get_cash(),
                "equity": broker.get_account_value(),
            }
        )


class OfflineVenue:
    """Only connection state. SafeBroker handles the full simulation locally."""

    execution_capabilities = frozenset()
    is_connected = False

    def __init__(self) -> None:
        self.pending_orders = []

    async def connect(self) -> None:
        self.is_connected = True

    async def disconnect(self) -> None:
        self.is_connected = False

    async def is_connected_async(self) -> bool:
        return self.is_connected

    async def get_pending_orders_async(self, asset: str | None = None) -> list:
        return self.pending_orders

    async def submit_order_async(self, *args, **kwargs) -> None:
        raise RuntimeError("No external orders in this example")


class Replay:
    feed_spec = FEED

    def __init__(self, feed: DataFeed) -> None:
        self.feed = feed
        self.done = asyncio.Event()
        self.stopped = asyncio.Event()

    async def start(self) -> None:
        self.stopped.clear()

    def stop(self) -> None:
        self.stopped.set()
        self.done.set()

    async def __aiter__(self) -> AsyncIterator[tuple[datetime, dict, dict]]:
        for event in self.feed:
            if self.stopped.is_set():
                return
            yield event
        self.done.set()
        await self.stopped.wait()


async def shadow(output: Path, source: Replay, strategy: OpeningRule) -> dict[str, Any]:
    journal = output / "journal.jsonl"
    risk = LiveRiskConfig(
        execution_mode="shadow",
        state_file=str(output / "state.json"),
        journal_file=str(journal),
    )
    broker = SafeBroker(OfflineVenue(), risk, instrument_catalog=CATALOG)
    try:
        engine = LiveEngine(strategy, broker, source, execution_policy=POLICY)
        await engine.connect()
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(engine.run())
            await source.done.wait()
            if not source.stopped.is_set():
                await engine.stop()
        if len(strategy.accounts) != len(source.feed):
            raise RuntimeError("Shadow replay ended early")
        fills = []
        for line in journal.read_text().splitlines():
            event = json.loads(line)
            if event["event"] == "shadow_order_filled":
                row = event["payload"]
                fills.append(
                    specs.ExecutionFill(
                        # One simulated execution per fill record, identified only within this journal.
                        execution_id=f"shadow-journal-{event['sequence']}",
                        multiplier=CATALOG[row["asset"]].multiplier,
                        order_id=row["order_id"],
                        asset=row["asset"],
                        side=row["side"],
                        quantity=row["filled_quantity"],
                        price=row["filled_price"],
                        fee=row["commission"],
                        currency="USD",
                        fee_currency="USD",
                    )
                )
        return engine.to_order_trace(fills=fills, account=strategy.accounts[-1])
    finally:
        broker.close_persistence()


def review_order(output: Path, engineer: bool) -> Path:
    prices = observations()
    target = opening_target(prices, engineer)
    feed = DataFeed(prices_df=prices, feed_spec=FEED)
    historical, replay = OpeningRule(target), OpeningRule(target)
    config = BacktestConfig(
        initial_cash=100_000,
        commission_type=CommissionType.PERCENTAGE,
        commission_rate=POLICY.fee_bps / 10_000,
        slippage_rate=0,
        retain_intent_history=True,
        periods_per_year=252,
    )
    result = Engine(
        feed,
        historical,
        config,
        execution_policy=POLICY,
        holdings_sampling="bar",
        contract_specs={asset: ContractSpec.from_binding(b) for asset, b in CATALOG.items()},
    ).run()
    backtest = result.to_order_trace(currency="USD")
    live = asyncio.run(shadow(output, Replay(feed), replay))
    if not backtest["children"]:
        raise ValueError("No order to review. Check the decision and opening observations.")
    (child,) = backtest["children"]
    comparison = compare_order_traces(
        backtest,
        live,
        child_intent_id=child["child_intent_id"],
        currency="USD",
    )
    if comparison["first_differing_stage_compared"] or historical.accounts != replay.accounts:
        raise RuntimeError("Shadow replay disagrees with Backtest")
    path = inspect_backtest(
        result,
        output_dir=output / "reports",
        title="Opening rule",
        periods_per_year=252,
    )
    relative_path = path.relative_to(output.resolve())
    review = {
        "versions": {
            name: version("ml4t-" + name)
            for name in ("data", "engineer", "specs", "backtest", "live", "diagnostic")
        },
        "signal": "mean" if engineer else "threshold",
        "target": target.to_dict(),
        "policy": POLICY.to_dict(),
        "accounts": historical.accounts,
        "comparison": comparison,
        "report": relative_path.as_posix(),
    }
    (output / "review.json").write_text(json.dumps(review, indent=2, allow_nan=False) + "\n")
    return relative_path


def run(output: Path, *, engineer: bool = False) -> None:
    if output.exists():
        raise FileExistsError("Choose a new directory for a fresh shadow account")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staged = Path(temp) / "run"
        staged.mkdir()
        report = review_order(staged, engineer)
        staged.rename(output)
    print((output / "review.json").resolve().as_uri())
    print((output / report).resolve().as_uri())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engineer", action="store_true")
    args = parser.parse_args()
    run(args.output, engineer=args.engineer)
