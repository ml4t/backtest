from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from ml4t.backtest import BacktestConfig, DataFeed, Engine, Strategy
from ml4t.backtest.config import CommissionType, ExecutionMode, ShareType, SlippageType
from ml4t.backtest.execution import VolumeParticipationLimit
from ml4t.backtest.types import OrderStatus

START = datetime(2025, 1, 6, 14, 30, tzinfo=UTC)
SUBMIT = START + timedelta(minutes=1)
LATER = SUBMIT + timedelta(minutes=1)


def _engine(strategy, *, volume=10, later_price=101.0, later_volume=20, immediate=True, **config):
    prices = pl.DataFrame(
        {
            "timestamp": [START, SUBMIT, LATER],
            "asset": ["A"] * 3,
            "close": [99.0, 100.0, later_price],
            "volume": [30, volume, later_volume],
        }
    )
    return Engine(
        DataFeed(prices_df=prices),
        strategy,
        BacktestConfig(
            calendar=None,
            initial_cash=10_000,
            execution_mode=ExecutionMode.SAME_BAR,
            immediate_fill=immediate,
            commission_type=CommissionType.PER_SHARE,
            commission_per_share=0.10,
            share_type=ShareType.INTEGER,
            **config,
        ),
        execution_limits=VolumeParticipationLimit(1.0),
    )


def test_immediate_partial_order_can_be_cancelled():
    class Buyer(Strategy):
        def on_data(self, timestamp, data, context, broker):
            if timestamp == SUBMIT:
                order = broker.submit_order("A", 25)
                assert broker.get_orders(pending_only=True) == (order,)
                assert (order.quantity, order.filled_quantity) == (15, 10)
                assert broker.cancel_order(order.order_id)
                assert not broker.cancel_order(order.order_id)
                assert broker.get_pending_orders() == []

    engine = _engine(Buyer())
    result = engine.run()
    (order,) = engine.broker.get_orders()
    assert order.status is OrderStatus.CANCELLED
    assert order.cancelled_at == SUBMIT
    assert [(f.timestamp, f.quantity, f.commission) for f in result.fills] == [(SUBMIT, 10, 1)]
    assert engine.broker.cash == 8999
    assert engine.broker.get_position("A").quantity == 10


@pytest.mark.parametrize(
    "holding,expected_cash,remaining",
    [(0, 7482.50, 25), (25, 10035, 0), (30, 9539.50, 5)],
    ids=["buy", "full-exit", "partial-exit"],
)
def test_immediate_residual_uses_later_liquidity(holding, expected_cash, remaining):
    class Trader(Strategy):
        def on_data(self, timestamp, data, context, broker):
            if timestamp == START and holding:
                assert broker.submit_order("A", holding).status is OrderStatus.FILLED
                assert broker.get_pending_orders() == []
            if timestamp == SUBMIT:
                order = broker.submit_order("A", -25 if holding else 25)
                assert order.status is OrderStatus.PENDING
                assert (order.quantity, order.filled_quantity) == (15, 10)

    engine = _engine(Trader())
    result = engine.run()
    order = engine.broker.get_orders()[-1]
    assert [
        (f.timestamp, f.quantity, f.price, f.commission)
        for f in result.fills
        if f.order_id == order.order_id
    ] == [(SUBMIT, 10, 100, 1), (LATER, 15, 101, 1.5)]
    assert order.status is OrderStatus.FILLED
    assert order.filled_at == LATER
    assert order.filled_quantity == 25
    assert order.filled_price == pytest.approx(100.6)
    assert engine.broker.get_pending_orders() == []
    assert engine.broker.cash == pytest.approx(expected_cash)
    position = engine.broker.get_position("A")
    if remaining:
        assert position.quantity == remaining
    else:
        assert position is None


def test_immediate_order_without_liquidity_waits_for_the_next_bar():
    class Buyer(Strategy):
        def on_data(self, timestamp, data, context, broker):
            if timestamp == SUBMIT:
                order = broker.submit_order("A", 10)
                assert broker.get_pending_orders() == [order]
                assert order.filled_quantity == 0

    engine = _engine(Buyer(), volume=0)
    result = engine.run()
    assert [(f.timestamp, f.quantity) for f in result.fills] == [(LATER, 10)]
    assert engine.broker.get_pending_orders() == []


@pytest.mark.parametrize("allow_partial", [True, False])
def test_immediate_cash_limit_does_not_queue_unaffordable_shares(allow_partial):
    class Buyer(Strategy):
        def on_data(self, timestamp, data, context, broker):
            if timestamp == SUBMIT:
                order = broker.submit_order("A", 120)
                assert broker.get_pending_orders() == []
                assert order.status is (
                    OrderStatus.FILLED if allow_partial else OrderStatus.REJECTED
                )

    engine = _engine(Buyer(), volume=120, partial_fills_allowed=allow_partial)
    result = engine.run()
    assert [f.quantity for f in result.fills] == ([99] if allow_partial else [])
    assert engine.broker.cash == pytest.approx(90.1 if allow_partial else 10_000)


@pytest.mark.parametrize("reject", [True, False])
def test_immediate_terminal_slippage_decision_never_enters_the_book(reject):
    class Buyer(Strategy):
        def on_data(self, timestamp, data, context, broker):
            if timestamp == SUBMIT:
                # 99 shares fit at 100 but exceed cash at 101 after fees.
                order = broker.submit_order("A", 99)
                assert order.status is (OrderStatus.REJECTED if reject else OrderStatus.CANCELLED)
                assert broker.get_pending_orders() == []

    engine = _engine(
        Buyer(),
        volume=99,
        reject_on_insufficient_cash=reject,
        slippage_type=SlippageType.PERCENTAGE,
        slippage_rate=0.01,
    )
    assert engine.run().fills == []
    assert engine.broker.cash == 10_000
    assert engine.broker.get_position("A") is None


@pytest.mark.parametrize(
    "requested,later_price,later_volume,later_fill,cash,pending",
    [
        (120, 101.0, 20, 9, 81.1, 0),
        (99, 125.0, 20, 7, 115.3, 0),
        (99, 125.0, 5, 5, 365.5, 2),
    ],
    ids=["capped-at-submission", "recapped-at-new-price", "recapped-then-limited-by-volume"],
)
@pytest.mark.parametrize("immediate", [True, False], ids=["immediate", "queued"])
def test_volume_limit_preserves_only_affordable_shares(
    requested, later_price, later_volume, later_fill, cash, pending, immediate
):
    class Buyer(Strategy):
        def on_data(self, timestamp, data, context, broker):
            if timestamp == SUBMIT:
                order = broker.submit_order("A", requested)
                assert order.status is OrderStatus.PENDING
                if immediate:
                    assert (order.quantity, order.filled_quantity) == (9, 90)

    engine = _engine(
        Buyer(),
        volume=90,
        immediate=immediate,
        later_price=later_price,
        later_volume=later_volume,
        partial_fills_allowed=True,
    )
    result = engine.run()
    (order,) = engine.broker.get_orders()
    assert [(f.timestamp, f.quantity) for f in result.fills] == [(SUBMIT, 90), (LATER, later_fill)]
    assert engine.broker.cash == pytest.approx(cash)
    assert order.requested_quantity == requested
    assert order.filled_quantity == 90 + later_fill
    assert order.status is (OrderStatus.PENDING if pending else OrderStatus.FILLED)
    assert [o.quantity for o in engine.broker.get_pending_orders()] == (
        [pending] if pending else []
    )


def test_immediate_remainder_is_not_revalidated_against_same_bar_cash():
    class Buyer(Strategy):
        def on_data(self, timestamp, data, context, broker):
            if timestamp == SUBMIT:
                broker.submit_order("A", 99)
                # The extra share puts the remainder just over budget at 100.
                broker.submit_order("A", 1)

    engine = _engine(Buyer(), later_price=99.0, later_volume=89)
    result = engine.run()
    assert [(f.timestamp, f.quantity) for f in result.fills] == [
        (SUBMIT, 10),
        (SUBMIT, 1),
        (LATER, 89),
    ]
    assert engine.broker.cash == pytest.approx(79)
    assert engine.broker.get_position("A").quantity == 100
