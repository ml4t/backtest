"""A position rule and its resting bracket must share the same exposure."""

import pytest

from ml4t.backtest import BacktestConfig, DataFeed, Engine, OrderStatus, Strategy
from ml4t.backtest.config import CommissionType, ExecutionMode, FillOrdering, StopFillMode
from ml4t.backtest.execution import VolumeParticipationLimit
from ml4t.backtest.risk import StopLoss

from .helpers.data import make_ohlcv_prices


class ProtectedTrade(Strategy):
    def __init__(self, direction, stops, *, reenter=False):
        self.direction = direction
        self.stops = stops
        self.reenter = reenter
        self.brackets = []
        self.row = -1

    def on_start(self, broker):
        broker.set_position_rules(StopLoss(pct=0.05))

    def on_data(self, timestamp, data, context, broker):
        self.row += 1
        if self.row == 0:
            for distance in self.stops:
                self.brackets.append(
                    broker.submit_bracket(
                        "TEST",
                        self.direction * 10,
                        100 + self.direction * 8,
                        100 - self.direction * distance,
                    )
                )
        elif self.reenter and self.row == 3:
            broker.submit_order("TEST", self.direction * 10)


def _run(strategy, rows, *, volumes=None, shorts=True, **settings):
    prices = [[100.0 + strategy.direction * m for m in row] for row in rows]
    frame = make_ohlcv_prices([(r[0], max(r), min(r), r[-1]) for r in prices], volumes=volumes)
    feed = DataFeed(prices_df=frame)
    times = frame["timestamp"].to_list()
    config = BacktestConfig(
        calendar=None,
        initial_cash=100_000,
        allow_short_selling=shorts,
        allow_leverage=shorts,
        commission_type=CommissionType.PER_SHARE,
        commission_per_share=0.1,
        **settings,
    )
    engine = Engine(
        feed,
        strategy,
        config,
        execution_limits=VolumeParticipationLimit(max_participation=0.5) if volumes else None,
    )
    return times, engine, engine.run().fills


@pytest.mark.parametrize("direction", [1, -1])
@pytest.mark.parametrize("ordering", [*FillOrdering, None])
@pytest.mark.parametrize("distance,level", [(7, 5), (3, 3), (5, 5)])
def test_rule_and_bracket_cannot_reverse_on_same_bar(direction, ordering, distance, level):
    strategy = ProtectedTrade(direction, [distance])
    times, engine, fills = _run(
        strategy,
        [(0,), (0,), (1, 2, -10, -8), (-9,)],
        fill_ordering=ordering or FillOrdering.EXIT_FIRST,
        next_bar_queue_shadow_validation=ordering is None,
    )
    assert [(f.timestamp, f.quantity, f.price) for f in fills] == [
        (times[1], 10, 100),
        (times[2], 10, 100 - direction * level),
    ]
    assert not engine.broker.get_pending_orders("TEST")
    assert engine.broker.get_position("TEST") is None
    assert engine.broker.cash == pytest.approx(100_000 - 10 * level - 2)


@pytest.mark.parametrize("direction", [1, -1])
def test_rule_close_cancels_all_brackets_before_later_touches(direction):
    strategy = ProtectedTrade(direction, [7, 9])
    times, engine, fills = _run(strategy, [(0,), (0,), (-5,), (-7,), (-9,)])
    assert [(f.timestamp, f.quantity) for f in fills] == [
        (times[1], 10),
        (times[1], 10),
        (times[2], 20),
    ]
    for _, target, stop in strategy.brackets:
        for child in (target, stop):
            assert child.status is OrderStatus.CANCELLED
            assert child.cancelled_at == times[2]
            assert child.cancellation_reason == "position_closed"
    assert engine.broker.get_position("TEST") is None


def test_old_bracket_cannot_sell_replacement_position_without_short_permission():
    strategy = ProtectedTrade(1, [7], reenter=True)
    times, engine, fills = _run(
        strategy, [(0,), (0,), (-5,), (-4,), (-4,), (-7,), (-8,)], shorts=False
    )
    assert [f.timestamp for f in fills] == [times[1], times[2], times[4]]
    assert engine.broker.get_position("TEST").quantity == 10


@pytest.mark.parametrize("direction", [1, -1])
def test_nearer_bracket_leaves_only_residual_for_full_position_rule(direction):
    strategy = ProtectedTrade(direction, [7, 3])
    _, engine, fills = _run(strategy, [(0,), (0,), (1, -10, -8), (-11,)])
    assert [(f.price, f.quantity) for f in fills[2:]] == [
        (100 - direction * 3, 10),
        (100 - direction * 5, 10),
    ]
    assert engine.broker.get_position("TEST") is None


@pytest.mark.parametrize("direction", [1, -1])
def test_target_at_open_wins_over_later_rule_stop(direction):
    _, engine, fills = _run(ProtectedTrade(direction, [7]), [(0,), (0,), (10, -10, -8)])
    assert [f.price for f in fills] == [100, 100 + direction * 10]
    assert engine.broker.get_position("TEST") is None


def test_partial_rule_exit_cannot_leave_an_oversized_bracket():
    strategy = ProtectedTrade(1, [7])
    times, engine, fills = _run(
        strategy, [(0,), (0,), (-5,), (-8,), (-9,)], volumes=[20, 20, 8, 20, 20]
    )
    assert [(f.timestamp, f.quantity) for f in fills] == [
        (times[1], 10),
        (times[2], 4),
        (times[3], 6),
    ]
    assert engine.broker.get_position("TEST") is None
    assert not engine.broker.get_pending_orders("TEST")


@pytest.mark.parametrize("shadow", [False, True])
@pytest.mark.parametrize("distance", [3, 7])
def test_volume_limited_collision_can_fill_only_one_protection_per_event(shadow, distance):
    strategy = ProtectedTrade(1, [distance])
    times, engine, fills = _run(
        strategy,
        [(0,), (0,), (1, -10, -8), (-8,), (-9,)],
        volumes=[20, 20, 8, 20, 20],
        next_bar_queue_shadow_validation=shadow,
    )
    assert [(f.timestamp, f.quantity) for f in fills] == [
        (times[1], 10),
        (times[2], 4),
        (times[3], 6),
    ]
    assert engine.broker.get_position("TEST") is None


def test_shadow_validates_rule_for_remaining_exposure_without_short_permission():
    strategy = ProtectedTrade(1, [7, 3])
    _, engine, fills = _run(
        strategy, [(0,), (0,), (1, -10, -8)], shorts=False, next_bar_queue_shadow_validation=True
    )
    assert [(f.price, f.quantity) for f in fills[2:]] == [(97, 10), (95, 10)]
    assert engine.broker.get_position("TEST") is None


@pytest.mark.parametrize("distance,expected", [(3, 97), (7, 95)])
def test_immediate_mode_cannot_skip_the_earlier_protection(distance, expected):
    _, engine, fills = _run(
        ProtectedTrade(1, [distance]),
        [(0,), (1, -10, -8), (-9,)],
        execution_mode=ExecutionMode.SAME_BAR,
        immediate_fill=True,
    )
    assert [f.price for f in fills] == [100, expected]
    assert engine.broker.get_position("TEST") is None


def test_deferred_rule_exit_retires_bracket_before_regular_queue():
    times, engine, fills = _run(
        ProtectedTrade(1, [7]),
        [(0,), (0,), (-5,), (-9,), (-10,)],
        stop_fill_mode=StopFillMode.NEXT_BAR_OPEN,
    )
    assert [(f.timestamp, f.price) for f in fills] == [(times[1], 100), (times[3], 91)]
    assert engine.broker.get_position("TEST") is None


def test_shadow_flip_preserves_independent_market_orders_and_filled_history():
    class Flip(ProtectedTrade):
        def on_data(self, timestamp, data, context, broker):
            super().on_data(timestamp, data, context, broker)
            if self.row == 1:
                self.batch = [broker.submit_order("TEST", qty) for qty in (1, -15, -2)]

    strategy = Flip(1, [7])
    _, engine, fills = _run(
        strategy, [(0,), (0,), (0,), (0,)], next_bar_queue_shadow_validation=True
    )
    assert [f.quantity for f in fills] == [10, 1, 15, 2]
    assert engine.broker.get_position("TEST").quantity == -6
    assert all(order.status is OrderStatus.FILLED for order in strategy.batch)
    assert all(order.status is OrderStatus.CANCELLED for order in strategy.brackets[0][1:])
