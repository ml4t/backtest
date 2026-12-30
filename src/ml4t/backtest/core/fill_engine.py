"""Fill checks and fill execution helpers extracted from Broker."""

from __future__ import annotations

from dataclasses import replace
from math import isfinite
from typing import TYPE_CHECKING

from ..config import ConditionalOrderMode, ExecutionPrice, LockNotionalUpdateMode, ShareType
from ..models import AssetSlippage, estimate_commission
from ..types import ExecutionMode, ExitReason, Order, OrderSide, OrderType
from .shared import CASH_TOLERANCE, add_with_zero_cancellation
from .state import MarketState, OrderState

if TYPE_CHECKING:
    from ..broker import Broker
    from ..execution.fill_executor import FillExecutor


class FillEngine:
    """Owns fill-price checks, quantity helpers, and fill execution delegation."""

    def __init__(
        self,
        broker: Broker,
        *,
        market: MarketState,
        orders: OrderState,
        executor: FillExecutor,
    ) -> None:
        self.broker = broker
        self.market = market
        self.orders = orders
        self.executor = executor

    def get_available_cash(self) -> float:
        broker = self.broker
        if (
            broker.short_cash_policy.value == "lock_notional"
            and not broker.account.policy.allow_leverage
        ):
            spendable = broker.account._lock_notional_free_cash
        else:
            spendable = broker.account.policy.get_spendable_cash(
                broker.account.cash, broker.account.positions
            )
        if broker.cash_buffer_pct > 0:
            return spendable * (1.0 - broker.cash_buffer_pct)
        return spendable

    def apply_share_rounding(self, order) -> None:
        if self.broker.share_type == ShareType.INTEGER:
            order.quantity = float(int(order.quantity))

    def _can_afford_quantity(self, order, fill_price: float, quantity: float) -> bool:
        if quantity <= 0:
            return True
        candidate = replace(order, quantity=quantity)
        valid, _reason = self.broker.gatekeeper.validate_order(candidate, fill_price)
        return valid

    def get_max_affordable_quantity(self, order, fill_price: float) -> float:
        """Return max fillable quantity under current cash constraints."""
        if fill_price <= 0 or order.quantity <= 0:
            return 0.0

        direct_limit = self._get_lock_notional_zero_cost_limit(order, fill_price)
        if direct_limit is not None:
            return min(order.quantity, direct_limit)

        if self.broker.share_type == ShareType.INTEGER:
            high_int = int(order.quantity)
            if high_int <= 0:
                return 0.0
            if self._can_afford_quantity(order, fill_price, float(high_int)):
                return float(high_int)

            low_int = 0
            while low_int < high_int:
                mid_int = (low_int + high_int + 1) // 2
                if self._can_afford_quantity(order, fill_price, float(mid_int)):
                    low_int = mid_int
                else:
                    high_int = mid_int - 1
            return float(low_int)

        high = order.quantity
        if self._can_afford_quantity(order, fill_price, high):
            return high

        low = 0.0
        for _ in range(64):
            mid = (low + high) / 2.0
            if self._can_afford_quantity(order, fill_price, mid):
                low = mid
            else:
                high = mid
        cash_tolerance = CASH_TOLERANCE
        if (
            self.broker.short_cash_policy.value == "lock_notional"
            and not self.broker.account.policy.allow_leverage
        ):
            cash_tolerance = 0.0
        return max(0.0, low - cash_tolerance / fill_price)

    def _get_lock_notional_zero_cost_limit(self, order, fill_price: float) -> float | None:
        broker = self.broker
        if (
            broker.short_cash_policy.value != "lock_notional"
            or broker.account.policy.allow_leverage
            or broker.cash_buffer_pct != 0.0
            or estimate_commission(
                broker.commission_model,
                order.asset,
                order.quantity,
                fill_price,
                order=order,
                multiplier=broker.get_multiplier(order.asset),
            )
            != 0.0
        ):
            return None

        free_cash = broker.account._lock_notional_free_cash
        current_quantity = broker.account.get_position_quantity(order.asset)
        multiplier = broker.get_multiplier(order.asset)
        unit_cost = fill_price * multiplier

        if broker.lock_notional_update_mode is LockNotionalUpdateMode.COMBINED_ORDER:
            if order.side is OrderSide.BUY and current_quantity < 0.0:
                short_quantity = abs(current_quantity)
                short_basis = broker.account._lock_notional_short_basis.get(order.asset, 0.0)
                cover_required = short_quantity * unit_cost
                cover_free_cash = add_with_zero_cancellation(
                    free_cash + 2 * short_basis,
                    -cover_required,
                )
                if cover_free_cash > 0.0:
                    cash_limit = free_cash + 2 * short_basis
                elif cover_free_cash < 0.0:
                    average_entry = short_basis / short_quantity
                    denominator = unit_cost - 2 * average_entry
                    if denominator == 0.0:
                        return 0.0
                    max_short_size = free_cash / denominator
                    cash_limit = max_short_size * unit_cost
                else:
                    cash_limit = broker.cash
                return max(0.0, min(cash_limit, broker.cash) / unit_cost)

            if order.side is OrderSide.SELL:
                long_quantity = max(current_quantity, 0.0)
                long_cash = long_quantity * unit_cost
                total_free_cash = add_with_zero_cancellation(free_cash, long_cash)
                if total_free_cash <= 0.0:
                    return long_quantity if current_quantity > 0.0 else 0.0
                max_short_size = total_free_cash / unit_cost
                return add_with_zero_cancellation(long_quantity, max_short_size)

            return max(0.0, free_cash / unit_cost)

        if order.side is OrderSide.BUY and current_quantity < 0.0:
            short_quantity = abs(current_quantity)
            short_basis = broker.account._lock_notional_short_basis.get(order.asset, 0.0)
            average_entry = short_basis / short_quantity
            cover_cash_delta = 2 * average_entry - unit_cost
            if cover_cash_delta < 0.0:
                max_cover = free_cash / -cover_cash_delta
                if max_cover < short_quantity:
                    return max_cover
            released = short_basis + short_basis - short_quantity * unit_cost
            free_after_cover = add_with_zero_cancellation(free_cash, released)
            return short_quantity + max(0.0, free_after_cover / unit_cost)

        if order.side is OrderSide.SELL and current_quantity > 0.0:
            sale_proceeds = current_quantity * unit_cost
            free_after_close = add_with_zero_cancellation(free_cash, sale_proceeds)
            return current_quantity + max(0.0, free_after_close / unit_cost)

        return max(0.0, free_cash / unit_cost)

    def constrain_to_affordable_quantity(
        self, order: Order, fill_price: float, *, allow_rebalance: bool = True
    ) -> bool:
        """Cap the outstanding request before applying execution limits."""
        if not self.broker.partial_fills_allowed and not (
            allow_rebalance
            and order.rebalance_id is not None
            and self.broker.share_type is ShareType.INTEGER
        ):
            return False
        max_shares = self.get_max_affordable_quantity(order, fill_price)

        if self.broker.share_type == ShareType.INTEGER:
            max_shares = float(int(max_shares))

        if max_shares <= 0:
            return False

        order.quantity = max_shares
        # A prior volume remainder must not override the new cash cap.
        self.orders.partial_quantities.pop(order.order_id, None)
        return True

    def constrain_locked_short_cover(self, order, fill_price: float) -> bool:
        """Apply locked-cash affordability before any short-cover fill path."""
        broker = self.broker
        current_quantity = broker.account.get_position_quantity(order.asset)
        if not (
            order.side is OrderSide.BUY
            and current_quantity < 0.0
            and broker.short_cash_policy.value == "lock_notional"
            and not broker.account.policy.allow_leverage
        ):
            return True

        effective_quantity = self.get_effective_quantity(order)
        max_quantity = self.get_max_affordable_quantity(order, fill_price)
        if broker.share_type is ShareType.INTEGER:
            max_quantity = float(int(max_quantity))
        if max_quantity <= 0.0:
            order.reject("Insufficient cash to cover short", "insufficient_cash")
            return False
        if max_quantity >= effective_quantity:
            return True
        if not broker.partial_fills_allowed:
            order.reject("Insufficient cash to cover short", "insufficient_cash")
            return False

        order.quantity = max_quantity
        self.orders.partial_quantities.pop(order.order_id, None)
        return True

    def get_fill_price_source(self, order, use_open: bool) -> ExecutionPrice:
        broker = self.broker
        if order.child_intent_id is not None and use_open:
            return ExecutionPrice.OPEN
        if order.order_type is OrderType.MOC:
            return ExecutionPrice.CLOSE
        if isinstance(broker.slippage_model, AssetSlippage):
            source = broker.slippage_model.price_sources.get(order.asset)
            if source is not None:
                return source
        if use_open and broker.next_bar_execution_price is not None:
            return broker.next_bar_execution_price
        source = broker.execution_price
        if (
            use_open
            and broker.execution_mode is ExecutionMode.NEXT_BAR
            and source
            not in {
                ExecutionPrice.BID,
                ExecutionPrice.ASK,
                ExecutionPrice.QUOTE_MID,
                ExecutionPrice.QUOTE_SIDE,
                ExecutionPrice.VWAP,
            }
        ):
            return ExecutionPrice.OPEN
        return source

    def get_fill_price_for_order(self, order, use_open: bool) -> float | None:
        if (
            self.broker.conditional_order_mode is ConditionalOrderMode.TRADE_QUOTE
            and order.order_type in {OrderType.LIMIT, OrderType.STOP, OrderType.STOP_LIMIT}
        ):
            if order.asset not in self.market.prices:
                return None
            quote = self.market.asks if order.side is OrderSide.BUY else self.market.bids
            value = quote.get(order.asset)
            if value is None or not isfinite(value) or value <= 0:
                raise ValueError(
                    "trade_quote conditional orders require an observed opposite quote"
                )
            return value
        return self.broker.get_price_for_source(
            self.get_fill_price_source(order, use_open),
            order.asset,
            side=order.side,
            use_open=False,
        )

    def get_effective_quantity(self, order) -> float:
        remaining = self.orders.partial_quantities.get(order.order_id)
        if remaining is not None:
            return remaining
        return order.quantity

    def update_partial_order(self, order) -> None:
        remaining = self.orders.partial_quantities.get(order.order_id)
        if remaining is not None:
            order.quantity = remaining

    def check_gap_through(
        self, side: OrderSide, stop_price: float, bar_open: float
    ) -> float | None:
        if side == OrderSide.SELL and bar_open <= stop_price:
            return bar_open
        if side == OrderSide.BUY and bar_open >= stop_price:
            return bar_open
        return None

    def check_market_fill(self, order, price: float) -> float:
        broker = self.broker
        risk_fill_price = getattr(order, "_risk_fill_price", None)
        if risk_fill_price is None:
            return price

        fill_price = risk_fill_price
        if broker.stop_slippage_rate > 0:
            if order.side == OrderSide.SELL:
                fill_price = fill_price * (1 - broker.stop_slippage_rate)
            else:
                fill_price = fill_price * (1 + broker.stop_slippage_rate)
        return fill_price

    def check_limit_fill(
        self, order, high: float, low: float, price: float | None = None
    ) -> float | None:
        if order.limit_price is None:
            return None
        if self.broker.conditional_order_mode is ConditionalOrderMode.EXECUTION_PRICE:
            if price is not None and (
                order.side is OrderSide.BUY
                and price <= order.limit_price
                or order.side is OrderSide.SELL
                and price >= order.limit_price
            ):
                return price
            return None
        if (
            order.side == OrderSide.BUY
            and low <= order.limit_price
            or order.side == OrderSide.SELL
            and high >= order.limit_price
        ):
            return order.limit_price
        return None

    def check_stop_fill(
        self, order, high: float, low: float, bar_open: float, price: float | None = None
    ) -> float | None:
        if order.stop_price is None:
            return None
        if order._stop_triggered:
            return price if price is not None else bar_open
        if self.broker.conditional_order_mode is ConditionalOrderMode.EXECUTION_PRICE:
            if price is not None and (
                order.side is OrderSide.BUY
                and price >= order.stop_price
                or order.side is OrderSide.SELL
                and price <= order.stop_price
            ):
                order._stop_triggered = True
                order._stop_triggered_at = self.market.time
                return price
            return None

        triggered = False
        if (
            order.side == OrderSide.BUY
            and high >= order.stop_price
            or order.side == OrderSide.SELL
            and low <= order.stop_price
        ):
            triggered = True

        if not triggered:
            return None

        order._stop_triggered = True
        order._stop_triggered_at = self.market.time
        if order._bracket_parent_index is not None and self._observed_open(order.asset) is None:
            return order.stop_price
        gap_price = self.check_gap_through(order.side, order.stop_price, bar_open)
        return gap_price if gap_price is not None else order.stop_price

    def check_stop_limit_fill(
        self, order, high: float, low: float, bar_open: float, price: float
    ) -> float | None:
        if order.limit_price is None or order.stop_price is None:
            return None
        if not order._stop_triggered:
            if self.check_stop_fill(order, high, low, bar_open, price) is None:
                return None
            if self.broker.conditional_order_mode is ConditionalOrderMode.BAR_OHLC:
                gap = self.check_gap_through(order.side, order.stop_price, bar_open)
                better_limit = (
                    order.side is OrderSide.BUY
                    and order.limit_price < order.stop_price
                    or order.side is OrderSide.SELL
                    and order.limit_price > order.stop_price
                )
                close = self.market.closes.get(order.asset)
                reached_after = close is not None and (
                    order.side is OrderSide.BUY
                    and close <= order.limit_price
                    or order.side is OrderSide.SELL
                    and close >= order.limit_price
                )
                if gap is None and better_limit and not reached_after:
                    return None
        return self.check_limit_fill(order, high, low, price)

    def update_and_check_trailing_stop(
        self, order, high: float, low: float, bar_open: float
    ) -> float | None:
        if order.trail_amount is None:
            return None

        if order.side == OrderSide.SELL:
            new_stop = high - order.trail_amount
            if order.stop_price is None or new_stop > order.stop_price:
                order.stop_price = new_stop
            if order.stop_price is None or low > order.stop_price:
                return None
        else:
            new_stop = low + order.trail_amount
            if order.stop_price is None or new_stop < order.stop_price:
                order.stop_price = new_stop
            if order.stop_price is None or high < order.stop_price:
                return None

        assert order.stop_price is not None
        gap_price = self.check_gap_through(order.side, order.stop_price, bar_open)
        return gap_price if gap_price is not None else order.stop_price

    def check_fill(self, order, price: float) -> float | None:
        if (
            self.broker.conditional_order_mode is ConditionalOrderMode.TRADE_QUOTE
            and order.order_type in {OrderType.LIMIT, OrderType.STOP, OrderType.STOP_LIMIT}
        ):
            return self._trade_quote_fill(order, price)
        high = self.market.highs.get(order.asset, price)
        low = self.market.lows.get(order.asset, price)
        bar_open = self.market.opens.get(order.asset, price)

        if order.order_type in {OrderType.MARKET, OrderType.MOC}:
            return self.check_market_fill(order, price)
        if order.order_type == OrderType.LIMIT:
            gap = self._resting_limit_open(order)
            return gap if gap is not None else self.check_limit_fill(order, high, low, price)
        if order.order_type == OrderType.STOP:
            return self.check_stop_fill(order, high, low, bar_open, price)
        if order.order_type == OrderType.STOP_LIMIT:
            return self.check_stop_limit_fill(order, high, low, bar_open, price)
        if order.order_type == OrderType.TRAILING_STOP:
            return self.update_and_check_trailing_stop(order, high, low, bar_open)
        return None

    def _trade_quote_fill(self, order: Order, quote: float) -> float | None:
        trade = self.market.closes.get(order.asset)
        if trade is None or not isfinite(trade) or trade <= 0:
            return None
        if order.order_type in {OrderType.STOP, OrderType.STOP_LIMIT}:
            assert order.stop_price is not None
            if not order._stop_triggered:
                crossed = (
                    trade >= order.stop_price
                    if order.side is OrderSide.BUY
                    else trade <= order.stop_price
                )
                if not crossed:
                    return None
                order._stop_triggered = True
                order._stop_triggered_at = self.market.time
                order._trigger_price = trade
        if order.order_type in {OrderType.LIMIT, OrderType.STOP_LIMIT}:
            assert order.limit_price is not None
            crossed = (
                trade <= order.limit_price
                if order.side is OrderSide.BUY
                else trade >= order.limit_price
            )
            if not crossed:
                return None
            if order.order_type is OrderType.LIMIT:
                order._trigger_price = trade
            # A quote outside the limit cannot be made executable by clamping it.
            if not self.executor._within_limit(order, quote):
                return None
        return quote

    def _observed_open(self, asset: str) -> float | None:
        missing = self.market.unobserved_opens
        if missing is not None and asset in missing:
            return None
        opening = self.market.opens.get(asset)
        return opening if opening is not None and opening > 0 and isfinite(opening) else None

    def bracket_filled_at_open(self, parent: Order) -> bool:
        return (
            self.broker.execution_mode is ExecutionMode.NEXT_BAR
            and self.broker.conditional_order_mode is ConditionalOrderMode.BAR_OHLC
            and parent.order_type is OrderType.MARKET
            and self.get_fill_price_source(parent, use_open=True) is ExecutionPrice.OPEN
            and self._observed_open(parent.asset) is not None
        )

    def protective_exit_priority(self, order: Order) -> tuple[int, float]:
        """Opening crossings precede intrabar stops, then targets, nearest level first."""
        target = order.order_type is OrderType.LIMIT or order._exit_reason is ExitReason.TAKE_PROFIT
        level = (
            order._risk_fill_price
            if order._risk_exit_reason is not None
            else (order.limit_price if target else order.stop_price)
        )
        if level is None:
            return (3, 0.0)
        opening = self._observed_open(order.asset)
        rising = (order.side is OrderSide.SELL) == target
        if order._stop_triggered or (
            opening is not None and (opening >= level if rising else opening <= level)
        ):
            return (0, 0.0)
        if order._bracket_parent_index is not None:
            extreme = self.market.highs if rising else self.market.lows
            price = extreme.get(order.asset, self.market.prices.get(order.asset))
            if price is None or (price < level if rising else price > level):
                return (4, 0.0)
        return (2 if target else 1, level if rising else -level)

    def first_bracket_exit(self, first: Order, second: Order) -> Order:
        """Choose before fill validation so a losing stop never becomes triggered."""
        target, stop = (first, second) if first.order_type is OrderType.LIMIT else (second, first)
        if stop._stop_triggered:
            return stop
        opening = self._observed_open(target.asset)
        if opening is not None and self.check_limit_fill(target, opening, opening) is not None:
            return target
        # With no earlier target at the open, an ambiguous range is stop-first.
        extreme = self.market.lows if stop.side is OrderSide.SELL else self.market.highs
        price = extreme.get(stop.asset, self.market.prices.get(stop.asset))
        if (
            price is not None
            and stop.stop_price is not None
            and self.check_gap_through(stop.side, stop.stop_price, price) is not None
        ):
            return stop
        return target

    def _resting_limit_open(self, order: Order) -> float | None:
        if (
            self.broker.conditional_order_mode is not ConditionalOrderMode.BAR_OHLC
            or order.limit_price is None
            or order._created_bar_index >= self.market.bar_index
        ):
            return None
        opening = self._observed_open(order.asset)
        if opening is not None and (
            order.side is OrderSide.BUY
            and opening < order.limit_price
            or order.side is OrderSide.SELL
            and opening > order.limit_price
        ):
            return opening
        return None

    def execute_fill(self, order, base_price: float, *, use_open: bool = False) -> bool:
        price_source = self.get_fill_price_source(order, use_open)
        if (
            self.broker.conditional_order_mode is ConditionalOrderMode.TRADE_QUOTE
            and order.order_type in {OrderType.LIMIT, OrderType.STOP, OrderType.STOP_LIMIT}
        ):
            price_source = ExecutionPrice.ASK if order.side is OrderSide.BUY else ExecutionPrice.BID
        if order.order_type is OrderType.LIMIT and self._resting_limit_open(order) == base_price:
            price_source = ExecutionPrice.OPEN
        return self.executor.execute(order, base_price, price_source=price_source.value)
