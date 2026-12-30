"""Order execution sequencing extracted from Broker."""

from __future__ import annotations

import copy
import math
from typing import TYPE_CHECKING, TypeGuard

from ..config import ConditionalOrderMode
from ..models import estimate_commission
from ..types import ExecutionMode, Order, OrderSide, OrderStatus, OrderType, Position
from .shared import is_exit_order, quantity_zero_tolerance
from .state import MarketState, OrderState

if TYPE_CHECKING:
    from ..accounting import AccountState
    from ..broker import Broker
    from .fill_engine import FillEngine


def _price_available(price: object) -> TypeGuard[int | float]:
    return isinstance(price, (int, float)) and math.isfinite(price)


class ExecutionEngine:
    """Executes pending orders using configured fill ordering."""

    def __init__(
        self,
        broker: Broker,
        *,
        account: AccountState,
        market: MarketState,
        orders: OrderState,
        fill_engine: FillEngine,
    ) -> None:
        self.broker = broker
        self.account = account
        self.market = market
        self.orders = orders
        self.fill_engine = fill_engine

    def process_orders(
        self,
        use_open: bool = False,
        *,
        order_types: set[OrderType] | None = None,
        order_ids: set[str] | None = None,
        include_orders_this_bar: bool = False,
    ):
        if self._should_use_next_bar_queue_shadow_validation(
            use_open,
            order_types=order_types,
            order_ids=order_ids,
            include_orders_this_bar=include_orders_this_bar,
        ):
            self._process_orders_next_bar_queue_shadow(
                use_open,
                order_types=order_types,
                order_ids=order_ids,
                include_orders_this_bar=include_orders_this_bar,
            )
            return

        ordering = self.broker.fill_ordering.value
        if ordering == "exit_first":
            self._process_orders_exit_first(
                use_open,
                order_types=order_types,
                order_ids=order_ids,
                include_orders_this_bar=include_orders_this_bar,
            )
        elif ordering == "sequential":
            self._process_orders_sequential(
                use_open,
                order_types=order_types,
                order_ids=order_ids,
                include_orders_this_bar=include_orders_this_bar,
            )
        elif ordering == "priority":
            self._process_orders_priority(
                use_open,
                order_types=order_types,
                order_ids=order_ids,
                include_orders_this_bar=include_orders_this_bar,
            )
        else:
            self._process_orders_fifo(
                use_open,
                order_types=order_types,
                order_ids=order_ids,
                include_orders_this_bar=include_orders_this_bar,
            )

    def _is_exit_order(self, order) -> bool:
        """Check if an order reduces an existing position without reversing."""
        return is_exit_order(order, self.account.positions)

    def _process_orders_exit_first(
        self,
        use_open: bool = False,
        *,
        order_types: set[OrderType] | None = None,
        order_ids: set[str] | None = None,
        include_orders_this_bar: bool = False,
    ):
        broker = self.broker
        fill = self.fill_engine
        exit_orders = []
        entry_orders = []
        eligible_orders = self._eligible_orders(
            use_open,
            order_types=order_types,
            order_ids=order_ids,
            include_orders_this_bar=include_orders_this_bar,
        )

        for order in eligible_orders:
            fill.apply_share_rounding(order)
            if order.quantity <= 0:
                order.reject(
                    "Quantity rounds to zero (share_type=INTEGER)",
                    "quantity_rounds_to_zero",
                )
                continue
            if self._is_exit_order(order):
                exit_orders.append(order)
            else:
                entry_orders.append(order)

        filled_orders: list = []
        deferred_entries: list = []

        for order in exit_orders:
            if order.status is not OrderStatus.PENDING:
                continue
            # Exit classification must be re-evaluated at fill time. Multiple
            # queued orders for the same asset can exhaust the current
            # position; later orders then become reversals/new entries and must
            # go through the normal entry validation path.
            if not self._is_exit_order(order):
                deferred_entries.append(order)
                continue
            price = fill.get_fill_price_for_order(order, use_open)
            if not _price_available(price):
                continue
            fill_price = fill.check_fill(order, price)
            if fill_price is not None and fill.constrain_locked_short_cover(order, fill_price):
                fully_filled = fill.execute_fill(order, fill_price, use_open=use_open)
                if fully_filled:
                    filled_orders.append(order)
                    self.orders.partial_quantities.pop(order.order_id, None)
                else:
                    fill.update_partial_order(order)

        broker.mark_account_positions(use_open=use_open)
        if deferred_entries:
            entry_order_ids = {order.order_id for order in entry_orders}
            entry_order_ids.update(order.order_id for order in deferred_entries)
            entry_orders = [order for order in eligible_orders if order.order_id in entry_order_ids]
        entry_orders = self._sort_orders_by_priority(entry_orders, use_open=use_open)

        for order in entry_orders:
            self._process_single_order(
                order,
                use_open,
                filled_orders,
            )

        self._cleanup_filled_orders(filled_orders, use_open)

    def _should_use_next_bar_queue_shadow_validation(
        self,
        use_open: bool,
        *,
        order_types: set[OrderType] | None = None,
        order_ids: set[str] | None = None,
        include_orders_this_bar: bool = False,
    ) -> bool:
        broker = self.broker
        if not (
            use_open
            and broker.execution_mode is ExecutionMode.NEXT_BAR
            and broker.next_bar_queue_shadow_validation
        ):
            return False
        if order_types is not None or order_ids is not None or include_orders_this_bar:
            return False

        eligible_orders = self._eligible_orders(
            use_open,
            order_types=order_types,
            order_ids=order_ids,
            include_orders_this_bar=include_orders_this_bar,
        )
        return bool(eligible_orders)

    def _process_orders_next_bar_queue_shadow(
        self,
        use_open: bool = False,
        *,
        order_types: set[OrderType] | None = None,
        order_ids: set[str] | None = None,
        include_orders_this_bar: bool = False,
    ):
        broker = self.broker
        fill = self.fill_engine
        eligible_orders = self._eligible_orders(
            use_open,
            order_types=order_types,
            order_ids=order_ids,
            include_orders_this_bar=include_orders_this_bar,
        )

        if not eligible_orders:
            return

        shadow_cash = self.account.cash
        shadow_positions = {
            asset: copy.deepcopy(position) for asset, position in self.account.positions.items()
        }
        for asset, position in shadow_positions.items():
            mark = self.market.prices.get(asset)
            if mark is not None:
                position.current_price = mark

        accepted_orders: list[tuple[Order, float]] = []
        filled_orders: list[Order] = []

        for order in eligible_orders:
            price = fill.get_fill_price_for_order(order, use_open)
            if not _price_available(price):
                continue

            fill.apply_share_rounding(order)
            if order.quantity <= 0:
                order.reject(
                    "Quantity rounds to zero (share_type=INTEGER)",
                    "quantity_rounds_to_zero",
                )
                continue

            fill_price = fill.check_fill(order, price)
            if fill_price is None:
                continue

            validation_price = self.market.prices.get(order.asset, fill_price)
            preview = order
            if order._risk_exit_reason is not None and order.asset in self.orders.bracket_assets:
                # An earlier bracket in this queue may already cover part of the rule.
                position = shadow_positions.get(order.asset)
                if position is None:
                    continue
                preview = copy.copy(order)
                preview.quantity = min(order.quantity, abs(position.quantity))
            valid, rejection_reason, rejection_code = self._validate_shadow_queue_order(
                order=preview,
                validation_price=validation_price,
                shadow_cash=shadow_cash,
                shadow_positions=shadow_positions,
            )
            if not valid:
                order.reject(
                    rejection_reason,
                    rejection_code or "order_validation_failed",
                )
                continue

            accepted_orders.append((order, fill_price))
            shadow_cash = self._commit_shadow_queue_fill(
                order=preview,
                fill_price=fill_price,
                shadow_cash=shadow_cash,
                shadow_positions=shadow_positions,
            )

        for order, fill_price in accepted_orders:
            if order.status is not OrderStatus.PENDING:
                continue
            if not fill.constrain_locked_short_cover(order, fill_price):
                continue
            fully_filled = fill.execute_fill(order, fill_price, use_open=use_open)
            if fully_filled:
                filled_orders.append(order)
                self.orders.partial_quantities.pop(order.order_id, None)
            else:
                fill.update_partial_order(order)
            broker.mark_account_positions(use_open=use_open)

        self._cleanup_filled_orders(filled_orders, use_open)

    def _validate_shadow_queue_order(
        self,
        *,
        order,
        validation_price: float,
        shadow_cash: float,
        shadow_positions: dict[str, Position],
    ) -> tuple[bool, str, str | None]:
        broker = self.broker
        policy = self.account.policy
        qty_delta = order.quantity if order.side is OrderSide.BUY else -order.quantity
        current_qty = (
            shadow_positions[order.asset].quantity if order.asset in shadow_positions else 0.0
        )
        new_qty = current_qty + qty_delta
        is_reversal = (
            abs(current_qty) > quantity_zero_tolerance(current_qty)
            and abs(new_qty) > quantity_zero_tolerance(current_qty, qty_delta)
            and ((current_qty > 0 and new_qty < 0) or (current_qty < 0 and new_qty > 0))
        )
        commission = estimate_commission(
            broker.commission_model,
            order.asset,
            order.quantity,
            validation_price,
            order=order,
            multiplier=broker.get_multiplier(order.asset),
        )
        multiplier = broker.get_multiplier(order.asset)
        available_shadow_cash = shadow_cash
        if policy.short_cash_policy == "lock_notional" and not policy.allow_leverage:
            available_shadow_cash = policy.get_spendable_cash(shadow_cash, shadow_positions)

        if abs(current_qty) <= quantity_zero_tolerance(current_qty):
            valid, reason = policy.validate_new_position(
                asset=order.asset,
                quantity=qty_delta,
                price=validation_price,
                current_positions=shadow_positions,
                cash=available_shadow_cash - commission,
                multiplier=multiplier,
            )
        elif is_reversal:
            valid, reason = policy.handle_reversal(
                asset=order.asset,
                current_quantity=current_qty,
                order_quantity_delta=qty_delta,
                price=validation_price,
                current_positions=shadow_positions,
                cash=available_shadow_cash,
                commission=commission,
                multiplier=multiplier,
            )
        else:
            valid, reason = policy.validate_position_change(
                asset=order.asset,
                current_quantity=current_qty,
                quantity_delta=qty_delta,
                price=validation_price,
                current_positions=shadow_positions,
                cash=available_shadow_cash - commission,
                multiplier=multiplier,
            )

        if valid:
            return True, reason, None
        return False, reason, broker.gatekeeper.classify_rejection(new_qty)

    def _commit_shadow_queue_fill(
        self,
        *,
        order,
        fill_price: float,
        shadow_cash: float,
        shadow_positions: dict[str, Position],
    ) -> float:
        broker = self.broker
        qty_delta = order.quantity if order.side is OrderSide.BUY else -order.quantity
        current_qty = (
            shadow_positions[order.asset].quantity if order.asset in shadow_positions else 0.0
        )
        new_qty = current_qty + qty_delta
        commission = estimate_commission(
            broker.commission_model,
            order.asset,
            order.quantity,
            fill_price,
            order=order,
            multiplier=broker.get_multiplier(order.asset),
        )
        basis = None
        if self.account.futures_methods is not None and order.asset in self.account.futures_methods:
            from .._variation import variation_fill

            position = shadow_positions.get(order.asset)
            payout, _quantity, basis = variation_fill(
                current_qty,
                position.variation_basis if position is not None else None,
                qty_delta,
                new_qty,
                fill_price,
                broker.get_multiplier(order.asset),
                self.account.futures_methods[order.asset],
            )
            shadow_cash += payout - commission
        else:
            shadow_cash += -qty_delta * fill_price * broker.get_multiplier(order.asset) - commission

        if abs(new_qty) <= quantity_zero_tolerance(current_qty, qty_delta):
            shadow_positions.pop(order.asset, None)
            return shadow_cash

        position = shadow_positions.get(order.asset)
        if position is None:
            current_time = self.market.time
            if current_time is None:
                raise RuntimeError("Cannot create a shadow position before market time is set")
            shadow_positions[order.asset] = Position(
                asset=order.asset,
                quantity=new_qty,
                entry_price=fill_price,
                entry_time=current_time,
                current_price=self.market.prices.get(order.asset, fill_price),
                multiplier=broker.get_multiplier(order.asset),
                variation_basis=basis,
            )
            return shadow_cash

        is_reversal = (
            abs(current_qty) > quantity_zero_tolerance(current_qty)
            and abs(new_qty) > quantity_zero_tolerance(current_qty, qty_delta)
            and ((current_qty > 0 and new_qty < 0) or (current_qty < 0 and new_qty > 0))
        )
        position.quantity = new_qty
        position.variation_basis = basis
        position.current_price = self.market.prices.get(order.asset, fill_price)
        if abs(current_qty) <= quantity_zero_tolerance(current_qty) or is_reversal:
            position.entry_price = fill_price

        return shadow_cash

    def _process_orders_fifo(
        self,
        use_open: bool = False,
        *,
        order_types: set[OrderType] | None = None,
        order_ids: set[str] | None = None,
        include_orders_this_bar: bool = False,
    ):
        broker = self.broker
        eligible_orders = self._eligible_orders(
            use_open,
            order_types=order_types,
            order_ids=order_ids,
            include_orders_this_bar=include_orders_this_bar,
        )

        filled_orders: list = []

        for order in eligible_orders:
            self._process_single_order(
                order,
                use_open,
                filled_orders,
            )
            if filled_orders and filled_orders[-1] is order:
                broker.mark_account_positions(use_open=use_open)

        self._cleanup_filled_orders(filled_orders, use_open)

    def _process_orders_priority(
        self,
        use_open: bool = False,
        *,
        order_types: set[OrderType] | None = None,
        order_ids: set[str] | None = None,
        include_orders_this_bar: bool = False,
    ) -> None:
        """Process complete orders in configured priority order."""
        eligible_orders = self._eligible_orders(
            use_open,
            order_types=order_types,
            order_ids=order_ids,
            include_orders_this_bar=include_orders_this_bar,
        )
        ordered = self._sort_orders_by_priority(eligible_orders, use_open=use_open)
        if self.orders.bracket_assets and self.broker.entry_order_priority.value != "submission":
            self._order_competing_exits(ordered)
        filled_orders: list[Order] = []
        for order in ordered:
            self._process_single_order(order, use_open, filled_orders)
            if filled_orders and filled_orders[-1] is order:
                self.broker.mark_account_positions(use_open=use_open)
        self._cleanup_filled_orders(filled_orders, use_open)

    def _process_orders_sequential(
        self,
        use_open: bool = False,
        *,
        order_types: set[OrderType] | None = None,
        order_ids: set[str] | None = None,
        include_orders_this_bar: bool = False,
    ):
        """Process orders in submission order without exit/entry separation.

        Each order is processed individually with mark-to-market after each fill,
        interleaving exits and entries in their original submission order.  This
        matches LEAN's per-order sequential buying-power model where alphabetical
        order determines which orders see freed cash from prior exits.

        When buying_power_reservation is enabled, orders have already been validated
        at submission time by the shadow cash pool.  In that case entries fill
        directly (skipping the gatekeeper) since the shadow IS the validation.
        This avoids double-validation that causes discrepancies between the shadow's
        sequential accounting and the gatekeeper's point-in-time accounting.
        """
        broker = self.broker
        fill = self.fill_engine
        eligible_orders = self._eligible_orders(
            use_open,
            order_types=order_types,
            order_ids=order_ids,
            include_orders_this_bar=include_orders_this_bar,
        )

        filled_orders: list = []
        # When buying_power_reservation is on, the shadow already validated
        # these orders at submission time — skip gatekeeper at fill time.
        shadow_validated = broker.buying_power_reservation

        for order in eligible_orders:
            if order.status is not OrderStatus.PENDING:
                continue

            price = fill.get_fill_price_for_order(order, use_open)
            if not _price_available(price):
                continue

            fill.apply_share_rounding(order)
            if order.quantity <= 0:
                order.reject(
                    "Quantity rounds to zero (share_type=INTEGER)",
                    "quantity_rounds_to_zero",
                )
                continue

            is_exit = self._is_exit_order(order)

            if is_exit or shadow_validated:
                # Exits always fill (they free capital).
                # Entries fill directly when shadow-validated at submission.
                fill_price = fill.check_fill(order, price)
                if fill_price is not None and fill.constrain_locked_short_cover(order, fill_price):
                    fully_filled = fill.execute_fill(order, fill_price, use_open=use_open)
                    if fully_filled:
                        filled_orders.append(order)
                        self.orders.partial_quantities.pop(order.order_id, None)
                    else:
                        fill.update_partial_order(order)
            else:
                # No shadow validation — use full gatekeeper path
                self._process_single_order(
                    order,
                    use_open,
                    filled_orders,
                )

            # Mark-to-market after every fill so the next order sees updated cash
            if filled_orders and filled_orders[-1] is order:
                broker.mark_account_positions(use_open=use_open)

        self._cleanup_filled_orders(filled_orders, use_open)

    def _process_single_order(
        self,
        order,
        use_open: bool,
        filled_orders: list,
    ) -> None:
        broker = self.broker
        fill = self.fill_engine
        if order.status is not OrderStatus.PENDING:
            return
        price = fill.get_fill_price_for_order(order, use_open)
        if not _price_available(price):
            return

        skip_cash = broker.skip_cash_validation
        use_simple_cash_check = not skip_cash and self._use_simple_next_bar_cash_check(
            order, use_open
        )

        fill.apply_share_rounding(order)
        if order.quantity <= 0:
            order.reject(
                "Quantity rounds to zero (share_type=INTEGER)",
                "quantity_rounds_to_zero",
            )
            return

        is_exit = self._is_exit_order(order)

        if is_exit:
            fill_price = fill.check_fill(order, price)
            if fill_price is not None:
                if use_simple_cash_check and not self._passes_simple_cash_check(order, fill_price):
                    order.reject("Insufficient cash (open cash check)", "insufficient_cash")
                    return

                if not fill.constrain_locked_short_cover(order, fill_price):
                    return

                fully_filled = fill.execute_fill(order, fill_price, use_open=use_open)
                if fully_filled:
                    filled_orders.append(order)
                    self.orders.partial_quantities.pop(order.order_id, None)
                else:
                    fill.update_partial_order(order)
        else:
            fill_price = fill.check_fill(order, price)
            if fill_price is None:
                return

            if use_simple_cash_check and not self._passes_simple_cash_check(order, fill_price):
                order.reject("Insufficient cash (open cash check)", "insufficient_cash")
                return

            # Under locked-short-cash semantics, reversal entries can be
            # cash-constrained and must follow partial-fill sizing.
            current_qty = self.account.get_position_quantity(order.asset)
            is_reversal_entry = broker.short_cash_policy.value == "lock_notional" and (
                (order.side is OrderSide.BUY and current_qty < 0)
                or (order.side is OrderSide.SELL and current_qty > 0)
            )
            if is_reversal_entry:
                max_qty = fill.get_max_affordable_quantity(order, fill_price)
                if broker.share_type.value == "integer":
                    max_qty = float(int(max_qty))
                if max_qty <= 0:
                    order.reject("Insufficient cash for reversal", "insufficient_cash")
                    return
                if max_qty < order.quantity:
                    if broker.partial_fills_allowed:
                        order.quantity = max_qty
                    else:
                        order.reject("Insufficient cash for reversal", "insufficient_cash")
                        return

            rejection_code: str | None = None
            if skip_cash or use_simple_cash_check:
                valid, rejection_reason = True, ""
            else:
                valid, rejection_reason, rejection_code = (
                    broker.gatekeeper.validate_order_with_code(order, fill_price)
                )

            if not valid:
                insufficient_cash = "insufficient" in rejection_reason.lower()
                if not insufficient_cash or not fill.constrain_to_affordable_quantity(
                    order, fill_price, allow_rebalance=broker.reject_on_insufficient_cash
                ):
                    if insufficient_cash and not broker.reject_on_insufficient_cash:
                        order.status = OrderStatus.CANCELLED
                    else:
                        order.reject(rejection_reason, rejection_code or "order_validation_failed")
                    return

            if fill.execute_fill(order, fill_price, use_open=use_open):
                filled_orders.append(order)
                self.orders.partial_quantities.pop(order.order_id, None)
            else:
                fill.update_partial_order(order)

    def _use_simple_next_bar_cash_check(self, order, use_open: bool) -> bool:
        broker = self.broker
        return (
            use_open
            and broker.execution_mode is ExecutionMode.NEXT_BAR
            and broker.next_bar_simple_cash_check
            and order.order_type is OrderType.MARKET
            and (
                self.account.futures_methods is None
                or order.asset not in self.account.futures_methods
            )
        )

    def _eligible_orders(
        self,
        use_open: bool,
        *,
        order_types: set[OrderType] | None = None,
        order_ids: set[str] | None = None,
        include_orders_this_bar: bool = False,
    ) -> list:
        broker = self.broker
        eligible_orders: list[Order] = []
        bracket_slots: dict[int, int] | None = None
        orders_this_bar_ids = self.orders.current_bar_ids
        for order in self.orders.pending[:]:
            if order._eligible_from is not None and (
                self.market.time is None
                or self.market.time < order._eligible_from
                or self.market.time == order._eligible_from
                and not order._eligible_on_boundary
            ):
                continue
            if use_open and order.order_type is OrderType.MOC:
                continue
            if order_types is not None and order.order_type not in order_types:
                continue
            if order_ids is not None and order.order_id not in order_ids:
                continue
            if (
                broker.execution_mode is ExecutionMode.NEXT_BAR
                and order.order_id in orders_this_bar_ids
                and not include_orders_this_bar
            ):
                continue
            if order._bracket_parent_index is not None:
                parent = self.orders.bracket_entry(order)
                if (
                    parent is None
                    or parent.status is not OrderStatus.FILLED
                    or parent._filled_bar_index is None
                ):
                    continue
                if parent._filled_bar_index == self.market.bar_index and not (
                    use_open and self.fill_engine.bracket_filled_at_open(parent)
                ):
                    continue
                if broker.conditional_order_mode is ConditionalOrderMode.BAR_OHLC:
                    if bracket_slots is None:
                        bracket_slots = {}
                    slot = bracket_slots.setdefault(
                        order._bracket_parent_index, len(eligible_orders)
                    )
                    if slot < len(eligible_orders):
                        eligible_orders[slot] = self.fill_engine.first_bracket_exit(
                            eligible_orders[slot], order
                        )
                        continue
            eligible_orders.append(order)
        if bracket_slots:
            self._order_competing_exits(eligible_orders)
        return eligible_orders

    def _order_competing_exits(self, orders: list[Order]) -> None:
        """Preserve unrelated queue slots when two protections cover the same asset."""
        slots: dict[str, list[int]] = {}
        for index, order in enumerate(orders):
            if order._bracket_parent_index is not None or order._risk_exit_reason is not None:
                slots.setdefault(order.asset, []).append(index)
        deferred = set()
        for asset, indices in slots.items():
            if len(indices) < 2 or asset not in self.orders.bracket_assets:
                continue
            exits = [orders[i] for i in indices]
            if not any(o._risk_exit_reason is not None for o in exits):
                continue
            position = self.account.positions.get(asset)
            remaining = abs(position.quantity) if position is not None else 0.0
            exits.sort(key=self.fill_engine.protective_exit_priority)
            for index, order in zip(indices, exits, strict=True):
                orders[index] = order
                # One event cannot consume a second volume allowance for the same shares.
                if remaining <= 0:
                    deferred.add(index)
                remaining -= order.quantity
        if deferred:
            orders[:] = [o for i, o in enumerate(orders) if i not in deferred]

    def _passes_simple_cash_check(self, order, fill_price: float) -> bool:
        broker = self.broker
        if broker.share_type.value == "integer":
            order.quantity = float(int(order.quantity))
            if order.quantity <= 0:
                return False

        current_qty = self.account.get_position_quantity(order.asset)
        is_opposite = (order.side is OrderSide.BUY and current_qty < 0) or (
            order.side is OrderSide.SELL and current_qty > 0
        )
        if is_opposite and order.quantity <= abs(current_qty):
            return True

        signed_qty = order.quantity if order.side is OrderSide.BUY else -order.quantity
        commission = estimate_commission(
            broker.commission_model,
            order.asset,
            order.quantity,
            fill_price,
            order=order,
            multiplier=broker.get_multiplier(order.asset),
        )
        # Match the fill debit, which scales notional by the contract multiplier.
        multiplier = broker.get_multiplier(order.asset)
        projected_cash = broker.cash - signed_qty * fill_price * multiplier - commission
        if projected_cash >= 0.0:
            return True

        # Backtrader executes the closing leg of a reversal after an
        # opening-price gap, even when that close leaves cash negative.
        if is_opposite and order.quantity > abs(current_qty):
            order.quantity = abs(current_qty)
            return True
        return False

    def _cleanup_filled_orders(self, filled_orders: list, use_open: bool) -> None:
        filled_ids = {o.order_id for o in filled_orders}
        if filled_ids:
            self.orders.current_bar_ids.difference_update(filled_ids)

        opening_exits: set[str] | None = None
        new_pending = []
        for order in self.orders.pending:
            if order.order_id in filled_ids or order.status in {
                OrderStatus.REJECTED,
                OrderStatus.CANCELLED,
            }:
                self.orders.current_bar_ids.discard(order.order_id)
                continue
            if order._bracket_parent_index is not None:
                parent = self.orders.bracket_entry(order)
                if parent is not None and parent.status in {
                    OrderStatus.REJECTED,
                    OrderStatus.CANCELLED,
                }:
                    self.broker._capture_lifecycle_mutation(order_id=order.order_id)
                    order.status = OrderStatus.CANCELLED
                    order.cancelled_at = self.market.time
                    order.cancellation_reason = f"bracket_entry_{parent.status.value.lower()}"
                    self.orders.current_bar_ids.discard(order.order_id)
                    continue
                if (
                    use_open
                    and parent is not None
                    and parent.order_id in filled_ids
                    and self.fill_engine.bracket_filled_at_open(parent)
                ):
                    if opening_exits is None:
                        opening_exits = set()
                    opening_exits.add(order.order_id)
            new_pending.append(order)
        self.orders.pending[:] = new_pending
        if self.orders.bracket_assets:
            self.orders.bracket_assets = OrderState.pending_bracket_assets(new_pending)

        if self.orders.current_bar:
            self.orders.current_bar[:] = [
                o for o in self.orders.current_bar if o.order_id in self.orders.current_bar_ids
            ]

        # The original queue was frozen before these entries filled. Only their
        # children get a pass over the remaining bar, never other pending orders.
        if opening_exits:
            self.process_orders(use_open=True, order_ids=opening_exits)

    def _sort_orders_by_priority(self, orders: list, use_open: bool) -> list:
        """Sort orders using the configured cash-constrained priority."""
        broker = self.broker
        fill = self.fill_engine
        priority = broker.entry_order_priority.value
        if priority == "submission":
            return orders

        def notional(order) -> float:
            if order._priority_notional is not None:
                return order._priority_notional
            px = fill.get_fill_price_for_order(order, use_open)
            if not _price_available(px):
                px = self.market.prices.get(order.asset, self.market.opens.get(order.asset, 0.0))
            if not _price_available(px):
                return 0.0
            return abs(order.quantity * px)

        if priority == "free_cash_asc":
            return sorted(
                orders,
                key=lambda order: self._estimated_free_cash_use(order, use_open),
            )
        if priority == "order_value_asc":
            return sorted(
                orders,
                key=lambda order: (-1.0 if order.side is OrderSide.SELL else 1.0) * notional(order),
            )
        reverse = priority == "notional_desc"
        return sorted(orders, key=notional, reverse=reverse)

    def _estimated_free_cash_use(self, order, use_open: bool) -> float:
        """Estimate an order's cash use for automatic portfolio call sequencing."""
        broker = self.broker
        price = self.fill_engine.get_fill_price_for_order(order, use_open)
        if not _price_available(price):
            price = self.market.prices.get(order.asset, self.market.opens.get(order.asset, 0.0))
        if not _price_available(price):
            return 0.0
        position = broker.account.positions.get(order.asset)
        current = 0.0 if position is None else float(position.quantity)
        signed = order.quantity if order.side is OrderSide.BUY else -order.quantity
        quantity = abs(float(order.quantity))
        unit_cost = float(price) * broker.get_multiplier(order.asset)
        notional = quantity * unit_cost
        commission = estimate_commission(
            broker.commission_model,
            order.asset,
            quantity,
            float(price),
            order=order,
            multiplier=broker.get_multiplier(order.asset),
        )

        if current < 0 and signed > 0:
            covered = min(quantity, abs(current))
            basis = broker.account._lock_notional_short_basis.get(order.asset, 0.0)
            released_basis = 0.0 if current == 0 else covered / abs(current) * basis
            remaining = max(0.0, quantity - covered)
            return covered * unit_cost - 2.0 * released_basis + remaining * unit_cost + commission
        if current > 0 and signed < 0:
            closed = min(quantity, current)
            remaining = max(0.0, quantity - closed)
            return -closed * unit_cost + remaining * unit_cost + commission
        return notional + commission
