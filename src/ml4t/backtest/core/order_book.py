"""Order-book operations extracted from Broker."""

from __future__ import annotations

import math
from datetime import datetime
from numbers import Real
from typing import TYPE_CHECKING

from ..config import CancelPolicy, MissingPricePolicy
from ..models import estimate_commission
from ..types import ExecutionMode, Order, OrderSide, OrderStatus, OrderType, Position
from .shared import SubmitOrderOptions, is_exit_order, quantity_zero_tolerance
from .state import MarketState, OrderState, RiskState

if TYPE_CHECKING:
    from ..accounting import AccountState
    from ..broker import Broker
    from .fill_engine import FillEngine

type SubmissionState = tuple[
    object | None, float, dict[str, tuple[float, float]], dict[str, float | None] | None
]


class OrderBook:
    """Handles order submission/mutation/retrieval."""

    _UPDATABLE_ORDER_FIELDS: frozenset[str] = frozenset(
        {"quantity", "limit_price", "stop_price", "trail_amount"}
    )
    _MIN_ORDER_SIZE: float = 1e-8

    def __init__(
        self,
        broker: Broker,
        *,
        account: AccountState,
        market: MarketState,
        orders: OrderState,
        risk: RiskState,
        fill_engine: FillEngine,
    ) -> None:
        self.broker = broker
        self.account = account
        self.market = market
        self.orders = orders
        self.risk = risk
        self.fill_engine = fill_engine
        self._submission_shadow_bar: object | None = None
        self._submission_shadow_cash: float = 0.0
        self._submission_shadow_positions: dict[str, tuple[float, float]] = {}
        self._submission_shadow_variation: dict[str, float | None] | None = None

    def snapshot_submission_state(self) -> SubmissionState:
        return (
            self._submission_shadow_bar,
            self._submission_shadow_cash,
            dict(self._submission_shadow_positions),
            dict(self._submission_shadow_variation)
            if self._submission_shadow_variation is not None
            else None,
        )

    def restore_submission_state(self, state: SubmissionState) -> None:
        (
            self._submission_shadow_bar,
            self._submission_shadow_cash,
            self._submission_shadow_positions,
            self._submission_shadow_variation,
        ) = state

    @staticmethod
    def _validate_prices(
        order_type: OrderType, limit_price: float | None, stop_price: float | None
    ) -> None:
        for name, value, required in (
            ("limit_price", limit_price, order_type in {OrderType.LIMIT, OrderType.STOP_LIMIT}),
            ("stop_price", stop_price, order_type in {OrderType.STOP, OrderType.STOP_LIMIT}),
        ):
            if value is None and not required:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a finite positive price for {order_type.value}")

    def submit_order(
        self,
        asset: str,
        quantity: float,
        side: OrderSide | None = None,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        stop_price: float | None = None,
        trail_amount: float | None = None,
        options: SubmitOrderOptions | None = None,
    ) -> Order | None:
        broker = self.broker
        self._validate_prices(order_type, limit_price, stop_price)
        if (
            isinstance(quantity, bool)
            or not isinstance(quantity, Real)
            or not math.isfinite(quantity)
        ):
            raise ValueError("Order quantity must be a finite real number")

        if side is None:
            side = OrderSide.BUY if quantity >= 0 else OrderSide.SELL
        quantity = abs(quantity)
        if quantity <= self._MIN_ORDER_SIZE:
            validate_zero = options is not None and options.validate_zero_quantity
            if not validate_zero:
                validate_zero = broker._requires_zero_order_validation()
            if not validate_zero:
                return None

        if asset in self.risk.stop_exits_this_bar:
            existing_pos = self.account.positions.get(asset)
            if existing_pos is None:
                return None

        control_request = broker._validate_trading_controls(
            asset, quantity if side is OrderSide.BUY else -quantity
        )
        if quantity <= self._MIN_ORDER_SIZE:
            return None
        eligible_from, eligible_on_boundary = broker._preopen_order_eligibility()
        submitted_session = (
            broker._submission_session_date(validate_active=True)
            if broker.cancel_policy is CancelPolicy.SESSION_END
            else None
        )

        self.orders.counter += 1
        order = Order(
            asset=asset,
            side=side,
            quantity=quantity,
            order_type=order_type,
            limit_price=limit_price,
            stop_price=stop_price,
            trail_amount=trail_amount,
            rebalance_id=options.rebalance_id if options is not None else None,
            order_id=f"ORD-{self.orders.counter}",
            created_at=self.market.time,
            _created_bar_index=self.market.bar_index,
            _priority_notional=options.priority_notional if options is not None else None,
            _risk_exit_reason=options.risk_exit_reason if options is not None else None,
            _exit_reason=options.exit_reason if options is not None else None,
            _risk_fill_price=options.risk_fill_price if options is not None else None,
            target_intent_id=options.target_intent_id if options is not None else None,
            child_intent_id=options.child_intent_id if options is not None else None,
            intent_idempotency_key=(
                options.intent_idempotency_key if options is not None else None
            ),
            _submitted_session_date=submitted_session,
            _eligible_from=eligible_from,
            _eligible_on_boundary=eligible_on_boundary,
        )

        order._signal_price = self.market.prices.get(asset)

        self.orders.orders.append(order)
        if control_request is not None:
            broker._commit_control_order(control_request)

        if self.account.corporate is not None and asset in self.account.corporate.converted_assets:
            order.reject("Instrument was converted by a corporate action", "instrument_converted")
            return order

        # Immediate orders validate against real cash at submission. Only
        # the unfilled remainder can enter the queue for later observations.
        if self._should_fill_immediately(order, options):
            return self._fill_immediately(order)

        if self._should_apply_submission_precheck(order) and not self._passes_submission_precheck(
            order
        ):
            if not order.rejection_reason:
                order.rejection_reason = "Insufficient cash (submission precheck)"
            order.reject(order.rejection_reason, order._rejection_code or "insufficient_cash")
            return order

        if self._should_apply_buying_power_reservation(
            order
        ) and not self._passes_buying_power_check(order):
            if not order.rejection_reason:
                order.rejection_reason = "Insufficient buying power"
            order.reject(
                order.rejection_reason,
                order._rejection_code or "insufficient_buying_power",
            )
            return order

        self.orders.pending.append(order)

        if broker.execution_mode is ExecutionMode.NEXT_BAR and (
            options is None or not options.eligible_in_next_bar_mode
        ):
            self.orders.current_bar.append(order)
            self.orders.current_bar_ids.add(order.order_id)

        return order

    def _should_fill_immediately(self, order: Order, options: SubmitOrderOptions | None) -> bool:
        """Check if an order qualifies for immediate fill.

        Immediate fill applies to same-bar market orders when the broker has
        immediate_fill enabled. Limit/stop orders still queue for later fill
        checks. A rule competing with a bracket must enter the same queue
        so their relative trigger levels determine execution order.
        """
        broker = self.broker
        return (
            broker.immediate_fill
            and broker._may_fill_immediately()
            and broker.execution_mode is ExecutionMode.SAME_BAR
            and order.order_type is OrderType.MARKET
            and order.child_intent_id is None
            and not (
                order._risk_exit_reason is not None and order.asset in self.orders.bracket_assets
            )
        )

    def _fill_immediately(self, order: Order) -> Order:
        """Fill a same-bar market order immediately during submit_order().

        Validates entries against real cash via the gatekeeper (single
        validation, no shadow), then executes the fill. Exits always pass.

        A liquidity limit can leave some or all of the order pending.
        """
        broker = self.broker
        fill = self.fill_engine

        # Apply share rounding
        fill.apply_share_rounding(order)
        if order.quantity <= 0:
            order.reject(
                "Quantity rounds to zero (share_type=INTEGER)",
                "quantity_rounds_to_zero",
            )
            return order

        # Get fill price (close price for same-bar)
        price = fill.get_fill_price_for_order(order, use_open=False)
        missing_price = price is None or not math.isfinite(price)
        if missing_price and broker.missing_price_policy is MissingPricePolicy.USE_LAST:
            price = broker.get_last_price(order.asset)
        if price is None or not math.isfinite(price):
            order.reject("No price available", "price_unavailable")
            return order

        fill_price = fill.check_fill(order, price)
        if fill_price is None:
            order.reject("Fill check failed", "fill_check_failed")
            return order
        if not fill.constrain_locked_short_cover(order, fill_price):
            return order

        if not self._is_exit_order(order) and not broker.skip_cash_validation:
            valid, rejection_reason, rejection_code = broker.gatekeeper.validate_order_with_code(
                order, fill_price
            )
            if not valid and not (
                "insufficient" in rejection_reason.lower()
                and fill.constrain_to_affordable_quantity(order, fill_price)
            ):
                order.reject(rejection_reason, rejection_code or "order_validation_failed")
                return order

        if fill.execute_fill(order, fill_price):
            self.orders.partial_quantities.pop(order.order_id, None)
        elif order.status is OrderStatus.PENDING:
            fill.update_partial_order(order)
            # The ordinary same-bar pass must not reconsider this submission.
            order._eligible_from = self.market.time
            order._eligible_on_boundary = False
            self.orders.pending.append(order)
        return order

    def _is_exit_order(self, order: Order) -> bool:
        """Check if an order reduces an existing position without reversing."""
        return is_exit_order(order, self.account.positions)

    def update_order(self, order_id: str, **kwargs) -> bool:
        invalid_fields = set(kwargs.keys()) - self._UPDATABLE_ORDER_FIELDS
        if invalid_fields:
            raise ValueError(
                f"Cannot update order fields: {invalid_fields}. "
                f"Updatable fields: {sorted(self._UPDATABLE_ORDER_FIELDS)}"
            )

        for order in self.orders.pending:
            if order.order_id == order_id:
                quantity = kwargs.get("quantity", self.fill_engine.get_effective_quantity(order))
                if (
                    isinstance(quantity, bool)
                    or not isinstance(quantity, Real)
                    or not math.isfinite(quantity)
                    or quantity <= 0
                ):
                    raise ValueError("Updated remaining quantity must be finite and positive")
                self.broker._validate_trading_controls(
                    order.asset,
                    quantity if order.side is OrderSide.BUY else -quantity,
                    replacing_order_id=order_id,
                )
                self._validate_prices(
                    order.order_type,
                    kwargs.get("limit_price", order.limit_price),
                    kwargs.get("stop_price", order.stop_price),
                )
                if "stop_price" in kwargs and kwargs["stop_price"] != order.stop_price:
                    order._stop_triggered = False
                    order._stop_triggered_at = None
                for key, value in kwargs.items():
                    setattr(order, key, value)
                if "quantity" in kwargs and order_id in self.orders.partial_quantities:
                    self.orders.partial_quantities[order_id] = quantity
                return True
        return False

    def _mark_cancelled(self, order: Order, reason: str, timestamp: datetime | None) -> None:
        order.status = OrderStatus.CANCELLED
        order.cancelled_at = timestamp if timestamp is not None else self.market.time
        order.cancellation_reason = reason
        self.orders.partial_quantities.pop(order.order_id, None)

    def cancel_order(
        self, order_id: str, *, timestamp: datetime | None = None, reason: str = "user"
    ) -> bool:
        for order in self.orders.pending:
            if order.order_id == order_id:
                self._mark_cancelled(order, reason, timestamp)
                self.orders.pending.remove(order)
                if order._has_bracket_exits:
                    self.cancel_bracket_exits(
                        order_id, timestamp=timestamp, reason="bracket_entry_cancelled"
                    )
                return True
        return False

    def reconcile_protection(self, filled: Order, remaining: float) -> None:
        """Retire protection for closed exposure and cap exits after reductions."""
        deferred = self.risk.pending_exits.get(filled.asset)
        if deferred is not None:
            if not remaining:
                del self.risk.pending_exits[filled.asset]
            elif abs(deferred["quantity"]) > remaining:
                deferred["quantity"] = remaining if deferred["quantity"] > 0 else -remaining

        sibling_remaining = self.orders.partial_quantities.get(filled.order_id, 0.0)
        cancelled = False
        for order in self.orders.pending:
            if (
                order is filled
                or order.asset != filled.asset
                or order.status is not OrderStatus.PENDING
            ):
                continue
            sibling = filled.parent_id is not None and order.parent_id == filled.parent_id
            if order._bracket_parent_index is not None:
                parent = self.orders.bracket_entry(order)
                if parent is None or parent.status is not OrderStatus.FILLED:
                    continue
            elif not sibling and order._risk_exit_reason is None:
                continue
            limit = min(remaining, sibling_remaining) if sibling else remaining
            if order.quantity <= limit:
                continue
            self.broker._capture_lifecycle_mutation(order_id=order.order_id)
            if limit == 0:
                reason = "bracket_sibling_filled" if sibling else "position_closed"
                self._mark_cancelled(order, reason, self.market.time)
                cancelled = True
            else:
                order.quantity = limit
                if order.order_id in self.orders.partial_quantities:
                    self.orders.partial_quantities[order.order_id] = limit

        if cancelled:
            self.orders.pending[:] = [
                o for o in self.orders.pending if o.status is not OrderStatus.CANCELLED
            ]

    def cancel_bracket_exits(
        self, entry_id: str, *, reason: str, timestamp: datetime | None = None
    ) -> None:
        for child in self.orders.pending[:]:
            if child._bracket_parent_index is not None and child.parent_id == entry_id:
                self.broker._capture_lifecycle_mutation(order_id=child.order_id)
                self.cancel_order(child.order_id, timestamp=timestamp, reason=reason)

    def get_order(self, order_id: str) -> Order | None:
        for order in self.orders.orders:
            if order.order_id == order_id:
                return order
        return None

    def get_pending_orders(self, asset: str | None = None) -> list[Order]:
        if asset is None:
            return list(self.orders.pending)
        return [o for o in self.orders.pending if o.asset == asset]

    def _should_apply_submission_precheck(self, order: Order) -> bool:
        broker = self.broker
        return (
            broker.execution_mode is ExecutionMode.NEXT_BAR
            and broker.next_bar_submission_precheck
            and order.order_type in {OrderType.MARKET, OrderType.MOC}
        )

    def _reset_submission_shadow_if_needed(self) -> None:
        broker = self.broker
        ts = self.market.time
        bar_key = (
            self.market.bar_index
            if self.account.futures_methods is not None
            else ts.date()
            if ts is not None
            else None
        )
        if bar_key == self._submission_shadow_bar:
            return

        self._submission_shadow_bar = bar_key
        self._submission_shadow_cash = broker.cash
        self._submission_shadow_positions = {
            asset: (
                pos.quantity,
                broker.get_mark_price(asset, quantity=pos.quantity)
                or pos.current_price
                or pos.entry_price,
            )
            for asset, pos in self.account.positions.items()
            if abs(pos.quantity) > quantity_zero_tolerance(pos.quantity)
        }
        self._submission_shadow_variation = (
            {
                asset: pos.variation_basis
                for asset, pos in self.account.positions.items()
                if asset in self.account.futures_methods
            }
            if self.account.futures_methods is not None
            else None
        )

    def _build_shadow_policy_positions(self) -> dict[str, Position]:
        broker = self.broker
        ts = self.market.time or datetime(1970, 1, 1)
        positions: dict[str, Position] = {}
        for asset, (qty, basis_price) in self._submission_shadow_positions.items():
            if abs(qty) <= quantity_zero_tolerance(qty):
                continue
            mark_price = broker.get_mark_price(asset, quantity=qty) or basis_price
            positions[asset] = Position(
                asset=asset,
                quantity=qty,
                entry_price=basis_price,
                current_price=mark_price,
                entry_time=ts,
                multiplier=broker.get_multiplier(asset),
                variation_basis=(
                    self._submission_shadow_variation.get(asset)
                    if self._submission_shadow_variation is not None
                    else None
                ),
            )
        return positions

    @staticmethod
    def _simulate_position_update(
        old_qty: float, old_price: float, size: float, price: float
    ) -> tuple[float, float, float, float]:
        """Mirror Backtrader Position.update for pseudo-exec prechecks."""
        new_qty = old_qty + size
        if abs(new_qty) <= quantity_zero_tolerance(old_qty, size):
            return 0.0, 0.0, 0.0, size

        if abs(old_qty) <= quantity_zero_tolerance(old_qty):
            return new_qty, price, size, 0.0

        if old_qty > 0:
            if size > 0:
                new_price = (old_price * old_qty + size * price) / new_qty
                return new_qty, new_price, size, 0.0
            if new_qty > 0:
                return new_qty, old_price, 0.0, size
            return new_qty, price, new_qty, -old_qty

        # old short position
        if size < 0:
            new_price = (old_price * old_qty + size * price) / new_qty
            return new_qty, new_price, size, 0.0
        if new_qty < 0:
            return new_qty, old_price, 0.0, size
        return new_qty, price, new_qty, -old_qty

    def _passes_submission_precheck(self, order: Order) -> bool:
        broker = self.broker

        if broker.share_type.value == "integer":
            order.quantity = float(int(order.quantity))
            if order.quantity <= 0:
                order.rejection_reason = "Quantity rounds to zero (share_type=INTEGER)"
                order._rejection_code = "quantity_rounds_to_zero"
                return False

        signal_price = getattr(order, "_signal_price", None)
        if signal_price is None:
            signal_price = self.market.prices.get(order.asset)
        if signal_price is None:
            # No local price to precheck with; keep order eligible.
            return True

        self._reset_submission_shadow_if_needed()

        variation = order.asset in (self.account.futures_methods or {})
        if broker.allow_leverage and (not broker.next_bar_simple_cash_check or variation):
            return self._passes_margin_submission_precheck(
                order,
                signal_price,
                commit=not broker.next_bar_queue_shadow_validation
                and not (variation and broker.buying_power_reservation),
            )

        size = order.quantity if order.side is OrderSide.BUY else -order.quantity
        old_qty, old_price = self._submission_shadow_positions.get(order.asset, (0.0, signal_price))
        new_qty, new_price, opened, closed = self._simulate_position_update(
            old_qty, old_price, size, signal_price
        )

        # Match Backtrader default stock-like, shortcash=True submission check semantics.
        shadow_cash = self._submission_shadow_cash

        if closed != 0.0:
            shadow_cash += (-closed) * signal_price
        if opened != 0.0:
            shadow_cash -= opened * signal_price
        shadow_cash -= estimate_commission(
            broker.commission_model,
            order.asset,
            order.quantity,
            signal_price,
            order=order,
            multiplier=broker.get_multiplier(order.asset),
        )

        # Keep shadow effects even for rejected orders to mirror Backtrader's
        # sequential submitted-queue pseudo-execution behavior.
        self._submission_shadow_cash = shadow_cash
        if abs(new_qty) <= quantity_zero_tolerance(old_qty, size):
            self._submission_shadow_positions.pop(order.asset, None)
        else:
            self._submission_shadow_positions[order.asset] = (new_qty, new_price)

        if shadow_cash < 0.0:
            trace_counts = getattr(broker, "_trace_submission_precheck_counts", None)
            if isinstance(trace_counts, dict) and self.market.time is not None:
                ts = self.market.time.date()
                counts = trace_counts.setdefault(ts, {"accepted": 0, "rejected": 0})
                counts["rejected"] += 1
            return False

        trace_counts = getattr(broker, "_trace_submission_precheck_counts", None)
        if isinstance(trace_counts, dict) and self.market.time is not None:
            ts = self.market.time.date()
            counts = trace_counts.setdefault(ts, {"accepted": 0, "rejected": 0})
            counts["accepted"] += 1
        return True

    def _should_apply_buying_power_reservation(self, order: Order) -> bool:
        broker = self.broker
        return broker.buying_power_reservation and order.order_type in {
            OrderType.MARKET,
            OrderType.MOC,
        }

    def _passes_buying_power_check(self, order: Order) -> bool:
        """LEAN-style buying power reservation at submission time.

        Unlike Backtrader precheck, rejected orders do NOT consume shadow
        buying power — only accepted orders update the shadow pool.

        When allow_leverage is True, delegates to the margin-aware precheck
        that uses policy validation (matching LEAN's margin-mode buying power
        model). When False, uses simple cash accounting.
        """
        broker = self.broker

        if broker.share_type.value == "integer":
            order.quantity = float(int(order.quantity))
            if order.quantity <= 0:
                order.rejection_reason = "Quantity rounds to zero (share_type=INTEGER)"
                order._rejection_code = "quantity_rounds_to_zero"
                return False

        signal_price = getattr(order, "_signal_price", None)
        if signal_price is None:
            signal_price = self.market.prices.get(order.asset)
        if signal_price is None:
            return True

        self._reset_submission_shadow_if_needed()

        if order.asset in (self.account.futures_methods or {}):
            return self._passes_margin_submission_precheck(order, signal_price)

        size = order.quantity if order.side is OrderSide.BUY else -order.quantity
        old_qty, old_price = self._submission_shadow_positions.get(order.asset, (0.0, signal_price))
        new_qty, new_price, opened, closed = self._simulate_position_update(
            old_qty, old_price, size, signal_price
        )

        shadow_cash = self._submission_shadow_cash
        multiplier = broker.get_multiplier(order.asset)

        if closed != 0.0:
            shadow_cash += (-closed) * signal_price * multiplier
        if opened != 0.0:
            # LEAN semantics: shorts consume buying power rather than crediting cash.
            shadow_cash -= abs(opened) * signal_price * multiplier
        shadow_cash -= estimate_commission(
            broker.commission_model,
            order.asset,
            order.quantity,
            signal_price,
            order=order,
            multiplier=broker.get_multiplier(order.asset),
        )

        if shadow_cash < 0.0:
            # Rejected — do NOT update shadow state (LEAN semantics)
            return False

        # Accepted — commit shadow changes
        self._submission_shadow_cash = shadow_cash
        if abs(new_qty) <= quantity_zero_tolerance(old_qty, size):
            self._submission_shadow_positions.pop(order.asset, None)
        else:
            self._submission_shadow_positions[order.asset] = (new_qty, new_price)
        return True

    def _passes_margin_submission_precheck(
        self,
        order: Order,
        signal_price: float,
        *,
        commit: bool = True,
    ) -> bool:
        """Margin-aware submission precheck for NEXT_BAR market orders.

        Validate at the signal-bar price. ``commit=False`` keeps each check
        independent, while ``commit=True`` reserves accepted orders in shadow state.
        """
        broker = self.broker

        size = order.quantity if order.side is OrderSide.BUY else -order.quantity
        old_qty, old_price = self._submission_shadow_positions.get(order.asset, (0.0, signal_price))
        new_qty, new_price, _opened, _closed = self._simulate_position_update(
            old_qty, old_price, size, signal_price
        )

        commission = estimate_commission(
            broker.commission_model,
            order.asset,
            order.quantity,
            signal_price,
            order=order,
            multiplier=broker.get_multiplier(order.asset),
        )
        shadow_positions = self._build_shadow_policy_positions()
        available_cash = self._submission_shadow_cash
        if (
            self.account.policy.short_cash_policy == "lock_notional"
            and not self.account.policy.allow_leverage
        ):
            available_cash = self.account.policy.get_spendable_cash(
                self._submission_shadow_cash, shadow_positions
            )
        if broker.cash_buffer_pct > 0 and available_cash > 0:
            available_cash *= 1.0 - broker.cash_buffer_pct

        is_reversal = (
            abs(old_qty) > quantity_zero_tolerance(old_qty)
            and abs(new_qty) > quantity_zero_tolerance(old_qty, size)
            and ((old_qty > 0 and new_qty < 0) or (old_qty < 0 and new_qty > 0))
        )

        if abs(old_qty) <= quantity_zero_tolerance(old_qty):
            valid, reason = self.account.policy.validate_new_position(
                asset=order.asset,
                quantity=size,
                price=signal_price,
                current_positions=shadow_positions,
                cash=available_cash - commission,
                multiplier=broker.get_multiplier(order.asset),
            )
        elif is_reversal:
            valid, reason = self.account.policy.handle_reversal(
                asset=order.asset,
                current_quantity=old_qty,
                order_quantity_delta=size,
                price=signal_price,
                current_positions=shadow_positions,
                cash=available_cash,
                commission=commission,
                multiplier=broker.get_multiplier(order.asset),
            )
        else:
            valid, reason = self.account.policy.validate_position_change(
                asset=order.asset,
                current_quantity=old_qty,
                quantity_delta=size,
                price=signal_price,
                current_positions=shadow_positions,
                cash=available_cash - commission,
                multiplier=broker.get_multiplier(order.asset),
            )

        trace_counts = getattr(broker, "_trace_submission_precheck_counts", None)
        if isinstance(trace_counts, dict) and self.market.time is not None:
            ts = self.market.time.date()
            counts = trace_counts.setdefault(ts, {"accepted": 0, "rejected": 0})
            counts["accepted" if valid else "rejected"] += 1

        if not valid:
            rejection_code = broker.gatekeeper.classify_rejection(old_qty + size)
            fallback_reason = {
                "account_restriction": "Account restriction (submission precheck)",
                "insufficient_cash": "Insufficient cash (submission precheck)",
                "insufficient_buying_power": "Insufficient buying power (submission precheck)",
            }[rejection_code]
            order.rejection_reason = reason or fallback_reason
            order._rejection_code = rejection_code
            return False

        if not commit:
            return True

        multiplier = broker.get_multiplier(order.asset)
        if self.account.futures_methods is not None and order.asset in self.account.futures_methods:
            from .._variation import variation_fill

            bases = self._submission_shadow_variation
            assert bases is not None
            payout, _quantity, basis = variation_fill(
                old_qty,
                bases.get(order.asset),
                size,
                new_qty,
                signal_price,
                multiplier,
                self.account.futures_methods[order.asset],
            )
            self._submission_shadow_cash += payout - commission
            if basis is None:
                bases.pop(order.asset, None)
            else:
                bases[order.asset] = basis
        else:
            self._submission_shadow_cash += -size * signal_price * multiplier - commission
        if abs(new_qty) <= quantity_zero_tolerance(old_qty, size):
            self._submission_shadow_positions.pop(order.asset, None)
        else:
            self._submission_shadow_positions[order.asset] = (new_qty, new_price)
        return True
