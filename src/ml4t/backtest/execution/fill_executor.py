"""Fill execution orchestration.

This module provides FillExecutor which handles order fill execution,
extracting the logic from Broker._execute_fill() into a focused class
with helper methods for position creation, closing, flipping, and scaling.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING

from ..config import InitialHwmSource, LimitSlippagePolicy, LockNotionalUpdateMode, ShareType
from ..core.shared import CASH_TOLERANCE, add_with_zero_cancellation, quantity_zero_tolerance
from ..core.state import ExecutionJournal, MarketState, OrderState, RiskState
from ..models import (
    AssetSlippage,
    CumulativeVolumeShareSlippage,
    FixedSlippage,
    NoSlippage,
    PercentageSlippage,
    SlippageContext,
    SlippageModel,
    SpreadSlippage,
    VolumeShareSlippage,
    calculate_commission,
    calculate_slippage,
    quote_commission,
)
from ..types import (
    ExitReason,
    Fill,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    Trade,
)
from .impact import LinearImpact, NoImpact, PowerLawImpact, SquareRootImpact
from .limits import AssetExecutionLimits

if TYPE_CHECKING:
    from ..accounting import AccountState
    from ..broker import Broker
    from ..core.fill_engine import FillEngine


def _get_exit_reason(order: Order) -> str:
    """Get exit reason from order.

    Args:
        order: Order with exit reason metadata

    Returns:
        ExitReason enum value as string
    """
    if order._exit_reason is not None:
        return order._exit_reason.value
    return ExitReason.SIGNAL.value


def _is_position_flip(old_quantity: float, new_quantity: float) -> bool:
    """Return whether a position crosses through zero to the opposite side."""
    return old_quantity > 0 > new_quantity or old_quantity < 0 < new_quantity


def _calculate_position_pnl(
    entry_price: float,
    exit_price: float,
    signed_quantity: float,
    multiplier: float,
) -> float:
    """Calculate PnL from entry and exit notionals in ledger operation order."""
    return (exit_price * signed_quantity - entry_price * signed_quantity) * multiplier


@dataclass
class FillContext:
    """Context for a single fill execution.

    Encapsulates all the data needed to execute a fill without
    passing many individual parameters between methods.
    """

    order: Order
    current_time: datetime  # Validated timestamp for fill
    fill_quantity: float
    fill_price: float
    commission: float
    slippage: float
    signed_qty: float  # fill_quantity with sign (positive=buy, negative=sell)
    is_partial: bool
    price_source: str
    quote_context: dict[str, float | None]
    close_commission: float | None = None
    open_commission: float | None = None


class FillExecutor:
    """Orchestrates order fill execution.

    Extracts fill execution logic from Broker into a focused class with
    helper methods for each type of position change:
    - create_position: New position from flat
    - close_position: Close existing position to flat
    - flip_position: Reverse position (long→short or short→long)
    - scale_position: Add to or reduce existing position

    """

    def __init__(
        self,
        broker: Broker,
        *,
        account: AccountState,
        market: MarketState,
        orders: OrderState,
        risk: RiskState,
        journal: ExecutionJournal,
        record_pnl: Callable[[str, float], None],
    ):
        """Initialize the fill executor with its state owners.

        Args:
            broker: Broker services and execution configuration.
            account: Canonical cash and position ledger.
            market: Canonical current market state.
            orders: Canonical order lifecycle state.
            risk: Canonical risk state.
            journal: Canonical fill and trade journal.
            record_pnl: Callback that records realized PnL statistics.
        """
        self.broker = broker
        self.account = account
        self.market = market
        self.orders = orders
        self.risk = risk
        self.journal = journal
        self.record_pnl = record_pnl
        self.fill_engine: FillEngine | None = None

    def execute(self, order: Order, base_price: float, *, price_source: str | None = None) -> bool:
        """Execute a fill and update positions.

        This is the main entry point, replacing Broker._execute_fill().

        Args:
            order: Order to fill
            base_price: Base fill price before adjustments

        Returns:
            True if order is fully filled, False if partially filled

        Raises:
            ValueError: If an execution model returns a non-finite, non-positive,
                negative, or directionally favorable value outside its contract.
        """
        broker = self.broker
        if not broker.allows_price_execution:
            return False
        current_time = self.market.time
        assert current_time is not None, "Cannot execute fill without current time"

        self._validate_execution_price(base_price, source="base execution price")

        available_size = broker.get_available_size(order.asset, order.side)
        slippage_model = broker.slippage_model
        if isinstance(slippage_model, AssetSlippage):
            slippage_model = slippage_model.for_asset(order.asset)
        contextual_slippage = callable(getattr(slippage_model, "calculate_with_context", None))
        traded_volume = self.market.volumes.get(order.asset)
        if getattr(slippage_model, "requires_traded_volume", False) and (
            traded_volume is None or not math.isfinite(traded_volume) or traded_volume <= 0
        ):
            return False

        # Get effective quantity (considering partial fills from previous bars)
        if self.fill_engine is None:
            raise RuntimeError("FillExecutor is not connected to a FillEngine")
        effective_quantity = self.fill_engine.get_effective_quantity(order)
        fill_quantity = effective_quantity

        # Apply execution limits (volume participation)
        remaining_quantity = 0.0
        shared_budget = None
        limits = broker.execution_limits
        if isinstance(limits, AssetExecutionLimits):
            limits = limits.for_asset(order.asset)
        if limits is not None:
            shared_budget = getattr(limits, "bar_capacity", None)
            if order.order_id in self.orders.filled_this_bar:
                return False

            exec_result = limits.calculate(
                effective_quantity,
                self.market.volumes.get(order.asset)
                if shared_budget is not None
                else available_size,
                base_price,
            )
            fill_quantity = exec_result.fillable_quantity
            if (
                not math.isfinite(fill_quantity)
                or fill_quantity < 0
                or fill_quantity > effective_quantity
            ):
                raise ValueError(
                    "Invalid execution quantity from "
                    f"{type(limits).__name__}: got {fill_quantity!r}, "
                    f"requested {effective_quantity!r}"
                )
            if shared_budget is not None:
                capacity = shared_budget(self.market.volumes.get(order.asset), base_price)
                if not math.isfinite(capacity) or capacity < 0:
                    raise ValueError("Shared volume capacity must be finite and nonnegative")
                consumed = self.orders.volume_consumed_by_asset.get(order.asset, 0.0)
                fill_quantity = min(fill_quantity, max(0.0, capacity - consumed))
                if available_size is not None:
                    fill_quantity = min(fill_quantity, max(0.0, available_size))

            if not math.isfinite(fill_quantity) or fill_quantity < 0:
                raise ValueError(
                    "Invalid execution quantity from "
                    f"{type(limits).__name__}: got {fill_quantity!r}"
                )
            if broker.share_type == ShareType.INTEGER:
                fill_quantity = float(int(fill_quantity))
            if fill_quantity == 0:
                return False

            remaining_quantity = max(0.0, effective_quantity - fill_quantity)
            if broker.share_type == ShareType.INTEGER:
                remaining_quantity = float(int(remaining_quantity))

        fill_price, slippage = self._price_for_quantity(
            order, fill_quantity, base_price, available_size, quote=True
        )
        if not self._within_limit(order, fill_price):
            return False

        if not broker.skip_cash_validation and fill_price != base_price:
            valid, reason, code = self._validate_final_price(order, fill_quantity, fill_price)
            if not valid:
                if broker.partial_fills_allowed and code != "account_restriction":
                    fill_quantity = self._affordable_cost_quantity(
                        order, fill_quantity, base_price, available_size
                    )
                else:
                    fill_quantity = 0.0
                if fill_quantity <= 0:
                    if broker.reject_on_insufficient_cash:
                        order.reject(reason, code or "order_validation_failed")
                    else:
                        order.status = OrderStatus.CANCELLED
                    return False
                fill_price, slippage = self._price_for_quantity(
                    order, fill_quantity, base_price, available_size, quote=True
                )
                if not self._within_limit(order, fill_price):
                    return False
                order.quantity = fill_quantity
                remaining_quantity = 0.0
                self.orders.partial_quantities.pop(order.order_id, None)

        if self._has_mutable_price_model(slippage_model):
            actual_price, actual_slippage = self._price_for_quantity(
                order, fill_quantity, base_price, available_size, quote=False
            )
            if actual_price != fill_price or actual_slippage != slippage:
                raise ValueError("Execution price model must produce its quoted deterministic cost")

        # Calculate commission
        multiplier = broker.get_multiplier(order.asset)
        commission = calculate_commission(
            broker.commission_model,
            order.asset,
            fill_quantity,
            fill_price,
            order=order,
            multiplier=multiplier,
        )
        quote_context = broker.get_quote_context(order.asset, order.side)

        signed_qty = fill_quantity if order.side == OrderSide.BUY else -fill_quantity
        close_commission = None
        open_commission = None
        position = self.account.positions.get(order.asset)
        is_exit_fill = position is not None and position.quantity * signed_qty < 0
        if position is not None:
            new_qty = position.quantity + signed_qty
            if _is_position_flip(position.quantity, new_qty):
                close_commission = commission * abs(position.quantity) / fill_quantity
                open_commission = commission - close_commission

        if broker.execution_limits is not None:
            self.orders.filled_this_bar.add(order.order_id)
            if remaining_quantity > 0:
                self.orders.partial_quantities[order.order_id] = remaining_quantity
            else:
                self.orders.partial_quantities.pop(order.order_id, None)

        # Create fill record
        if price_source is None:
            price_source = (
                "open" if order.child_intent_id is not None else broker.execution_price.value
            )
        fill = Fill(
            order_id=order.order_id,
            rebalance_id=order.rebalance_id,
            asset=order.asset,
            side=order.side,
            quantity=fill_quantity,
            price=fill_price,
            timestamp=current_time,
            commission=commission,
            slippage=slippage,
            order_type=order.order_type.value,
            limit_price=order.limit_price,
            stop_price=order.stop_price,
            stop_triggered_at=order.stop_triggered_at,
            trigger_price=order._trigger_price,
            price_source=price_source,
            reference_price=quote_context["reference_price"],
            quote_mid_price=quote_context["quote_mid_price"],
            bid_price=quote_context["bid_price"],
            ask_price=quote_context["ask_price"],
            spread=quote_context["spread"],
            bid_size=quote_context["bid_size"],
            ask_size=quote_context["ask_size"],
            available_size=quote_context["available_size"],
            exit_reason=_get_exit_reason(order) if is_exit_fill else "",
            exit_reason_detail=order._risk_exit_reason,
            target_intent_id=order.target_intent_id,
            child_intent_id=order.child_intent_id,
            intent_idempotency_key=order.intent_idempotency_key,
            multiplier=multiplier,
            currency=broker._get_contract_currency(order.asset),
        )
        self.journal.fills.append(fill)
        if self.account.corporate is not None and self.account.corporate.flat_deliveries:
            self.account.corporate.flat_deliveries.pop(order.asset, None)

        # Determine if partial fill
        is_partial = order.order_id in self.orders.partial_quantities
        previous_filled_quantity = order.filled_quantity
        cumulative_filled_quantity = previous_filled_quantity + fill_quantity
        previous_fill_notional = (order.filled_price or 0.0) * previous_filled_quantity
        order.filled_price = (
            previous_fill_notional + fill_price * fill_quantity
        ) / cumulative_filled_quantity
        order.filled_quantity = cumulative_filled_quantity
        if not is_partial:
            order.status = OrderStatus.FILLED
            order.filled_at = current_time
            if order._has_bracket_exits:
                order._filled_bar_index = self.market.bar_index

        # Build fill context
        ctx = FillContext(
            order=order,
            current_time=current_time,
            fill_quantity=fill_quantity,
            fill_price=fill_price,
            commission=commission,
            slippage=slippage,
            signed_qty=signed_qty,
            is_partial=is_partial,
            price_source=price_source,
            quote_context=quote_context,
            close_commission=close_commission,
            open_commission=open_commission,
        )

        old_position = self.account.positions.get(order.asset)
        old_quantity = old_position.quantity if old_position is not None else 0.0
        old_basis = (
            old_position._commission_adjusted_cost_basis if old_position is not None else None
        )
        old_entry = old_position.entry_price if old_position is not None else 0.0
        variation_basis = old_position.variation_basis if old_position is not None else None

        # Update position and get actual commission (may change for flips)
        actual_commission = self._update_position(ctx)
        fill.commission = actual_commission
        order.commission_paid += actual_commission
        position = self.account.positions.get(order.asset)
        if position is not None and (actual_commission != 0.0 or old_basis is not None):
            basis = old_entry if old_basis is None else old_basis
            if old_quantity == 0.0 or old_quantity * position.quantity < 0.0:
                basis = fill_price
            elif old_quantity * signed_qty > 0.0:
                basis = (basis * old_quantity + fill_price * signed_qty) / position.quantity
            position._commission_adjusted_cost_basis = (
                (basis * position.quantity + actual_commission / multiplier) / position.quantity
                if actual_commission
                else basis
            )

        self._update_lock_notional_free_cash(
            ctx,
            old_quantity=old_quantity,
            commission=actual_commission,
        )

        # Update cash (include multiplier for futures/derivatives)
        if self.account.futures_methods is not None and order.asset in self.account.futures_methods:
            from .._variation import variation_fill

            mode = self.account.futures_methods[order.asset]
            payout, payout_quantity, basis = variation_fill(
                old_quantity,
                variation_basis,
                signed_qty,
                position.quantity if position is not None else 0.0,
                fill_price,
                multiplier,
                mode,
            )
            cash_change = payout - actual_commission
            if position is not None:
                position.variation_basis = basis
            if payout_quantity:
                settlements = self.journal.futures_settlements
                assert settlements is not None
                settlements.append(
                    {
                        "timestamp": current_time,
                        "available_at": current_time,
                        "asset": order.asset,
                        "source": "ml4t.backtest/fill",
                        "event_id": f"{order.order_id}:{len(self.journal.fills) - 1}",
                        "revision_id": "generated",
                        "phase": "fill_mark" if mode == "on_mark" else "close",
                        "quantity": payout_quantity,
                        "basis_before": variation_basis,
                        "settlement_price": fill_price,
                        "multiplier": multiplier,
                        "currency": broker._get_contract_currency(order.asset),
                        "cash_delta": payout,
                        "fill_sequence": len(self.journal.fills) - 1,
                    }
                )
        else:
            cash_change = -signed_qty * fill_price * multiplier - actual_commission
        broker.cash += cash_change
        if shared_budget is not None or contextual_slippage:
            self.orders.volume_consumed_by_asset[order.asset] = (
                self.orders.volume_consumed_by_asset.get(order.asset, 0.0) + fill_quantity
            )

        # Sync position to AccountState using execution price for this fill.
        # In next-bar/open execution this avoids close-price mark-to-market
        # leaking into same-cycle buying-power checks.
        self._sync_account_state(order.asset, current_price=ctx.fill_price)

        # Settlement delay: hold sale proceeds until settlement completes
        if broker.settlement_delay > 0 and cash_change > 0:
            self.account.add_settlement_hold(
                self.market.bar_index, broker.settlement_delay, cash_change
            )

        if order.parent_id is not None or (
            is_exit_fill and order.asset in self.orders.bracket_assets
        ):
            remaining = (
                abs(position.quantity)
                if position is not None and not _is_position_flip(old_quantity, position.quantity)
                else 0.0
            )
            broker._reconcile_protection(order, remaining)

        if self.journal.fill_snapshots is not None:
            state, holdings = broker._portfolio_snapshot(
                include_holdings=True, observation_key=(current_time, len(self.journal.fills) - 1)
            )
            if self.journal.corporate_receivable_snapshots is not None:
                assert self.account.corporate is not None
                self.journal.corporate_receivable_snapshots[
                    (current_time, len(self.journal.fills) - 1)
                ] = self.account.corporate.receivable_value
            assert holdings is not None
            self.journal.fill_snapshots.append(
                (len(self.journal.fills) - 1, current_time, state, holdings)
            )

        return not is_partial

    @staticmethod
    def _within_limit(order: Order, price: float) -> bool:
        if order.order_type not in {OrderType.LIMIT, OrderType.STOP_LIMIT}:
            return True
        assert order.limit_price is not None
        return (
            price <= order.limit_price
            if order.side is OrderSide.BUY
            else price >= order.limit_price
        )

    def _has_mutable_price_model(self, slippage_model: SlippageModel) -> bool:
        return type(slippage_model) not in (
            NoSlippage,
            FixedSlippage,
            PercentageSlippage,
            SpreadSlippage,
            VolumeShareSlippage,
            CumulativeVolumeShareSlippage,
        ) or type(self.broker.market_impact_model) not in (
            type(None),
            NoImpact,
            LinearImpact,
            SquareRootImpact,
            PowerLawImpact,
        )

    def quote_opening_cost(self, asset: str, delta: float) -> float:
        """Quote a signed opening order without consuming mutable execution models."""
        side = OrderSide.BUY if delta > 0 else OrderSide.SELL
        quantity = abs(delta)
        order = Order(asset, side, quantity)
        opening = self.market.opens[asset]
        price, _ = self._price_for_quantity(
            order, quantity, opening, self.broker.get_available_size(asset, side), quote=True
        )
        multiplier = self.broker.get_multiplier(asset)
        return delta * (price - opening) * multiplier + quote_commission(
            self.broker.commission_model, asset, quantity, price, order=order, multiplier=multiplier
        )

    def _price_for_quantity(
        self,
        order: Order,
        quantity: float,
        base_price: float,
        available_size: float | None,
        *,
        quote: bool,
    ) -> tuple[float, float]:
        broker = self.broker
        original_base = base_price
        impact_model = broker.market_impact_model
        slippage_model = broker.slippage_model
        if isinstance(slippage_model, AssetSlippage):
            slippage_model = slippage_model.for_asset(order.asset)
        original_slippage = slippage_model
        if quote and self._has_mutable_price_model(slippage_model):
            impact_model = deepcopy(impact_model)
            slippage_model = deepcopy(slippage_model)
            if slippage_model is original_slippage or (
                impact_model is not None and impact_model is broker.market_impact_model
            ):
                raise TypeError("Execution price models must support independent deepcopy quotes")
        if impact_model is not None:
            is_buy = order.side is OrderSide.BUY
            impact = impact_model.calculate(quantity, base_price, available_size, is_buy)
            self._validate_market_impact(impact, is_buy=is_buy)
            base_price += impact
            self._validate_execution_price(base_price, source="market-impact execution price")
        contextual = callable(getattr(slippage_model, "calculate_with_context", None))
        slippage = calculate_slippage(
            slippage_model,
            order.asset,
            quantity,
            base_price,
            available_size,
            context=self._slippage_context(
                slippage_model, order.asset, quantity, base_price, available_size
            )
            if contextual
            else None,
        )
        price = base_price + slippage if order.side is OrderSide.BUY else base_price - slippage
        self._validate_execution_price(price, source="execution price")
        if (
            broker.limit_slippage_policy is LimitSlippagePolicy.CLAMP
            and order.order_type in {OrderType.LIMIT, OrderType.STOP_LIMIT}
            and self._within_limit(order, original_base)
            and not self._within_limit(order, price)
        ):
            assert order.limit_price is not None
            price = order.limit_price
            # Impact is applied first. Retain only the slippage actually paid after capping.
            slippage = min(
                slippage, max(0.0, abs(price - original_base) - abs(base_price - original_base))
            )
        return price, slippage

    def _slippage_context(
        self, model, asset: str, quantity: float, price: float, available_size: float | None
    ) -> SlippageContext:
        current_time = self.market.time
        assert current_time is not None
        if getattr(model, "requires_observed_ohlc", False):
            if self.market.observed_high_low is None:
                raise ValueError("This slippage model requires an active raw observation service")
            bar_high, bar_low = self.market.observed_high_low(asset)
        else:
            bar_high, bar_low = None, None
        return SlippageContext(
            asset,
            quantity,
            price,
            self.market.volumes.get(asset),
            self.orders.volume_consumed_by_asset.get(asset, 0.0),
            available_size,
            current_time,
            bar_high=bar_high,
            bar_low=bar_low,
        )

    def _validate_final_price(
        self, order: Order, quantity: float, price: float
    ) -> tuple[bool, str, str | None]:
        candidate = replace(order, quantity=quantity)
        valid, reason, code = self.broker.gatekeeper.validate_order_with_code(candidate, price)
        if valid and (
            order.side is OrderSide.BUY
            and self.account.get_position_quantity(order.asset) < 0
            and self.broker.short_cash_policy.value == "lock_notional"
            and not self.account.policy.allow_leverage
        ):
            assert self.fill_engine is not None
            valid = self.fill_engine.get_max_affordable_quantity(candidate, price) >= quantity
            if not valid:
                return False, "Insufficient cash to cover short at final price", "insufficient_cash"
        return valid, reason, code

    def _affordable_cost_quantity(
        self, order: Order, upper: float, base_price: float, available_size: float | None
    ) -> float:
        def affordable(quantity: float) -> bool:
            price, _ = self._price_for_quantity(
                order, quantity, base_price, available_size, quote=True
            )
            return self._validate_final_price(order, quantity, price)[0]

        low = 0.0
        if self.broker.share_type is ShareType.INTEGER:
            high_int = int(upper)
            low_int = 0
            while low_int < high_int:
                mid = (low_int + high_int + 1) // 2
                if affordable(float(mid)):
                    low_int = mid
                else:
                    high_int = mid - 1
            return float(low_int)
        high = upper
        for _ in range(64):
            mid = (low + high) / 2
            if affordable(mid):
                low = mid
            else:
                high = mid
        # Gatekeeper allows a numerical cash tolerance. Retain a spendable buffer
        # so binary-search rounding cannot turn a cash account negative.
        price, _ = self._price_for_quantity(order, low, base_price, available_size, quote=True)
        tolerance = (
            0.0 if self.broker.short_cash_policy.value == "lock_notional" else CASH_TOLERANCE
        )
        return max(
            0.0, low - (tolerance + 1e-8) / (price * self.broker.get_multiplier(order.asset))
        )

    def _update_lock_notional_free_cash(
        self,
        ctx: FillContext,
        *,
        old_quantity: float,
        commission: float,
    ) -> None:
        broker = self.broker
        policy = self.account.policy
        if policy.allow_leverage or policy.short_cash_policy != "lock_notional":
            return

        if broker.lock_notional_update_mode is LockNotionalUpdateMode.COMBINED_ORDER:
            self._update_combined_lock_notional_cash(
                ctx,
                old_quantity=old_quantity,
                commission=commission,
            )
            return

        remaining = ctx.signed_qty
        free_cash = self.account._lock_notional_free_cash
        multiplier = broker.get_multiplier(ctx.order.asset)
        asset = ctx.order.asset
        short_basis = self.account._lock_notional_short_basis.get(asset, 0.0)

        if old_quantity < 0.0 and remaining > 0.0:
            covered = min(remaining, abs(old_quantity))
            size_fraction = covered / abs(old_quantity)
            released_basis = size_fraction * short_basis
            required_cash = covered * ctx.fill_price * multiplier
            free_cash = add_with_zero_cancellation(
                free_cash,
                released_basis + released_basis - required_cash,
            )
            new_quantity = old_quantity + covered
            if new_quantity < 0.0:
                new_fraction = abs(new_quantity) / abs(old_quantity)
                self.account._lock_notional_short_basis[asset] = new_fraction * short_basis
            else:
                self.account._lock_notional_short_basis.pop(asset, None)
            remaining -= covered
        elif old_quantity > 0.0 and remaining < 0.0:
            closed = min(abs(remaining), old_quantity)
            free_cash = add_with_zero_cancellation(free_cash, closed * ctx.fill_price * multiplier)
            remaining += closed

        new_position = self.account.positions.get(asset)
        if (
            new_position is not None
            and old_quantity * new_position.quantity < 0.0
            and remaining != 0.0
        ):
            remaining = new_position.quantity

        if remaining != 0.0:
            required_cash = abs(remaining) * ctx.fill_price * multiplier
            free_cash = add_with_zero_cancellation(free_cash, -required_cash)
            if remaining < 0.0:
                current_basis = self.account._lock_notional_short_basis.get(asset, 0.0)
                self.account._lock_notional_short_basis[asset] = current_basis + required_cash

        self.account._lock_notional_free_cash = add_with_zero_cancellation(free_cash, -commission)

    def _update_combined_lock_notional_cash(
        self,
        ctx: FillContext,
        *,
        old_quantity: float,
        commission: float,
    ) -> None:
        """Settle locked collateral in VectorBT OSS combined-order operation order."""
        broker = self.broker
        asset = ctx.order.asset
        free_cash = self.account._lock_notional_free_cash
        short_basis = self.account._lock_notional_short_basis.get(asset, 0.0)
        unit_cost = ctx.fill_price * broker.get_multiplier(asset)
        fill_quantity = abs(ctx.signed_qty)

        if ctx.signed_qty > 0.0:
            required_cash = add_with_zero_cancellation(fill_quantity * unit_cost, commission)
            if old_quantity < 0.0:
                covered = min(fill_quantity, abs(old_quantity))
                average_entry = short_basis / abs(old_quantity)
                released_basis = covered * average_entry
                free_cash = add_with_zero_cancellation(
                    free_cash + 2 * released_basis,
                    -required_cash,
                )
                new_basis = add_with_zero_cancellation(short_basis, -released_basis)
                if old_quantity + covered < 0.0:
                    self.account._lock_notional_short_basis[asset] = new_basis
                else:
                    self.account._lock_notional_short_basis.pop(asset, None)
            else:
                free_cash = add_with_zero_cancellation(free_cash, -required_cash)
        else:
            acquired_cash = add_with_zero_cancellation(fill_quantity * unit_cost, -commission)
            new_quantity = old_quantity - fill_quantity
            if new_quantity < 0.0:
                short_quantity = fill_quantity if old_quantity < 0.0 else abs(new_quantity)
                short_value = short_quantity * unit_cost
                self.account._lock_notional_short_basis[asset] = short_basis + short_value
                free_cash_difference = add_with_zero_cancellation(
                    acquired_cash,
                    -2 * short_value,
                )
                free_cash = add_with_zero_cancellation(free_cash, free_cash_difference)
            else:
                free_cash = free_cash + acquired_cash

        self.account._lock_notional_free_cash = free_cash

    @staticmethod
    def _validate_execution_price(value: float, *, source: str) -> None:
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"Invalid {source}: expected a finite positive number, got {value!r}")

    def _validate_market_impact(self, value: float, *, is_buy: bool) -> None:
        model_name = type(self.broker.market_impact_model).__name__
        if not math.isfinite(value):
            raise ValueError(
                f"Invalid market impact from {model_name}: expected a finite adverse value, "
                f"got {value!r}"
            )
        wrong_direction = (is_buy and value < 0.0) or (not is_buy and value > 0.0)
        if wrong_direction:
            expected = ">= 0 for buys" if is_buy else "<= 0 for sells"
            raise ValueError(
                f"Invalid market impact from {model_name}: expected {expected}, got {value!r}"
            )

    def _update_position(self, ctx: FillContext) -> float:
        """Update position based on fill.

        Args:
            ctx: Fill context with all execution details

        Returns:
            Actual commission charged (may differ from ctx.commission for flips)
        """
        pos = self.account.positions.get(ctx.order.asset)

        if pos is None:
            if ctx.signed_qty != 0:
                self._create_position(ctx)
            return ctx.commission
        else:
            old_qty = pos.quantity
            new_qty = old_qty + ctx.signed_qty
            if abs(new_qty) <= quantity_zero_tolerance(old_qty, ctx.signed_qty):
                new_qty = 0.0

            if new_qty == 0:
                self._close_position(ctx, pos, old_qty)
                return ctx.commission
            elif _is_position_flip(old_qty, new_qty):
                new_qty = self._get_lock_notional_flip_quantity(ctx, old_qty, new_qty)
                return self._flip_position(ctx, pos, old_qty, new_qty)
            else:
                self._scale_position(ctx, pos, old_qty, new_qty)
                return ctx.commission

    def _get_lock_notional_flip_quantity(
        self,
        ctx: FillContext,
        old_quantity: float,
        fallback: float,
    ) -> float:
        broker = self.broker
        if (
            broker.share_type != ShareType.FRACTIONAL
            or broker.short_cash_policy.value != "lock_notional"
            or broker.account.policy.allow_leverage
            or broker.cash_buffer_pct != 0.0
            or ctx.commission != 0.0
            or broker.lock_notional_update_mode is LockNotionalUpdateMode.COMBINED_ORDER
        ):
            return fallback

        unit_cost = ctx.fill_price * broker.get_multiplier(ctx.order.asset)
        if ctx.fill_quantity == ctx.order.quantity:
            requested_quantity = ctx.order.requested_quantity or ctx.order.quantity
            requested_open = abs(requested_quantity) - abs(old_quantity)
        else:
            requested_open = abs(ctx.signed_qty) - abs(old_quantity)
        free_cash = self.account._lock_notional_free_cash
        if old_quantity < 0.0:
            short_basis = self.account._lock_notional_short_basis.get(ctx.order.asset, 0.0)
            released = short_basis + short_basis - abs(old_quantity) * unit_cost
            free_after_close = add_with_zero_cancellation(free_cash, released)
        else:
            free_after_close = add_with_zero_cancellation(
                free_cash,
                abs(old_quantity) * unit_cost,
            )
        open_quantity = min(requested_open, max(0.0, free_after_close / unit_cost))
        return math.copysign(open_quantity, ctx.signed_qty)

    def _get_initial_hwm(
        self, asset: str, fill_price: float, signal_price: float | None = None
    ) -> float:
        """Get initial high water mark based on configuration.

        This is the single source of truth for HWM initialization,
        eliminating the duplication that existed in _execute_fill().

        Args:
            asset: Asset symbol
            fill_price: Fill price (default fallback)

        Returns:
            Initial HWM value based on configuration
        """
        broker = self.broker
        if broker.initial_hwm_source == InitialHwmSource.SIGNAL_PRICE:
            return signal_price if signal_price is not None else fill_price
        if broker.initial_hwm_source == InitialHwmSource.BAR_HIGH:
            return self.market.highs.get(asset, fill_price)
        elif broker.initial_hwm_source == InitialHwmSource.BAR_CLOSE:
            return self.market.closes.get(asset, self.market.prices.get(asset, fill_price))
        else:
            return fill_price

    def _get_initial_lwm(
        self, asset: str, fill_price: float, signal_price: float | None = None
    ) -> float:
        """Get initial low water mark based on configuration.

        For VBT Pro compatibility with OHLC data, LWM should be initialized
        from the entry bar's LOW price, not the high. This is critical for
        short positions where trailing stops use LWM.

        Args:
            asset: Asset symbol
            fill_price: Fill price (default fallback)

        Returns:
            Initial LWM value based on configuration
        """
        broker = self.broker
        if broker.initial_hwm_source == InitialHwmSource.SIGNAL_PRICE:
            return signal_price if signal_price is not None else fill_price
        # When using BAR_HIGH for HWM, use BAR_LOW for LWM
        if broker.initial_hwm_source == InitialHwmSource.BAR_HIGH:
            return self.market.lows.get(asset, fill_price)
        elif broker.initial_hwm_source == InitialHwmSource.BAR_CLOSE:
            return self.market.closes.get(asset, self.market.prices.get(asset, fill_price))
        else:
            return fill_price

    def _build_position_context(self, order: Order) -> dict:
        """Build position context with signal_price.

        This is the single source of truth for context building,
        eliminating the duplication that existed in _execute_fill().

        Args:
            order: Order with optional _signal_price

        Returns:
            Context dict for Position
        """
        broker = self.broker
        signal_price = getattr(order, "_signal_price", None)
        context = {
            "stop_fill_mode": broker.stop_fill_mode,
            "stop_level_basis": broker.stop_level_basis,
            "trail_hwm_source": broker.trail_hwm_source,
            "trail_stop_timing": broker.trail_stop_timing,
            "entry_quote_context": broker.get_quote_context(order.asset, order.side),
        }
        if signal_price is not None:
            context["signal_price"] = signal_price
        return context

    def _create_position(self, ctx: FillContext) -> None:
        """Create a new position from flat.

        Args:
            ctx: Fill context
        """
        broker = self.broker
        order = ctx.order

        signal_price = getattr(order, "_signal_price", None)
        initial_hwm = self._get_initial_hwm(order.asset, ctx.fill_price, signal_price)
        initial_lwm = self._get_initial_lwm(order.asset, ctx.fill_price, signal_price)
        context = self._build_position_context(order)

        pos = Position(
            asset=order.asset,
            quantity=ctx.signed_qty,
            entry_price=ctx.fill_price,
            entry_time=ctx.current_time,
            context=context,
            multiplier=broker.get_multiplier(order.asset),
            entry_commission=ctx.commission,
            entry_slippage=ctx.slippage,
            high_water_mark=initial_hwm,
            low_water_mark=initial_lwm,
        )
        self.account.positions[order.asset] = pos
        self.risk.positions_created_this_bar.add(order.asset)

    def _close_position(self, ctx: FillContext, pos: Position, old_qty: float) -> None:
        """Close an existing position to flat.

        Args:
            ctx: Fill context
            pos: Position being closed
            old_qty: Original position quantity
        """
        order = ctx.order

        # PnL includes both entry and exit commission, and multiplier for futures
        total_commission = pos.entry_commission + ctx.commission
        pnl = (
            _calculate_position_pnl(pos.entry_price, ctx.fill_price, old_qty, pos.multiplier)
            - total_commission
        )
        raw_pct = (ctx.fill_price - pos.entry_price) / pos.entry_price if pos.entry_price else 0.0
        pnl_pct = raw_pct if old_qty > 0 else -raw_pct
        entry_quote = pos.context.get("entry_quote_context", {})
        exit_quote = ctx.quote_context

        trade = Trade(
            symbol=order.asset,  # Order.asset -> Trade.symbol
            entry_time=pos.entry_time,
            exit_time=ctx.current_time,
            entry_price=pos.entry_price,
            exit_price=ctx.fill_price,
            quantity=old_qty,
            pnl=pnl,
            pnl_percent=pnl_pct,
            bars_held=pos.bars_held,
            fees=total_commission,
            exit_slippage=ctx.slippage,
            exit_reason=_get_exit_reason(order),
            exit_reason_detail=order._risk_exit_reason,
            mfe=max(pos.max_favorable_excursion, pnl_pct),
            mae=min(pos.max_adverse_excursion, pnl_pct),
            entry_slippage=pos.entry_slippage,
            multiplier=pos.multiplier,
            entry_quote_mid_price=entry_quote.get("quote_mid_price"),
            entry_bid_price=entry_quote.get("bid_price"),
            entry_ask_price=entry_quote.get("ask_price"),
            entry_spread=entry_quote.get("spread"),
            entry_available_size=entry_quote.get("available_size"),
            exit_quote_mid_price=exit_quote.get("quote_mid_price"),
            exit_bid_price=exit_quote.get("bid_price"),
            exit_ask_price=exit_quote.get("ask_price"),
            exit_spread=exit_quote.get("spread"),
            exit_available_size=exit_quote.get("available_size"),
        )
        self.journal.trades.append(trade)
        del self.account.positions[order.asset]

        # Record P&L event for trading stats
        self.record_pnl(order.asset, pnl)

    def _flip_position(
        self, ctx: FillContext, pos: Position, old_qty: float, new_qty: float
    ) -> float:
        """Handle position flip (long→short or short→long).

        Args:
            ctx: Fill context
            pos: Position being flipped
            old_qty: Original position quantity
            new_qty: New position quantity (opposite sign)

        Returns:
            Total commission charged (close + open portions)
        """
        broker = self.broker
        order = ctx.order

        # Calculate separate commissions for close and open portions
        if ctx.close_commission is None or ctx.open_commission is None:
            raise RuntimeError("Position flip commissions were not calculated before mutation")
        close_commission = ctx.close_commission
        open_commission = ctx.open_commission
        total_commission = close_commission + open_commission

        # Close the old position (include multiplier for futures)
        total_close_commission = pos.entry_commission + close_commission
        pnl = (
            _calculate_position_pnl(pos.entry_price, ctx.fill_price, old_qty, pos.multiplier)
            - total_close_commission
        )
        raw_pct = (ctx.fill_price - pos.entry_price) / pos.entry_price if pos.entry_price else 0.0
        pnl_pct = raw_pct if old_qty > 0 else -raw_pct
        entry_quote = pos.context.get("entry_quote_context", {})
        exit_quote = ctx.quote_context

        trade = Trade(
            symbol=order.asset,  # Order.asset -> Trade.symbol
            entry_time=pos.entry_time,
            exit_time=ctx.current_time,
            entry_price=pos.entry_price,
            exit_price=ctx.fill_price,
            quantity=old_qty,
            pnl=pnl,
            pnl_percent=pnl_pct,
            bars_held=pos.bars_held,
            fees=total_close_commission,
            exit_slippage=ctx.slippage,
            exit_reason=_get_exit_reason(order),
            exit_reason_detail=order._risk_exit_reason,
            mfe=max(pos.max_favorable_excursion, pnl_pct),
            mae=min(pos.max_adverse_excursion, pnl_pct),
            entry_slippage=pos.entry_slippage,
            multiplier=pos.multiplier,
            entry_quote_mid_price=entry_quote.get("quote_mid_price"),
            entry_bid_price=entry_quote.get("bid_price"),
            entry_ask_price=entry_quote.get("ask_price"),
            entry_spread=entry_quote.get("spread"),
            entry_available_size=entry_quote.get("available_size"),
            exit_quote_mid_price=exit_quote.get("quote_mid_price"),
            exit_bid_price=exit_quote.get("bid_price"),
            exit_ask_price=exit_quote.get("ask_price"),
            exit_spread=exit_quote.get("spread"),
            exit_available_size=exit_quote.get("available_size"),
        )
        self.journal.trades.append(trade)

        # Record P&L event for trading stats (flip = close old position)
        self.record_pnl(order.asset, pnl)

        # Create new position in opposite direction
        signal_price = getattr(order, "_signal_price", None)
        initial_hwm = self._get_initial_hwm(order.asset, ctx.fill_price, signal_price)
        initial_lwm = self._get_initial_lwm(order.asset, ctx.fill_price, signal_price)
        context = self._build_position_context(order)

        self.account.positions[order.asset] = Position(
            asset=order.asset,
            quantity=new_qty,
            entry_price=ctx.fill_price,
            entry_time=ctx.current_time,
            context=context,
            multiplier=broker.get_multiplier(order.asset),
            entry_commission=open_commission,
            entry_slippage=ctx.slippage,
            high_water_mark=initial_hwm,
            low_water_mark=initial_lwm,
        )
        self.risk.positions_created_this_bar.add(order.asset)

        # The shadow queue validates independent market orders as a sequence.
        # A reversal retires stale protection, not later legs of that sequence.
        for pending_order in list(self.orders.pending):
            if (
                pending_order.asset != order.asset
                or pending_order is order
                or pending_order.status is not OrderStatus.PENDING
            ):
                continue
            if (
                broker.next_bar_queue_shadow_validation
                and pending_order.order_type is OrderType.MARKET
                and pending_order._risk_exit_reason is None
                and pending_order.parent_id is None
            ):
                continue
            pending_order.status = OrderStatus.CANCELLED
            self.orders.pending.remove(pending_order)

        return total_commission

    def _scale_position(
        self, ctx: FillContext, pos: Position, old_qty: float, new_qty: float
    ) -> None:
        """Scale an existing position up or down.

        Args:
            ctx: Fill context
            pos: Position being scaled
            old_qty: Original position quantity
            new_qty: New position quantity (same sign)
        """
        if abs(new_qty) < abs(old_qty):
            # Scaling down - this is a partial exit, calculate and record P&L
            exited_qty = abs(old_qty) - abs(new_qty)

            # Calculate P&L for the exited portion (include multiplier for futures)
            signed_exited_qty = math.copysign(exited_qty, old_qty)
            pnl = _calculate_position_pnl(
                pos.entry_price,
                ctx.fill_price,
                signed_exited_qty,
                pos.multiplier,
            )

            # Allocate the current position's entry costs in proportion to the quantity
            # removed. The residual cost remains attached to the residual position.
            exit_portion_ratio = exited_qty / abs(old_qty)
            proportional_entry_commission = pos.entry_commission * exit_portion_ratio
            pos.entry_commission -= proportional_entry_commission
            partial_exit_commission = ctx.commission
            total_commission = proportional_entry_commission + partial_exit_commission
            pnl -= total_commission

            raw_pct = (
                (ctx.fill_price - pos.entry_price) / pos.entry_price if pos.entry_price else 0.0
            )
            pnl_pct = raw_pct if old_qty > 0 else -raw_pct
            entry_quote = pos.context.get("entry_quote_context", {})
            exit_quote = ctx.quote_context
            self.journal.trades.append(
                Trade(
                    symbol=ctx.order.asset,
                    entry_time=pos.entry_time,
                    exit_time=ctx.current_time,
                    entry_price=pos.entry_price,
                    exit_price=ctx.fill_price,
                    quantity=math.copysign(exited_qty, old_qty),
                    pnl=pnl,
                    pnl_percent=pnl_pct,
                    bars_held=pos.bars_held,
                    fees=total_commission,
                    exit_slippage=ctx.slippage,
                    exit_reason=_get_exit_reason(ctx.order),
                    exit_reason_detail=ctx.order._risk_exit_reason,
                    status="partial",
                    mfe=max(pos.max_favorable_excursion, pnl_pct),
                    mae=min(pos.max_adverse_excursion, pnl_pct),
                    entry_slippage=pos.entry_slippage,
                    multiplier=pos.multiplier,
                    entry_quote_mid_price=entry_quote.get("quote_mid_price"),
                    entry_bid_price=entry_quote.get("bid_price"),
                    entry_ask_price=entry_quote.get("ask_price"),
                    entry_spread=entry_quote.get("spread"),
                    entry_available_size=entry_quote.get("available_size"),
                    exit_quote_mid_price=exit_quote.get("quote_mid_price"),
                    exit_bid_price=exit_quote.get("bid_price"),
                    exit_ask_price=exit_quote.get("ask_price"),
                    exit_spread=exit_quote.get("spread"),
                    exit_available_size=exit_quote.get("available_size"),
                )
            )

            # Record P&L event for trading stats
            self.record_pnl(ctx.order.asset, pnl)

        elif abs(new_qty) > abs(old_qty):
            # Scaling up - recalculate average entry price
            total_cost = pos.entry_price * abs(old_qty) + ctx.fill_price * abs(ctx.signed_qty)
            pos.entry_price = total_cost / abs(new_qty)
            # Accumulate entry-side costs so eventual close trade includes all entry legs.
            pos.entry_commission += ctx.commission
            if abs(new_qty) > 0:
                total_entry_slippage = pos.entry_slippage * abs(old_qty) + ctx.slippage * abs(
                    ctx.signed_qty
                )
                pos.entry_slippage = total_entry_slippage / abs(new_qty)

        pos.quantity = new_qty

    def _sync_account_state(self, asset: str, current_price: float | None = None) -> None:
        """Apply the fill mark to the canonical AccountState position.

        Args:
            asset: Asset to sync
            current_price: Optional mark price for account sync; defaults to latest
                broker close price when not provided.
        """
        broker = self.broker
        position = self.account.positions.get(asset)
        if position is None:
            return
        mark_price = (
            current_price
            if current_price is not None
            else broker.get_mark_price(asset, quantity=position.quantity) or position.entry_price
        )
        position.current_price = mark_price
