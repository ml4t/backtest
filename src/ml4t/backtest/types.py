"""Core types for backtesting engine."""

from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from math import inf, isfinite
from numbers import Real
from typing import Any, Literal

from .spec_bridge import InstrumentBinding

# === Enums ===


class OrderType(Enum):
    MARKET = "market"
    MOC = "moc"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"
    TRAILING_STOP = "trailing_stop"


class OrderSide(Enum):
    BUY = "buy"
    SELL = "sell"


class OrderStatus(Enum):
    PENDING = "pending"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class ExecutionMode(str, Enum):
    """Order execution timing mode."""

    SAME_BAR = "same_bar"  # Orders fill at current bar's close (default)
    NEXT_BAR = "next_bar"  # Orders fill at next bar's open (like Backtrader)


class StopFillMode(str, Enum):
    """Stop/take-profit fill price mode.

    Different frameworks handle stop order fills differently:
    - STOP_PRICE: Fill at exact stop/target price (standard model, default)
                  Matches VectorBT Pro with OHLC and Backtrader behavior
    - CLOSE_PRICE: Fill at bar's close price when stop triggers
                   Matches VectorBT Pro with close-only data
    - BAR_EXTREME: Fill at bar's low (stop-loss) or high (take-profit)
                   Worst/best case model (conservative/optimistic)
    - NEXT_BAR_OPEN: Fill at next bar's open price when stop triggers
                     Matches Zipline behavior (strategy-level stops)
    """

    STOP_PRICE = "stop_price"  # Fill at exact stop/target price (default, VBT Pro OHLC, Backtrader)
    CLOSE_PRICE = "close_price"  # Fill at close price (VBT Pro close-only)
    BAR_EXTREME = "bar_extreme"  # Fill at bar's low/high (conservative/optimistic)
    NEXT_BAR_OPEN = "next_bar_open"  # Fill at next bar's open (Zipline)


class AssetClass(Enum):
    """Asset class for contract specification."""

    EQUITY = "equity"  # Stocks, ETFs (multiplier=1)
    FUTURE = "future"  # Futures contracts (multiplier varies)
    FOREX = "forex"  # FX pairs (pip value varies)


def _validated_multiplier(value: float) -> float:
    if type(value) is float and 0.0 < value < inf:
        return value
    try:
        valid = (
            not isinstance(value, bool)
            and isinstance(value, Real)
            and isfinite(value)
            and value > 0
        )
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("Contract multiplier must be finite and positive")
    return value


@dataclass
class ContractSpec:
    """Contract specification for an asset.

    Defines the characteristics that affect P&L calculation and margin:
    - Equities: multiplier=1, tick_size=0.01
    - Futures: multiplier varies (ES=$50, CL=$1000, etc.)
    - Forex: pip value varies by pair and account currency

    Example:
        # E-mini S&P 500 futures
        es_spec = ContractSpec(
            symbol="ES",
            asset_class=AssetClass.FUTURE,
            multiplier=50.0,      # $50 per point
            tick_size=0.25,       # Minimum move
            margin=15000.0,       # Initial margin per contract
        )

        # Price-aware margin approximation
        nq_spec = ContractSpec(
            symbol="NQ",
            asset_class=AssetClass.FUTURE,
            multiplier=20.0,
            margin_pct=(0.05, 0.035),  # 5.0% initial, 3.5% maintenance
        )

        # Apple stock
        aapl_spec = ContractSpec(
            symbol="AAPL",
            asset_class=AssetClass.EQUITY,
            # multiplier=1.0 (default)
            # tick_size=0.01 (default)
        )
    """

    symbol: str
    asset_class: AssetClass = AssetClass.EQUITY
    multiplier: float = 1.0  # Point value ($ per point move)
    tick_size: float = 0.01  # Minimum price increment
    margin: float | None = None  # Initial margin per contract (overrides account default)
    margin_pct: tuple[float, float] | None = None  # (initial, maintenance) fractions of notional
    currency: str = "USD"
    accounting_method: Literal["signed_notional", "futures_variation"] | None = field(
        default=None, kw_only=True
    )
    settlement_policy: Literal["scheduled", "on_mark"] = field(default="scheduled", kw_only=True)
    binding: "InstrumentBinding | None" = field(default=None, kw_only=True)

    @classmethod
    def from_binding(
        cls,
        binding: "InstrumentBinding",
        *,
        margin: float | None = None,
        margin_pct: tuple[float, float] | None = None,
    ) -> "ContractSpec":
        """Use verified instrument units with independent account margin requirements."""
        if InstrumentBinding is None:
            raise ValueError("Instrument bindings require ml4t-specs with target sizing support")
        if not isinstance(binding, InstrumentBinding):
            raise TypeError("binding must be an InstrumentBinding")
        return cls(
            symbol=binding.asset,
            asset_class=AssetClass(binding.instrument_type),
            multiplier=binding.multiplier,
            tick_size=binding.tick_size,
            currency=binding.currency,
            margin=margin,
            margin_pct=margin_pct,
            binding=binding,
        )

    def _validate_binding(self, asset: str) -> None:
        b = self.binding
        if b is not None and (
            InstrumentBinding is None
            or not isinstance(b, InstrumentBinding)
            or asset != b.asset
            or self.symbol != b.asset
            or self.asset_class is not AssetClass(b.instrument_type)
            or self.multiplier != b.multiplier
            or self.tick_size != b.tick_size
            or self.currency != b.currency
        ):
            raise ValueError(f"Contract terms for {asset} conflict with instrument binding")

    def __post_init__(self) -> None:
        _validated_multiplier(self.multiplier)
        self.asset_class = AssetClass(self.asset_class)
        self._validate_binding(self.symbol)
        if self.accounting_method not in {None, "signed_notional", "futures_variation"}:
            raise ValueError("Unknown instrument accounting_method")
        if self.settlement_policy not in {"scheduled", "on_mark"}:
            raise ValueError("settlement_policy must be scheduled or on_mark")
        if (
            self.accounting_method == "futures_variation"
            and self.asset_class is not AssetClass.FUTURE
        ):
            raise ValueError("futures_variation requires a FUTURE instrument")
        if self._uses_variation and (
            not isinstance(self.currency, str) or not self.currency.strip()
        ):
            raise ValueError("futures_variation requires a declared currency")

    @property
    def _uses_variation(self) -> bool:
        if self.accounting_method is None:
            return self.asset_class is AssetClass.FUTURE
        return self.accounting_method == "futures_variation"


class ExitReason(str, Enum):
    """Reason for trade exit - used for analysis and debugging.

    This enum is part of the cross-library API specification, designed to be
    identical across Python, Numba, and Rust implementations.
    """

    SIGNAL = "signal"  # Normal signal-based exit
    STOP_LOSS = "stop_loss"  # Stop-loss triggered
    TAKE_PROFIT = "take_profit"  # Take-profit triggered
    TRAILING_STOP = "trailing_stop"  # Trailing stop triggered
    TIME_STOP = "time_stop"  # Max hold time exceeded
    RISK_LIQUIDATION = "risk_liquidation"  # Portfolio risk limit forced liquidation
    END_OF_DATA = "end_of_data"  # Backtest ended with open position


class StopLevelBasis(str, Enum):
    """Basis for calculating stop/take-profit levels.

    Different frameworks calculate stop levels from different reference prices:
    - FILL_PRICE: Calculate from actual entry fill price (ml4t default)
                  stop_level = fill_price * (1 - pct)
    - SIGNAL_PRICE: Calculate from signal close price at order time (Backtrader)
                    stop_level = signal_close * (1 - pct)

    In NEXT_BAR mode, fill_price is next bar's open while signal_price is
    current bar's close. This creates a small difference in stop levels.
    """

    FILL_PRICE = "fill_price"  # Use actual entry fill price (default)
    SIGNAL_PRICE = "signal_price"  # Use signal close price at order time (Backtrader)


# === Dataclasses ===


@dataclass
class Order:
    asset: str
    side: OrderSide
    quantity: float
    order_type: OrderType = OrderType.MARKET
    limit_price: float | None = None
    stop_price: float | None = None
    trail_amount: float | None = None
    parent_id: str | None = None
    rebalance_id: str | None = None
    order_id: str = ""
    status: OrderStatus = OrderStatus.PENDING
    created_at: datetime | None = None
    filled_at: datetime | None = None
    filled_price: float | None = None
    filled_quantity: float = 0.0
    rejection_reason: str | None = None  # Reason if order was rejected
    requested_quantity: float | None = None
    target_intent_id: str | None = None
    child_intent_id: str | None = None
    intent_idempotency_key: str | None = None
    _rejection_code: str | None = None
    # Internal risk management fields (set by broker)
    _created_bar_index: int = 0
    _signal_price: float | None = None  # Close price at order creation time
    _priority_notional: float | None = None
    _risk_exit_reason: str | None = None  # Human-readable reason (legacy, for logging)
    _exit_reason: ExitReason | None = None  # Typed exit reason (preferred)
    _risk_fill_price: float | None = None  # Stop/target price for risk exits
    commission_paid: float = field(default=0.0, kw_only=True)
    action_adjusted_quantity: float | None = field(default=None, kw_only=True)
    cancelled_at: datetime | None = field(default=None, kw_only=True)
    cancellation_reason: str | None = field(default=None, kw_only=True)
    _submitted_session_date: date | None = field(default=None, kw_only=True)
    _eligible_from: datetime | None = field(default=None, kw_only=True)
    _eligible_on_boundary: bool = field(default=True, kw_only=True)
    _has_bracket_exits: bool = field(default=False, init=False, repr=False, compare=False)
    _bracket_parent_index: int | None = field(default=None, init=False, repr=False, compare=False)
    _filled_bar_index: int | None = field(default=None, init=False, repr=False, compare=False)
    _stop_triggered: bool = field(default=False, kw_only=True)
    _stop_triggered_at: datetime | None = field(default=None, kw_only=True)
    _trigger_price: float | None = field(default=None, kw_only=True)

    @property
    def stop_triggered(self) -> bool:
        """Whether a stop or stop-limit order has become eligible for execution."""
        return self._stop_triggered

    @property
    def stop_triggered_at(self) -> datetime | None:
        """Actual observed trigger instant, before any later partial fills."""
        return self._stop_triggered_at

    def __post_init__(self) -> None:
        if self.requested_quantity is None:
            self.requested_quantity = self.quantity

    @property
    def rejection_code(self) -> str | None:
        """Return a stable machine-readable category for the rejection reason."""
        if self.status is not OrderStatus.REJECTED:
            return None
        if self._rejection_code is not None:
            return self._rejection_code
        reason = (self.rejection_reason or "").lower()
        if "rounds to zero" in reason:
            return "quantity_rounds_to_zero"
        if "no price" in reason:
            return "price_unavailable"
        if "fill check" in reason:
            return "fill_check_failed"
        if "not allowed" in reason:
            return "account_restriction"
        if "buying power" in reason or "margin" in reason:
            return "insufficient_buying_power"
        if "cash" in reason or "insufficient" in reason:
            return "insufficient_cash"
        if "short" in reason or "reversal not allowed" in reason:
            return "account_restriction"
        return "order_validation_failed"

    def reject(self, reason: str, code: str) -> None:
        """Move the order to a rejected state with a stable reason code."""
        self.status = OrderStatus.REJECTED
        self.rejection_reason = reason
        self._rejection_code = code


@dataclass
class Position:
    """Unified position tracking for strategy and accounting.

    Supports both long and short positions with:
    - Weighted average cost basis tracking
    - Mark-to-market price tracking
    - Risk metrics (MFE/MAE, water marks)
    - Contract multipliers for futures

    Attributes:
        asset: Asset identifier (e.g., "AAPL", "ES")
        quantity: Position size (positive=long, negative=short)
        entry_price: Weighted average entry price (cost basis)
        entry_time: Timestamp when position was first opened
        current_price: Latest mark-to-market price (updated each bar)
        bars_held: Number of bars this position has been held

    Examples:
        Long position:
            Position("AAPL", 100, 150.0, datetime.now())
            -> quantity=100, unrealized_pnl depends on current_price

        Short position:
            Position("AAPL", -100, 150.0, datetime.now())
            -> quantity=-100, profit if price drops
    """

    asset: str
    quantity: float  # Positive for long, negative for short
    entry_price: float  # Weighted average cost basis
    entry_time: datetime
    current_price: float | None = None  # Mark-to-market price (set each bar)
    bars_held: int = 0
    # Risk tracking fields
    high_water_mark: float | None = None  # Highest price since entry (for longs)
    low_water_mark: float | None = None  # Lowest price since entry (for shorts)
    max_favorable_excursion: float = 0.0  # Best unrealized return seen
    max_adverse_excursion: float = 0.0  # Worst unrealized return seen
    initial_quantity: float | None = None  # Original size when opened
    context: dict = field(default_factory=dict)  # Strategy-provided context
    multiplier: float = 1.0  # Contract multiplier (for futures)
    entry_commission: float = 0.0  # Commission paid on entry (for Trade PnL)
    entry_slippage: float = 0.0  # Per-unit slippage on entry (for cost decomposition)

    _commission_adjusted_cost_basis: float | None = field(default=None, kw_only=True, repr=False)
    variation_basis: float | None = field(default=None, kw_only=True)

    @property
    def commission_adjusted_cost_basis(self) -> float:
        """Reported price basis with each fill fee allocated over remaining signed units.

        Reductions retain the prior price basis before their fee adjustment; reversals
        reset it to the fill price before allocating the entire reversal fee. This is
        a reporting convention and does not replace gross entry price or P&L costs.
        """
        return (
            self.entry_price
            if self._commission_adjusted_cost_basis is None
            else self._commission_adjusted_cost_basis
        )

    def __post_init__(self):
        # Initialize water marks to entry price
        if self.high_water_mark is None:
            self.high_water_mark = self.entry_price
        if self.low_water_mark is None:
            self.low_water_mark = self.entry_price
        if self.initial_quantity is None:
            self.initial_quantity = self.quantity
        if self.current_price is None:
            self.current_price = self.entry_price

    @property
    def market_value(self) -> float:
        """Signed position value, limited to unpaid P&L for variation contracts."""
        price = self.current_price if self.current_price is not None else self.entry_price
        return self._value_at(price)

    def _value_at(self, price: float) -> float:
        if self.variation_basis is not None:
            return self.quantity * (price - self.variation_basis) * self.multiplier
        return self.quantity * price * self.multiplier

    def unrealized_pnl(self, current_price: float | None = None) -> float:
        """Calculate unrealized P&L including contract multiplier.

        Args:
            current_price: Price to calculate P&L at. If None, uses self.current_price.

        Returns:
            Unrealized P&L = (current_price - entry_price) × quantity × multiplier
        """
        price = current_price if current_price is not None else self.current_price
        if price is None:
            price = self.entry_price
        return (price - self.entry_price) * self.quantity * self.multiplier

    def pnl_percent(self, current_price: float | None = None) -> float:
        """Calculate direction-aware percentage return on position.

        For long positions: (price - entry) / entry
        For short positions: (entry - price) / entry

        Args:
            current_price: Price to calculate return at. If None, uses self.current_price.
        """
        price = current_price if current_price is not None else self.current_price
        if price is None:
            price = self.entry_price
        if self.entry_price == 0:
            return 0.0
        raw = (price - self.entry_price) / self.entry_price
        return raw if self.quantity >= 0 else -raw

    def notional_value(self, current_price: float | None = None) -> float:
        """Calculate notional value of position.

        Args:
            current_price: Price to calculate value at. If None, uses self.current_price.
        """
        price = current_price if current_price is not None else self.current_price
        if price is None:
            price = self.entry_price
        return abs(self.quantity) * price * self.multiplier

    def update_water_marks(
        self,
        current_price: float,
        bar_high: float | None = None,
        bar_low: float | None = None,
        use_high_for_hwm: bool = False,
        use_low_for_lwm: bool = False,
    ) -> None:
        """Update high/low water marks and excursion tracking.

        Args:
            current_price: Current bar's close price
            bar_high: Bar's high price (used for HWM if use_high_for_hwm=True)
            bar_low: Bar's low price (used for LWM if use_low_for_lwm=True)
            use_high_for_hwm: If True, use bar_high for HWM (VBT Pro OHLC mode).
                              If False, use current_price (close) for HWM (default).
            use_low_for_lwm: If True, use bar_low for LWM (VBT Pro OHLC mode).
                             If False, use current_price (close) for LWM (default).
        """
        # Update current price
        self.current_price = current_price

        # Select HWM source based on configuration
        high_for_hwm = bar_high if use_high_for_hwm and bar_high is not None else current_price
        low_for_lwm = bar_low if use_low_for_lwm and bar_low is not None else current_price

        # Update water marks (guaranteed non-None after __post_init__)
        if self.high_water_mark is None or high_for_hwm > self.high_water_mark:
            self.high_water_mark = high_for_hwm
        if self.low_water_mark is None or low_for_lwm < self.low_water_mark:
            self.low_water_mark = low_for_lwm

        # Update MFE/MAE using bar extremes (more accurate than close only)
        # For longs: MFE from high, MAE from low
        # For shorts: MFE from low, MAE from high
        if self.quantity > 0:  # Long position
            mfe_return = self.pnl_percent(high_for_hwm)
            mae_return = self.pnl_percent(low_for_lwm)
        else:  # Short position
            mfe_return = self.pnl_percent(low_for_lwm)
            mae_return = self.pnl_percent(high_for_hwm)

        if mfe_return > self.max_favorable_excursion:
            self.max_favorable_excursion = mfe_return
        if mae_return < self.max_adverse_excursion:
            self.max_adverse_excursion = mae_return

    @property
    def side(self) -> str:
        """Return 'long' or 'short' based on quantity sign."""
        return "long" if self.quantity > 0 else "short"

    def __repr__(self) -> str:
        """String representation for debugging."""
        direction = "LONG" if self.quantity > 0 else "SHORT"
        price = self.current_price if self.current_price is not None else self.entry_price
        pnl = self.unrealized_pnl()
        return (
            f"Position({direction} {abs(self.quantity):.2f} {self.asset} "
            f"@ ${self.entry_price:.2f}, "
            f"current ${price:.2f}, "
            f"PnL ${pnl:+.2f})"
        )


@dataclass
class Fill:
    order_id: str
    asset: str
    side: OrderSide
    quantity: float
    price: float
    timestamp: datetime
    rebalance_id: str | None = None
    commission: float = 0.0
    slippage: float = 0.0
    order_type: str = ""  # OrderType.value string (for fill-level invariants)
    limit_price: float | None = None  # For limit bound checking
    stop_price: float | None = None  # For stop bound checking
    price_source: str = ""
    reference_price: float | None = None
    quote_mid_price: float | None = None
    bid_price: float | None = None
    ask_price: float | None = None
    spread: float | None = None
    bid_size: float | None = None
    ask_size: float | None = None
    available_size: float | None = None
    exit_reason: str = ""
    exit_reason_detail: str | None = None
    target_intent_id: str | None = None
    child_intent_id: str | None = None
    intent_idempotency_key: str | None = None
    multiplier: float | None = None
    currency: str | None = None
    stop_triggered_at: datetime | None = field(default=None, kw_only=True)
    trigger_price: float | None = field(default=None, kw_only=True)


@dataclass
class Trade:
    """Realized exit leg or open position mark.

    This dataclass is part of the cross-library API specification, designed to
    produce identical Parquet output across Python, Numba, and Rust implementations.

    Fully closed positions use ``status="closed"``. Incremental reductions use
    ``status="partial"`` so lifecycle analytics can exclude repeated position-level
    excursion and holding-period values. Open positions use ``status="open"`` and
    their exit fields represent end-of-backtest mark-to-market values.

    Schema Alignment (v0.1.0a6):
        - symbol: Asset identifier (was 'asset' in earlier versions)
        - fees: Total transaction fees (was 'commission')
        - mfe/mae: Max favorable/adverse excursion (was 'max_favorable_excursion'/'max_adverse_excursion')
        - direction: Derived property from quantity sign
    """

    symbol: str  # Asset identifier (aligned with ml4t-diagnostic TradeRecord)
    entry_time: datetime
    exit_time: datetime
    entry_price: float
    exit_price: float
    quantity: float  # Signed: positive=long, negative=short
    pnl: float
    pnl_percent: float
    bars_held: int
    fees: float = 0.0  # Total transaction fees (aligned with ml4t-diagnostic)
    exit_slippage: float = 0.0  # Per-unit slippage on exit
    # Exit reason for trade analysis (cross-library API field)
    exit_reason: str = "signal"  # ExitReason enum value as string
    exit_reason_detail: str | None = None
    # Trade status: "closed", "partial", or "open"
    status: str = "closed"
    # MFE/MAE preserved from Position for trade analysis (shorter field names)
    mfe: float = 0.0  # Max favorable excursion (best unrealized return)
    mae: float = 0.0  # Max adverse excursion (worst unrealized return)
    # Cost decomposition fields
    entry_slippage: float = 0.0  # Per-unit slippage on entry
    multiplier: float = 1.0  # Contract multiplier (for futures)
    entry_quote_mid_price: float | None = None
    entry_bid_price: float | None = None
    entry_ask_price: float | None = None
    entry_spread: float | None = None
    entry_available_size: float | None = None
    exit_quote_mid_price: float | None = None
    exit_bid_price: float | None = None
    exit_ask_price: float | None = None
    exit_spread: float | None = None
    exit_available_size: float | None = None
    # Optional metadata extension point
    metadata: dict[str, Any] | None = None

    @property
    def direction(self) -> str:
        """Return 'long' or 'short' based on quantity sign."""
        return "long" if self.quantity > 0 else "short"

    @property
    def is_open(self) -> bool:
        """Return True if this is an open (mark-to-market) trade."""
        return self.status == "open"

    @property
    def commission(self) -> float:
        """Backward-compat alias for validation scripts expecting `commission`."""
        return self.fees

    @property
    def gross_pnl(self) -> float:
        """Price-move P&L before fees: (exit - entry) * quantity * multiplier."""
        return (self.exit_price - self.entry_price) * self.quantity * self.multiplier

    @property
    def net_pnl(self) -> float:
        """P&L after all costs. Alias for self.pnl."""
        return self.pnl

    @property
    def gross_return(self) -> float:
        """Direction-aware gross return. Same as pnl_percent."""
        return self.pnl_percent

    @property
    def net_return(self) -> float:
        """Direction-aware net return including fees."""
        notional = self.entry_price * abs(self.quantity) * self.multiplier
        if notional == 0:
            return 0.0
        return self.pnl / notional

    @property
    def total_slippage_cost(self) -> float:
        """Total slippage cost in dollars (entry + exit)."""
        return (self.entry_slippage + self.exit_slippage) * abs(self.quantity) * self.multiplier

    @property
    def cost_drag(self) -> float:
        """Total cost as fraction of notional: (fees + total slippage cost) / notional."""
        notional = self.entry_price * abs(self.quantity) * self.multiplier
        if notional == 0:
            return 0.0
        return (self.fees + self.total_slippage_cost) / notional


@dataclass
class PartialExit:
    """Record of a partial position exit (scaling down).

    This dataclass tracks when a position is partially reduced, enabling
    strategies to access trade history during the backtest for stateful
    decision-making (e.g., adjusting position sizing based on recent wins/losses).

    Trade also records partial reductions for result accounting, with
    ``status="partial"``. PartialExit is the compact strategy-facing record used
    by AssetTradingStats while the position remains open.
    """

    symbol: str  # Asset identifier
    timestamp: datetime  # When the partial exit occurred
    quantity: float  # Quantity exited (positive value)
    direction: str  # 'long' or 'short' (original position direction)
    entry_price: float  # Average entry price at time of exit
    exit_price: float  # Fill price of the exit
    pnl: float  # Realized P&L from this portion
    pnl_percent: float  # Return as decimal (0.05 = 5%)
    exit_reason: str = "partial_exit"  # Why the exit occurred
    fees: float = 0.0  # Transaction fees for this exit

    @property
    def is_win(self) -> bool:
        """Return True if this partial exit was profitable."""
        return self.pnl > 0


@dataclass
class AssetTradingStats:
    """Per-asset trading statistics for stateful decision-making.

    Tracks realized P&L events (both full closes and partial exits) to enable
    strategies to make decisions based on recent trading performance.

    This dataclass provides O(1) aggregate statistics plus O(N) recent history
    where N is the configurable window size.

    Example usage in strategy:
        def on_data(self, timestamp, data, context, broker):
            stats = broker.get_asset_stats("BTC")

            # Kelly criterion sizing based on recent win rate
            if stats.recent_win_rate > 0.6:
                size = 100  # Full size when winning
            elif stats.recent_win_rate < 0.4:
                size = 25   # Reduced size when losing
            else:
                size = 50   # Normal size

            # Stop trading after N consecutive losses
            if stats.total_trades > 0 and stats.recent_win_rate == 0:
                return  # Sit out until win streak improves
    """

    # All-time aggregates (O(1) memory)
    total_realized_pnl: float = 0.0
    total_trades: int = 0  # Count of P&L realizations (full close or partial exit)
    total_wins: int = 0

    # Recent window - last N P&L events (O(N) memory, N configurable)
    recent_pnls: deque = field(default_factory=lambda: deque(maxlen=50))
    recent_wins: int = 0  # Count of wins in window

    # Current session (for intraday, reset at session boundary)
    session_pnl: float = 0.0
    session_trades: int = 0
    session_wins: int = 0
    session_id: int | None = None  # Current session identifier

    @property
    def win_rate(self) -> float:
        """All-time win rate as decimal (0.0 to 1.0).

        Returns 0.0 if no trades have been recorded.
        """
        if self.total_trades == 0:
            return 0.0
        return self.total_wins / self.total_trades

    @property
    def recent_win_rate(self) -> float:
        """Win rate for recent window as decimal (0.0 to 1.0).

        Returns 0.0 if no trades in recent window.
        """
        if len(self.recent_pnls) == 0:
            return 0.0
        return self.recent_wins / len(self.recent_pnls)

    @property
    def recent_expectancy(self) -> float:
        """Average P&L per trade in recent window.

        Returns 0.0 if no trades in recent window.
        """
        if len(self.recent_pnls) == 0:
            return 0.0
        return sum(self.recent_pnls) / len(self.recent_pnls)

    @property
    def recent_total_pnl(self) -> float:
        """Total P&L in recent window."""
        return sum(self.recent_pnls)

    @property
    def session_win_rate(self) -> float:
        """Win rate for current session as decimal (0.0 to 1.0).

        Returns 0.0 if no trades in current session.
        """
        if self.session_trades == 0:
            return 0.0
        return self.session_wins / self.session_trades

    @property
    def avg_pnl(self) -> float:
        """All-time average P&L per trade.

        Returns 0.0 if no trades have been recorded.
        """
        if self.total_trades == 0:
            return 0.0
        return self.total_realized_pnl / self.total_trades

    def record_pnl(self, pnl: float) -> None:
        """Record a P&L event (internal use by broker).

        Updates all-time aggregates and recent window. The recent window
        uses a circular buffer that automatically drops the oldest entry
        when full.

        Args:
            pnl: Realized P&L from a full close or partial exit
        """
        # Update all-time aggregates
        self.total_realized_pnl += pnl
        self.total_trades += 1
        if pnl > 0:
            self.total_wins += 1

        # Update recent window (circular buffer)
        # If buffer is full, the oldest entry will be dropped
        if len(self.recent_pnls) == self.recent_pnls.maxlen:
            # Oldest entry is about to be dropped - adjust recent_wins
            old_pnl = self.recent_pnls[0]
            if old_pnl > 0:
                self.recent_wins -= 1

        self.recent_pnls.append(pnl)
        if pnl > 0:
            self.recent_wins += 1

        # Update session stats
        self.session_pnl += pnl
        self.session_trades += 1
        if pnl > 0:
            self.session_wins += 1

    def reset_session(self, new_session_id: int | None = None) -> None:
        """Reset session statistics (called at session boundary).

        Args:
            new_session_id: Identifier for the new session (e.g., date ordinal)
        """
        self.session_pnl = 0.0
        self.session_trades = 0
        self.session_wins = 0
        self.session_id = new_session_id

    def __repr__(self) -> str:
        """String representation for debugging."""
        return (
            f"AssetTradingStats("
            f"trades={self.total_trades}, "
            f"win_rate={self.win_rate:.1%}, "
            f"total_pnl=${self.total_realized_pnl:,.2f}, "
            f"recent_win_rate={self.recent_win_rate:.1%})"
        )
