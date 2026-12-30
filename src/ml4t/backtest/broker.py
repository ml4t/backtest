"""Broker for order execution and position management."""

from __future__ import annotations

import copy
import logging
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Set
from contextlib import contextmanager
from dataclasses import replace
from datetime import date, datetime
from math import isfinite
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, TypedDict, Unpack
from zoneinfo import ZoneInfo

from .capital import CapitalChange, CapitalEvent
from .config import (
    CancelPolicy,
    ConditionalOrderMode,
    EntryOrderPriority,
    ExecutionPrice,
    FillOrdering,
    InitialHwmSource,
    LateAssetPolicy,
    LimitSlippagePolicy,
    LockNotionalUpdateMode,
    MissingPricePolicy,
    ShareType,
    ShortCashPolicy,
    StatsConfig,
    TrailStopTiming,
    WaterMarkSource,
)
from .controls import AccountControl, AccountControlContext, OrderControlContext, TradingControl
from .core import (
    ExecutionEngine,
    ExecutionJournal,
    FillEngine,
    MarketState,
    OrderBook,
    OrderState,
    PortfolioLedger,
    RiskEngine,
    RiskState,
    SubmitOrderOptions,
)
from .execution.fill_executor import FillExecutor
from .funding import FundingEvent, FundingPayment
from .models import CommissionModel, NoCommission, NoSlippage, SlippageModel
from .types import (
    AssetClass,
    AssetTradingStats,
    ContractSpec,
    ExecutionMode,
    ExitReason,
    Fill,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    Position,
    StopFillMode,
    StopLevelBasis,
    Trade,
    _validated_multiplier,
)

if TYPE_CHECKING:
    from ml4t.specs import (
        CanonicalChildOrderIntent,
        CanonicalTargetIntent,
        ExecutionPolicy,
        LifecyclePhase,
        LifecycleVersion,
    )

    from .accounting.policy import AccountPolicy
    from .config import BacktestConfig
    from .execution import ExecutionLimits, MarketImpactModel
    from .preopen import IntentReconciliation, PreOpenTargetManager, TargetRuleReconciliation
    from .risk.position import PositionRule
    from .sessions import SessionConfig
    from .spec_bridge import BoundTargetIntent


class OrderUpdate(TypedDict, total=False):
    """Fields accepted by :meth:`Broker.update_order`."""

    quantity: float
    limit_price: float | None
    stop_price: float | None
    trail_amount: float | None


def _snapshot_asset_stats(stats: AssetTradingStats | None) -> AssetTradingStats | None:
    if stats is None:
        return None
    history = stats.recent_pnls
    # Preserve the window on eviction without recursively copying each immutable P&L.
    if type(history) is deque and all(type(pnl) is float for pnl in history):
        return copy.deepcopy(stats, {id(history): history.copy()})
    return copy.deepcopy(stats)


class Broker:
    """Broker interface - same for backtest and live trading."""

    def __init__(
        self,
        initial_cash: float = 100000.0,
        commission_model: CommissionModel | None = None,
        slippage_model: SlippageModel | None = None,
        stop_slippage_rate: float = 0.0,
        execution_mode: ExecutionMode = ExecutionMode.SAME_BAR,
        execution_price: ExecutionPrice = ExecutionPrice.CLOSE,
        mark_price: ExecutionPrice = ExecutionPrice.PRICE,
        stop_fill_mode: StopFillMode = StopFillMode.STOP_PRICE,
        stop_level_basis: StopLevelBasis = StopLevelBasis.FILL_PRICE,
        trail_hwm_source: WaterMarkSource = WaterMarkSource.CLOSE,
        trail_include_entry_bar_extremes: bool = False,
        initial_hwm_source: InitialHwmSource = InitialHwmSource.FILL_PRICE,
        trail_stop_timing: TrailStopTiming = TrailStopTiming.LAGGED,
        allow_short_selling: bool = False,
        allow_leverage: bool = False,
        initial_margin: float = 0.5,
        long_maintenance_margin: float = 0.25,
        short_maintenance_margin: float = 0.30,
        fixed_margin_schedule: dict[str, tuple[float, float]] | None = None,
        margin_pct_schedule: dict[str, tuple[float, float]] | None = None,
        short_cash_policy: ShortCashPolicy = ShortCashPolicy.CREDIT,
        lock_notional_update_mode: LockNotionalUpdateMode = LockNotionalUpdateMode.POSITION_LEGS,
        execution_limits: ExecutionLimits | None = None,
        market_impact_model: MarketImpactModel | None = None,
        contract_specs: dict[str, ContractSpec] | None = None,
        share_type: ShareType = ShareType.INTEGER,
        fill_ordering: FillOrdering = FillOrdering.EXIT_FIRST,
        entry_order_priority: EntryOrderPriority = EntryOrderPriority.SUBMISSION,
        next_bar_submission_precheck: bool = False,
        next_bar_simple_cash_check: bool = False,
        buying_power_reservation: bool = False,
        next_bar_queue_shadow_validation: bool = False,
        immediate_fill: bool = False,
        reject_on_insufficient_cash: bool = True,
        skip_cash_validation: bool = False,
        cash_buffer_pct: float = 0.0,
        partial_fills_allowed: bool = False,
        rebalance_headroom_pct: float = 1.0,
        missing_price_policy: MissingPricePolicy = MissingPricePolicy.SKIP,
        late_asset_policy: LateAssetPolicy = LateAssetPolicy.ALLOW,
        late_asset_min_bars: int = 1,
        settlement_delay: int = 0,
        settlement_reduces_buying_power: bool = True,
        next_bar_execution_price: ExecutionPrice | None = None,
        cancel_policy: CancelPolicy = CancelPolicy.NEVER,
        *,
        conditional_order_mode: ConditionalOrderMode = ConditionalOrderMode.BAR_OHLC,
        limit_slippage_policy: LimitSlippagePolicy = LimitSlippagePolicy.DEFER,
    ):
        # Runtime imports for accounting classes.
        # These are imported here rather than at module level because:
        # 1. The package __init__.py imports Broker, creating a potential import order issue
        # 2. TYPE_CHECKING block above provides type hints for static analysis
        # 3. This pattern allows mypy/pyright to validate types without runtime circular import
        from .accounting import (
            AccountState,
            Gatekeeper,
            UnifiedAccountPolicy,
        )

        self.initial_cash = initial_cash
        # Note: self.cash is now a property delegating to self.account.cash (Bug #5 fix)
        self.commission_model = commission_model if commission_model is not None else NoCommission()
        self.slippage_model = slippage_model if slippage_model is not None else NoSlippage()
        self.stop_slippage_rate = stop_slippage_rate
        self.execution_mode = execution_mode
        self.execution_price = execution_price
        self.conditional_order_mode = ConditionalOrderMode(conditional_order_mode)
        self.limit_slippage_policy = LimitSlippagePolicy(limit_slippage_policy)
        self.next_bar_execution_price = (
            ExecutionPrice(next_bar_execution_price)
            if next_bar_execution_price is not None
            else None
        )
        self.mark_price = mark_price
        self.stop_fill_mode = stop_fill_mode
        self.stop_level_basis = stop_level_basis
        self.trail_hwm_source = trail_hwm_source
        self.trail_include_entry_bar_extremes = trail_include_entry_bar_extremes
        self.initial_hwm_source = initial_hwm_source
        self.trail_stop_timing = trail_stop_timing
        self.share_type = share_type
        self.fill_ordering = fill_ordering
        self.entry_order_priority = entry_order_priority
        self.next_bar_submission_precheck = next_bar_submission_precheck
        self.next_bar_simple_cash_check = next_bar_simple_cash_check
        self.buying_power_reservation = buying_power_reservation
        self.next_bar_queue_shadow_validation = next_bar_queue_shadow_validation
        self.immediate_fill = immediate_fill
        self.reject_on_insufficient_cash = reject_on_insufficient_cash
        self.skip_cash_validation = skip_cash_validation
        self.cash_buffer_pct = cash_buffer_pct
        self.partial_fills_allowed = partial_fills_allowed
        self.rebalance_headroom_pct = rebalance_headroom_pct
        self.missing_price_policy = missing_price_policy
        self.late_asset_policy = late_asset_policy
        self.late_asset_min_bars = late_asset_min_bars
        self.settlement_delay = settlement_delay
        self.settlement_reduces_buying_power = settlement_reduces_buying_power
        self._market_state = MarketState()
        self._order_state = OrderState()
        self._trading_controls: list[TradingControl] = []
        self._account_controls: list[tuple[str, AccountControl]] = []
        self._account_control_sessions: dict[date, bool] = {}
        self._order_session_config: SessionConfig | None = None
        self._scheduled_session_date: date | None = None
        self._scheduled_session_open: datetime | None = None
        self._scheduled_price_event = True
        self.cancel_policy = CancelPolicy(cancel_policy)
        self._session_expiry_cache: dict[tuple[str, date], tuple[datetime, datetime]] = {}
        self._session_order_bounds: Mapping[date, tuple[datetime, datetime]] = MappingProxyType({})
        self._warn_on_session_cancel = False
        self._risk_state = RiskState()
        self._execution_journal = ExecutionJournal()

        # Auto-populate margin schedules from ContractSpec settings
        # This lets users specify margin once on ContractSpec rather than duplicating
        # it in both ContractSpec and BacktestConfig.fixed_margin_schedule.
        effective_margin_schedule = dict(fixed_margin_schedule or {})
        effective_margin_pct_schedule = dict(margin_pct_schedule or {})
        if contract_specs:
            currency = next(iter(contract_specs.values())).currency
            identities = set()
            deliveries = set()
            for symbol, spec in contract_specs.items():
                if (binding := spec.binding) is not None:
                    spec._validate_binding(symbol)
                    delivery = (binding.exchange, binding.root, binding.expiry)
                    if binding.instrument_id in identities or (
                        binding.expiry is not None and delivery in deliveries
                    ):
                        raise ValueError(f"Duplicate instrument identity for {symbol}")
                    identities.add(binding.instrument_id)
                    deliveries.add(delivery)
                if (
                    not isinstance(currency, str)
                    or not currency.strip()
                    or spec.currency != currency
                ):
                    raise ValueError(
                        "A single cash account requires the same declared currency for all "
                        "contracts. Convert prices and costs to the account currency before trading."
                    )
                if spec.margin is not None and symbol not in effective_margin_schedule:
                    # Use spec.margin as initial margin, 50% as maintenance (industry standard)
                    effective_margin_schedule[symbol] = (spec.margin, spec.margin * 0.5)
                if spec.margin_pct is not None and symbol not in effective_margin_pct_schedule:
                    effective_margin_pct_schedule[symbol] = spec.margin_pct

        # Create AccountState with UnifiedAccountPolicy
        futures_methods = {
            asset: spec.settlement_policy
            for asset, spec in (contract_specs or {}).items()
            if spec._uses_variation
        }
        if futures_methods and not allow_leverage:
            raise ValueError(
                "futures_variation requires a margin-enabled account (allow_leverage=True). "
                "Set margin requirements for the contract. For historical full-notional "
                "replay, specify accounting_method='signed_notional'."
            )
        policy: AccountPolicy = UnifiedAccountPolicy(
            allow_short_selling=allow_short_selling,
            allow_leverage=allow_leverage,
            initial_margin=initial_margin,
            long_maintenance_margin=long_maintenance_margin,
            short_maintenance_margin=short_maintenance_margin,
            fixed_margin_schedule=effective_margin_schedule or None,
            margin_pct_schedule=effective_margin_pct_schedule or None,
            short_cash_policy=short_cash_policy.value,
            variation_assets=frozenset(futures_methods),
        )

        self.account = AccountState(initial_cash=initial_cash, policy=policy)
        self.account.futures_methods = futures_methods or None
        if futures_methods:
            self._execution_journal.futures_settlements = []
            self._execution_journal.accounting_snapshots = {}
        # Derive account_type string from flags for backward compat
        if allow_leverage:
            self.account_type = "margin"
        elif allow_short_selling:
            self.account_type = "crypto"
        else:
            self.account_type = "cash"
        self.allow_short_selling = allow_short_selling
        self.allow_leverage = allow_leverage
        self.initial_margin = initial_margin
        self.long_maintenance_margin = long_maintenance_margin
        self.short_maintenance_margin = short_maintenance_margin
        self.fixed_margin_schedule = effective_margin_schedule
        self.margin_pct_schedule = effective_margin_pct_schedule
        self.short_cash_policy = short_cash_policy
        self.lock_notional_update_mode = lock_notional_update_mode

        # Create Gatekeeper for order validation
        self.gatekeeper = Gatekeeper(
            self.account,
            self.commission_model,
            cash_buffer_pct=self.cash_buffer_pct,
            settlement_reduces_buying_power=self.settlement_reduces_buying_power,
            multiplier_resolver=self.get_multiplier,
        )

        self._rebalance_counter = 0
        self._lifecycle_transaction: Any | None = None
        self._active_lifecycle_phase: LifecyclePhase | None = None
        self._preopen_target_manager: PreOpenTargetManager | None = None
        self._completion_validators: dict[int, Callable[[int], None]] = {}

        # Execution model (volume limits and market impact)
        self.execution_limits = execution_limits  # ExecutionLimits instance
        self.market_impact_model = market_impact_model  # MarketImpactModel instance

        # Contract specifications (for futures and other derivatives)
        self._contract_specs: dict[str, ContractSpec] = (
            copy.deepcopy(contract_specs) if contract_specs else {}
        )
        for spec in self._contract_specs.values():
            _validated_multiplier(spec.multiplier)

        # Fill execution (extracted from _execute_fill)
        self._fill_executor = FillExecutor(
            self,
            account=self.account,
            market=self._market_state,
            orders=self._order_state,
            risk=self._risk_state,
            journal=self._execution_journal,
            record_pnl=self._record_pnl_event,
        )

        # Per-asset trading statistics for stateful decision-making
        self._asset_stats: dict[str, AssetTradingStats] = {}
        self._stats_config = StatsConfig()
        self._session_config = None  # Optional SessionConfig for session boundary detection
        self._session_boundary: tuple[ZoneInfo, ZoneInfo, int, int] | None = None
        self._last_session_id: int | None = None  # Track current session for boundary detection

        # Extracted orchestration components (Phase B1 alpha-reset)
        self._fill_engine = FillEngine(
            self,
            market=self._market_state,
            orders=self._order_state,
            executor=self._fill_executor,
        )
        self._fill_executor.fill_engine = self._fill_engine
        self._order_book = OrderBook(
            self,
            account=self.account,
            market=self._market_state,
            orders=self._order_state,
            risk=self._risk_state,
            fill_engine=self._fill_engine,
        )
        self._risk_engine = RiskEngine(
            self,
            account=self.account,
            market=self._market_state,
            risk=self._risk_state,
            fill_engine=self._fill_engine,
        )
        self._execution_engine = ExecutionEngine(
            self,
            account=self.account,
            market=self._market_state,
            orders=self._order_state,
            fill_engine=self._fill_engine,
        )
        self._portfolio_ledger = PortfolioLedger(
            self,
            account=self.account,
            market=self._market_state,
            orders=self._order_state,
        )

    @classmethod
    def from_config(
        cls,
        config: BacktestConfig,
        execution_limits: ExecutionLimits | None = None,
        market_impact_model: MarketImpactModel | None = None,
        contract_specs: dict[str, ContractSpec] | None = None,
        commission_model: CommissionModel | None = None,
        slippage_model: SlippageModel | None = None,
    ) -> Broker:
        """Create Broker from BacktestConfig.

        Config supplies the execution and account settings. Explicit native fee,
        impact and execution-limit models override their configured counterparts.

        Args:
            config: BacktestConfig with all behavioral settings
            execution_limits: Optional execution limits (not in config)
            market_impact_model: Optional market impact model (not in config)
            contract_specs: Optional contract specifications (not in config)
            commission_model: Explicit fee model overriding configured fee rates
            slippage_model: Explicit slippage model overriding configured rates

        Returns:
            Configured Broker instance

        Example:
            config = BacktestConfig.from_preset("backtrader")
            broker = Broker.from_config(config)
        """
        from .config import CommissionType, SlippageType
        from .models import (
            CombinedCommission,
            CumulativeVolumeShareSlippage,
            FixedSlippage,
            NoCommission,
            NoSlippage,
            PercentageCommission,
            PercentageSlippage,
            PerOrderCommission,
            PerOrderPerShareCommission,
            PerShareCommission,
            SpreadSlippage,
            TieredCommission,
            VolumeShareSlippage,
        )

        config._validate_for_execution()

        effective_commission_type = config.commission_type
        if effective_commission_type == CommissionType.NONE:
            if config.commission_per_share > 0:
                effective_commission_type = CommissionType.PER_SHARE
            elif config.commission_per_trade > 0:
                effective_commission_type = CommissionType.PER_TRADE
            elif config.commission_rate > 0:
                effective_commission_type = CommissionType.PERCENTAGE

        effective_slippage_type = config.slippage_type
        if effective_slippage_type == SlippageType.NONE:
            if config.slippage_spread > 0 or config.slippage_spread_by_asset:
                effective_slippage_type = SlippageType.SPREAD
            elif config.slippage_fixed > 0:
                effective_slippage_type = SlippageType.FIXED
            elif config.slippage_rate > 0:
                effective_slippage_type = SlippageType.PERCENTAGE

        # Build commission model from config
        explicit_commission = commission_model
        if explicit_commission is not None and not isinstance(explicit_commission, CommissionModel):
            raise TypeError("commission_model must implement the native CommissionModel protocol")
        commission_model = None
        if effective_commission_type == CommissionType.PERCENTAGE:
            commission_model = PercentageCommission(rate=config.commission_rate)
        elif effective_commission_type == CommissionType.PER_SHARE:
            commission_model = PerShareCommission(
                per_share=config.commission_per_share,
                minimum=config.commission_minimum,
            )
        elif effective_commission_type == CommissionType.PER_ORDER:
            commission_model = PerOrderCommission(
                per_share=config.commission_per_share,
                rate=config.commission_rate,
                per_trade=config.commission_per_trade,
                minimum=config.commission_minimum,
            )
        elif effective_commission_type == CommissionType.PER_ORDER_PER_SHARE:
            commission_model = PerOrderPerShareCommission(
                per_share=config.commission_per_share, minimum=config.commission_minimum
            )
        elif effective_commission_type == CommissionType.PER_TRADE:
            commission_model = CombinedCommission(fixed=config.commission_per_trade)
        elif effective_commission_type == CommissionType.TIERED:
            commission_model = TieredCommission(
                tiers=[(float("inf"), config.commission_rate)],
            )
        elif effective_commission_type == CommissionType.NONE:
            commission_model = NoCommission()

        explicit_slippage = slippage_model
        if explicit_slippage is not None and not isinstance(explicit_slippage, SlippageModel):
            raise TypeError("slippage_model must implement the native SlippageModel protocol")
        # Build slippage model from config
        slippage_model = None
        if effective_slippage_type == SlippageType.PERCENTAGE:
            slippage_model = PercentageSlippage(rate=config.slippage_rate)
        elif effective_slippage_type == SlippageType.FIXED:
            slippage_model = FixedSlippage(amount=config.slippage_fixed)
        elif effective_slippage_type == SlippageType.SPREAD:
            slippage_model = SpreadSlippage(
                spread=config.slippage_spread,
                asset_spreads=config.slippage_spread_by_asset,
                convention=config.slippage_spread_convention.value,
            )
        elif effective_slippage_type == SlippageType.VOLUME_BASED:
            slippage_model = VolumeShareSlippage(impact_factor=config.slippage_rate)
        elif effective_slippage_type == SlippageType.CUMULATIVE_VOLUME_SHARE:
            slippage_model = CumulativeVolumeShareSlippage(price_impact=config.slippage_rate)
        elif effective_slippage_type == SlippageType.NONE:
            slippage_model = NoSlippage()

        broker = cls(
            initial_cash=config.initial_cash,
            commission_model=explicit_commission
            if explicit_commission is not None
            else commission_model,
            slippage_model=explicit_slippage if explicit_slippage is not None else slippage_model,
            stop_slippage_rate=config.stop_slippage_rate,
            execution_mode=config.execution_mode,
            execution_price=config.execution_price,
            next_bar_execution_price=config.next_bar_execution_price,
            cancel_policy=config.cancel_policy,
            conditional_order_mode=config.conditional_order_mode,
            limit_slippage_policy=config.limit_slippage_policy,
            mark_price=config.mark_price,
            stop_fill_mode=config.stop_fill_mode,
            stop_level_basis=config.stop_level_basis,
            trail_hwm_source=config.trail_hwm_source,
            trail_include_entry_bar_extremes=config.trail_include_entry_bar_extremes,
            initial_hwm_source=config.initial_hwm_source,
            trail_stop_timing=config.trail_stop_timing,
            allow_short_selling=config.allow_short_selling,
            allow_leverage=config.allow_leverage,
            initial_margin=config.initial_margin,
            long_maintenance_margin=config.long_maintenance_margin,
            short_maintenance_margin=config.short_maintenance_margin,
            fixed_margin_schedule=config.fixed_margin_schedule,
            margin_pct_schedule=config.margin_pct_schedule,
            short_cash_policy=config.short_cash_policy,
            lock_notional_update_mode=config.lock_notional_update_mode,
            execution_limits=execution_limits,
            market_impact_model=market_impact_model,
            contract_specs=contract_specs,
            share_type=config.share_type,
            fill_ordering=config.fill_ordering,
            entry_order_priority=config.entry_order_priority,
            next_bar_submission_precheck=config.next_bar_submission_precheck,
            next_bar_simple_cash_check=config.next_bar_simple_cash_check,
            buying_power_reservation=config.buying_power_reservation,
            next_bar_queue_shadow_validation=config.next_bar_queue_shadow_validation,
            immediate_fill=config.immediate_fill,
            reject_on_insufficient_cash=config.reject_on_insufficient_cash,
            skip_cash_validation=config.skip_cash_validation,
            cash_buffer_pct=config.cash_buffer_pct,
            partial_fills_allowed=config.partial_fills_allowed,
            rebalance_headroom_pct=config.rebalance_headroom_pct,
            missing_price_policy=config.missing_price_policy,
            late_asset_policy=config.late_asset_policy,
            late_asset_min_bars=config.late_asset_min_bars,
            settlement_delay=config.settlement_delay,
            settlement_reduces_buying_power=config.settlement_reduces_buying_power,
        )
        if config.resolved_calendar is not None:
            from .sessions import SessionConfig

            broker._order_session_config = SessionConfig(
                calendar=config.resolved_calendar,
                timezone=config.resolved_timezone,
                session_start_time=config.resolved_session_start_time,
                data_frequency=config.resolved_data_frequency,
                timestamp_semantics=config.resolved_timestamp_semantics,
                bar_label=config.resolved_feed_spec.bar_label,
            )
        return broker

    # Phase 4.1: Make cash a property delegating to account to prevent state drift
    @property
    def cash(self) -> float:
        """Return the cash balance owned by the account ledger.

        The value can be negative for a configured margin account. Assignment is
        retained for compatibility and updates the same account ledger.
        """
        return self.account.cash

    @cash.setter
    def cash(self, value: float) -> None:
        """Set cash balance (delegates to AccountState)."""
        self._capture_lifecycle_mutation()
        self.account.cash = value

    def _configure_result_capture(self, *, mark_times: bool, after_fill: bool) -> None:
        if mark_times:
            self._market_state.last_price_times = {}
        if after_fill:
            self._execution_journal.fill_snapshots = []

    def _create_corporate_action_ledger(self, frame, manifest, config, timestamps):
        from .corporate_actions import CorporateActionLedger

        ledger = CorporateActionLedger(
            frame,
            manifest,
            config,
            self,
            timestamps,
            account=self.account,
            market=self._market_state,
            orders=self._order_state,
            journal=self._execution_journal,
        )
        self._execution_journal.corporate_receivable_snapshots = {}
        self._market_state.last_price_times = {}
        return ledger

    def _create_futures_ledger(self, events, timestamps):
        from .futures import FuturesLedger

        if self.account.futures_methods is None:
            if events is not None:
                raise ValueError("settlement_events require declared futures_variation instruments")
            return None
        return FuturesLedger(
            self, events, timestamps, account=self.account, journal=self._execution_journal
        )

    def _corporate_receivable_observations(self, account, metadata):
        snapshots = self._execution_journal.corporate_receivable_snapshots
        if snapshots is None:
            return None
        return [
            snapshots[(row[0], observation[2])]
            for row, observation in zip(
                account, metadata or [("bar", False, None)] * len(account), strict=True
            )
        ]

    def _portfolio_snapshot(
        self, *, include_holdings: bool, observation_key: tuple[datetime, int] | None = None
    ):
        state, holdings, accounting = self._portfolio_ledger.snapshot(
            include_holdings=include_holdings
        )
        if observation_key is not None and accounting is not None:
            snapshots = self._execution_journal.accounting_snapshots
            assert snapshots is not None
            snapshots[observation_key] = accounting
        return state, holdings

    def _accounting_observations(self, account, metadata):
        snapshots = self._execution_journal.accounting_snapshots
        if snapshots is None:
            return None
        return [
            snapshots[(row[0], observation[2])]
            for row, observation in zip(
                account, metadata or [("bar", False, None)] * len(account), strict=True
            )
        ]

    def _observe_portfolio(self, timestamp: datetime, observation: int, *, include_holdings: bool):
        account, holdings, accounting = self._portfolio_ledger.snapshot(
            include_holdings=include_holdings
        )
        if accounting is not None:
            snapshots = self._execution_journal.accounting_snapshots
            assert snapshots is not None
            snapshots[(timestamp, None)] = accounting
        receivables = self._execution_journal.corporate_receivable_snapshots
        if receivables is not None:
            corporate = self.account.corporate
            assert corporate is not None
            receivables[(timestamp, None)] = corporate.receivable_value
        recorded = self._execution_journal.recorded_values
        if recorded is not None:
            rows = self._execution_journal.recorded_rows
            assert rows is not None
            rows.extend((timestamp, observation, name, recorded[name]) for name in sorted(recorded))
        return account, holdings

    def _observed_fill_accounts(self):
        return tuple(self._execution_journal.fill_snapshots or ())

    def _recorded_variables(self):
        rows = self._execution_journal.recorded_rows
        return list(rows) if rows is not None else None

    def _position_mark(self, asset: str, position: Position):
        return self._portfolio_ledger.position_mark(asset, position)

    def record(self, **values: Any) -> None:
        """Record JSON-compatible strategy values, carrying them to later bar observations.

        Values live outside authoritative cash/return fields. Unsupported objects
        and reserved artifact tags fail before any recorded value changes.
        """
        import json

        import numpy as np
        import polars as pl

        from .result import _NONFINITE_FLOAT_KEY, ArtifactWriteError, _serialize_metric_value

        def validate(value: Any) -> None:
            if isinstance(value, dict):
                if _NONFINITE_FLOAT_KEY in value:
                    raise ValueError("record values cannot contain reserved artifact tags")
                for nested in value.values():
                    validate(nested)
            elif isinstance(value, (list, tuple)):
                for nested in value:
                    validate(nested)
            elif isinstance(value, (np.ndarray, np.generic)):
                validate(value.tolist())
            elif isinstance(value, pl.Series):
                validate(value.to_list())

        encoded = {}
        for name, value in values.items():
            if not name:
                raise ValueError("record names must be nonempty")
            validate(value)
            try:
                encoded[name] = json.dumps(
                    _serialize_metric_value(value, path=f"record[{name!r}]"),
                    allow_nan=False,
                    sort_keys=True,
                )
            except (ArtifactWriteError, TypeError, ValueError) as exc:
                raise ValueError(f"record value {name!r} is not serializable") from exc
        if not encoded:
            return
        self._capture_lifecycle_mutation()
        if self._execution_journal.recorded_values is None:
            self._execution_journal.recorded_values = {}
            self._execution_journal.recorded_rows = []
        self._execution_journal.recorded_values.update(encoded)

    def _apply_capital_events(self, events: list[CapitalEvent]) -> list[CapitalChange]:
        missing = [
            asset
            for asset, position in self.positions.items()
            if self.get_mark_price(asset, quantity=position.quantity) is None
        ]
        if missing:
            raise ValueError(
                "capital change requires a current mark for held assets: " + ", ".join(missing)
            )
        nav = self.get_account_value()
        cash = self.cash
        changes = []
        for event in events:
            delta = event.value if event.kind == "delta" else event.value - nav
            new_cash = cash + delta
            new_nav = nav + delta
            if not isfinite(new_cash) or not isfinite(new_nav) or new_nav < 0:
                raise ValueError("capital change would make cash/NAV invalid")
            if not self.allow_leverage and new_cash < 0:
                raise ValueError("capital withdrawal exceeds available cash")
            changes.append(
                CapitalChange(
                    event.timestamp, event.event_id, event.kind, event.value, delta, nav, new_nav
                )
            )
            cash, nav = new_cash, new_nav
        delta = cash - self.cash
        free_cash = self.account._lock_notional_free_cash + delta
        if not isfinite(free_cash):
            raise ValueError("capital change would make available cash nonfinite")
        if delta:
            self.cash = cash
            self.account._lock_notional_free_cash = free_cash
        return changes

    def _apply_funding(self, events: list[FundingEvent]) -> list[FundingPayment]:
        """Apply one timestamp's validated funding events before any fills at that time."""
        payments: list[FundingPayment] = []
        for event in events:
            position = self.positions.get(event.asset)
            quantity = position.quantity if position is not None else 0.0
            multiplier = (
                position.multiplier if position is not None else self.get_multiplier(event.asset)
            )
            mark_price = self.get_last_price(event.asset) if position is not None else None
            if quantity == 0.0:
                cash_delta = 0.0
            elif event.rate is not None:
                if mark_price is None or not isfinite(mark_price) or mark_price <= 0:
                    raise ValueError(f"funding mark is unavailable for {event.asset}")
                cash_delta = -quantity * mark_price * multiplier * event.rate
            else:
                assert event.amount_per_unit is not None
                cash_delta = -quantity * multiplier * event.amount_per_unit
            if not isfinite(cash_delta):
                raise ValueError(f"funding cash flow is nonfinite for {event.asset}")
            payments.append(
                FundingPayment(
                    timestamp=event.timestamp,
                    asset=event.asset,
                    quantity=quantity,
                    mark_price=mark_price,
                    multiplier=multiplier,
                    rate=event.rate,
                    amount_per_unit=event.amount_per_unit,
                    cash_delta=cash_delta,
                )
            )
        total = sum(payment.cash_delta for payment in payments)
        new_cash = self.cash + total
        new_free_cash = self.account._lock_notional_free_cash + total
        if not isfinite(new_cash) or not isfinite(new_free_cash):
            raise ValueError("funding would make the cash ledger nonfinite")
        if total:
            self.cash = new_cash
            self.account._lock_notional_free_cash = new_free_cash
        return payments

    @property
    def positions(self) -> dict[str, Position]:
        """Return the open-position ledger owned by AccountState."""
        return self.account.positions

    @positions.setter
    def positions(self, value: dict[str, Position]) -> None:
        self._reject_lifecycle_collection_replacement("positions")
        self.account.positions = value

    @property
    def orders(self) -> list[Order]:
        """Return the complete order history owned by OrderState."""
        return self._order_state.orders

    @orders.setter
    def orders(self, value: list[Order]) -> None:
        self._reject_lifecycle_collection_replacement("orders")
        self._order_state.orders = value

    @property
    def pending_orders(self) -> list[Order]:
        """Return the pending-order collection owned by OrderState."""
        return self._order_state.pending

    @pending_orders.setter
    def pending_orders(self, value: list[Order]) -> None:
        self._reject_lifecycle_collection_replacement("pending_orders")
        self._order_state.pending = value

    @property
    def fills(self) -> list[Fill]:
        """Return the fill journal owned by ExecutionJournal."""
        return self._execution_journal.fills

    @fills.setter
    def fills(self, value: list[Fill]) -> None:
        self._reject_lifecycle_collection_replacement("fills")
        self._execution_journal.fills = value

    @property
    def trades(self) -> list[Trade]:
        """Return the trade journal owned by ExecutionJournal."""
        return self._execution_journal.trades

    @trades.setter
    def trades(self, value: list[Trade]) -> None:
        self._reject_lifecycle_collection_replacement("trades")
        self._execution_journal.trades = value

    def _reject_lifecycle_collection_replacement(self, name: str) -> None:
        if self._lifecycle_transaction is not None:
            raise RuntimeError(
                f"direct Broker.{name} assignment is not allowed during strategy callbacks"
            )

    @property
    def _bar_index(self) -> int:
        return self._market_state.bar_index

    @_bar_index.setter
    def _bar_index(self, value: int) -> None:
        self._market_state.bar_index = value

    @property
    def _current_time(self) -> datetime | None:
        return self._market_state.time

    @_current_time.setter
    def _current_time(self, value: datetime | None) -> None:
        self._market_state.time = value

    @property
    def _current_prices(self) -> dict[str, float]:
        return self._market_state.prices

    @_current_prices.setter
    def _current_prices(self, value: dict[str, float]) -> None:
        self._market_state.prices = value

    @property
    def _current_opens(self) -> dict[str, float]:
        return self._market_state.opens

    @_current_opens.setter
    def _current_opens(self, value: dict[str, float]) -> None:
        self._market_state.opens = value

    @property
    def _current_highs(self) -> dict[str, float]:
        return self._market_state.highs

    @_current_highs.setter
    def _current_highs(self, value: dict[str, float]) -> None:
        self._market_state.highs = value

    @property
    def _current_lows(self) -> dict[str, float]:
        return self._market_state.lows

    @_current_lows.setter
    def _current_lows(self, value: dict[str, float]) -> None:
        self._market_state.lows = value

    @property
    def _current_closes(self) -> dict[str, float]:
        return self._market_state.closes

    @_current_closes.setter
    def _current_closes(self, value: dict[str, float]) -> None:
        self._market_state.closes = value

    @property
    def _current_volumes(self) -> dict[str, float]:
        return self._market_state.volumes

    @_current_volumes.setter
    def _current_volumes(self, value: dict[str, float]) -> None:
        self._market_state.volumes = value

    @property
    def _current_vwaps(self) -> dict[str, float]:
        return self._market_state.vwaps

    @_current_vwaps.setter
    def _current_vwaps(self, value: dict[str, float]) -> None:
        self._market_state.vwaps = value

    @property
    def _current_bids(self) -> dict[str, float]:
        return self._market_state.bids

    @_current_bids.setter
    def _current_bids(self, value: dict[str, float]) -> None:
        self._market_state.bids = value

    @property
    def _current_asks(self) -> dict[str, float]:
        return self._market_state.asks

    @_current_asks.setter
    def _current_asks(self, value: dict[str, float]) -> None:
        self._market_state.asks = value

    @property
    def _current_mids(self) -> dict[str, float]:
        return self._market_state.mids

    @_current_mids.setter
    def _current_mids(self, value: dict[str, float]) -> None:
        self._market_state.mids = value

    @property
    def _current_bid_sizes(self) -> dict[str, float]:
        return self._market_state.bid_sizes

    @_current_bid_sizes.setter
    def _current_bid_sizes(self, value: dict[str, float]) -> None:
        self._market_state.bid_sizes = value

    @property
    def _current_ask_sizes(self) -> dict[str, float]:
        return self._market_state.ask_sizes

    @_current_ask_sizes.setter
    def _current_ask_sizes(self, value: dict[str, float]) -> None:
        self._market_state.ask_sizes = value

    @property
    def _current_signals(self) -> dict[str, dict[str, float]]:
        return self._market_state.signals

    @_current_signals.setter
    def _current_signals(self, value: dict[str, dict[str, float]]) -> None:
        self._market_state.signals = value

    @property
    def _last_prices(self) -> dict[str, float]:
        return self._market_state.last_prices

    @_last_prices.setter
    def _last_prices(self, value: dict[str, float]) -> None:
        self._market_state.last_prices = value

    @property
    def _asset_bars_seen(self) -> dict[str, int]:
        return self._market_state.asset_bars_seen

    @_asset_bars_seen.setter
    def _asset_bars_seen(self, value: dict[str, int]) -> None:
        self._market_state.asset_bars_seen = value

    @property
    def _order_counter(self) -> int:
        return self._order_state.counter

    @_order_counter.setter
    def _order_counter(self, value: int) -> None:
        self._order_state.counter = value

    @property
    def _orders_this_bar(self) -> list[Order]:
        return self._order_state.current_bar

    @_orders_this_bar.setter
    def _orders_this_bar(self, value: list[Order]) -> None:
        self._order_state.current_bar = value

    @property
    def _orders_this_bar_ids(self) -> set[str]:
        return self._order_state.current_bar_ids

    @_orders_this_bar_ids.setter
    def _orders_this_bar_ids(self, value: set[str]) -> None:
        self._order_state.current_bar_ids = value

    @property
    def _partial_orders(self) -> dict[str, float]:
        return self._order_state.partial_quantities

    @_partial_orders.setter
    def _partial_orders(self, value: dict[str, float]) -> None:
        self._order_state.partial_quantities = value

    @property
    def _filled_this_bar(self) -> set[str]:
        return self._order_state.filled_this_bar

    @_filled_this_bar.setter
    def _filled_this_bar(self, value: set[str]) -> None:
        self._order_state.filled_this_bar = value

    @property
    def _position_rules(self) -> Any:
        return self._risk_state.position_rules

    @_position_rules.setter
    def _position_rules(self, value: Any) -> None:
        self._risk_state.position_rules = value

    @property
    def _position_rules_by_asset(self) -> dict[str, Any]:
        return self._risk_state.position_rules_by_asset

    @_position_rules_by_asset.setter
    def _position_rules_by_asset(self, value: dict[str, Any]) -> None:
        self._risk_state.position_rules_by_asset = value

    @property
    def _pending_exits(self) -> dict[str, dict[str, Any]]:
        return self._risk_state.pending_exits

    @_pending_exits.setter
    def _pending_exits(self, value: dict[str, dict[str, Any]]) -> None:
        self._risk_state.pending_exits = value

    @property
    def _stop_exits_this_bar(self) -> set[str]:
        return self._risk_state.stop_exits_this_bar

    @_stop_exits_this_bar.setter
    def _stop_exits_this_bar(self, value: set[str]) -> None:
        self._risk_state.stop_exits_this_bar = value

    @property
    def _positions_created_this_bar(self) -> set[str]:
        return self._risk_state.positions_created_this_bar

    @_positions_created_this_bar.setter
    def _positions_created_this_bar(self, value: set[str]) -> None:
        self._risk_state.positions_created_this_bar = value

    def _capture_lifecycle_mutation(self, **scope: Any) -> None:
        transaction = self._lifecycle_transaction
        if transaction is not None:
            transaction.capture(**scope)

    def _snapshot_lifecycle_state(self, **scope: Any) -> dict[str, Any]:
        state = {
            "account_state": {
                key: value if key == "policy" else copy.deepcopy(value)
                for key, value in self.account.__dict__.items()
                if key != "positions"
            },
            "original_position_keys": set(self.account.positions),
            "positions": {},
            "all_positions": False,
            "risk_state": {
                "pending_exits": copy.deepcopy(self._risk_state.pending_exits),
                "stop_exits_this_bar": set(self._risk_state.stop_exits_this_bar),
                "positions_created_this_bar": set(self._risk_state.positions_created_this_bar),
            },
            "risk_rules": None,
            "orders_length": len(self.orders),
            "pending_orders": tuple(self.pending_orders),
            "pending_order_state": {},
            "order_counter": self._order_state.counter,
            "partial_quantities": copy.deepcopy(self._order_state.partial_quantities),
            "filled_this_bar": set(self._order_state.filled_this_bar),
            "volume_consumed_by_asset": dict(self._order_state.volume_consumed_by_asset),
            "control_counts": dict(self._order_state.control_counts),
            "trading_controls": tuple(self._trading_controls),
            "account_controls": tuple(self._account_controls),
            "account_control_sessions": dict(self._account_control_sessions),
            "orders_this_bar": tuple(self._order_state.current_bar),
            "orders_this_bar_ids": set(self._order_state.current_bar_ids),
            "fills_length": len(self._execution_journal.fills),
            "recorded_values": dict(self._execution_journal.recorded_values)
            if self._execution_journal.recorded_values is not None
            else None,
            "recorded_length": len(self._execution_journal.recorded_rows or []),
            "trades_length": len(self._execution_journal.trades),
            "fill_snapshots_length": len(self._execution_journal.fill_snapshots or []),
            "futures_submission_state": self._order_book.snapshot_submission_state()
            if self.account.futures_methods is not None
            else None,
            "futures_settlements_length": len(self._execution_journal.futures_settlements or []),
            "futures_roll_intents_length": len(self._execution_journal.futures_roll_intents or []),
            "futures_roll_intents_enabled": self._execution_journal.futures_roll_intents
            is not None,
            "accounting_snapshots": dict(self._execution_journal.accounting_snapshots)
            if self._execution_journal.accounting_snapshots is not None
            else None,
            "completed_entitlements_length": len(
                self._execution_journal.completed_corporate_entitlements or []
            ),
            "corporate_receivable_snapshots": dict(
                self._execution_journal.corporate_receivable_snapshots
            )
            if self._execution_journal.corporate_receivable_snapshots is not None
            else None,
            "rebalance_counter": self._rebalance_counter,
            "original_asset_stats_keys": set(self._asset_stats),
            "asset_stats": {},
            "all_asset_stats": False,
            "stats_config": copy.deepcopy(self._stats_config),
            "session_config": self._session_config,
            "session_boundary": self._session_boundary,
            "last_session_id": self._last_session_id,
            "target_intent_state": None,
        }
        self._extend_lifecycle_state(state, **scope)
        return state

    def _extend_lifecycle_state(
        self,
        state: dict[str, Any],
        *,
        asset: str | None = None,
        all_positions: bool = False,
        order_id: str | None = None,
        all_pending_orders: bool = False,
        risk_rules: bool = False,
        all_asset_stats: bool = False,
        target_intents: bool = False,
    ) -> None:
        assets = state["original_position_keys"] if all_positions else ({asset} if asset else ())
        for asset_name in assets:
            if asset_name not in state["positions"]:
                state["positions"][asset_name] = copy.deepcopy(
                    self.account.positions.get(asset_name)
                )
        state["all_positions"] = state["all_positions"] or all_positions

        order_ids = (
            {order.order_id for order in state["pending_orders"]}
            if all_pending_orders
            else ({order_id} if order_id else set())
        )
        for order in state["pending_orders"]:
            if order.order_id in order_ids and id(order) not in state["pending_order_state"]:
                state["pending_order_state"][id(order)] = copy.deepcopy(vars(order))

        if risk_rules and state["risk_rules"] is None:
            state["risk_rules"] = (
                copy.deepcopy(self._risk_state.position_rules),
                copy.deepcopy(self._risk_state.position_rules_by_asset),
            )

        stats_assets = (
            state["original_asset_stats_keys"] if all_asset_stats else ({asset} if asset else ())
        )
        for asset_name in stats_assets:
            if asset_name not in state["asset_stats"]:
                state["asset_stats"][asset_name] = _snapshot_asset_stats(
                    self._asset_stats.get(asset_name)
                )
        state["all_asset_stats"] = state["all_asset_stats"] or all_asset_stats

        if (
            target_intents
            and state["target_intent_state"] is None
            and self._preopen_target_manager is not None
        ):
            state["target_intent_state"] = self._preopen_target_manager.capture_transaction_state()

    def _restore_lifecycle_state(self, state: dict[str, Any]) -> None:
        if len(self._order_state.orders) < state["orders_length"]:
            raise RuntimeError("order history was shortened during lifecycle dispatch")
        if len(self._execution_journal.fills) < state["fills_length"]:
            raise RuntimeError("fill history was shortened during lifecycle dispatch")
        if len(self._execution_journal.trades) < state["trades_length"]:
            raise RuntimeError("trade history was shortened during lifecycle dispatch")

        positions = self.account.positions
        if state["all_positions"]:
            positions.clear()
        for asset, position in state["positions"].items():
            if position is None:
                positions.pop(asset, None)
            else:
                positions[asset] = position
        self.account.__dict__.clear()
        self.account.__dict__.update({**state["account_state"], "positions": positions})

        if state["risk_rules"] is not None:
            self._risk_state.position_rules, self._risk_state.position_rules_by_asset = state[
                "risk_rules"
            ]
        self._risk_state.pending_exits = state["risk_state"]["pending_exits"]
        self._risk_state.stop_exits_this_bar = state["risk_state"]["stop_exits_this_bar"]
        self._risk_state.positions_created_this_bar = state["risk_state"][
            "positions_created_this_bar"
        ]

        for order in state["pending_orders"]:
            order_state = state["pending_order_state"].get(id(order))
            if order_state is not None:
                order.__dict__.clear()
                order.__dict__.update(copy.deepcopy(order_state))
        del self._order_state.orders[state["orders_length"] :]
        self._order_state.pending[:] = state["pending_orders"]
        self._order_state.bracket_assets = OrderState.pending_bracket_assets(
            self._order_state.pending
        )
        self._order_state.counter = state["order_counter"]
        self._order_state.partial_quantities.clear()
        self._order_state.partial_quantities.update(state["partial_quantities"])
        self._order_state.filled_this_bar.clear()
        self._order_state.filled_this_bar.update(state["filled_this_bar"])
        self._order_state.volume_consumed_by_asset.clear()
        self._order_state.volume_consumed_by_asset.update(state["volume_consumed_by_asset"])
        self._order_state.control_counts.clear()
        self._order_state.control_counts.update(state["control_counts"])
        self._trading_controls[:] = state["trading_controls"]
        self._account_controls[:] = state["account_controls"]
        self._account_control_sessions = dict(state["account_control_sessions"])
        self._order_state.current_bar[:] = state["orders_this_bar"]
        self._order_state.current_bar_ids.clear()
        self._order_state.current_bar_ids.update(state["orders_this_bar_ids"])
        self._execution_journal.recorded_values = state["recorded_values"]
        if state["recorded_values"] is None:
            self._execution_journal.recorded_rows = None
        elif self._execution_journal.recorded_rows is not None:
            del self._execution_journal.recorded_rows[state["recorded_length"] :]
        del self._execution_journal.fills[state["fills_length"] :]
        del self._execution_journal.trades[state["trades_length"] :]
        if self._execution_journal.completed_corporate_entitlements is not None:
            del self._execution_journal.completed_corporate_entitlements[
                state["completed_entitlements_length"] :
            ]
        self._execution_journal.corporate_receivable_snapshots = state[
            "corporate_receivable_snapshots"
        ]
        if self._execution_journal.fill_snapshots is not None:
            del self._execution_journal.fill_snapshots[state["fill_snapshots_length"] :]
        if self._execution_journal.futures_settlements is not None:
            del self._execution_journal.futures_settlements[state["futures_settlements_length"] :]
        self._execution_journal.accounting_snapshots = state["accounting_snapshots"]
        if not state["futures_roll_intents_enabled"]:
            self._execution_journal.futures_roll_intents = None
        elif self._execution_journal.futures_roll_intents is not None:
            del self._execution_journal.futures_roll_intents[state["futures_roll_intents_length"] :]
        if state["futures_submission_state"] is not None:
            self._order_book.restore_submission_state(state["futures_submission_state"])

        self._rebalance_counter = state["rebalance_counter"]
        if state["all_asset_stats"]:
            self._asset_stats.clear()
        for asset, stats in state["asset_stats"].items():
            if stats is None:
                self._asset_stats.pop(asset, None)
            else:
                self._asset_stats[asset] = stats
        self._stats_config = state["stats_config"]
        self._session_config = state["session_config"]
        self._session_boundary = state["session_boundary"]
        self._last_session_id = state["last_session_id"]
        target_intent_state = state["target_intent_state"]
        if target_intent_state is not None and self._preopen_target_manager is not None:
            self._preopen_target_manager.restore_transaction_state(target_intent_state)

    @contextmanager
    def _scheduled_callback_clock(
        self,
        timestamp: datetime,
        *,
        session_date: date | None = None,
        session_open: datetime | None = None,
        has_price_event: bool = True,
    ) -> Iterator[None]:
        previous = self._market_state.time
        previous_session = self._scheduled_session_date
        previous_open = self._scheduled_session_open
        previous_price_event = self._scheduled_price_event
        self._scheduled_price_event = has_price_event
        self._market_state.time = timestamp
        self._scheduled_session_date = session_date
        self._scheduled_session_open = session_open
        try:
            self._expire_session_orders(timestamp, after_event=False)
            yield
        finally:
            self._market_state.time = previous
            self._scheduled_session_date = previous_session
            self._scheduled_session_open = previous_open
            self._scheduled_price_event = previous_price_event

    def _preopen_order_eligibility(self) -> tuple[datetime | None, bool]:
        if self._scheduled_session_open is None:
            return None, True
        from ml4t.specs import LifecyclePhase

        from .sessions import _is_right_labeled_bar

        if self._active_lifecycle_phase is not LifecyclePhase.PRE_OPEN:
            return None, True
        clock = self._order_session_config or self._session_config
        inclusive = clock is None or not _is_right_labeled_bar(
            clock.timestamp_semantics, clock.bar_label
        )
        return self._scheduled_session_open, inclusive

    @property
    def allows_price_execution(self) -> bool:
        """Whether the current callback scope permits fills on observed prices."""
        return self._scheduled_price_event

    def _set_observed_high_low_reader(
        self, reader: Callable[[str], tuple[float | None, float | None]] | None
    ) -> None:
        self._market_state.observed_high_low = reader

    def _may_fill_immediately(self) -> bool:
        from ml4t.specs import LifecyclePhase

        return (
            self.allows_price_execution
            and self._active_lifecycle_phase is not LifecyclePhase.PRE_OPEN
        )

    def _begin_lifecycle_dispatch(
        self,
        phase: LifecyclePhase,
        transaction: Any,
    ) -> LifecyclePhase | None:
        if self._lifecycle_transaction is not None:
            raise RuntimeError("nested lifecycle dispatch is not supported")
        previous_phase = self._active_lifecycle_phase
        self._lifecycle_transaction = transaction
        self._active_lifecycle_phase = phase
        return previous_phase

    def _end_lifecycle_dispatch(self, previous_phase: LifecyclePhase | None) -> None:
        self._active_lifecycle_phase = previous_phase
        self._lifecycle_transaction = None

    def _create_preopen_target_manager(
        self,
        policy: ExecutionPolicy,
        lifecycle_version: LifecycleVersion,
        *,
        calendar: str | None,
        timezone: str | None = None,
        session_start_time: str | None = None,
        data_frequency: Any | None = None,
        timestamp_semantics: Any | None = None,
    ) -> PreOpenTargetManager:
        from .preopen import PreOpenTargetManager

        manager = PreOpenTargetManager(
            self,
            policy,
            lifecycle_version,
            account=self.account,
            market=self._market_state,
            ledger=self._portfolio_ledger,
            catalog={
                asset: spec.binding
                for asset, spec in self._contract_specs.items()
                if spec.binding is not None
            },
            quote_cost=self._fill_executor.quote_opening_cost,
            calendar=calendar,
            timezone=timezone,
            session_start_time=session_start_time,
            data_frequency=data_frequency,
            timestamp_semantics=timestamp_semantics,
        )
        self._preopen_target_manager = manager
        return manager

    def _register_completion_validator(
        self,
        owner: object,
        validator: Callable[[int], None],
    ) -> None:
        self._completion_validators.setdefault(id(owner), validator)

    def _validate_completed_run(self, market_event_count: int) -> None:
        missing = [
            session for session, checked in self._account_control_sessions.items() if not checked
        ]
        if missing:
            raise ValueError(f"Session account controls require a close observation for {missing}")
        for validator in tuple(self._completion_validators.values()):
            validator(market_event_count)

    def get_contract_spec(self, asset: str) -> ContractSpec | None:
        """Return a detached contract specification, or None when absent."""
        spec = self._contract_specs.get(asset)
        return copy.deepcopy(spec) if spec is not None else None

    def _get_contract_currency(self, asset: str) -> str | None:
        spec = self._contract_specs.get(asset)
        return spec.currency if spec is not None else None

    def get_multiplier(self, asset: str) -> float:
        """Get contract multiplier for an asset (1.0 for equities)."""
        spec = self._contract_specs.get(asset)
        return _validated_multiplier(spec.multiplier) if spec is not None else 1.0

    def _next_rebalance_id(self) -> str:
        self._capture_lifecycle_mutation()
        self._rebalance_counter += 1
        return f"rebalance-{self._rebalance_counter}"

    def get_quote_mid(self, asset: str) -> float | None:
        """Return explicit quote midpoint or derive it from bid/ask."""
        mid = self._current_mids.get(asset)
        if mid is not None:
            return mid
        bid = self._current_bids.get(asset)
        ask = self._current_asks.get(asset)
        if bid is not None and ask is not None:
            return (bid + ask) / 2.0
        return None

    def get_price_for_source(
        self,
        source: ExecutionPrice,
        asset: str,
        *,
        side: OrderSide | None = None,
        quantity: float | None = None,
        use_open: bool = False,
    ) -> float | None:
        """Resolve a configured price source with sensible OHLCV fallbacks."""
        if (
            use_open
            and self.execution_mode == ExecutionMode.NEXT_BAR
            and source
            not in {
                ExecutionPrice.BID,
                ExecutionPrice.ASK,
                ExecutionPrice.QUOTE_MID,
                ExecutionPrice.QUOTE_SIDE,
                # VWAP is already a whole-bar price, so the open short-circuit must not
                # override it. While VWAP was absent from this set the branch below was
                # unreachable under NEXT_BAR, and every VWAP fill silently returned the
                # open - the assumption a caller chooses VWAP specifically to avoid.
                ExecutionPrice.VWAP,
            }
        ):
            return self._current_opens.get(asset, self._current_prices.get(asset))

        if source == ExecutionPrice.PRICE:
            return self._current_prices.get(asset, self._current_closes.get(asset))
        if source == ExecutionPrice.CLOSE:
            return self._current_closes.get(asset, self._current_prices.get(asset))
        if source == ExecutionPrice.OPEN:
            return self._current_opens.get(asset, self._current_prices.get(asset))
        if source == ExecutionPrice.MID:
            high = self._current_highs.get(asset)
            low = self._current_lows.get(asset)
            if high is not None and low is not None:
                return (high + low) / 2.0
            return self._current_prices.get(asset, self._current_closes.get(asset))
        if source == ExecutionPrice.VWAP:
            # None, not a fallback and not a raise. A bar in which nothing traded has no
            # volume-weighted price, and that is an ordinary market state rather than an
            # error: callers already treat None as "this asset cannot be priced on this
            # bar" and skip it, which leaves the order unfilled and the prior position
            # standing - what happens to a real order resting in a bar with no prints.
            # Substituting the close would invent a price from a stale carried print.
            # A feed that declares no VWAP column at all is a different thing entirely,
            # and Engine rejects that configuration before the first bar.
            return self._current_vwaps.get(asset)
        if source == ExecutionPrice.BID:
            return self._current_bids.get(asset, self._current_prices.get(asset))
        if source == ExecutionPrice.ASK:
            return self._current_asks.get(asset, self._current_prices.get(asset))
        if source == ExecutionPrice.QUOTE_MID:
            return self.get_quote_mid(asset) or self._current_prices.get(asset)
        if source == ExecutionPrice.QUOTE_SIDE:
            if side is None and quantity is not None:
                side = OrderSide.BUY if quantity > 0 else OrderSide.SELL
            if side == OrderSide.BUY:
                return self._current_asks.get(
                    asset,
                    self._current_opens.get(asset) if use_open else self._current_prices.get(asset),
                )
            if side == OrderSide.SELL:
                return self._current_bids.get(
                    asset,
                    self._current_opens.get(asset) if use_open else self._current_prices.get(asset),
                )
            return self.get_quote_mid(asset) or self._current_prices.get(asset)
        return self._current_prices.get(asset, self._current_closes.get(asset))

    def get_last_price(self, asset: str) -> float | None:
        """Return the most recent positive reference price observed for an asset."""
        return self._last_prices.get(asset)

    def get_mark_price(
        self,
        asset: str,
        *,
        quantity: float | None = None,
        use_open: bool = False,
    ) -> float | None:
        """Resolve a finite configured mark, returning None when unavailable."""
        corporate = self.account.corporate
        if corporate is not None:
            adjusted = corporate.marks.get(asset)
            if adjusted is not None:
                return adjusted[0 if quantity is not None and quantity > 0 else 1]
        mark_side = None
        if self.mark_price == ExecutionPrice.QUOTE_SIDE and quantity is not None:
            mark_side = OrderSide.SELL if quantity > 0 else OrderSide.BUY
        price = self.get_price_for_source(
            self.mark_price,
            asset,
            side=mark_side,
            quantity=quantity,
            use_open=use_open,
        )
        return price if price is not None and isfinite(price) else None

    def get_available_size(self, asset: str, side: OrderSide | None = None) -> float | None:
        """Return side-aware quote size when available, otherwise bar volume."""
        if side == OrderSide.BUY:
            return self._current_ask_sizes.get(asset, self._current_volumes.get(asset))
        if side == OrderSide.SELL:
            return self._current_bid_sizes.get(asset, self._current_volumes.get(asset))
        return self._current_volumes.get(asset)

    def get_quote_context(
        self, asset: str, side: OrderSide | None = None
    ) -> dict[str, float | None]:
        """Return quote context for fills and trade summaries."""
        bid = self._current_bids.get(asset)
        ask = self._current_asks.get(asset)
        quote_mid = self.get_quote_mid(asset)
        spread = ask - bid if bid is not None and ask is not None else None
        return {
            "reference_price": self._current_prices.get(asset),
            "quote_mid_price": quote_mid,
            "bid_price": bid,
            "ask_price": ask,
            "spread": spread,
            "bid_size": self._current_bid_sizes.get(asset),
            "ask_size": self._current_ask_sizes.get(asset),
            "available_size": self.get_available_size(asset, side),
        }

    def mark_account_positions(self, use_open: bool = False) -> None:
        """Synchronize account position marks using configured price semantics."""
        self._capture_lifecycle_mutation(all_positions=True)
        for asset, position in self.account.positions.items():
            mark_price = self.get_mark_price(asset, quantity=position.quantity, use_open=use_open)
            if mark_price is not None:
                position.current_price = mark_price

    # === Trading Statistics ===

    def configure_stats(
        self,
        recent_window_size: int | None = None,
        track_session_stats: bool | None = None,
        enabled: bool | None = None,
        config: StatsConfig | None = None,
    ) -> None:
        """Configure trading statistics tracking.

        Can either pass individual parameters or a StatsConfig object.
        Individual parameters override config values if both are provided.

        Args:
            recent_window_size: Number of recent trades to track (default 50)
            track_session_stats: Whether to track per-session statistics
            enabled: Whether stats tracking is enabled
            config: StatsConfig object (alternative to individual params)

        Example:
            # Using individual parameters
            broker.configure_stats(recent_window_size=100)

            # Using StatsConfig
            broker.configure_stats(config=StatsConfig(
                recent_window_size=100,
                track_session_stats=True,
            ))
        """
        self._capture_lifecycle_mutation(all_asset_stats=True)
        if config is not None:
            self._stats_config = config
        else:
            self._stats_config = StatsConfig()

        # Override with individual parameters if provided
        if recent_window_size is not None:
            self._stats_config.recent_window_size = recent_window_size
        if track_session_stats is not None:
            self._stats_config.track_session_stats = track_session_stats
        if enabled is not None:
            self._stats_config.enabled = enabled

        # Update existing stats deques to new window size
        new_size = self._stats_config.recent_window_size
        for stats in self._asset_stats.values():
            if stats.recent_pnls.maxlen != new_size:
                # Create new deque with updated maxlen, preserving recent data
                old_pnls = list(stats.recent_pnls)
                stats.recent_pnls = deque(old_pnls[-new_size:], maxlen=new_size)
                # Recalculate recent_wins from preserved data
                stats.recent_wins = sum(1 for pnl in stats.recent_pnls if pnl > 0)

    def get_asset_stats(self, asset: str) -> AssetTradingStats:
        """Get trading statistics for an asset.

        Returns the AssetTradingStats object for the given asset, creating
        one if it doesn't exist. Stats are automatically updated when
        positions are closed or scaled down.

        Args:
            asset: Asset symbol (e.g., "BTC", "AAPL")

        Returns:
            AssetTradingStats object with all-time and recent statistics

        Example:
            stats = broker.get_asset_stats("BTC")

            # Check recent performance
            if stats.recent_win_rate > 0.6:
                # Increase position size when winning
                size = base_size * 1.5
            elif stats.recent_win_rate < 0.4:
                # Reduce size when losing
                size = base_size * 0.5

            # Check session performance (intraday)
            if stats.session_trades > 3 and stats.session_win_rate < 0.25:
                # Stop trading this asset for today
                return
        """
        if asset not in self._asset_stats:
            self._capture_lifecycle_mutation(asset=asset)
            self._asset_stats[asset] = AssetTradingStats(
                recent_pnls=deque(maxlen=self._stats_config.recent_window_size)
            )
        return self._asset_stats[asset]

    def _record_pnl_event(
        self,
        asset: str,
        pnl: float,
    ) -> None:
        """Record a P&L realization event (internal use).

        Called by FillExecutor when a position is closed or scaled down.
        Updates the AssetTradingStats for the asset.

        Args:
            asset: Asset symbol
            pnl: Realized P&L from the exit
        """
        if not self._stats_config.enabled:
            return

        stats = self.get_asset_stats(asset)
        stats.record_pnl(pnl)

    def set_session_config(self, config: SessionConfig | None) -> None:
        """Set session configuration for session-aware statistics.

        When a session config is set, trading statistics are reset at
        session boundaries. This is useful for intraday strategies that
        want to track performance within each trading session.

        Args:
            config: SessionConfig object from ml4t.backtest.sessions, or None to
                disable session-aware statistics resets.

        Example:
            from ml4t.backtest.sessions import SessionConfig

            # CME futures: sessions start 5pm CT previous day
            session_config = SessionConfig(
                calendar="CME_Equity",
                timezone="America/Chicago",
                session_start_time="17:00",
            )
            broker.set_session_config(session_config)
        """
        self._capture_lifecycle_mutation()
        self._session_config = config
        self._session_boundary = (
            None
            if config is None
            else (
                ZoneInfo(config.timezone),
                config.get_session_timezone(),
                config.get_session_start_hour(),
                config.get_session_start_minute(),
            )
        )
        self._last_session_id = None

    def _check_session_boundary(self, timestamp: datetime) -> None:
        """Check for session boundary and reset session stats if crossed.

        Called each bar in _update_time() when session_config is set.
        Computes the session date from the timestamp and resets session
        stats for all assets when the session changes.

        Args:
            timestamp: Current bar timestamp
        """
        if self._session_config is None or self._session_boundary is None:
            return

        if not self._stats_config.track_session_stats:
            return

        from .sessions import _timestamp_in_session_timezone, assign_session_date

        data_tz, tz, session_start_hour, session_start_minute = self._session_boundary

        # Compute session date for current timestamp
        session_timestamp = _timestamp_in_session_timezone(timestamp, data_tz, tz)
        session_date = assign_session_date(
            session_timestamp,
            tz,
            session_start_hour,
            session_start_minute,
        )
        # Use ordinal as session ID for comparison
        current_session_id = session_date.toordinal()

        # Check if session changed
        if self._last_session_id is not None and current_session_id != self._last_session_id:
            # Session boundary crossed - reset session stats for all assets
            for stats in self._asset_stats.values():
                stats.reset_session(current_session_id)

        self._last_session_id = current_session_id

    def get_position(self, asset: str) -> Position | None:
        """Get the current position for an asset.

        Args:
            asset: Asset symbol

        Returns:
            Position object if position exists, None otherwise
        """
        return self.positions.get(asset)

    def get_positions(self) -> dict[str, Position]:
        """Get all current positions.

        Returns:
            Dictionary mapping asset symbols to Position objects
        """
        return self.positions

    def get_cash(self) -> float:
        """Get current cash balance.

        Returns:
            Current cash balance (can be negative for margin accounts)
        """
        return self.cash

    def equity(self) -> float:
        """Return cash plus positions marked from the configured price source."""
        return self._portfolio_ledger.get_account_value()

    def get_account_snapshot(self) -> AccountControlContext:
        """Return one immutable, currently marked native account observation."""
        (equity, cash, gross, net, _), _holdings, accounting = self._portfolio_ledger.snapshot(
            include_holdings=False
        )
        if accounting is not None:
            return accounting
        return AccountControlContext(
            self._market_state.time, equity, cash, gross, net, positions_value=net
        )

    def get_account_value(self) -> float:
        """Return marked account equity using the compatibility method name."""
        return self.equity()

    def get_rejected_orders(self, asset: str | None = None) -> list[Order]:
        """Get all rejected orders, optionally filtered by asset.

        Args:
            asset: If provided, filter to only this asset's rejected orders

        Returns:
            List of rejected Order objects with rejection_reason populated
        """
        return self._portfolio_ledger.get_rejected_orders(asset=asset)

    @property
    def last_rejection_reason(self) -> str | None:
        """Get reason for most recent order rejection.

        Returns:
            Rejection reason string, or None if no orders have been rejected
        """
        return self._portfolio_ledger.last_rejection_reason

    # === Risk Management ===

    def set_position_rules(
        self,
        rules: PositionRule | None,
        asset: str | None = None,
    ) -> None:
        """Set position rules globally or per-asset.

        Args:
            rules: PositionRule or RuleChain to apply. ``None`` explicitly
                disables rules for the selected scope.
            asset: If provided, apply only to this asset; otherwise global
        """
        self._capture_lifecycle_mutation(risk_rules=True)
        if asset is not None:
            self._position_rules_by_asset[asset] = rules
        else:
            self._position_rules = rules

    def clear_position_rules(self, asset: str | None = None) -> None:
        """Disable position rules globally or for one asset."""
        self.set_position_rules(None, asset=asset)

    def _remove_position_rule_override(self, asset: str) -> None:
        """Remove a manager-owned override so the global rule applies again."""
        self._capture_lifecycle_mutation(risk_rules=True)
        self._position_rules_by_asset.pop(asset, None)

    def _get_position_rule_override(self, asset: str) -> PositionRule | None:
        """Return the current per-asset override for an internal collaborator."""
        return self._position_rules_by_asset.get(asset)

    def update_position_context(self, asset: str, context: dict) -> None:
        """Update context data for a position (used by signal-based rules).

        Args:
            asset: Asset symbol
            context: Dict of signal/indicator values (e.g., {'exit_signal': -0.5, 'atr': 2.5})
        """
        self._capture_lifecycle_mutation(asset=asset)
        pos = self.positions.get(asset)
        if pos:
            pos.context.update(context)

    @contextmanager
    def _opening_submissions(self) -> Iterator[None]:
        """Expose the open to controls and submission prechecks, undoing a rejected batch."""
        checkpoint = self._snapshot_lifecycle_state() if self._trading_controls else None
        prices = self._current_prices
        self._current_prices = self._current_opens
        try:
            yield
        except BaseException:
            if checkpoint is not None:
                self._restore_lifecycle_state(checkpoint)
            raise
        finally:
            self._current_prices = prices

    def register_target_intent(
        self,
        intent: CanonicalTargetIntent | BoundTargetIntent,
        *,
        position_rules: PositionRule | Mapping[str, PositionRule] | None = None,
    ) -> CanonicalTargetIntent:
        """Register an idempotent target for a causal opening phase."""
        self._capture_lifecycle_mutation(target_intents=True)
        if self._preopen_target_manager is None:
            raise RuntimeError("target intents require an Engine-configured broker")
        return self._preopen_target_manager.register(
            intent,
            position_rules=position_rules,
            active_phase=self._active_lifecycle_phase,
        )

    def register_position_rule_policy(self, policy_id: str, rules: PositionRule) -> None:
        """Bind a position-rule implementation to a portable policy identity."""
        self._capture_lifecycle_mutation(target_intents=True)
        if self._preopen_target_manager is None:
            raise RuntimeError("position rule policies require an Engine-configured broker")
        self._preopen_target_manager.register_position_rule_policy(policy_id, rules)

    def get_target_intents(self) -> tuple[CanonicalTargetIntent, ...]:
        """Return accepted canonical target intents."""
        if self._preopen_target_manager is None:
            return ()
        return self._preopen_target_manager.targets

    def get_child_order_intents(self) -> tuple[CanonicalChildOrderIntent, ...]:
        """Return canonical child intents derived from accepted targets."""
        if self._preopen_target_manager is None:
            return ()
        return self._preopen_target_manager.children

    def get_intent_reconciliations(self) -> tuple[IntentReconciliation, ...]:
        """Return retained child fill and remainder evidence."""
        if self._preopen_target_manager is None:
            return ()
        return self._preopen_target_manager.reconciliations

    def get_target_rule_reconciliations(self) -> tuple[TargetRuleReconciliation, ...]:
        """Return retained per-target rule transition evidence."""
        if self._preopen_target_manager is None:
            return ()
        return self._preopen_target_manager.target_rule_reconciliations

    def export_target_intent_state(self) -> dict[str, Any]:
        """Serialize accepted target, child, and reconciliation state."""
        if self._preopen_target_manager is None:
            return {}
        return self._preopen_target_manager.to_state()

    def restore_target_intent_state(self, state: dict[str, Any]) -> None:
        """Restore target intent state before strategy initialization."""
        if self._active_lifecycle_phase is not None:
            raise RuntimeError("target intent state cannot be restored during a lifecycle callback")
        if self._preopen_target_manager is None:
            raise RuntimeError("target intents require an Engine-configured broker")
        self._preopen_target_manager.restore_state(state)

    def evaluate_position_rules(self) -> list[Order]:
        """Evaluate position rules for all open positions.

        Called by Engine before processing orders. Returns list of exit orders.
        Handles defer_fill=True by storing pending exits for next bar.
        """
        self._capture_lifecycle_mutation(
            all_positions=True,
            all_pending_orders=True,
            risk_rules=True,
            all_asset_stats=True,
        )
        return self._risk_engine.evaluate_position_rules()

    def register_trading_control(self, control: TradingControl) -> None:
        """Add an ordered, side-effect-free pre-submission validator."""
        if not callable(getattr(control, "validate", None)):
            raise TypeError("Trading controls must define validate(request)")
        self._capture_lifecycle_mutation()
        self._trading_controls.append(control)

    def unregister_trading_control(self, control: TradingControl) -> bool:
        """Remove the exact registered validator, preserving every other rule."""
        for index, registered in enumerate(self._trading_controls):
            if registered is control:
                self._capture_lifecycle_mutation()
                del self._trading_controls[index]
                if not any(registered is control for registered in self._trading_controls):
                    prefix = f"requests:{id(control)}"
                    counts = self._order_state.control_counts
                    for key in list(counts):
                        if key[0] == prefix:
                            del counts[key]
                return True
        return False

    def register_account_control(
        self,
        control: AccountControl,
        *,
        boundary: Literal["after_callbacks", "after_fills", "session_end"] = "after_fills",
    ) -> None:
        """Validate the marked account after callbacks, fills or a calendar session close.

        Session controls must be registered before the first market observation.
        They require physical timestamps, a calendar and each observed session's
        close clock point. A close row may have null prices; no quote is fabricated.
        """
        if boundary not in {"after_callbacks", "after_fills", "session_end"}:
            raise ValueError("Unknown account control boundary")
        if boundary == "session_end":
            clock = self._order_session_config or self._session_config
            if clock is None or clock.calendar is None:
                raise ValueError("Session account controls require a declared calendar")
            if (
                getattr(clock.timestamp_semantics, "value", clock.timestamp_semantics)
                == "session_label"
            ):
                raise ValueError(
                    "Session account controls require physical instants, not session labels"
                )
            if self._bar_index:
                raise ValueError(
                    "Session account controls must be registered before market observations"
                )
        if not callable(getattr(control, "validate", None)):
            raise TypeError("Account controls must define validate(account)")
        self._capture_lifecycle_mutation()
        self._account_controls.append((boundary, control))

    def _requires_zero_order_validation(self) -> bool:
        return bool(self._trading_controls) and any(
            getattr(control, "counts_order_requests", False) for control in self._trading_controls
        )

    def _validate_trading_controls(
        self, asset: str, quantity: float, *, replacing_order_id: str | None = None
    ) -> OrderControlContext | None:
        if not self._trading_controls:
            return None
        from ml4t.specs import LifecyclePhase

        timestamp = self._market_state.time
        clock = self._order_session_config or self._session_config
        session = (
            clock.date_for_timestamp(timestamp).date()
            if clock is not None and timestamp is not None
            else None
        )
        if self._scheduled_session_date is not None:
            session = self._scheduled_session_date
        counts = self._order_state.control_counts
        position = self.positions.get(asset)
        pending_buy = pending_sell = 0.0
        for order in self.pending_orders:
            if order.asset != asset or order.order_id == replacing_order_id:
                continue
            remaining = self._fill_engine.get_effective_quantity(order)
            if order.side is OrderSide.BUY:
                pending_buy += remaining
            else:
                pending_sell += remaining
        request = OrderControlContext(
            timestamp,
            asset,
            quantity,
            position.quantity if position else 0.0,
            pending_buy,
            pending_sell,
            None
            if self._active_lifecycle_phase is LifecyclePhase.PRE_OPEN
            else self._current_prices.get(asset),
            self.get_multiplier(asset),
            session,
            counts.get(("session", session), 0) if session is not None else 0,
            counts.get(("day", timestamp.date()), 0) if timestamp is not None else 0,
            is_update=replacing_order_id is not None,
        )
        for control in self._trading_controls:
            if getattr(control, "counts_order_requests", False) and not request.is_update:
                if timestamp is None:
                    raise ValueError("Request counts require a simulation timestamp")
                instant = (
                    timestamp
                    if timestamp.tzinfo is not None
                    else timestamp.replace(
                        tzinfo=ZoneInfo(clock.timezone if clock is not None else "UTC")
                    )
                )
                day = instant.astimezone(ZoneInfo(getattr(control, "timezone", "UTC"))).date()
                prefix = f"requests:{id(control)}"
                key = (prefix, day)
                prior_count = counts.get(key, 0)
                control.validate(replace(request, orders_in_day=prior_count))
                for previous in list(counts):
                    if previous[0] == prefix and previous != key:
                        del counts[previous]
                counts[key] = prior_count + 1
            else:
                control.validate(request)
        return request

    def _submission_session_date(self, *, validate_active: bool = False) -> date | None:
        timestamp = self._market_state.time
        clock = self._order_session_config or self._session_config
        session = self._scheduled_session_date or (
            clock.date_for_timestamp(timestamp).date()
            if clock is not None and timestamp is not None
            else None
        )
        if validate_active and clock is not None and session is not None and timestamp is not None:
            from ml4t.specs import LifecyclePhase

            from .sessions import _is_right_labeled_bar

            opened, closed = self._order_session_bounds(clock, session)
            instant = (
                timestamp
                if timestamp.tzinfo is not None
                else timestamp.replace(tzinfo=ZoneInfo(clock.timezone))
            )
            pre = self._active_lifecycle_phase is LifecyclePhase.PRE_OPEN
            right = not pre and _is_right_labeled_bar(clock.timestamp_semantics, clock.bar_label)
            active = opened < instant <= closed if right else opened <= instant < closed
            if not active and not (
                pre and self._scheduled_session_date is not None and instant < opened
            ):
                raise ValueError(
                    "session_end orders require an active declared session or its scheduled pre-open"
                )
        return session

    def configure_session_cancellation(
        self,
        *,
        bounds: Mapping[date, tuple[datetime, datetime]] | None = None,
        warn_on_cancel: bool = False,
    ) -> None:
        """Set explicit physical order-session bounds before the first market event.

        Bounds must lie within their declared calendar session. Native defaults
        continue to expire at the full calendar close. This only configures the
        existing session-end cancellation policy; it does not enable that policy.
        """
        if self._market_state.time is not None or self.orders:
            raise RuntimeError("Configure session cancellation before the first market event")
        clock = self._order_session_config or self._session_config
        if clock is None or clock.calendar is None:
            raise ValueError("Session cancellation bounds require a declared calendar")
        if not isinstance(warn_on_cancel, bool):
            raise TypeError("warn_on_cancel must be boolean")
        selected = {}
        for session, pair in (bounds or {}).items():
            if not isinstance(session, date) or isinstance(session, datetime):
                raise ValueError("Order-session bounds require civil session dates")
            if len(pair) != 2 or any(
                not isinstance(value, datetime) or value.tzinfo is None for value in pair
            ):
                raise ValueError("Order-session bounds require aware physical open/close instants")
            opened, closed = pair
            from .calendar import get_schedule

            schedule = get_schedule(clock.calendar, session, session)
            if schedule.height != 1:
                raise ValueError(f"Cannot assign order-session bounds to non-session {session}")
            native_open, native_close = schedule["market_open"][0], schedule["market_close"][0]
            if not native_open <= opened < closed <= native_close:
                raise ValueError("Order-session bounds must lie within their declared session")
            selected[session] = (opened, closed)
        self._session_order_bounds = MappingProxyType(selected)
        self._warn_on_session_cancel = warn_on_cancel

    def _order_session_bounds(
        self, clock: SessionConfig, session: date
    ) -> tuple[datetime, datetime]:
        from .calendar import get_schedule

        if clock.calendar is None:
            raise ValueError("session_end cancellation requires a declared calendar")
        if session in self._session_order_bounds:
            return self._session_order_bounds[session]
        key = (clock.calendar, session)
        bounds = self._session_expiry_cache.get(key)
        if bounds is None:
            schedule = get_schedule(clock.calendar, session, session)
            if schedule.height != 1:
                raise ValueError(f"Cannot assign an order to non-session {session}")
            bounds = (schedule["market_open"][0], schedule["market_close"][0])
            self._session_expiry_cache[key] = bounds
        return bounds

    def _expire_session_orders(self, timestamp: datetime, *, after_event: bool) -> None:
        if self.cancel_policy is CancelPolicy.NEVER or not self.pending_orders:
            return
        clock = self._order_session_config or self._session_config
        if clock is None or clock.calendar is None:
            raise ValueError("session_end cancellation requires a declared calendar")
        current = self._submission_session_date()
        if self._scheduled_session_date is None:
            current = clock.date_for_timestamp(timestamp).date()
        for order in list(self.pending_orders):
            if order._submitted_session_date is None:
                order._submitted_session_date = current
            session = order._submitted_session_date
            assert session is not None
            _, closed = self._order_session_bounds(clock, session)
            if timestamp.tzinfo is None:
                closed = closed.astimezone(ZoneInfo(clock.timezone)).replace(tzinfo=None)
            if timestamp > closed or timestamp == closed and (after_event or current != session):
                self._capture_lifecycle_mutation(order_id=order.order_id)
                remaining = self._order_state.partial_quantities.get(order.order_id, order.quantity)
                self._order_book.cancel_order(
                    order.order_id, timestamp=closed, reason="session_end"
                )
                if self._warn_on_session_cancel:
                    logging.getLogger(__name__).warning(
                        "Order %s for %s cancelled at session end: %s filled, %s remaining",
                        order.order_id,
                        order.asset,
                        order.filled_quantity,
                        remaining,
                    )

    def _commit_control_order(self, request: OrderControlContext) -> None:
        counts = self._order_state.control_counts
        requests = {key: count for key, count in counts.items() if key[0].startswith("requests:")}
        counts.clear()
        counts.update(requests)
        if request.session_date is not None:
            counts[("session", request.session_date)] = request.orders_in_session + 1
        if request.timestamp is not None:
            counts[("day", request.timestamp.date())] = request.orders_in_day + 1

    def _has_account_controls(self) -> bool:
        return bool(self._account_controls)

    def validate_account_controls(
        self, *, boundary: Literal["after_callbacks", "after_fills", "session_end"] | None = None
    ) -> None:
        """Run registered validators over one native marked account snapshot.

        Calling without a boundary validates every registered rule immediately.
        Account validation raises on breach; it does not liquidate or roll back
        completed callbacks. Portfolio risk actions remain with the risk manager.
        """
        if boundary not in {None, "after_callbacks", "after_fills", "session_end"}:
            raise ValueError("Unknown account control boundary")
        controls = [
            rule for phase, rule in self._account_controls if boundary is None or phase == boundary
        ]
        if not controls:
            return
        state = self.get_account_snapshot()
        for control in controls:
            control.validate(state)

    def _validate_session_end_account_controls(self, timestamp: datetime) -> None:
        if not any(phase == "session_end" for phase, _ in self._account_controls):
            return
        clock = self._order_session_config or self._session_config
        assert clock is not None
        session = clock.date_for_timestamp(timestamp).date()
        opened, closed = self._order_session_bounds(clock, session)
        if timestamp.tzinfo is None:
            zone = ZoneInfo(clock.timezone)
            opened = opened.astimezone(zone).replace(tzinfo=None)
            closed = closed.astimezone(zone).replace(tzinfo=None)
        if not opened <= timestamp <= closed:
            return
        if self._account_control_sessions.get(session):
            return
        self._account_control_sessions[session] = False
        if timestamp == closed:
            self.validate_account_controls(boundary="session_end")
            self._account_control_sessions[session] = True

    def submit_order(
        self,
        asset: str,
        quantity: float,
        side: OrderSide | None = None,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
        stop_price: float | None = None,
        trail_amount: float | None = None,
        _options: SubmitOrderOptions | None = None,
    ) -> Order | None:
        """Submit a new order to the broker.

        Creates and queues an order for execution. Orders are validated by the
        Gatekeeper before fills to ensure account constraints are met.

        Args:
            asset: Asset symbol (e.g., "AAPL", "BTC-USD")
            quantity: Number of shares/units. Positive = buy, negative = sell
                     (if side is not specified)
            side: OrderSide.BUY or OrderSide.SELL. If None, inferred from quantity sign
            order_type: Order type (MARKET, LIMIT, STOP, TRAILING_STOP)
            limit_price: Limit price for LIMIT orders
            stop_price: Stop/trigger price for STOP orders
            trail_amount: Trail distance for TRAILING_STOP orders

        Returns:
            Order object if submitted successfully, None if rejected
            (e.g., same-bar re-entry after stop exit in VBT Pro mode)

        Examples:
            # Market buy
            order = broker.submit_order("AAPL", 100)

            # Market sell (using negative quantity)
            order = broker.submit_order("AAPL", -100)

            # Limit buy
            order = broker.submit_order("AAPL", 100, order_type=OrderType.LIMIT,
                                        limit_price=150.0)

            # Stop sell (stop-loss)
            order = broker.submit_order("AAPL", -100, order_type=OrderType.STOP,
                                        stop_price=145.0)
        """
        if asset in self._contract_specs:
            self.get_multiplier(asset)
        self._capture_lifecycle_mutation(asset=asset)
        return self._order_book.submit_order(
            asset=asset,
            quantity=quantity,
            side=side,
            order_type=order_type,
            limit_price=limit_price,
            stop_price=stop_price,
            trail_amount=trail_amount,
            options=_options,
        )

    def roll_position(
        self,
        old_asset: str,
        new_asset: str,
        *,
        roll_id: str,
        decision_at: datetime | None = None,
        available_at: datetime | None = None,
        new_quantity: float | None = None,
        selection: Mapping[str, Any] | None = None,
    ) -> tuple[Order | None, Order | None]:
        """Submit paired non-atomic market legs, retaining actual outcomes under one ID.

        The current execution mode and ordinary order controls remain effective. A
        filled close does not guarantee a filled open. Repeating an unchanged roll
        ID returns its existing orders. Declared selection clocks must be causal;
        raw execution quotes still come exclusively from the feed.
        """
        from .corporate_actions import action_terms_json

        now = self._market_state.time
        if now is None:
            raise ValueError("A futures roll requires an active market clock")
        if not isinstance(roll_id, str) or not roll_id.strip():
            raise ValueError("A futures roll requires a nonempty roll_id")
        if old_asset == new_asset:
            raise ValueError("Roll legs require distinct contracts")
        specs = [self.get_contract_spec(asset) for asset in (old_asset, new_asset)]
        if any(spec is None or spec.asset_class is not AssetClass.FUTURE for spec in specs):
            raise ValueError("Both roll legs require declared FUTURE ContractSpecs")
        old_spec, new_spec = specs
        assert old_spec is not None and new_spec is not None
        if old_spec.currency != new_spec.currency:
            raise ValueError("Roll contract currencies must agree; FX is not implicit")
        point = decision_at if decision_at is not None else now
        for value in (point, available_at):
            if value is not None and (
                not isinstance(value, datetime)
                or value != value
                or (value.tzinfo is None) != (now.tzinfo is None)
            ):
                raise ValueError("Roll clocks require feed-compatible physical instants")
        if point > now or available_at is not None and available_at > point:
            raise ValueError("A roll cannot precede its selection decision or availability")
        selection_json = action_terms_json(dict(selection)) if selection is not None else None
        existing = self._execution_journal.futures_roll_intents
        for intent in existing or ():
            if intent["roll_id"] != roll_id:
                continue
            if (
                intent["close_asset"] != old_asset
                or intent["open_asset"] != new_asset
                or decision_at is not None
                and intent["decision_at"] != point.isoformat()
                or available_at is not None
                and intent["available_at"] != available_at.isoformat()
                or new_quantity is not None
                and intent["open_quantity"] != new_quantity
                or selection_json is not None
                and intent["selection_json"] != selection_json
            ):
                raise ValueError("Conflicting roll_id cannot replace an existing intent")
            return (
                self.get_order(intent["close_order_id"])
                if intent["close_order_id"] is not None
                else None,
                self.get_order(intent["open_order_id"])
                if intent["open_order_id"] is not None
                else None,
            )
        if any(
            order.asset in (old_asset, new_asset) for order in self.get_orders(pending_only=True)
        ):
            raise ValueError("Resolve pending orders for both contracts before submitting a roll")
        position = self.get_position(old_asset)
        quantity = position.quantity if position is not None else 0.0
        replacement = quantity if new_quantity is None else new_quantity
        if (
            isinstance(replacement, bool)
            or not isinstance(replacement, (int, float))
            or not isfinite(replacement)
            or quantity
            and replacement * quantity <= 0
        ):
            raise ValueError("Replacement quantity must be finite and preserve the roll direction")
        if quantity and new_quantity is None and old_spec.multiplier != new_spec.multiplier:
            raise ValueError("Declare new_quantity when roll contract multipliers differ")
        self._capture_lifecycle_mutation(
            all_positions=True, all_pending_orders=True, all_asset_stats=True
        )
        state = self._snapshot_lifecycle_state(
            all_positions=True, all_pending_orders=True, all_asset_stats=True
        )
        try:
            options = SubmitOrderOptions(rebalance_id=f"FUTURES-ROLL:{roll_id}")
            close = self.submit_order(old_asset, -quantity, _options=options) if quantity else None
            opened = (
                self.submit_order(new_asset, replacement, _options=options)
                if quantity and close is not None and close.status is not OrderStatus.REJECTED
                else None
            )
            if self._execution_journal.futures_roll_intents is None:
                self._execution_journal.futures_roll_intents = []
            self._execution_journal.futures_roll_intents.append(
                {
                    "roll_id": roll_id,
                    "close_asset": old_asset,
                    "open_asset": new_asset,
                    "close_quantity": -quantity,
                    "open_quantity": replacement if quantity else 0.0,
                    "close_order_id": close.order_id if close is not None else None,
                    "open_order_id": opened.order_id if opened is not None else None,
                    "decision_at": point.isoformat(),
                    "available_at": available_at.isoformat() if available_at is not None else None,
                    "submitted_at": now.isoformat(),
                    "selection_json": selection_json,
                }
            )
            return close, opened
        except Exception:
            self._restore_lifecycle_state(state)
            raise

    def _observed_rolls(self):
        intents = self._execution_journal.futures_roll_intents
        if intents is None:
            return None
        from ._rolls import project_rolls

        return project_rolls(intents, self._order_state.orders, self._execution_journal.fills)

    def submit_bracket(
        self,
        asset: str,
        quantity: float,
        take_profit: float,
        stop_loss: float,
        entry_type: OrderType = OrderType.MARKET,
        entry_limit: float | None = None,
        validate_prices: bool = True,
    ) -> tuple[Order, Order, Order] | None:
        """Submit entry with take-profit and stop-loss.

        Creates a bracket order with entry, take-profit limit, and stop-loss orders.
        The exit side is automatically determined from the entry direction.

        Args:
            asset: Asset symbol to trade
            quantity: Position size (positive for long, negative for short)
            take_profit: Take-profit price level (LIMIT order)
            stop_loss: Stop-loss price level (STOP order)
            entry_type: Entry order type (default MARKET)
            entry_limit: Entry limit price (if entry_type is LIMIT)
            validate_prices: If True, validate that TP/SL prices are sensible
                            for the position direction (default True)

        Returns:
            Tuple of (entry_order, take_profit_order, stop_loss_order) or None if any fails.

        Raises:
            ValueError: If validate_prices=True and prices are inverted for direction.

        Notes:
            For LONG entries (quantity > 0):
                - take_profit should be > reference_price (profit on up move)
                - stop_loss should be < reference_price (exit on down move)

            For SHORT entries (quantity < 0):
                - take_profit should be < reference_price (profit on down move)
                - stop_loss should be > reference_price (exit on up move)

            Reference price is entry_limit (if LIMIT order) or current market price.
        """
        import warnings

        entry_index = len(self._order_state.orders)
        entry = self.submit_order(asset, quantity, order_type=entry_type, limit_price=entry_limit)
        if entry is None:
            return None
        entry._has_bracket_exits = True
        if entry.status is OrderStatus.FILLED:
            entry._filled_bar_index = self._bar_index

        # Derive exit side from entry direction (Bug #4 fix)
        # Long entry (BUY) -> SELL to exit; Short entry (SELL) -> BUY to cover
        exit_side = OrderSide.SELL if entry.side == OrderSide.BUY else OrderSide.BUY
        exit_qty = abs(quantity)

        # Validate bracket prices if requested
        if validate_prices:
            ref_price = entry_limit if entry_limit is not None else self._current_prices.get(asset)
            if ref_price is not None:
                is_long = entry.side == OrderSide.BUY

                if is_long:
                    # Long: TP should be above entry, SL should be below
                    if take_profit <= ref_price:
                        warnings.warn(
                            f"Bracket order for LONG {asset}: take_profit ({take_profit}) <= "
                            f"entry ({ref_price}). TP should be above entry for longs.",
                            UserWarning,
                            stacklevel=2,
                        )
                    if stop_loss >= ref_price:
                        warnings.warn(
                            f"Bracket order for LONG {asset}: stop_loss ({stop_loss}) >= "
                            f"entry ({ref_price}). SL should be below entry for longs.",
                            UserWarning,
                            stacklevel=2,
                        )
                else:
                    # Short: TP should be below entry, SL should be above
                    if take_profit >= ref_price:
                        warnings.warn(
                            f"Bracket order for SHORT {asset}: take_profit ({take_profit}) >= "
                            f"entry ({ref_price}). TP should be below entry for shorts.",
                            UserWarning,
                            stacklevel=2,
                        )
                    if stop_loss <= ref_price:
                        warnings.warn(
                            f"Bracket order for SHORT {asset}: stop_loss ({stop_loss}) <= "
                            f"entry ({ref_price}). SL should be above entry for shorts.",
                            UserWarning,
                            stacklevel=2,
                        )

        tp = self.submit_order(asset, exit_qty, exit_side, OrderType.LIMIT, limit_price=take_profit)
        if tp is None:
            return None
        tp.parent_id = entry.order_id
        tp._bracket_parent_index = entry_index
        self._order_state.bracket_assets.add(asset)

        sl = self.submit_order(asset, exit_qty, exit_side, OrderType.STOP, stop_price=stop_loss)
        if sl is None:
            return None
        sl.parent_id = entry.order_id
        sl._bracket_parent_index = entry_index
        if entry.status is OrderStatus.REJECTED:
            self._order_book.cancel_bracket_exits(entry.order_id, reason="bracket_entry_rejected")

        return entry, tp, sl

    def update_order(self, order_id: str, **kwargs: Unpack[OrderUpdate]) -> bool:
        """Update pending order parameters.

        Only the following fields can be updated:
        - quantity: Order size
        - limit_price: Limit price for LIMIT orders
        - stop_price: Stop/trigger price for STOP orders
        - trail_amount: Trail distance for TRAILING_STOP orders

        Args:
            order_id: ID of the order to update
            **kwargs: Fields to update

        Returns:
            True if order was found and updated, False otherwise

        Raises:
            ValueError: If attempting to update non-updatable fields
        """
        order = self.get_order(order_id)
        if order is not None:
            self.get_multiplier(order.asset)
        self._capture_lifecycle_mutation(order_id=order_id)
        return self._order_book.update_order(order_id, **kwargs)

    def _reconcile_protection(self, filled: Order, remaining: float) -> None:
        self._order_book.reconcile_protection(filled, remaining)

    def cancel_order(self, order_id: str) -> bool:
        """Cancel a pending order.

        Returns True only when the identifier names a pending order. Filled,
        rejected, cancelled, and unknown orders return False.
        """
        self._capture_lifecycle_mutation(order_id=order_id)
        return self._order_book.cancel_order(order_id)

    def _cancel_order_at(self, order_id: str, *, timestamp: datetime, reason: str) -> bool:
        self._capture_lifecycle_mutation(order_id=order_id)
        return self._order_book.cancel_order(order_id, timestamp=timestamp, reason=reason)

    def get_orders(
        self, asset: str | None = None, *, pending_only: bool = False
    ) -> tuple[Order, ...]:
        """Return detached order snapshots in submission order."""
        source = self._order_state.pending if pending_only else self._order_state.orders
        return tuple(
            copy.deepcopy(order) for order in source if asset is None or order.asset == asset
        )

    def close_position(
        self,
        asset: str,
        order_type: OrderType = OrderType.MARKET,
        _options: SubmitOrderOptions | None = None,
    ) -> Order | None:
        """Close an open position for the given asset.

        Submits an order to fully close the position.

        Args:
            asset: Asset symbol to close
            order_type: Exit order type (default MARKET). Use `OrderType.MOC`
                for market-on-close flattening.

        Returns:
            Order object if position exists and order submitted, None otherwise

        Example:
            # Close AAPL position
            order = broker.close_position("AAPL")

            # Flatten at the bar close
            order = broker.close_position("AAPL", order_type=OrderType.MOC)
        """
        pos = self.positions.get(asset)
        if pos and pos.quantity != 0:
            side = OrderSide.SELL if pos.quantity > 0 else OrderSide.BUY
            return self.submit_order(
                asset,
                abs(pos.quantity),
                side,
                order_type=order_type,
                _options=_options,
            )
        return None

    def flatten_all_positions(
        self,
        reason: str,
        order_type: OrderType = OrderType.MARKET,
    ) -> list[Order]:
        """Cancel pending orders and submit exits for every open position.

        Args:
            reason: Human-readable risk reason for the liquidation
            order_type: Exit order type to use for the flattening orders

        Returns:
            List of submitted exit orders
        """
        for order in list(self.pending_orders):
            self.cancel_order(order.order_id)

        liquidations: list[Order] = []
        for asset in list(self.positions):
            order = self.close_position(
                asset,
                order_type=order_type,
                _options=SubmitOrderOptions(
                    risk_exit_reason=reason,
                    exit_reason=ExitReason.RISK_LIQUIDATION,
                ),
            )
            if order is None:
                continue
            liquidations.append(order)

        return liquidations

    def reduce_all_positions(
        self,
        fraction: float,
        reason: str,
        order_type: OrderType = OrderType.MARKET,
    ) -> list[Order]:
        """Cancel pending orders and reduce each open position atomically."""
        if not isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError(f"fraction must be a finite value in (0, 1], got {fraction!r}")

        active = [(asset, pos.quantity) for asset, pos in self.positions.items() if pos.quantity]
        if not active:
            return []
        for asset, quantity in active:
            exit_qty = abs(quantity) * fraction
            if not isfinite(exit_qty) or exit_qty <= self._order_book._MIN_ORDER_SIZE:
                raise ValueError(f"reduction quantity for {asset} is not executable")
            if self.share_type == ShareType.INTEGER and int(exit_qty) == 0:
                raise ValueError(f"reduction quantity for {asset} rounds to zero")

        state = self._snapshot_lifecycle_state(
            all_positions=True, all_pending_orders=True, all_asset_stats=True
        )
        try:
            for order in list(self.pending_orders):
                self.cancel_order(order.order_id)

            reductions: list[Order] = []
            for asset, quantity in active:
                exit_side = OrderSide.SELL if quantity > 0 else OrderSide.BUY
                order = self.submit_order(
                    asset,
                    abs(quantity) * fraction,
                    exit_side,
                    order_type,
                    _options=SubmitOrderOptions(
                        risk_exit_reason=f"risk reduction: {reason}",
                        exit_reason=ExitReason.RISK_LIQUIDATION,
                    ),
                )
                if order is None or order.status is OrderStatus.REJECTED:
                    raise RuntimeError(f"risk reduction order was not accepted for {asset}")
                reductions.append(order)
            return reductions
        except Exception:
            self._restore_lifecycle_state(state)
            raise

    # === Position Modification (P1 Features) ===

    def reduce_position(
        self,
        asset: str,
        fraction: float,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
    ) -> Order | None:
        """Reduce an existing position by a fraction.

        Sells (for long) or covers (for short) a percentage of the current position.

        Args:
            asset: Asset symbol to reduce
            fraction: Fraction to exit (0.5 = sell half, 0.25 = sell quarter)
                     Must be between 0 and 1 (exclusive of 0, inclusive of 1)
            order_type: Order type (default MARKET)
            limit_price: Limit price for LIMIT orders

        Returns:
            Order object if position exists and order submitted, None otherwise

        Raises:
            ValueError: If fraction is not in (0, 1]

        Example:
            # Sell half of AAPL position
            order = broker.reduce_position("AAPL", fraction=0.5)

            # Sell 25% of position with limit
            order = broker.reduce_position("AAPL", fraction=0.25,
                                           order_type=OrderType.LIMIT,
                                           limit_price=155.0)
        """
        if fraction <= 0 or fraction > 1:
            raise ValueError(f"fraction must be in (0, 1], got {fraction}")

        pos = self.positions.get(asset)
        if pos is None or pos.quantity == 0:
            return None

        # Calculate quantity to exit
        exit_qty = abs(pos.quantity) * fraction

        # Determine exit side (opposite of position direction)
        side = OrderSide.SELL if pos.quantity > 0 else OrderSide.BUY

        return self.submit_order(asset, exit_qty, side, order_type, limit_price)

    def _submit_side_order(
        self,
        side: OrderSide,
        asset: str,
        shares: float | None = None,
        contracts: int | None = None,
        amount: float | None = None,
        dollars: float | None = None,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
    ) -> Order | None:
        """Resolve quantity parameters and submit an order for the given side.

        Exactly one of shares/contracts/amount/dollars must be provided.

        Args:
            side: BUY or SELL
            asset: Asset symbol
            shares: Number of shares (equities)
            contracts: Number of contracts (futures)
            amount: Base currency amount (crypto)
            dollars: Dollar value (converted to quantity at current price)
            order_type: Order type (default MARKET)
            limit_price: Limit price for LIMIT orders

        Returns:
            Order object if submitted, None if no current price or invalid params

        Raises:
            ValueError: If zero or more than one quantity parameter is provided
        """
        # Count non-None parameters
        qty_params = [shares, contracts, amount, dollars]
        provided = sum(1 for p in qty_params if p is not None)

        if provided == 0:
            raise ValueError("Must provide one of: shares, contracts, amount, dollars")
        if provided > 1:
            raise ValueError("Must provide only one of: shares, contracts, amount, dollars")

        # Determine quantity
        quantity: float
        if shares is not None:
            quantity = shares
        elif contracts is not None:
            quantity = float(contracts)
        elif amount is not None:
            quantity = amount
        elif dollars is not None:
            price = self._current_prices.get(asset)
            if price is None or price <= 0:
                return None
            multiplier = self.get_multiplier(asset)
            quantity = dollars / (price * multiplier)
        else:
            return None  # Should not reach here

        if quantity <= 0:
            return None

        return self.submit_order(asset, quantity, side, order_type, limit_price)

    def buy(
        self,
        asset: str,
        shares: float | None = None,
        contracts: int | None = None,
        amount: float | None = None,
        dollars: float | None = None,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
    ) -> Order | None:
        """Buy an asset with explicit quantity specification.

        Provides a clean API for buying with different quantity types:
        - shares: Number of shares (equities)
        - contracts: Number of contracts (futures)
        - amount: Base currency amount (crypto)
        - dollars: Dollar value to buy (any asset)

        Exactly one quantity parameter must be provided.

        Args:
            asset: Asset symbol
            shares: Number of shares to buy (equities)
            contracts: Number of contracts to buy (futures)
            amount: Base currency amount to buy (crypto)
            dollars: Dollar value to buy (converted to quantity at current price)
            order_type: Order type (default MARKET)
            limit_price: Limit price for LIMIT orders

        Returns:
            Order object if submitted, None if no current price or invalid params

        Raises:
            ValueError: If zero or more than one quantity parameter is provided

        Example:
            # Buy 100 shares of AAPL
            broker.buy("AAPL", shares=100)

            # Buy 2 ES futures contracts
            broker.buy("ES", contracts=2)

            # Buy $5000 worth of BTC
            broker.buy("BTC", dollars=5000)

            # Buy 0.5 BTC
            broker.buy("BTC", amount=0.5)
        """
        return self._submit_side_order(
            OrderSide.BUY,
            asset,
            shares,
            contracts,
            amount,
            dollars,
            order_type,
            limit_price,
        )

    def sell(
        self,
        asset: str,
        shares: float | None = None,
        contracts: int | None = None,
        amount: float | None = None,
        dollars: float | None = None,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
    ) -> Order | None:
        """Sell an asset with explicit quantity specification.

        Provides a clean API for selling with different quantity types:
        - shares: Number of shares (equities)
        - contracts: Number of contracts (futures)
        - amount: Base currency amount (crypto)
        - dollars: Dollar value to sell (any asset)

        Exactly one quantity parameter must be provided.

        Args:
            asset: Asset symbol
            shares: Number of shares to sell (equities)
            contracts: Number of contracts to sell (futures)
            amount: Base currency amount to sell (crypto)
            dollars: Dollar value to sell (converted to quantity at current price)
            order_type: Order type (default MARKET)
            limit_price: Limit price for LIMIT orders

        Returns:
            Order object if submitted, None if no current price or invalid params

        Raises:
            ValueError: If zero or more than one quantity parameter is provided

        Example:
            # Sell 50 shares of AAPL
            broker.sell("AAPL", shares=50)

            # Sell 1 ES futures contract
            broker.sell("ES", contracts=1)

            # Sell $2500 worth of position
            broker.sell("BTC", dollars=2500)
        """
        return self._submit_side_order(
            OrderSide.SELL,
            asset,
            shares,
            contracts,
            amount,
            dollars,
            order_type,
            limit_price,
        )

    # === Trade History Access (P1 Features) ===

    def get_trades(
        self,
        asset: str | None = None,
        last_n: int | None = None,
    ) -> list[Trade]:
        """Get completed trades, optionally filtered.

        Provides access to trade history during the backtest for stateful
        decision-making (e.g., adjusting position sizing based on recent
        wins/losses, implementing cooldown logic after stop-outs).

        Args:
            asset: Filter to only this asset's trades. If None, returns all trades.
            last_n: Return only the last N trades (after other filters)

        Returns:
            List of Trade objects matching the filters, ordered by exit time

        Example:
            # Get all trades for BTC
            btc_trades = broker.get_trades(asset="BTC")

            # Get last 5 trades overall
            recent = broker.get_trades(last_n=5)

            # Get recent trades for cooldown logic
            last_trade = broker.get_last_trade("AAPL")
            if last_trade and last_trade.exit_reason == "stop_loss":
                # Implement cooldown after stop-out
                pass
        """
        result = self.trades

        # Filter by asset
        if asset is not None:
            result = [t for t in result if t.symbol == asset]

        # Apply last_n limit
        if last_n is not None and last_n > 0:
            result = result[-last_n:]

        return result

    def get_last_trade(self, asset: str | None = None) -> Trade | None:
        """Get the most recent completed trade.

        Convenience method for strategies that need to check the last trade
        (e.g., for cooldown logic after stop-outs).

        Args:
            asset: Filter to only this asset. If None, returns last trade overall.

        Returns:
            Most recent Trade object, or None if no trades

        Example:
            last = broker.get_last_trade("AAPL")
            if last and last.exit_reason == "stop_loss":
                # Was stopped out - implement cooldown
                cooldown_bars = 5
        """
        trades = self.get_trades(asset=asset, last_n=1)
        return trades[0] if trades else None

    def get_buying_power(self) -> float:
        """Get current buying power.

        Returns:
            Available buying power based on account policy:
            - Cash account: max(0, cash)
            - Margin account: (NLV - maintenance_margin) / initial_margin_rate
        """
        return self.account.buying_power

    def order_target_percent(
        self,
        asset: str,
        target_percent: float,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
    ) -> Order | None:
        """Order to achieve target portfolio weight.

        Calculates the order quantity needed to reach the target percentage
        of total portfolio value for this asset. Weights can exceed 1.0 for
        leveraged portfolios (e.g., futures, margin accounts). The gatekeeper
        validates whether the account has sufficient buying power.

        Args:
            asset: Asset symbol
            target_percent: Target weight as decimal (0.10 = 10% of portfolio).
                Can exceed 1.0 for leveraged positions if allow_leverage=True.
            order_type: Order type (default MARKET)
            limit_price: Limit price for LIMIT orders

        Returns:
            Submitted order, or None if no order needed or rejected

        Example:
            # Target 10% of portfolio in AAPL
            broker.order_target_percent("AAPL", 0.10)

            # Target 0% (close position)
            broker.order_target_percent("AAPL", 0.0)

            # Leveraged: target 150% in ES futures (requires allow_leverage=True)
            broker.order_target_percent("ES", 1.50)
        """

        portfolio_value = self.get_account_value()
        if portfolio_value <= 0:
            return None

        price = self._current_prices.get(asset)
        if price is None or price <= 0:
            return None

        target_value = portfolio_value * target_percent
        return self._order_to_target_value(asset, target_value, price, order_type, limit_price)

    def order_target_value(
        self,
        asset: str,
        target_value: float,
        order_type: OrderType = OrderType.MARKET,
        limit_price: float | None = None,
    ) -> Order | None:
        """Order to achieve target position value.

        Calculates the order quantity needed to reach the target dollar value
        for this position.

        Args:
            asset: Asset symbol
            target_value: Target position value in dollars (negative for short)
            order_type: Order type (default MARKET)
            limit_price: Limit price for LIMIT orders

        Returns:
            Submitted order, or None if no order needed or rejected

        Example:
            # Target $10,000 position in AAPL
            broker.order_target_value("AAPL", 10000)

            # Target short $5,000
            broker.order_target_value("AAPL", -5000)
        """
        price = self._current_prices.get(asset)
        if price is None or price <= 0:
            return None

        return self._order_to_target_value(asset, target_value, price, order_type, limit_price)

    def _order_to_target_value(
        self,
        asset: str,
        target_value: float,
        price: float,
        order_type: OrderType,
        limit_price: float | None,
        _options: SubmitOrderOptions | None = None,
    ) -> Order | None:
        """Internal helper to order toward a target value."""
        # Bug #2 fix: Include contract multiplier in value calculations
        multiplier = self.get_multiplier(asset)
        unit_notional = price * multiplier  # Notional value per share/contract

        # Get current position value (with multiplier)
        pos = self.positions.get(asset)
        current_value = 0.0
        if pos and pos.quantity != 0:
            current_value = pos.quantity * unit_notional

        # Calculate delta
        delta_value = target_value - current_value
        if abs(delta_value) < 0.01:  # Less than 1 cent, no trade needed
            return None

        if _options is not None and _options.priority_notional is None:
            _options.priority_notional = abs(delta_value)

        # Convert to quantity (accounting for multiplier)
        delta_qty = delta_value / unit_notional

        # Submit order
        if delta_qty > 0:
            return self.submit_order(
                asset,
                delta_qty,
                OrderSide.BUY,
                order_type,
                limit_price=limit_price,
                _options=_options,
            )
        elif delta_qty < 0:
            return self.submit_order(
                asset,
                abs(delta_qty),
                OrderSide.SELL,
                order_type,
                limit_price=limit_price,
                _options=_options,
            )
        return None

    def rebalance_to_weights(
        self,
        target_weights: dict[str, float],
        order_type: OrderType = OrderType.MARKET,
    ) -> list[Order]:
        """Rebalance portfolio to target weights.

        Calculates orders needed to achieve target portfolio allocation.
        Processes sells before buys to free up capital.

        Args:
            target_weights: Dict of {asset: weight} where weights are decimals
                           (0.10 = 10%). Weights should sum to <= 1.0.
            order_type: Order type for all orders (default MARKET)

        Returns:
            List of submitted orders (may include None for rejected orders)

        Example:
            # Equal weight three stocks
            broker.rebalance_to_weights({
                "AAPL": 0.33,
                "GOOGL": 0.33,
                "MSFT": 0.34,
            })
        """
        portfolio_value = self.get_account_value()
        if portfolio_value <= 0:
            return []

        orders: list[Order] = []
        sells: list[tuple[str, float]] = []  # (asset, target_value)
        buys: list[tuple[str, float]] = []  # (asset, target_value)
        rebalance_id: str | None = None

        scaled_weights = {
            asset: weight * self.rebalance_headroom_pct for asset, weight in target_weights.items()
        }

        def resolve_price(asset: str) -> float | None:
            price = self._current_prices.get(asset)
            if price is not None and price > 0:
                return price
            if self.missing_price_policy == MissingPricePolicy.USE_LAST:
                last = self._last_prices.get(asset)
                if last is not None and last > 0:
                    return last
            return None

        def allows_trading(asset: str) -> bool:
            if self.late_asset_policy != LateAssetPolicy.REQUIRE_HISTORY:
                return True
            return self._asset_bars_seen.get(asset, 0) >= self.late_asset_min_bars

        def rebalance_options() -> SubmitOrderOptions:
            nonlocal rebalance_id
            if rebalance_id is None:
                rebalance_id = self._next_rebalance_id()
            return SubmitOrderOptions(rebalance_id=rebalance_id)

        # Calculate target values and categorize as buys or sells
        for asset, weight in scaled_weights.items():
            if not allows_trading(asset):
                continue
            price = resolve_price(asset)
            if price is None:
                continue

            target_value = portfolio_value * weight

            pos = self.positions.get(asset)
            # Bug #2 fix: Include contract multiplier in value calculations
            multiplier = self.get_multiplier(asset)
            current_value = pos.quantity * price * multiplier if pos and pos.quantity != 0 else 0.0

            delta = target_value - current_value
            if abs(delta) < 0.01:  # Less than 1 cent
                continue

            if delta < 0:
                sells.append((asset, target_value))
            else:
                buys.append((asset, target_value))

        # Also close positions not in target weights
        for asset, pos in self.positions.items():
            if pos.quantity != 0 and asset not in scaled_weights:
                sells.append((asset, 0.0))

        # Process sells first (frees capital for buys)
        for asset, target_value in sells:
            price = resolve_price(asset)
            if price is not None:
                order = self._order_to_target_value(
                    asset,
                    target_value,
                    price,
                    order_type,
                    None,
                    rebalance_options(),
                )
                if order:
                    orders.append(order)

        # Then process buys
        for asset, target_value in buys:
            price = resolve_price(asset)
            if price is not None:
                order = self._order_to_target_value(
                    asset,
                    target_value,
                    price,
                    order_type,
                    None,
                    rebalance_options(),
                )
                if order:
                    orders.append(order)

        return orders

    def get_order(self, order_id: str) -> Order | None:
        """Return an order from the complete order history, or None when unknown."""
        return self._order_book.get_order(order_id)

    def get_fills(self, order_id: str | None = None) -> list[Fill]:
        """Return detached observed fills, optionally selecting one native order."""
        return [
            copy.deepcopy(fill)
            for fill in self._execution_journal.fills
            if order_id is None or fill.order_id == order_id
        ]

    def get_pending_orders(self, asset: str | None = None) -> list[Order]:
        """Return a copy of pending orders, optionally filtered by asset."""
        return self._order_book.get_pending_orders(asset=asset)

    def _process_pending_exits(self) -> list[Order]:
        """Process pending exits from NEXT_BAR_OPEN mode.

        Called at the start of a new bar to fill deferred exits.
        The fill price depends on stop_fill_mode:
        - STOP_PRICE: Fill at the stop price (with gap-through check)
        - NEXT_BAR_OPEN: Fill at open price
        - Other modes: Fill at open price

        Returns list of exit orders that were created and will be filled.
        """
        self._capture_lifecycle_mutation(
            all_positions=True,
            all_pending_orders=True,
            risk_rules=True,
            all_asset_stats=True,
        )
        return self._risk_engine.process_pending_exits()

    def _update_time(
        self,
        timestamp: datetime,
        prices: dict[str, float],
        opens: dict[str, float],
        highs: dict[str, float] | None = None,
        lows: dict[str, float] | None = None,
        *rest,
        unobserved_opens: Set[str] | None = None,
        **kwargs,
    ):
        if kwargs:
            if rest:
                raise TypeError("_update_time does not accept mixed positional/keyword cache args")
            highs = highs if highs is not None else kwargs.pop("highs", None)
            lows = lows if lows is not None else kwargs.pop("lows", None)
            closes = kwargs.pop("closes", prices)
            volumes = kwargs.pop("volumes")
            vwaps = kwargs.pop("vwaps", {})
            bids = kwargs.pop("bids", {})
            asks = kwargs.pop("asks", {})
            mids = kwargs.pop("mids", {})
            bid_sizes = kwargs.pop("bid_sizes", {})
            ask_sizes = kwargs.pop("ask_sizes", {})
            signals = kwargs.pop("signals")
            if kwargs:
                raise TypeError(f"_update_time got unexpected keyword arguments: {sorted(kwargs)}")
        elif len(rest) == 2:
            volumes, signals = rest
            closes = prices
            vwaps = {}
            bids = {}
            asks = {}
            mids = {}
            bid_sizes = {}
            ask_sizes = {}
        elif len(rest) == 8:
            # Pre-VWAP positional form, kept working: a caller that does not pass VWAPs
            # gets an empty cache, and get_price_for_source raises if it then asks for one.
            closes, volumes, bids, asks, mids, bid_sizes, ask_sizes, signals = rest
            vwaps = {}
        elif len(rest) == 9:
            closes, volumes, vwaps, bids, asks, mids, bid_sizes, ask_sizes, signals = rest
        else:
            raise TypeError(
                "_update_time expects either legacy arguments "
                "(timestamp, prices, opens, highs, lows, volumes, signals) "
                "or quote-aware arguments with closes/vwap/bid/ask caches."
            )
        if highs is None or lows is None:
            raise TypeError("_update_time requires highs and lows")

        self._capture_lifecycle_mutation(all_positions=True, all_asset_stats=True)
        self._current_time = timestamp
        self._current_prices = prices
        self._current_opens = opens
        self._market_state.unobserved_opens = unobserved_opens
        self._current_highs = highs
        self._current_lows = lows
        self._current_closes = closes
        self._current_volumes = volumes
        self._current_vwaps = vwaps
        self._current_bids = bids
        self._current_asks = asks
        self._current_mids = mids
        self._current_bid_sizes = bid_sizes
        self._current_ask_sizes = ask_sizes
        self._current_signals = signals
        self._bar_index += 1

        # Release settled holds at bar start
        if self.settlement_delay > 0:
            self.account.release_settled(self._bar_index)

        corporate = self.account.corporate
        if corporate is not None and corporate.marks:
            for asset, price in prices.items():
                if isfinite(price):
                    corporate.marks.pop(asset, None)
        for asset, price in prices.items():
            if not isfinite(price):
                continue
            self._last_prices[asset] = price
            if self._market_state.last_price_times is not None:
                self._market_state.last_price_times[asset] = timestamp
            if price > 0:
                self._asset_bars_seen[asset] = self._asset_bars_seen.get(asset, 0) + 1

        # Clear per-bar tracking at start of new bar
        self._filled_this_bar.clear()
        self._order_state.volume_consumed_by_asset.clear()
        self._stop_exits_this_bar.clear()  # VBT Pro: allow re-entry on next bar
        self._positions_created_this_bar.clear()  # VBT Pro: update HWM from next bar

        # Check for session boundary (resets session stats if crossed)
        self._check_session_boundary(timestamp)

        # In next-bar mode, move orders from this bar to pending for next bar
        if self.execution_mode == ExecutionMode.NEXT_BAR:
            # Orders placed last bar are now eligible for execution
            pass  # They're already in pending_orders
            # Clear orders placed this bar (will be processed next bar)
            self._orders_this_bar = []
            self._orders_this_bar_ids.clear()

        for _asset, pos in self.positions.items():
            pos.bars_held += 1
            # NOTE: Water marks are updated AFTER position rules are evaluated
            # via _update_water_marks(). VBT Pro evaluates trailing stops using
            # HWM from PREVIOUS bar, then updates HWM with current bar's high.

    def _update_water_marks(self):
        """Update water marks for all positions after position rules are evaluated.

        This must be called AFTER evaluate_position_rules() to match VBT Pro behavior:
        VBT Pro calculates trailing stop using HWM from previous bar, then updates HWM.

        CRITICAL VBT Pro behavior: For new positions, the entry bar's HIGH is NOT used
        to update HWM. VBT Pro uses CLOSE for initial HWM, then only starts updating
        from bar HIGHs on the NEXT bar after entry. This is because VBT Pro's vectorized
        calculation computes HWM as max(highs[entry_bar+1:current_bar+1]).

        Water mark source configuration:
        - trail_hwm_source == BAR_EXTREME: Update HWM from high, LWM from low (VBT Pro OHLC mode)
        - trail_hwm_source == CLOSE: Update HWM/LWM from close only (default)
        - trail_include_entry_bar_extremes: Include a completed entry bar's
          extreme in the watermark used from the next bar onward
        """
        self._capture_lifecycle_mutation(all_positions=True)
        # The ordinary next-bar price mark now runs before the market callback.
        # update_water_marks already writes that price for every observed position.
        refresh_marks = (
            self.execution_mode != ExecutionMode.NEXT_BAR
            or self.mark_price != ExecutionPrice.PRICE
            or self.account.corporate is not None
        )
        for asset, pos in self.positions.items():
            if asset in self._current_prices:
                # For new positions (created this bar), skip updating from entry bar's HIGH/LOW
                # VBT Pro only updates water marks from bar extremes on the bar AFTER entry
                is_new_position = asset in self._positions_created_this_bar
                # BAR_EXTREME: use HIGH for HWM (longs), LOW for LWM (shorts)
                use_extremes = self.trail_hwm_source.value == "bar_extreme" and (
                    not is_new_position or self.trail_include_entry_bar_extremes
                )
                pos.update_water_marks(
                    current_price=self._current_prices[asset],
                    bar_high=self._current_highs.get(asset),
                    bar_low=self._current_lows.get(asset),
                    use_high_for_hwm=use_extremes,
                    use_low_for_lwm=use_extremes,
                )
            else:
                refresh_marks = True
        if refresh_marks:
            self.mark_account_positions()

    def _process_orders(
        self,
        use_open: bool = False,
        *,
        order_types: set[OrderType] | None = None,
        order_ids: set[str] | None = None,
        include_orders_this_bar: bool = False,
    ):
        """Process pending orders against current prices.

        Fill ordering is controlled by ``self.fill_ordering``:

        - EXIT_FIRST: All exits → mark-to-market → all entries (capital-efficient).
        - FIFO: Orders process in submission order with sequential cash updates.

        ``reject_on_insufficient_cash``, ``cash_buffer_pct``, ``partial_fills_allowed``,
        and ``share_type`` are all enforced here.

        Args:
            use_open: If True, use open prices (for next-bar mode at bar start).
        """
        self._capture_lifecycle_mutation(
            all_positions=True,
            all_pending_orders=True,
            all_asset_stats=True,
        )
        self._execution_engine.process_orders(
            use_open=use_open,
            order_types=order_types,
            order_ids=order_ids,
            include_orders_this_bar=include_orders_this_bar,
        )
