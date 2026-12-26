"""Backtesting engine orchestration."""

from __future__ import annotations

import inspect
import warnings
from copy import deepcopy
from datetime import date, datetime
from math import ceil
from typing import TYPE_CHECKING, Any

import polars as pl
from ml4t.specs import (
    LIFECYCLE_V1,
    ExecutionPolicy,
    HistoricalStrategyCompatibilityError,
    LifecyclePhase,
    LifecycleVersion,
    TimestampSemantics,
    negotiate_lifecycle_version,
)

from ._temporal import temporal_frame, timestamp_values
from .analytics import EquityCurve, TradeAnalyzer
from .analytics.metrics import calmar_ratio
from .benchmark import BenchmarkData
from .broker import Broker
from .capital import CapitalChange, index_capital_events
from .config import DataFrequency, ExecutionPrice
from .datafeed import DataFeed
from .funding import FundingPayment, index_funding_events
from .lifecycle import LifecycleDispatcher
from .models import CommissionModel, SlippageModel
from .preopen import default_execution_policy
from .runtime import RuntimeServices
from .sessions import session_date_for_timestamp
from .strategy import Strategy
from .types import ExecutionMode, OrderSide, OrderType

if TYPE_CHECKING:
    from .config import BacktestConfig
    from .result import BacktestResult

# Compare at most 20 dates; require min(4, 10% of sample) bars and 25% relative recovery.
_TIMEZONE_DIAGNOSTIC_MAX_DATES = 20
_TIMEZONE_DIAGNOSTIC_MAX_RETENTION = 0.5
_TIMEZONE_DIAGNOSTIC_MAX_REQUIRED_GAIN = 4
_TIMEZONE_DIAGNOSTIC_MIN_GAIN_FRACTION = 0.1
_TIMEZONE_DIAGNOSTIC_MIN_RELATIVE_GAIN = 1.25
_TIMEZONE_DIAGNOSTIC_NEAR_TOTAL_LOSS = 0.1


class Engine:
    """Event-driven backtesting engine.

    The Engine orchestrates the backtest by iterating through market data,
    managing the broker, and calling the strategy on each bar.
    Engine instances are single-use; create a new instance for each run.

    Execution Flow:
        1. Call on_start before any market bar is registered.
        2. Call on_prepare with the resolved config and no future feed data.
        3. For each accepted session bar, register data, process eligible
           deferred orders and risk, call the per-bar strategy callbacks, process
           configured current-bar orders, and record marked portfolio state.
        4. Call on_end after the final timestamp.
        5. Return closed trades plus marked open positions. The engine does not
           submit automatic end-of-data liquidation orders.

    Attributes:
        feed: DataFeed providing price and signal data
        strategy: Strategy implementing trading logic
        broker: Broker handling order execution and positions
        config: BacktestConfig with all behavioral settings
        equity_curve: List of (timestamp, equity) tuples

    Example:
        >>> from ml4t.backtest import Engine, DataFeed, Strategy, BacktestConfig
        >>>
        >>> class MyStrategy(Strategy):
        ...     def on_data(self, timestamp, data, context, broker):
        ...         for asset, bar in data.items():
        ...             if bar.get('signal', 0) > 0.5:
        ...                 broker.submit_order(asset, 100)
        >>>
        >>> feed = DataFeed(prices_df=df)
        >>> engine = Engine(feed=feed, strategy=MyStrategy())
        >>> result = engine.run()
        >>> print(result['total_return'])
    """

    def __init__(
        self,
        feed: DataFeed,
        strategy: Strategy,
        config: BacktestConfig | None = None,
        *,
        contract_specs: dict[str, Any] | None = None,
        market_impact_model: Any | None = None,
        commission_model: CommissionModel | None = None,
        slippage_model: SlippageModel | None = None,
        execution_limits: Any | None = None,
        funding_df: pl.DataFrame | None = None,
        settlement_events: pl.DataFrame | None = None,
        lifecycle_version: LifecycleVersion | str = LifecycleVersion.V1,
        execution_policy: ExecutionPolicy | None = None,
        target_intent_state: dict[str, Any] | None = None,
        holdings_sampling: str = "none",
        runtime: RuntimeServices | None = None,
        benchmark: BenchmarkData | None = None,
    ):
        from .config import BacktestConfig as ConfigCls

        negotiated_version = negotiate_lifecycle_version(lifecycle_version)
        if holdings_sampling not in {"none", "bar", "session", "fill_and_session"}:
            raise ValueError("holdings_sampling must be none, bar, session or fill_and_session")
        self.runtime = (
            runtime
            if runtime is not None
            else RuntimeServices()
            if (
                getattr(feed, "feature_metadata", None) is not None
                or getattr(slippage_model, "requires_observed_ohlc", False)
            )
            else None
        )
        self.holdings_sampling = holdings_sampling
        if benchmark is not None and not isinstance(benchmark, BenchmarkData):
            raise TypeError("benchmark must be prepared BenchmarkData")
        self._benchmark = benchmark
        self.holdings: list[tuple[Any, ...]] | None = [] if holdings_sampling != "none" else None
        self._validate_strategy_lifecycle(strategy)
        if config is None:
            config = ConfigCls()

        self.feed = feed
        self.strategy = strategy
        self.config = deepcopy(config).merge_feed_spec(getattr(feed, "feed_spec", None))
        if (
            holdings_sampling in {"session", "fill_and_session"}
            and self.config.resolved_calendar is None
        ):
            raise ValueError("session holdings sampling requires a calendar")
        self._session_holdings: dict[Any, tuple[int, list[tuple[Any, ...]]]] = {}
        self.execution_mode = self.config.execution_mode
        if (
            getattr(feed, "session_col", None) is not None
            and self.execution_mode != ExecutionMode.NEXT_BAR
        ):
            raise ValueError("session decisions require NEXT_BAR execution")
        self.lifecycle_version = negotiated_version
        self.execution_policy = execution_policy or default_execution_policy(self.config)
        self.broker = Broker.from_config(
            self.config,
            contract_specs=contract_specs,
            market_impact_model=market_impact_model,
            commission_model=commission_model,
            slippage_model=slippage_model,
            execution_limits=execution_limits,
        )
        if self.config.cancel_policy.value == "session_end":
            if self.config.resolved_calendar is None:
                raise ValueError("session_end cancellation requires a declared calendar")
            if self.config.resolved_timestamp_semantics not in {
                TimestampSemantics.EVENT_TIME,
                TimestampSemantics.BAR_CLOSE,
            }:
                raise ValueError(
                    "session_end cancellation requires declared physical timestamp_semantics"
                )
        self.broker._configure_result_capture(
            mark_times=holdings_sampling != "none",
            after_fill=holdings_sampling == "fill_and_session",
        )
        if funding_df is None:
            self._funding_events = {}
        else:
            prices_frame = feed.prices
            assert prices_frame is not None
            self._funding_events = index_funding_events(
                funding_df,
                list(feed.timestamps),
                set(prices_frame[feed._entity_col].unique().to_list()),
            )
        self.funding_payments: list[FundingPayment] = []
        self._capital_events = index_capital_events(
            getattr(feed, "capital_flows", None), list(feed.timestamps)
        )
        self.capital_changes: list[CapitalChange] = []
        actions = getattr(feed, "corporate_actions", None)
        self._corporate_actions = (
            self.broker._create_corporate_action_ledger(
                actions, feed.input_manifest, self.config, list(feed.timestamps)
            )
            if actions is not None
            else None
        )
        self._futures_ledger = self.broker._create_futures_ledger(
            settlement_events, list(feed.timestamps)
        )
        if self.broker.execution_price is ExecutionPrice.VWAP and not getattr(
            self.feed.feed_spec, "vwap_col", None
        ):
            raise ValueError(
                "execution_price is VWAP but the feed declares no VWAP column. Set "
                "FeedSpec.vwap_col to the column holding the volume-weighted average "
                "price. This is checked here, once, rather than at fill time: a missing "
                "column is a configuration error, while an individual bar with no VWAP is "
                "an ordinary no-trade bar that leaves its order unfilled."
            )
        self.equity_curve: list[tuple[datetime, float]] = []
        self.portfolio_state: list[tuple[datetime, float, float, float, float, int]] = []
        self.lifecycle_dispatcher = LifecycleDispatcher(
            strategy,
            LIFECYCLE_V1,
            retain_invocations=self.config.retain_lifecycle_history,
        )
        self.preopen_target_manager = self.broker._create_preopen_target_manager(
            self.execution_policy,
            self.lifecycle_version,
            calendar=self.config.resolved_calendar,
            timezone=self.config.resolved_timezone,
            session_start_time=self.config.resolved_session_start_time,
            data_frequency=self.config.resolved_data_frequency,
            timestamp_semantics=self.config.resolved_timestamp_semantics,
        )
        if target_intent_state is not None:
            self.preopen_target_manager.restore_state(target_intent_state)
        self._strategy_finalized = False
        self._accepted_market_event_count = 0

        # Calendar session enforcement (lazy initialized in run())
        self._calendar = None
        self._skipped_bars = 0
        self._has_run = False

    def run(self) -> BacktestResult:
        """Run backtest and return structured results.

        Returns:
            BacktestResult with trades, equity curve, metrics, and export methods.
            Call .to_dict() for backward-compatible dictionary output.

        Raises:
            RuntimeError: If a run was already started on this Engine instance.
        """
        if self._has_run:
            raise RuntimeError("Engine.run() was already started; create a new Engine for each run")
        verify_inputs = getattr(self.feed, "verify_input_integrity", None)
        if verify_inputs is not None:
            verify_inputs()
        self._has_run = True
        if self._benchmark is not None:
            self._validate_benchmark_coverage()
        if self.runtime is not None:
            self.runtime._bind(self)
        try:
            result = self._run_once()
            if verify_inputs is not None:
                verify_inputs()
            if self._benchmark is not None:
                result.benchmark = self._benchmark.select(
                    [time for time, _ in result.equity_curve],
                    timezone=self.config.resolved_timezone,
                )
                result.benchmark_metadata = self._benchmark.metadata
            return result
        except BaseException as failure:
            try:
                self._finalize_strategy()
            except BaseException as finalization_failure:
                failure.add_note(
                    "on_end also failed during cleanup: "
                    f"{type(finalization_failure).__name__}: {finalization_failure}"
                )
            raise
        finally:
            if self.runtime is not None:
                self.runtime._unbind()

    def _validate_benchmark_coverage(self) -> None:
        from .calendar import filter_to_trading_sessions

        if self.config.resolved_timestamp_semantics not in {
            TimestampSemantics.EVENT_TIME,
            TimestampSemantics.BAR_CLOSE,
        }:
            raise ValueError(
                "Benchmark alignment requires physical event_time/bar_close feed instants"
            )

        points = [
            point
            for point in self.feed.timestamps
            if self.runtime is None or self.runtime._accepts(point)
        ]
        frame = temporal_frame({"timestamp": points})
        if self.config.resolved_calendar is not None and self.config.enforce_sessions:
            frame = filter_to_trading_sessions(
                frame,
                self.config.resolved_calendar,
                naive_tz=self.config.resolved_timezone,
                timestamp_semantics=self.config.resolved_timestamp_semantics,
                bar_label=self.config.resolved_feed_spec.bar_label,
            )
        assert self._benchmark is not None
        self._benchmark.select(
            timestamp_values(frame["timestamp"]), timezone=self.config.resolved_timezone
        )

    def _run_once(self) -> BacktestResult:
        """Execute one guarded engine run."""

        # Lazy calendar initialization (zero cost if unused)
        is_trading_day_fn = None
        valid_intraday_bar_mask: bytearray | None = None
        use_session_labels = False
        timestamps = self.feed.timestamps
        if self.config and self.config.resolved_calendar:
            from .calendar import filter_to_trading_sessions, get_calendar, is_trading_day

            self._calendar = get_calendar(self.config.resolved_calendar)
            is_trading_day_fn = is_trading_day
            semantics = self.config.resolved_timestamp_semantics
            use_session_labels = semantics == TimestampSemantics.SESSION_LABEL or (
                semantics is None and self.config.resolved_data_frequency == DataFrequency.DAILY
            )

            if self.config.enforce_sessions and not use_session_labels:
                prices_frame = self.feed.prices
                timestamp_dtype = (
                    prices_frame.schema[self.feed.feed_spec.timestamp_col]
                    if prices_frame is not None
                    else None
                )
                naive_timestamps = (
                    isinstance(timestamp_dtype, pl.Datetime) and timestamp_dtype.time_zone is None
                )
                timestamp_frame = temporal_frame(
                    {
                        "timestamp": timestamps,
                        "__feed_bar_index": range(len(timestamps)),
                    }
                )
                filtered = filter_to_trading_sessions(
                    timestamp_frame,
                    self.config.resolved_calendar,
                    naive_tz=self.config.resolved_timezone,
                    timestamp_semantics=self.config.resolved_timestamp_semantics,
                    bar_label=self.config.resolved_feed_spec.bar_label,
                )
                retained_bars = len(filtered)
                total_bars = len(timestamp_frame)
                calendar_id = self.config.resolved_calendar
                retention = retained_bars / total_bars if total_bars else 1.0
                calendar_timezone = str(self._calendar.tz)
                compare_calendar_timezone = (
                    naive_timestamps
                    and self.config.resolved_timezone != calendar_timezone
                    and retention <= _TIMEZONE_DIAGNOSTIC_MAX_RETENTION
                )
                configured_sample_retained = retained_bars
                alternative_sample_retained = retained_bars
                sample_bars = total_bars
                if compare_calendar_timezone:
                    sample_dates: set[date] = set()
                    sample_bars = 0
                    for sample_bars, timestamp in enumerate(timestamps, start=1):
                        sample_date = timestamp.date()
                        if (
                            sample_date not in sample_dates
                            and len(sample_dates) == _TIMEZONE_DIAGNOSTIC_MAX_DATES
                        ):
                            sample_bars -= 1
                            break
                        sample_dates.add(sample_date)
                    diagnostic_frame = timestamp_frame.head(sample_bars)
                    if sample_bars != total_bars:
                        configured_sample_retained = len(
                            filter_to_trading_sessions(
                                diagnostic_frame,
                                calendar_id,
                                naive_tz=self.config.resolved_timezone,
                                timestamp_semantics=self.config.resolved_timestamp_semantics,
                                bar_label=self.config.resolved_feed_spec.bar_label,
                            )
                        )
                    alternative_sample_retained = len(
                        filter_to_trading_sessions(
                            diagnostic_frame,
                            calendar_id,
                            naive_tz=calendar_timezone,
                            timestamp_semantics=self.config.resolved_timestamp_semantics,
                            bar_label=self.config.resolved_feed_spec.bar_label,
                        )
                    )
                if configured_sample_retained:
                    relative_retention_gain = (
                        alternative_sample_retained / configured_sample_retained
                    )
                elif alternative_sample_retained:
                    relative_retention_gain = float("inf")
                else:
                    relative_retention_gain = 1.0
                minimum_absolute_gain = max(
                    1,
                    min(
                        _TIMEZONE_DIAGNOSTIC_MAX_REQUIRED_GAIN,
                        ceil(sample_bars * _TIMEZONE_DIAGNOSTIC_MIN_GAIN_FRACTION),
                    ),
                )
                alternative_timezone_explains_loss = (
                    compare_calendar_timezone
                    and alternative_sample_retained - configured_sample_retained
                    >= minimum_absolute_gain
                    and relative_retention_gain >= _TIMEZONE_DIAGNOSTIC_MIN_RELATIVE_GAIN
                )
                possible_session_misconfiguration = (
                    retention <= _TIMEZONE_DIAGNOSTIC_NEAR_TOTAL_LOSS
                    or alternative_timezone_explains_loss
                )
                should_warn = possible_session_misconfiguration and any(
                    is_trading_day_fn(calendar_id, feed_date)
                    for feed_date in {ts.date() for ts in timestamps}
                )
                if should_warn:
                    timezone_note = ""
                    if alternative_timezone_explains_loss:
                        timezone_note = (
                            f" Interpreting naive timestamps as {calendar_timezone!r} would "
                            f"retain {alternative_sample_retained} bars instead of "
                            f"{configured_sample_retained} in a {sample_bars}-bar sample."
                        )
                    elif naive_timestamps:
                        timezone_note = (
                            f" Naive timestamps were interpreted as "
                            f"{self.config.resolved_timezone!r}."
                        )
                    warnings.warn(
                        f"Session filtering for {self.config.resolved_calendar!r} retained "
                        f"{retained_bars} of {total_bars} intraday bars.{timezone_note} "
                        "Verify the configured calendar, data timezone, and session coverage.",
                        UserWarning,
                        stacklevel=2,
                    )
                valid_intraday_bar_mask = bytearray(len(timestamps))
                for index in filtered["__feed_bar_index"]:
                    valid_intraday_bar_mask[index] = 1

        if self._funding_events and self.config.enforce_sessions and self._calendar:
            if use_session_labels:
                assert is_trading_day_fn is not None
                calendar_id = self.config.resolved_calendar
                assert calendar_id is not None
                accepted = {
                    ts
                    for ts in timestamps
                    if is_trading_day_fn(
                        calendar_id, self.feed._session_by_timestamp.get(ts, ts.date())
                    )
                }
            else:
                accepted = {
                    ts
                    for index, ts in enumerate(timestamps)
                    if valid_intraday_bar_mask is not None and valid_intraday_bar_mask[index]
                }
            filtered_events = self._funding_events.keys() - accepted
            if filtered_events:
                raise ValueError("funding event timestamp is excluded by session filtering")

        self.lifecycle_dispatcher.dispatch(
            LifecyclePhase.RUN_START,
            self.broker,
            self.broker,
        )
        self.lifecycle_dispatcher.dispatch(
            LifecyclePhase.CAUSAL_INITIALIZATION,
            self.broker,
            self.broker,
            self.config,
        )

        if self.runtime is not None:
            self.runtime.scheduler._prepare()

        session_mode = getattr(self.feed, "session_col", None) is not None
        session_assets: dict[str, dict[str, Any]] = {}
        session_context: dict[str, Any] = {}
        expire_orders = (
            self.broker._expire_session_orders
            if self.config.cancel_policy.value == "session_end"
            else None
        )
        corporate_actions = self._corporate_actions
        futures_ledger = self._futures_ledger
        for feed_bar_index, (timestamp, assets_data, context) in enumerate(self.feed):
            # Calendar session enforcement
            calendar_id = self.config.resolved_calendar if self.config else None
            if (
                self._calendar
                and calendar_id
                and self.config
                and self.config.enforce_sessions
                and is_trading_day_fn
            ):
                # Session labels use dates; instants use precomputed session intervals.
                if use_session_labels:
                    session_date = (
                        self.feed._session_by_timestamp[timestamp]
                        if session_mode
                        else session_date_for_timestamp(
                            timestamp,
                            calendar=calendar_id,
                            timezone=self.config.resolved_timezone,
                            session_start_time=self.config.resolved_session_start_time,
                            data_frequency=self.config.resolved_data_frequency,
                            timestamp_semantics=self.config.resolved_timestamp_semantics,
                        )
                    )
                    if not is_trading_day_fn(calendar_id, session_date):
                        self._skipped_bars += 1
                        continue
                elif valid_intraday_bar_mask is None or not valid_intraday_bar_mask[feed_bar_index]:
                    self._skipped_bars += 1
                    continue

            unobserved_opens = getattr(assets_data, "_unobserved_opens", None)
            if self.runtime is not None:
                if not self.runtime._accepts(timestamp):
                    continue
                self.runtime.scheduler._before_event(timestamp, has_price_event=bool(assets_data))
                if corporate_actions is not None:
                    corporate_actions.advance(timestamp)
                if futures_ledger is not None:
                    futures_ledger.advance(timestamp)
                assets_data = self.runtime._advance(timestamp, assets_data)
                context = self.runtime._mask_context(timestamp, context)

            if expire_orders is not None:
                expire_orders(timestamp, after_event=False)

            if corporate_actions is not None and self.runtime is None:
                corporate_actions.advance(timestamp)
            if futures_ledger is not None and self.runtime is None:
                futures_ledger.advance(timestamp)

            prices = getattr(assets_data, "_prices", None)
            opens = getattr(assets_data, "_opens", None)
            highs = getattr(assets_data, "_highs", None)
            lows = getattr(assets_data, "_lows", None)
            closes = getattr(assets_data, "_closes", None)
            volumes = getattr(assets_data, "_volumes", None)
            # Not in the None-check below: a feed with no vwap_col legitimately has no
            # VWAP cache, and that is not a reason to take the slow rebuild path. An
            # empty cache is the correct value; the broker refuses at fill time if a
            # VWAP execution price is then asked for.
            vwaps = getattr(assets_data, "_vwaps", None) or {}
            bids = getattr(assets_data, "_bids", None)
            asks = getattr(assets_data, "_asks", None)
            mids = getattr(assets_data, "_mids", None)
            bid_sizes = getattr(assets_data, "_bid_sizes", None)
            ask_sizes = getattr(assets_data, "_ask_sizes", None)
            signals = getattr(assets_data, "_signals", None)

            if (
                prices is None
                or opens is None
                or highs is None
                or lows is None
                or closes is None
                or volumes is None
                or bids is None
                or asks is None
                or mids is None
                or bid_sizes is None
                or ask_sizes is None
                or signals is None
            ):
                prices = {
                    a: price
                    for a, d in assets_data.items()
                    if (price := d.get("price", d.get("close"))) is not None
                }
                opens = {}
                highs = {}
                lows = {}
                closes = {
                    a: close
                    for a, d in assets_data.items()
                    if (close := d.get("close", d.get("price"))) is not None
                }
                missing_opens = set()
                for asset, data in assets_data.items():
                    base_price = data.get("close")
                    if base_price is None:
                        base_price = data.get("price")
                    observed_open = data.get("open")
                    if observed_open is None:
                        missing_opens.add(asset)
                    opens[asset] = observed_open if observed_open is not None else base_price
                    highs[asset] = data.get("high") if data.get("high") is not None else base_price
                    lows[asset] = data.get("low") if data.get("low") is not None else base_price
                if missing_opens:
                    unobserved_opens = missing_opens | (unobserved_opens or set())
                volumes = {a: d.get("volume", 0) for a, d in assets_data.items()}
                vwaps = {a: d["vwap"] for a, d in assets_data.items() if d.get("vwap") is not None}
                bids = {a: d["bid"] for a, d in assets_data.items() if d.get("bid") is not None}
                asks = {a: d["ask"] for a, d in assets_data.items() if d.get("ask") is not None}
                mids = {a: d["mid"] for a, d in assets_data.items() if d.get("mid") is not None}
                bid_sizes = {
                    a: d["bid_size"]
                    for a, d in assets_data.items()
                    if d.get("bid_size") is not None
                }
                ask_sizes = {
                    a: d["ask_size"]
                    for a, d in assets_data.items()
                    if d.get("ask_size") is not None
                }
                signals = {a: d.get("signals", {}) for a, d in assets_data.items()}

            self.broker._update_time(
                timestamp,
                prices,
                opens,
                highs,
                lows,
                closes,
                volumes,
                vwaps,
                bids,
                asks,
                mids,
                bid_sizes,
                ask_sizes,
                signals,
                unobserved_opens=unobserved_opens,
            )
            if corporate_actions is not None:
                corporate_actions.refresh()
            if session_mode:
                session_assets.update(assets_data)
                session_context.update(context)
            capital_events = self._capital_events.get(timestamp)
            if capital_events:
                self.capital_changes.extend(self.broker._apply_capital_events(capital_events))
            funding_events = self._funding_events.get(timestamp)
            if funding_events:
                self.funding_payments.extend(self.broker._apply_funding(funding_events))

            # Process pending exits from NEXT_BAR_OPEN mode (fills at open)
            # before opening targets are sized against the resulting positions.
            pending_exits = self.broker._process_pending_exits()
            if pending_exits:
                self.broker._process_orders(
                    use_open=True,
                    order_ids={order.order_id for order in pending_exits},
                )

            self.preopen_target_manager.process_opening(timestamp)

            # Evaluate position rules (stops, trails, etc.) - generates exit orders
            self.broker.evaluate_position_rules()

            if self.execution_mode == ExecutionMode.NEXT_BAR:
                # Process same-cycle risk exits before ordinary strategy decisions.
                self.broker._process_orders(use_open=True)
                if futures_ledger is not None:
                    futures_ledger.on_mark(timestamp, "before_callbacks")
                if self.runtime is not None:
                    self.runtime.scheduler._on_event(timestamp, assets_data, context, opening=True)
                # Strategy generates new orders
                if not session_mode or timestamp in self.feed._session_decision_timestamps:
                    self._dispatch_market_event(
                        timestamp,
                        session_assets if session_mode else assets_data,
                        session_context if session_mode else context,
                    )
                    session_assets = {}
                    session_context = {}
                if self.runtime is not None:
                    self.runtime.scheduler._on_event(timestamp, assets_data, context, opening=False)
                if self.broker._has_account_controls():
                    self.broker.validate_account_controls(boundary="after_callbacks")
                # MOC orders are the one next-bar exception: they execute on the
                # current bar close after strategy logic runs.
                self.broker._process_orders(
                    order_types={OrderType.MOC},
                    include_orders_this_bar=not session_mode,
                )
            else:
                # Same-bar mode: process before and after strategy
                self.broker._process_orders()
                if futures_ledger is not None:
                    futures_ledger.on_mark(timestamp, "before_callbacks")
                if self.runtime is not None:
                    self.runtime.scheduler._on_event(timestamp, assets_data, context, opening=True)
                self._dispatch_market_event(timestamp, assets_data, context)
                if self.runtime is not None:
                    self.runtime.scheduler._on_event(timestamp, assets_data, context, opening=False)
                if self.broker._has_account_controls():
                    self.broker.validate_account_controls(boundary="after_callbacks")
                self.broker._process_orders()

            self.preopen_target_manager.reconcile(timestamp)
            if expire_orders is not None:
                expire_orders(timestamp, after_event=True)
            if self.broker._has_account_controls():
                self.broker.validate_account_controls(boundary="after_fills")
                self.broker._validate_session_end_account_controls(timestamp)

            # Update water marks at END of bar, AFTER all orders processed
            # This ensures new positions get their HWM updated from entry bar's high
            # VBT Pro behavior: HWM updated at bar end, used in NEXT bar's trail evaluation
            if futures_ledger is not None:
                futures_ledger.on_mark(timestamp, "after_fills")
            self.broker._update_water_marks()

            self._record_portfolio_state(timestamp)
            if self.runtime is not None:
                self.runtime.scheduler._after_event(timestamp)

        self._finalize_strategy()
        self.strategy._validate_completed_run()
        self.broker._validate_completed_run(self._accepted_market_event_count)
        self.lifecycle_dispatcher.validate_completed_run(self._accepted_market_event_count)
        return self._generate_results()

    @staticmethod
    def _validate_strategy_lifecycle(strategy: Strategy) -> None:
        strategy_type = type(strategy)
        if getattr(strategy_type, "on_before_risk", None) is not None:
            raise HistoricalStrategyCompatibilityError(
                strategy_type.__name__,
                "on_before_risk",
                LifecyclePhase.PRE_OPEN,
            )
        parameters = tuple(inspect.signature(strategy_type.on_prepare).parameters.values())
        positional = tuple(
            parameter
            for parameter in parameters
            if parameter.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        )
        if any(parameter.name == "timestamps" for parameter in parameters) or len(positional) > 3:
            raise HistoricalStrategyCompatibilityError(
                strategy_type.__name__,
                "on_prepare(timestamps)",
                LifecyclePhase.CAUSAL_INITIALIZATION,
            )

    def _dispatch_market_event(
        self,
        timestamp: datetime,
        assets_data: Any,
        context: dict[str, Any],
    ) -> None:
        self._accepted_market_event_count += 1
        # Opening fills use opening marks for buying power. At the strategy callback,
        # position P&L must use the same configured marks as the account snapshot.
        if self.execution_mode == ExecutionMode.NEXT_BAR:
            self.broker.mark_account_positions()
        self.lifecycle_dispatcher.dispatch(
            LifecyclePhase.MARKET_EVENT,
            self.broker,
            timestamp,
            assets_data,
            context,
            self.broker,
            event_time=timestamp,
        )

    def _finalize_strategy(self) -> None:
        if (
            self._strategy_finalized
            or self.lifecycle_dispatcher.callback_counts[LifecyclePhase.RUN_START] == 0
        ):
            return
        self._strategy_finalized = True
        self.lifecycle_dispatcher.dispatch(
            LifecyclePhase.RUN_END,
            self.broker,
            self.broker,
        )

    def run_dict(self) -> dict[str, Any]:
        """Run backtest and return dictionary (backward compatible).

        This is equivalent to run().to_dict() but more explicit for code
        that requires dictionary output.

        Returns:
            Dictionary with metrics, trades, and equity curve.

        Raises:
            RuntimeError: If a run was already started on this Engine instance.
        """
        return self.run().to_dict()

    def _advance_account_events(self, timestamp: datetime) -> None:
        if self._corporate_actions is not None:
            self._corporate_actions.advance(timestamp)
        if self._futures_ledger is not None:
            self._futures_ledger.advance(timestamp)

    def _record_portfolio_state(self, timestamp: datetime) -> None:
        """Capture per-bar NAV and explicitly sampled observed positions."""
        observation = len(self.portfolio_state)
        state, holdings = self.broker._observe_portfolio(
            timestamp, observation, include_holdings=self.holdings is not None
        )
        self.equity_curve.append((timestamp, state[0]))
        self.portfolio_state.append((timestamp, state[0], state[1], state[2], state[3], state[4]))
        if holdings is not None:
            if self.holdings_sampling == "bar":
                assert self.holdings is not None
                self.holdings.extend((timestamp, observation, *row) for row in holdings)
            else:
                session = session_date_for_timestamp(
                    timestamp,
                    calendar=self.config.resolved_calendar,
                    timezone=self.config.resolved_timezone,
                    session_start_time=self.config.resolved_session_start_time,
                    data_frequency=self.config.resolved_data_frequency,
                    timestamp_semantics=self.config.resolved_timestamp_semantics,
                    bar_label=self.config.resolved_feed_spec.bar_label,
                )
                self._session_holdings[session] = (observation, holdings)

    def _result_observations(self):
        if self.holdings_sampling in {"none", "bar"}:
            metadata = (
                []
                if self.holdings_sampling == "none"
                else [("bar", True, None)] * len(self.portfolio_state)
            )
            return list(self.portfolio_state), self.holdings, metadata
        selected = dict(self._session_holdings.values())
        events = []
        for index, row in enumerate(self.portfolio_state):
            holdings = selected.get(index)
            kind = "session_last_observed" if holdings is not None else "bar"
            events.append((row[0], len(self.broker.fills), row, holdings, kind, None))
        for sequence, timestamp, state, holdings in self.broker._observed_fill_accounts():
            events.append(
                (timestamp, sequence, (timestamp, *state), holdings, "after_fill", sequence)
            )
        events.sort(key=lambda event: (event[0], event[1]))
        account, captured, metadata = [], [], []
        for timestamp, _, state, holdings, kind, sequence in events:
            observation = len(account)
            account.append(state)
            metadata.append((kind, holdings is not None, sequence))
            if holdings is not None:
                captured.extend((timestamp, observation, *row) for row in holdings)
        return account, captured, metadata

    def _build_activity_metrics(self) -> dict[str, int | float]:
        """Compute fill and portfolio activity metrics."""
        if not self.broker.fills:
            avg_open_positions = (
                sum(state[5] for state in self.portfolio_state) / len(self.portfolio_state)
                if self.portfolio_state
                else 0.0
            )
            max_open_positions = max((state[5] for state in self.portfolio_state), default=0)
            return {
                "num_orders": len(self.broker.orders),
                "num_rejected_orders": len(self.broker.get_rejected_orders()),
                "num_fills": 0,
                "num_rebalance_events": 0,
                "unique_symbols_traded": 0,
                "total_filled_notional": 0.0,
                "avg_turnover": 0.0,
                "max_turnover": 0.0,
                "avg_open_positions": avg_open_positions,
                "max_open_positions": max_open_positions,
            }

        fill_notional_by_timestamp: dict[datetime, float] = {}
        total_filled_notional = 0.0
        traded_symbols: set[str] = set()
        rebalance_events: set[str | datetime] = set()

        for fill in self.broker.fills:
            multiplier = self.broker.get_multiplier(fill.asset)
            notional = abs(fill.quantity) * fill.price * multiplier
            total_filled_notional += notional
            fill_notional_by_timestamp[fill.timestamp] = (
                fill_notional_by_timestamp.get(fill.timestamp, 0.0) + notional
            )
            traded_symbols.add(fill.asset)
            rebalance_events.add(fill.rebalance_id or fill.timestamp)

        turnovers = [
            fill_notional_by_timestamp.get(timestamp, 0.0) / equity if equity else 0.0
            for timestamp, equity, *_ in self.portfolio_state
        ]
        avg_open_positions = (
            sum(state[5] for state in self.portfolio_state) / len(self.portfolio_state)
            if self.portfolio_state
            else 0.0
        )
        max_open_positions = max((state[5] for state in self.portfolio_state), default=0)

        return {
            "num_orders": len(self.broker.orders),
            "num_rejected_orders": len(self.broker.get_rejected_orders()),
            "num_fills": len(self.broker.fills),
            "num_rebalance_events": len(rebalance_events),
            "unique_symbols_traded": len(traded_symbols),
            "total_filled_notional": total_filled_notional,
            "avg_turnover": sum(turnovers) / len(turnovers) if turnovers else 0.0,
            "max_turnover": max(turnovers, default=0.0),
            "avg_open_positions": avg_open_positions,
            "max_open_positions": max_open_positions,
        }

    def _generate_results(self) -> BacktestResult:
        """Generate backtest results with full analytics."""
        from .result import BacktestResult
        from .types import Trade

        retain_intent_history = self.config.retain_intent_history
        callback_counts = self.lifecycle_dispatcher.callback_counts
        contract_evidence = {
            "lifecycle_version": self.lifecycle_version.value,
            "lifecycle_callback_counts": {
                phase.value: callback_counts[phase] for phase in LifecyclePhase
            },
            "lifecycle_invocations": [],
            "execution_policy": self.execution_policy.to_dict(),
            "target_intent_count": self.preopen_target_manager.target_count,
            "child_order_intent_count": self.preopen_target_manager.child_count,
            "intent_reconciliation_count": self.preopen_target_manager.reconciliation_count,
            "target_rule_reconciliation_count": (
                self.preopen_target_manager.target_rule_reconciliation_count
            ),
            "target_intents": [],
            "child_order_intents": [],
            "intent_reconciliations": [],
            "target_rule_reconciliations": [],
        }
        if retain_intent_history:
            contract_evidence.update(
                {
                    "trace_orders": [
                        {
                            "order_id": order.order_id,
                            "child_intent_id": order.child_intent_id,
                            "asset": order.asset,
                            "side": order.side.value,
                            "quantity": order.quantity,
                            "status": order.status.value,
                            "created_at": order.created_at.isoformat()
                            if order.created_at
                            else None,
                            "cancelled_at": (
                                order.cancelled_at.isoformat() if order.cancelled_at else None
                            ),
                            "rejection_reason": order.rejection_reason,
                            "replaces_order_id": None,
                        }
                        for order in self.broker.orders
                        if order.child_intent_id is not None
                    ],
                    "target_intents": [
                        intent.to_dict() for intent in self.preopen_target_manager.targets
                    ],
                    "child_order_intents": [
                        child.to_dict() for child in self.preopen_target_manager.children
                    ],
                    "intent_reconciliations": [
                        record.to_dict() for record in self.preopen_target_manager.reconciliations
                    ],
                    "target_rule_reconciliations": [
                        record.to_dict()
                        for record in self.preopen_target_manager.target_rule_reconciliations
                    ],
                }
            )
        if self.config.retain_lifecycle_history:
            contract_evidence["lifecycle_invocations"] = [
                {
                    "phase": invocation.phase.value,
                    "callback": invocation.callback,
                    "event_time": invocation.event_time.isoformat()
                    if invocation.event_time is not None
                    else None,
                }
                for invocation in self.lifecycle_dispatcher.invocations
            ]

        if len(self.capital_changes) != sum(map(len, self._capital_events.values())):
            raise ValueError("capital flow occurs outside accepted calendar observations")

        observed_account, observed_holdings, observation_metadata = self._result_observations()

        action_records = (
            None if self._corporate_actions is None else deepcopy(self._corporate_actions.records)
        )
        action_entitlements = (
            None
            if self._corporate_actions is None
            else deepcopy(
                sorted(
                    [
                        *self._corporate_actions.completed,
                        *self._corporate_actions.entitlements.values(),
                    ],
                    key=lambda entry: (entry["entitlement_at"], entry["source"], entry["event_id"]),
                )
            )
        )
        action_receivables = self.broker._corporate_receivable_observations(
            observed_account, observation_metadata
        )
        accounting_observations = self.broker._accounting_observations(
            observed_account, observation_metadata
        )
        instrument_accounting = (
            {
                asset: {
                    "accounting_method": "futures_variation",
                    "settlement_policy": mode,
                    "currency": self.broker._get_contract_currency(asset),
                    "multiplier": self.broker.get_multiplier(asset),
                }
                for asset, mode in self.broker.account.futures_methods.items()
            }
            if self.broker.account.futures_methods is not None
            else None
        )
        futures_settlements = (
            deepcopy(self._futures_ledger.records) if self._futures_ledger is not None else None
        )
        futures_rolls = self.broker._observed_rolls()
        account_method = (
            "per_instrument" if instrument_accounting is not None else "signed_notional"
        )

        if not self.equity_curve:
            # Return empty result for no-data case
            return BacktestResult(
                trades=[],
                equity_curve=[],
                fills=[],
                rejected_orders=self.broker.get_rejected_orders(),
                funding_payments=list(self.funding_payments),
                predictions=self.feed.signals,
                portfolio_state=[],
                metrics={
                    "skipped_bars": self._skipped_bars,
                    "num_orders": len(self.broker.orders),
                    "num_rejected_orders": len(self.broker.get_rejected_orders()),
                    "total_funding": 0.0,
                    "num_funding_events": 0,
                    **contract_evidence,
                },
                config=deepcopy(self.config),
                initial_capital=self.config.initial_cash,
                returns_include_commissions=True,
                account_method=account_method,
                instrument_accounting=instrument_accounting,
                accounting_observations=accounting_observations,
                futures_settlements=futures_settlements,
                futures_rolls=futures_rolls,
                input_provenance=getattr(self.feed, "input_provenance", None),
                holdings=observed_holdings,
                observation_metadata=observation_metadata,
                recorded_variables=self.broker._recorded_variables(),
                holdings_sampling=self.holdings_sampling,
                capital_changes=list(self.capital_changes),
                corporate_actions=action_records,
                corporate_entitlements=action_entitlements,
                corporate_receivables=action_receivables,
            )

        # Build EquityCurve from raw data
        equity = EquityCurve.from_config(self.config)
        equity.capital_changes = list(self.capital_changes)
        for ts, value in self.equity_curve:
            equity.append(ts, value)

        # Collect all trades (closed + open)
        all_trades = list(self.broker.trades)  # Closed trades

        # Add open positions as trades with status="open" (mark-to-market)
        if self.equity_curve:
            last_timestamp = self.equity_curve[-1][0]
            for asset, pos in self.broker.positions.items():
                # Get last known price for this asset
                last_price, _, _ = self.broker._position_mark(asset, pos)
                entry_quote = pos.context.get("entry_quote_context", {})
                exit_quote = self.broker.get_quote_context(
                    asset,
                    OrderSide.BUY if pos.quantity < 0 else OrderSide.SELL,
                )

                # Calculate mark-to-market PnL (include multiplier for futures)
                pnl = (
                    last_price - pos.entry_price
                ) * pos.quantity * pos.multiplier - pos.entry_commission
                raw_pct = (
                    (last_price - pos.entry_price) / pos.entry_price if pos.entry_price else 0.0
                )
                pnl_pct = raw_pct if pos.quantity > 0 else -raw_pct

                open_trade = Trade(
                    symbol=asset,  # Asset identifier (Position.asset -> Trade.symbol)
                    entry_time=pos.entry_time,
                    exit_time=last_timestamp,  # Mark-to-market time
                    entry_price=pos.entry_price,
                    exit_price=last_price,  # Mark-to-market price
                    quantity=pos.quantity,
                    pnl=pnl,
                    pnl_percent=pnl_pct,
                    bars_held=pos.bars_held,
                    fees=pos.entry_commission,  # Only entry fees so far
                    exit_slippage=0.0,  # No exit slippage yet
                    exit_reason="end_of_backtest",
                    status="open",
                    mfe=pos.max_favorable_excursion,
                    mae=pos.max_adverse_excursion,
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
                all_trades.append(open_trade)

        # Realized-P&L metrics include partial reductions. TradeAnalyzer limits
        # lifecycle metrics such as holding period and excursions to full closes.
        realized_trades = [t for t in all_trades if t.status in {"closed", "partial"}]
        trade_analyzer = TradeAnalyzer(realized_trades)
        activity_metrics = self._build_activity_metrics()

        # Build metrics dictionary (backward compatible)
        metrics = {
            # Core metrics (backward compatible)
            "initial_cash": equity.initial_value,
            "final_value": equity.final_value,
            "total_return": equity.total_return,
            "total_return_pct": equity.total_return * 100,
            "max_drawdown": abs(equity.max_dd),  # Keep as positive for backward compat
            "max_drawdown_pct": abs(equity.max_dd) * 100,
            "num_trades": trade_analyzer.num_trades,
            "winning_trades": trade_analyzer.num_winners,
            "losing_trades": trade_analyzer.num_losers,
            "win_rate": trade_analyzer.win_rate,
            # Commission/slippage from fills (includes open positions)
            "total_commission": sum(f.commission for f in self.broker.fills),
            "total_slippage": sum(t.total_slippage_cost for t in all_trades),
            "total_funding": sum(payment.cash_delta for payment in self.funding_payments),
            "total_external_flow": sum(change.cash_delta for change in self.capital_changes),
            "num_capital_changes": len(self.capital_changes),
            "num_funding_events": len(self.funding_payments),
            # Additional metrics
            "sharpe": equity.sharpe,
            "sortino": equity.sortino,
            "calmar": calmar_ratio(equity.cagr, equity.max_dd),
            "cagr": equity.cagr,
            "volatility": equity.volatility,
            "profit_factor": trade_analyzer.profit_factor,
            # Per-trade return metrics (percentage-based, direction-aware)
            "expectancy": trade_analyzer.expectancy,
            "avg_trade": trade_analyzer.avg_trade,
            "avg_win": trade_analyzer.avg_win,
            "avg_loss": trade_analyzer.avg_loss,
            "largest_win": trade_analyzer.largest_win,
            "largest_loss": trade_analyzer.largest_loss,
            "payoff_ratio": trade_analyzer.payoff_ratio,
            # Cost decomposition
            "total_gross_pnl": trade_analyzer.total_gross_pnl,
            "total_costs": trade_analyzer.total_costs,
            "avg_cost_drag": trade_analyzer.avg_cost_drag,
            "gross_profit_factor": trade_analyzer.gross_profit_factor,
            # Calendar enforcement
            "skipped_bars": self._skipped_bars,
            # Activity and exposure summaries
            **activity_metrics,
            **contract_evidence,
        }

        return BacktestResult(
            trades=all_trades,  # Includes both closed and open trades
            corporate_actions=action_records,
            corporate_entitlements=action_entitlements,
            corporate_receivables=action_receivables,
            equity_curve=list(self.equity_curve),
            fills=list(self.broker.fills),
            rejected_orders=self.broker.get_rejected_orders(),
            funding_payments=list(self.funding_payments),
            predictions=self.feed.signals,
            portfolio_state=observed_account,
            metrics=metrics,
            config=deepcopy(self.config),
            initial_capital=self.config.initial_cash,
            returns_include_commissions=True,
            account_method=account_method,
            instrument_accounting=instrument_accounting,
            accounting_observations=accounting_observations,
            futures_settlements=futures_settlements,
            futures_rolls=futures_rolls,
            input_provenance=getattr(self.feed, "input_provenance", None),
            holdings=observed_holdings,
            observation_metadata=observation_metadata,
            recorded_variables=self.broker._recorded_variables(),
            holdings_sampling=self.holdings_sampling,
            capital_changes=list(self.capital_changes),
            equity=equity,
            trade_analyzer=trade_analyzer,
        )

    @classmethod
    def from_config(
        cls,
        feed: DataFeed,
        strategy: Strategy,
        config: BacktestConfig,
        *,
        contract_specs: dict[str, Any] | None = None,
        market_impact_model: Any | None = None,
        commission_model: CommissionModel | None = None,
        slippage_model: SlippageModel | None = None,
        execution_limits: Any | None = None,
        funding_df: pl.DataFrame | None = None,
        settlement_events: pl.DataFrame | None = None,
        lifecycle_version: LifecycleVersion | str = LifecycleVersion.V1,
        execution_policy: ExecutionPolicy | None = None,
        target_intent_state: dict[str, Any] | None = None,
        holdings_sampling: str = "none",
        runtime: RuntimeServices | None = None,
        benchmark: BenchmarkData | None = None,
    ) -> Engine:
        """Create an Engine instance from a BacktestConfig.

        Equivalent to ``Engine(feed, strategy, config)``. Kept as a convenience
        for code that reads more clearly with a named constructor.

        Args:
            feed: DataFeed with price data
            strategy: Strategy to execute
            config: BacktestConfig with all behavioral settings
            contract_specs: Per-asset contract specifications (futures multipliers, etc.)
            market_impact_model: Market impact model for fill simulation
            commission_model: Explicit native fee model overriding configured fee rates
            slippage_model: Explicit native slippage model overriding configured rates
            execution_limits: Execution limits (max order size, etc.)
            funding_df: Timestamped funding rates or amounts for named assets
            runtime: Optional causal market/history and callback services for this run

        Returns:
            Configured Engine instance
        """
        return cls(
            feed,
            strategy,
            config,
            contract_specs=contract_specs,
            market_impact_model=market_impact_model,
            commission_model=commission_model,
            slippage_model=slippage_model,
            execution_limits=execution_limits,
            funding_df=funding_df,
            settlement_events=settlement_events,
            lifecycle_version=lifecycle_version,
            execution_policy=execution_policy,
            target_intent_state=target_intent_state,
            holdings_sampling=holdings_sampling,
            runtime=runtime,
            benchmark=benchmark,
        )


# === Convenience Function ===


def run_backtest(
    prices: pl.DataFrame | str,
    strategy: Strategy,
    signals: pl.DataFrame | str | None = None,
    context: pl.DataFrame | str | None = None,
    config: BacktestConfig | str | None = None,
    *,
    feed_spec: Any | None = None,
    contract: Any | None = None,
    contract_specs: dict[str, Any] | None = None,
    market_impact_model: Any | None = None,
    commission_model: CommissionModel | None = None,
    slippage_model: SlippageModel | None = None,
    execution_limits: Any | None = None,
    funding_df: pl.DataFrame | None = None,
    settlement_events: pl.DataFrame | None = None,
    capital_flows: pl.DataFrame | None = None,
    corporate_actions: pl.DataFrame | None = None,
    input_manifest: dict[str, Any] | None = None,
    lifecycle_version: LifecycleVersion | str = LifecycleVersion.V1,
    execution_policy: ExecutionPolicy | None = None,
    target_intent_state: dict[str, Any] | None = None,
    holdings_sampling: str = "none",
    runtime: RuntimeServices | None = None,
    benchmark: BenchmarkData | None = None,
) -> BacktestResult:
    """Run a backtest with minimal setup.

    Args:
        prices: Price DataFrame or path to parquet file
        strategy: Strategy instance to execute
        signals: Optional signals DataFrame or path
        context: Optional context DataFrame or path
        config: BacktestConfig instance, preset name (str), or None for defaults
        feed_spec: Optional shared dataset contract for schema and temporal metadata
        contract: Alias for feed_spec
        contract_specs: Per-asset contract specifications (futures multipliers, etc.)
        market_impact_model: Market impact model for fill simulation
        commission_model: Explicit native fee model overriding configured fee rates
        slippage_model: Explicit native slippage model overriding configured rates
        execution_limits: Execution limits (max order size, etc.)
        funding_df: Timestamped funding rates or amounts for named assets
        runtime: Optional causal market/history and callback services for this run

    Returns:
        BacktestResult with metrics, trades, equity curve, and export methods.

    Example:
        # Using config preset
        result = run_backtest(prices_df, strategy, config="backtrader")
        print(result.metrics["sharpe"])

        # Using custom config
        config = BacktestConfig.from_preset("backtrader")
        config.commission_rate = 0.002
        result = run_backtest(prices_df, strategy, config=config)

        # Futures with contract specs
        from ml4t.backtest import ContractSpec, AssetClass
        specs = {"ES": ContractSpec(symbol="ES", asset_class=AssetClass.FUTURE, multiplier=50.0)}
        result = run_backtest(prices_df, strategy, config=config, contract_specs=specs)
    """
    feed = DataFeed(
        prices_path=prices if isinstance(prices, str) else None,
        signals_path=signals if isinstance(signals, str) else None,
        context_path=context if isinstance(context, str) else None,
        prices_df=prices if isinstance(prices, pl.DataFrame) else None,
        signals_df=signals if isinstance(signals, pl.DataFrame) else None,
        context_df=context if isinstance(context, pl.DataFrame) else None,
        feed_spec=feed_spec,
        contract=contract,
        capital_flows=capital_flows,
        corporate_actions=corporate_actions,
        input_manifest=input_manifest,
    )

    if isinstance(config, str):
        from .config import BacktestConfig as ConfigCls

        config = ConfigCls.from_preset(config)

    return Engine(
        feed,
        strategy,
        config,
        contract_specs=contract_specs,
        market_impact_model=market_impact_model,
        commission_model=commission_model,
        slippage_model=slippage_model,
        execution_limits=execution_limits,
        funding_df=funding_df,
        settlement_events=settlement_events,
        lifecycle_version=lifecycle_version,
        execution_policy=execution_policy,
        target_intent_state=target_intent_state,
        holdings_sampling=holdings_sampling,
        runtime=runtime,
        benchmark=benchmark,
    ).run()
