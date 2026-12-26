"""Event-by-event checks of a single-currency account using independent cash flows."""

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from ml4t.backtest import AssetClass, BacktestConfig, ContractSpec, Strategy, run_backtest
from ml4t.backtest.config import CommissionType, ExecutionPrice

TIMES = [datetime(2025, 3, 3, 21, tzinfo=UTC) + timedelta(days=i) for i in range(5)]


@pytest.mark.parametrize("currency", ["JPY", "", None])
def test_mixed_quote_currencies_fail_before_trading(currency):
    callbacks = []

    class Buy(Strategy):
        def on_data(self, timestamp, data, context, broker):
            callbacks.append(timestamp)
            if timestamp == TIMES[0]:
                for asset in data:
                    broker.submit_order(asset, 1)

    prices = pl.DataFrame(
        [
            {"timestamp": time, "asset": asset, "close": price}
            for i, time in enumerate(TIMES)
            for asset, price in [("EURUSD", 1.2), ("USDJPY", 150.0 + i)]
        ]
    )
    with pytest.raises(ValueError, match="currency"):
        run_backtest(
            prices,
            Buy(),
            config=BacktestConfig(calendar=None),
            contract_specs={
                "EURUSD": ContractSpec("EURUSD", AssetClass.FOREX, currency="USD"),
                "USDJPY": ContractSpec("USDJPY", AssetClass.FOREX, currency=currency),
            },
        )
    assert not callbacks


@pytest.mark.parametrize(
    "symbol,kind,scale,units,multiplier,margin,side",
    [
        (*case, direction)
        for case in [
            ("AAPL", AssetClass.EQUITY, 1, 1, 1, 0),
            ("SPY", AssetClass.EQUITY, 1, 1, 1, 0),
            ("EURUSD", AssetClass.FOREX, 0.01, 1000, 1, 0),
            ("BTC-USD", AssetClass.EQUITY, 100, 1, 1, 0),
            ("BTC-PERP", AssetClass.FUTURE, 100, 1, 2, 4000),
            ("ESM25", AssetClass.FUTURE, 40, 1, 50, 15000),
        ]
        for direction in ((1,) if case[0] == "BTC-USD" else (1, -1))
    ],
)
def test_asset_economics_by_event(symbol, kind, scale, units, multiplier, margin, side):
    observed = []
    snapshots = []

    class ScaleOut(Strategy):
        def on_data(self, timestamp, data, context, broker):
            snapshots.append(broker.get_account_snapshot().equity)
            position = broker.get_position(symbol)
            observed.append(position.unrealized_pnl() if position else 0)
            if timestamp == TIMES[0]:
                broker.submit_order(symbol, 2 * side * units)
            if timestamp in TIMES[2:4]:
                broker.submit_order(symbol, -side * units)

    prices = pl.DataFrame(
        {
            "timestamp": TIMES,
            "asset": [symbol] * 5,
            "open": [price * scale for price in (95.0, 100.0, 105.0, 115.0, 120.0)],
            "close": [price * scale for price in (96.0, 100.0, 110.0, 116.0, 121.0)],
        }
    )
    events = {}
    if symbol == "BTC-PERP":
        events["funding_df"] = pl.DataFrame(
            {"timestamp": [TIMES[2]], "asset": [symbol], "rate": [0.001]}
        )
    if symbol == "ESM25":
        events["settlement_events"] = pl.DataFrame(
            [
                {
                    "timestamp": TIMES[2],
                    "available_at": TIMES[2],
                    "asset": symbol,
                    "settlement_price": 109 * scale,
                    "currency": "USD",
                    "source": "fixture",
                    "event_id": "settlement-1",
                    "revision_id": "r1",
                }
            ]
        )
    result = run_backtest(
        prices,
        ScaleOut(),
        config=BacktestConfig(
            initial_cash=100000,
            calendar=None,
            allow_short_selling=side < 0,
            allow_leverage=bool(margin) or side < 0,
            next_bar_execution_price=ExecutionPrice.OPEN,
            commission_type=CommissionType.PER_TRADE,
            commission_per_trade=2,
            slippage_rate=0,
            fixed_margin_schedule={symbol: (margin, margin * 0.8)} if margin else None,
        ),
        contract_specs={symbol: ContractSpec(symbol, kind, multiplier=multiplier, currency="USD")},
        holdings_sampling="bar",
        **events,
    )
    fills = result.to_fills_dataframe()
    assert fills["timestamp"].to_list() == [TIMES[1], TIMES[3], TIMES[4]]
    assert fills["price"].to_list() == pytest.approx([100 * scale, 115 * scale, 120 * scale])
    assert fills["signed_quantity"].to_list() == [side * units * n for n in (2, -1, -1)]
    assert fills["commission"].to_list() == [2, 2, 2]
    assert fills["currency"].to_list() == ["USD"] * 3
    holdings = result.to_holdings_dataframe()
    assert holdings["quantity"].to_list() == [side * units * n for n in (2, 2, 1)]
    assert holdings["multiplier"].to_list() == [multiplier] * 3

    # Dollar value of one price step on the half of the position closed each time.
    step = scale * multiplier * side * units
    funding = -0.001 * 220 * step if symbol == "BTC-PERP" else 0
    settled = 9 * step if symbol == "ESM25" else 0
    if margin:
        flows = [0, 0, 2 * settled, 15 * step + settled, 35 * step]
    else:
        flows = [0, -200 * step, -200 * step, -85 * step, 35 * step]
    balance = [100000, 99998, 99998 + funding, 99996 + funding, 99994 + funding]
    account = result.to_portfolio_state_dataframe()
    assert account["cash"].to_list() == pytest.approx(
        [base + delta for base, delta in zip(balance, flows, strict=True)]
    )
    assert account["equity"].to_list() == pytest.approx(
        [base + n * step for base, n in zip(balance, [0, 0, 20, 31, 35], strict=True)]
    )
    assert account["net_exposure"].to_list() == pytest.approx(
        [0, 200 * step, 220 * step, 116 * step, 0]
    )
    if symbol == "BTC-PERP":
        assert result.to_funding_dataframe()["cash_delta"].to_list() == pytest.approx([funding])
    if symbol == "ESM25":
        # Settlement at 109, then each exit pays only the difference from 109.
        payments = result.to_futures_settlements_dataframe()
        assert payments["cash_delta"].to_list() == pytest.approx([2 * settled, 6 * step, 11 * step])
    if margin:
        assert account["initial_margin_required"].to_list() == [
            0,
            2 * margin,
            2 * margin,
            margin,
            0,
        ]
        assert account["positions_value"].to_list() == pytest.approx(
            [0, 0, 20 * step - 2 * settled, 16 * step - settled, 0]
        )
    assert snapshots == pytest.approx(account["equity"].to_list())
    assert observed == pytest.approx([0, 0, 20 * step, 16 * step, 0])
    assert [trade.pnl for trade in result.trades] == pytest.approx([15 * step - 3, 20 * step - 3])
