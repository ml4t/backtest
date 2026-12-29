"""Check reuse against files emitted by the actual strategy runner."""

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest

from ml4t.backtest import BacktestConfig, Strategy, run_backtest
from ml4t.backtest.config import CommissionType
from validation import build_real_strategy_evidence as builder
from validation import real_strategy_runner


def _save_run(path: Path, commission: float) -> str:
    class Buy(Strategy):
        def on_data(self, timestamp, data, context, broker):
            if timestamp.day == 3:
                broker.submit_order("SPY", 1)

    prices = pl.DataFrame(
        {
            "timestamp": [datetime(2025, 3, day) for day in (3, 4)],
            "asset": ["SPY", "SPY"],
            "close": [100.0, 100.0],
        }
    )
    result = run_backtest(
        prices,
        Buy(),
        config=BacktestConfig(
            calendar=None,
            commission_type=CommissionType.PER_TRADE,
            commission_per_trade=commission,
            slippage_rate=0,
        ),
    )
    assert len(result.fills) == 1
    real_strategy_runner._write_evidence(
        output=path,
        inputs={
            "manifest": {"case_study": "etfs", "bundle_sha256": "a" * 64},
            "spec": {"backtest_config": {}},
        },
        result=result,
        engine_seconds=0.1,
        funding_metrics={},
        comparison_profile=None,
        price_decimals=None,
        execution_specs_sha256=None,
    )
    return real_strategy_runner._sha256(path / "manifest.json")


def test_changed_cash_cannot_reuse_a_verified_manifest(tmp_path):
    output = tmp_path / "run"
    expected = _save_run(output, 1)
    ledger = output / "portfolio_state.parquet"
    ledger.touch()
    builder._verify_files(output, expected)
    cash = pl.read_parquet(ledger)
    cash.with_columns(pl.col("cash") + 1).write_parquet(ledger)
    with pytest.raises(ValueError, match="portfolio_state.parquet"):
        builder._verify_files(output, expected)


def test_new_commission_cannot_supply_its_own_replacement_manifest(tmp_path):
    original = _save_run(tmp_path / "original", 1)
    changed = tmp_path / "changed"
    current = _save_run(changed, 2)
    builder._verify_files(changed, current)
    with pytest.raises(ValueError, match="Unrecognized manifest"):
        builder._verify_files(changed, original)


def test_partial_cohort_stops_before_invoking_the_first_engine(tmp_path):
    case, framework = builder.required_pairs()[-1]
    (tmp_path / case / framework).mkdir(parents=True)
    with pytest.raises(FileExistsError, match="verify-retained"):
        builder.build(bundle_root=tmp_path, evidence_root=tmp_path)
