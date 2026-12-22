import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import portfolio_metrics as pm  # noqa: E402

PORTFOLIO = ROOT / "sample_data" / "portfolio.csv"
BENCHMARK = ROOT / "sample_data" / "benchmark.csv"


def test_max_drawdown():
    mdd, drawdown = pm.max_drawdown([100, 120, 90, 130])
    assert mdd == pytest.approx(-0.25)
    assert drawdown == pytest.approx([0, 0, -0.25, 0])


def test_value_series_starts_at_initial_capital():
    assert pm.build_value_series([0.1, -0.5], 100) == pytest.approx([100, 110, 55])


def test_risk_free_accrues_over_calendar_days():
    dates = pd.to_datetime(["2024-01-04", "2024-01-05", "2024-01-08"])  # Thu, Fri, Mon
    rf = pm.risk_free_period_returns(pm.constant_risk_free_series(0.036, dates))
    assert rf.to_numpy() == pytest.approx([0.0001, 0.0003])


def test_capm_recovers_known_alpha_and_beta():
    dates = pd.bdate_range("2023-01-02", periods=300)
    bench = pd.Series(np.random.default_rng(0).normal(0, 0.01, 300), index=dates)
    noise = pd.Series(np.random.default_rng(1).normal(0, 1e-6, 300), index=dates)
    rf = pd.Series(0.0, index=dates)
    stats, _, _ = pm.capm_regression(0.001 + 1.5 * bench + noise, bench, rf)
    assert stats["beta"] == pytest.approx(1.5, abs=1e-3)
    assert stats["alpha_annualized"] == pytest.approx(0.252, abs=1e-3)


def test_load_price_series_cleans_rows(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("datetime,close\n20240103,11\n20240102,10\n20240103,12\n20240104,0\n20240105,\n")
    close = pm.load_price_series(path)["close"]
    assert close.tolist() == [10, 12]
    assert close.index.is_monotonic_increasing


def test_load_price_series_missing_column(tmp_path):
    path = tmp_path / "prices.csv"
    path.write_text("datetime,price\n20240102,10\n")
    with pytest.raises(ValueError, match="missing column"):
        pm.load_price_series(path)


def test_final_expanding_sharpe_matches_ratio():
    excess = np.random.default_rng(2).normal(0.001, 0.01, 200)
    assert pm.expanding_sharpe(excess).iloc[-1] == pytest.approx(pm.sharpe_ratio(excess))


def test_window_is_inclusive_and_short_history_works():
    results, _ = pm.compute_and_build(
        PORTFOLIO, BENCHMARK, start_date="2024-01-02", end_date="2024-02-15", risk_free_rate=0.02)
    assert results["rf_annual"].index[0] == pd.Timestamp("2024-01-02")
    assert results["rf_annual"].index[-1] == pd.Timestamp("2024-02-15")


def test_cli_writes_report(tmp_path):
    out = tmp_path / "report.html"
    code = pm.main(["-p", str(PORTFOLIO), "-b", str(BENCHMARK),
                    "--risk-free-rate", "2", "-o", str(out), "--no-open"])
    assert code == 0
    assert "CAPM model" in out.read_text(encoding="utf-8")


def test_cli_without_key_fails_cleanly(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv(pm.FRED_API_KEY_ENV, raising=False)
    out = tmp_path / "report.html"
    assert pm.main(["-p", str(PORTFOLIO), "-b", str(BENCHMARK), "-o", str(out), "--no-open"]) == 1
    assert pm.FRED_API_KEY_ENV in capsys.readouterr().err
    assert not out.exists()
