"""
Portfolio Metrics: portfolio vs benchmark report.

Reads two CSV files of daily closes, computes return/risk/CAPM metrics and
writes one self-contained HTML page with interactive Plotly charts that also
works offline.

    python portfolio_metrics.py --portfolio data/portfolio.csv --benchmark data/benchmark.csv

See README.md for the CSV format and `--help` for every option.
"""

import argparse
import html
import os
import sys
import warnings
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from fredapi import Fred
from plotly.subplots import make_subplots


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

# Default input files, used when --portfolio / --benchmark are not given.
# Expected columns: 'datetime' (YYYYMMDD) and 'close'. Any other column (e.g.
# 'return') is ignored: returns are recomputed from the closes on the dates
# common to both files, so none is lost when one file has dates the other lacks.
#
# DIVIDENDS: the closes must be a TOTAL RETURN series (accumulating ETF or
# adjusted close). With the plain price of a distributing ETF the benchmark is
# underestimated and the CAPM alpha is inflated. Use --close-column to select
# an adjusted column.
DATA_DIR = Path(__file__).resolve().parent / "data"
PORTFOLIO_CSV_PATH = DATA_DIR / "portfolio.csv"
BENCHMARK_CSV_PATH = DATA_DIR / "benchmark.csv"
CLOSE_COLUMN = "close"

# Risk-free rate (€STR), downloaded from FRED. The API key is read from this
# environment variable and must never be written in the source code.
FRED_API_KEY_ENV = "FRED_API_KEY"
FRED_SERIES_ID = "ECBESTRVOLWGTTRMDMNRT"  # annual %, ACT/360

# Common initial capital (€): both value curves start at S0 on the FIRST
# date of the analysis window and are then compounded with the returns of
# the following days, so they are comparable on an equal-capital basis.
S0 = 100_000

# CAPM standard errors: HAC (Newey-West), robust to heteroskedasticity and
# autocorrelation of daily returns. None = automatic lag selection
# (floor(4 * (n/100)^(2/9))); otherwise an integer number of lags.
CAPM_HAC_MAXLAGS = None

# Windows for rolling / expanding metrics
ROLLING_WINDOW_SHARPE = 63
ROLLING_WINDOW_BETA = 63
EXPANDING_MIN_PERIODS = 21

# Animation (used ONLY by Section 3 and Section 4, with a shared slider)
N_ANIM_FRAMES = 150
FRAME_DURATION_MS = 20

# Default output file (override with --output).
REPORT_PATH = Path(__file__).resolve().with_name("portfolio_metrics_report.html")


# =============================================================================
# 2. UNIFIED CHART THEME
# =============================================================================

COLOR_PRIMARY = "#4FC3F7"
COLOR_SECONDARY = "#FF6B6B"
COLOR_REF = "#888888"
COLOR_REF_LIGHT = "#aaaaaa"

DARK_TEMPLATE = dict(
    layout=go.Layout(
        paper_bgcolor="#1e1e1e",
        plot_bgcolor="#1e1e1e",
        font=dict(color="#f0f0f0", family="Arial"),
        xaxis=dict(gridcolor="#333333", zerolinecolor="#555555"),
        yaxis=dict(gridcolor="#333333", zerolinecolor="#555555"),
    )
)


# =============================================================================
# 3. COMPUTATION ENGINE
# =============================================================================

def max_drawdown(port_value):
    """Return the maximum drawdown and the full drawdown series."""
    port_value = np.asarray(port_value)
    running_max = np.maximum.accumulate(port_value)
    drawdown = port_value / running_max - 1
    return drawdown.min(), drawdown


ANN_FACTOR = 252  # trading days per year, used for every annualization


def sharpe_ratio(excess_returns, ann_factor=ANN_FACTOR):
    """
    Annualized Sharpe Ratio — the SINGLE definition used everywhere
    (Section 5, rolling and expanding): mean of the per-period excess
    returns divided by their standard deviation, times sqrt(ann_factor).
    The final value of the expanding Sharpe therefore coincides with the
    Sharpe shown in Section 5.
    """
    excess_returns = np.asarray(excess_returns, dtype=float)
    std = np.std(excess_returns, ddof=1)
    if np.isclose(std, 0.0):
        return np.nan
    return np.mean(excess_returns) / std * np.sqrt(ann_factor)


def compute_annualized_metrics(returns, rf_period, value_curve, horizon_years):
    """
    Compute CAGR, annualized volatility and annualized Sharpe Ratio.

    returns      : the N-1 period returns (from the 2nd date of the window on)
    rf_period    : risk-free return of each of those N-1 periods (same length)
    value_curve  : the N values, starting at S0 on the 1st date
    horizon_years: (last date - first date) / 365.25, i.e. N-1 intervals

    The SAME convention is used for portfolio and benchmark, so the two
    CAGRs are directly comparable.
    """
    returns = np.asarray(returns, dtype=float)
    value_curve = np.asarray(value_curve, dtype=float)
    cagr = (value_curve[-1] / value_curve[0]) ** (1 / horizon_years) - 1
    vol_annual = np.std(returns, ddof=1) * np.sqrt(ANN_FACTOR)
    sharpe = sharpe_ratio(returns - np.asarray(rf_period, dtype=float))
    return {"cagr": cagr, "vol_annual": vol_annual, "sharpe": sharpe}


def compute_sortino(rets, rf_period):
    """Compute the annualized Sortino Ratio (per-period, time-varying rf)."""
    excess_returns = np.asarray(rets, dtype=float) - np.asarray(rf_period, dtype=float)
    downside_returns = np.minimum(excess_returns, 0.0)
    downside_deviation = np.sqrt(np.mean(downside_returns ** 2))
    if np.isclose(downside_deviation, 0.0):
        return np.nan
    return np.mean(excess_returns) / downside_deviation * np.sqrt(ANN_FACTOR)


def get_risk_free_series(api_key, series_id, dates):
    """
    Download from FRED the HISTORICAL risk-free rate (€STR, annual %) and
    align it to the analysis dates: for every date the last published
    rate on or before that date is used (forward fill). Returns the
    annual rate as a decimal, indexed by `dates`.
    """
    fred = Fred(api_key=api_key)
    # Start a month earlier so the first date already has a published rate.
    start = dates[0] - pd.Timedelta(days=31)
    series = fred.get_series(series_id, observation_start=start, observation_end=dates[-1])
    series = (series.dropna() / 100).sort_index()
    if series.empty:
        raise ValueError(f"FRED series {series_id} has no data in the analysis window.")

    rf_annual = series.reindex(series.index.union(dates)).ffill().reindex(dates)
    if rf_annual.isna().any():
        n_missing = int(rf_annual.isna().sum())
        warnings.warn(
            f"Risk-free series {series_id} starts on {series.index[0].date()}: the first "
            f"{n_missing} date(s) of the window use its first available value."
        )
        rf_annual = rf_annual.bfill()
    return rf_annual.rename("rf_annual")


def constant_risk_free_series(annual_rate, dates):
    """Constant annual risk-free rate (as a decimal), indexed by `dates`."""
    return pd.Series(float(annual_rate), index=dates, name="rf_annual")


def risk_free_period_returns(rf_annual):
    """
    Convert the annual rate (ACT/360, as €STR is quoted) into the risk-free
    return of each period between two consecutive dates: the rate in force
    at the START of the period times the calendar days elapsed / 360.
    A multi-day period (weekend, holiday, or a date missing in one of the
    files) therefore accrues the risk-free for all of its days, consistently
    with the multi-day asset return of the same period.
    Returns N-1 values, indexed by the END date of each period.
    """
    days = rf_annual.index.to_series().diff().dt.days
    rf_period = rf_annual.shift(1) * days / 360
    return rf_period.iloc[1:].rename("rf_period")


def load_price_series(csv_path, close_column=CLOSE_COLUMN):
    """
    Load a daily series from a CSV with a 'datetime' column (YYYYMMDD) and a
    price / value column. Dates are sorted; duplicates and rows with missing
    or non-positive prices are dropped.
    """
    df = pd.read_csv(csv_path, sep=",", dtype={"datetime": str})
    missing = [c for c in ("datetime", close_column) if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path}: missing column(s) {missing}; found {list(df.columns)}.")
    df["datetime"] = pd.to_datetime(df["datetime"], format="%Y%m%d")
    df = df.set_index("datetime").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    close = pd.to_numeric(df[close_column], errors="coerce").dropna()
    close = close[close > 0]
    return close.rename("close").to_frame()


def build_value_series(returns, s0):
    """
    Rebuild the value curve (portfolio or benchmark) from the N-1 period
    returns and a common initial capital s0: the curve is EXACTLY s0 on the
    first date of the window and is then compounded with the returns of the
    following dates. Returns N values.
    """
    returns = np.asarray(returns, dtype=float)
    return s0 * np.concatenate(([1.0], np.cumprod(1.0 + returns)))


def rolling_sharpe(excess_rets, window):
    """Rolling annualized Sharpe (same definition as sharpe_ratio)."""
    excess_rets = pd.Series(excess_rets)
    roll_mean = excess_rets.rolling(window).mean()
    roll_std = excess_rets.rolling(window).std(ddof=1)
    return (roll_mean / roll_std * np.sqrt(ANN_FACTOR)).to_numpy()


def expanding_sharpe(excess_rets, min_periods=21):
    """Expanding annualized Sharpe (same definition as sharpe_ratio),
    indexed by number of observations."""
    excess_rets = pd.Series(excess_rets).dropna().reset_index(drop=True)
    expanding_mean = excess_rets.expanding(min_periods=min_periods).mean()
    expanding_std = excess_rets.expanding(min_periods=min_periods).std()
    return (expanding_mean / expanding_std * np.sqrt(ANN_FACTOR)) \
        .rename("expanding_sharpe").dropna()


def capm_regression(port_rets, bench_rets, rf_period, hac_maxlags=CAPM_HAC_MAXLAGS):
    """
    CAPM regression of portfolio excess returns on benchmark excess
    returns, subtracting the risk-free of EACH period (time-varying).
    Standard errors and p-values are HAC (Newey-West).
    """
    df = pd.concat([port_rets.rename("port"), bench_rets.rename("bench"),
                    rf_period.rename("rf")], axis=1).dropna()
    excess_port = df["port"] - df["rf"]
    excess_bench = (df["bench"] - df["rf"]).rename("bench")

    if hac_maxlags is None:
        hac_maxlags = int(np.floor(4 * (len(df) / 100) ** (2 / 9)))

    x = sm.add_constant(excess_bench)
    results = sm.OLS(excess_port, x).fit(cov_type="HAC", cov_kwds={"maxlags": hac_maxlags})

    alpha, beta = results.params["const"], results.params["bench"]
    alpha_se = results.bse["const"]
    beta_se = results.bse["bench"]
    alpha_p, beta_p = results.pvalues["const"], results.pvalues["bench"]
    r_squared = results.rsquared

    alpha_annualized = alpha * ANN_FACTOR
    alpha_se_annualized = alpha_se * ANN_FACTOR

    stats_dict = {
        "alpha": alpha, "alpha_annualized": alpha_annualized, "alpha_pvalue": alpha_p,
        "alpha_se": alpha_se, "alpha_se_annualized": alpha_se_annualized,
        "beta": beta, "beta_se": beta_se, "beta_pvalue": beta_p,
        "r_squared": r_squared, "n_obs": int(results.nobs), "hac_maxlags": hac_maxlags,
    }

    return stats_dict, excess_bench, excess_port


def rolling_beta(port_rets, bench_rets, window=63, min_periods=None):
    df = pd.concat([port_rets.rename("port"), bench_rets.rename("bench")], axis=1).dropna()
    if min_periods is None:
        min_periods = window
    rolling_cov = df["port"].rolling(window=window, min_periods=min_periods).cov(df["bench"])
    rolling_var = df["bench"].rolling(window=window, min_periods=min_periods).var()
    beta_series = (rolling_cov / rolling_var).rename("rolling_beta").dropna()

    return beta_series


def expanding_beta(port_rets, bench_rets, min_periods=21):
    df = pd.concat([port_rets.rename("port"), bench_rets.rename("bench")], axis=1).dropna().reset_index(drop=True)
    expanding_cov = df["port"].expanding(min_periods=min_periods).cov(df["bench"])
    expanding_var = df["bench"].expanding(min_periods=min_periods).var()
    return (expanding_cov / expanding_var).rename("expanding_beta").dropna()


# =============================================================================
# 4. RENDER LAYER — STATIC KPIs (Sections 1, 2, 5, 7)
#    Each function RETURNS an HTML fragment; build_html_report() assembles them.
# =============================================================================

def _fmt(x, spec):
    """Format a number, showing 'n/a' for NaN/inf instead of crashing."""
    return format(x, spec) if np.isfinite(x) else "n/a"


def _sign_color(x):
    return COLOR_PRIMARY if np.isfinite(x) and x >= 0 else COLOR_SECONDARY


def _kpi_card(label, value, color, sub=None):
    """Single KPI card. 'sub' is an optional smaller line below the main
    value (e.g. the p-value of a coefficient)."""
    sub_html = f'<div class="kpi-sub">{sub}</div>' if sub else ""
    return (f'<div class="kpi"><div class="kpi-label">{label}</div>'
            f'<div class="kpi-value" style="color:{color};">{value}</div>{sub_html}</div>')


def render_kpi_row(row_title, cards_html):
    """A titled row of KPI cards."""
    title = f'<div class="kpi-row-title">{row_title}</div>' if row_title else ""
    return f'{title}<div class="kpi-grid">{"".join(cards_html)}</div>'


def render_section1_kpi_portfolio(metrics_portfolio, mdd):
    """Section 1 — Portfolio KPIs (static): CAGR, Volatility, Max Drawdown."""
    cards = [
        _kpi_card("CAGR", f"{_fmt(metrics_portfolio['cagr']*100, '.2f')}%",
                  _sign_color(metrics_portfolio['cagr'])),
        _kpi_card("Volatility (ann.)", f"{_fmt(metrics_portfolio['vol_annual']*100, '.2f')}%", COLOR_PRIMARY),
        _kpi_card("Max Drawdown", f"{_fmt(mdd*100, '.2f')}%", COLOR_SECONDARY),
    ]
    return render_kpi_row("Portfolio", cards)


def render_section2_kpi_benchmark(metrics_benchmark, mdd_bench):
    """Section 2 — Benchmark KPIs (static): CAGR, Volatility, Max Drawdown."""
    cards = [
        _kpi_card("CAGR", f"{_fmt(metrics_benchmark['cagr']*100, '.2f')}%",
                  _sign_color(metrics_benchmark['cagr'])),
        _kpi_card("Volatility (ann.)", f"{_fmt(metrics_benchmark['vol_annual']*100, '.2f')}%", COLOR_PRIMARY),
        _kpi_card("Max Drawdown", f"{_fmt(mdd_bench*100, '.2f')}%", COLOR_SECONDARY),
    ]
    return render_kpi_row("Benchmark", cards)


def render_section5_kpi_ratios(metrics_portfolio, sortino, metrics_benchmark, sortino_bench):
    """Section 5 — Risk/Return Ratios (static): Portfolio Sharpe and Sortino,
    followed right below by the same ratios for the Benchmark."""
    cards_port = [
        _kpi_card("Sharpe Ratio", _fmt(metrics_portfolio['sharpe'], '.3f'),
                  _sign_color(metrics_portfolio['sharpe'])),
        _kpi_card("Sortino Ratio", _fmt(sortino, '.3f'), _sign_color(sortino)),
    ]
    cards_bench = [
        _kpi_card("Sharpe Ratio", _fmt(metrics_benchmark['sharpe'], '.3f'),
                  _sign_color(metrics_benchmark['sharpe'])),
        _kpi_card("Sortino Ratio", _fmt(sortino_bench, '.3f'), _sign_color(sortino_bench)),
    ]
    return render_kpi_row("Portfolio", cards_port) + render_kpi_row("Benchmark", cards_bench)


def render_section7_kpi_capm(capm_stats):
    """Section 7 — CAPM Model KPIs (static): annualized Alpha (with
    p-value), Beta (with p-value), R². Precedes the regression chart
    in the same section."""
    cards = [
        _kpi_card(
            "Annualized Alpha", f"{_fmt(capm_stats['alpha_annualized']*100, '.2f')}%",
            _sign_color(capm_stats['alpha_annualized']),
            sub=f"HAC SE = {capm_stats['alpha_se_annualized']:.4f} &nbsp;|&nbsp; p-value = {capm_stats['alpha_pvalue']:.4f}",
        ),
        _kpi_card(
            "Beta", _fmt(capm_stats['beta'], '.3f'), COLOR_PRIMARY,
            sub=f"HAC SE = {capm_stats['beta_se']:.4f} &nbsp;|&nbsp; p-value = {capm_stats['beta_pvalue']:.4f}",
        ),
        _kpi_card("R²", _fmt(capm_stats['r_squared'], '.3f'), COLOR_PRIMARY,
                  sub=f"n = {capm_stats['n_obs']} &nbsp;|&nbsp; HAC lags = {capm_stats['hac_maxlags']}"),
    ]
    return render_kpi_row("", cards)


# =============================================================================
# 5. RENDER LAYER — ANIMATED CHARTS (Sections 3 and 4, EXCLUSIVELY)
#    A single figure, two stacked panels, ONE shared slider + Play/Pause:
#    moving the slider (or pressing Play) advances both charts in sync
#    along the same time progression.
# =============================================================================

def _compact_x(x):
    """Daily dates -> 'YYYY-MM-DD' strings for the chart payload. Plotly
    would otherwise serialize every date as a full ISO timestamp in EACH of
    the animation frames, multiplying the size of the HTML report."""
    x = np.asarray(x)
    if np.issubdtype(x.dtype, np.datetime64):
        return pd.DatetimeIndex(x).strftime("%Y-%m-%d").to_numpy()
    return x


def build_animated_dashboard(panels, n_frames=N_ANIM_FRAMES, frame_duration=FRAME_DURATION_MS,
                              vertical_spacing=0.14, height=750):
    """
    Build a single Plotly figure with multiple vertically stacked panels
    (1 column), animated in sync by ONE slider + Play/Pause button.

    panels: list of dicts, each with the keys:
        'title'   : subplot title
        'traces'  : list of trace dicts with 'x','y' and optional 'name','color',
                    'mode','width','fill','fillcolor','hovertemplate','showlegend'
                    The ORDER of the traces in the list determines the z-order in
                    the chart: later traces are drawn ON TOP of earlier ones
                    (Plotly renders in the order they are added).
        'x_title', 'y_title' : axis labels
        'x_range', 'y_range' : explicit ranges (optional)
        'row_height'          : relative panel height (optional)

    All traces of all panels share the same time progression (0% -> 100%),
    regardless of their own length, so that a single slider controls the
    animation of the whole figure.
    """
    rows = len(panels)
    row_heights = [p.get("row_height", 1 / rows) for p in panels]
    fig = make_subplots(
        rows=rows, cols=1,
        subplot_titles=[p["title"] for p in panels],
        vertical_spacing=vertical_spacing,
        row_heights=row_heights,
    )

    animated = []  # {'index': int, 'x': np.array, 'y': np.array}
    for r, panel in enumerate(panels, start=1):
        for tr in panel["traces"]:
            idx = len(fig.data)
            x_plot = _compact_x(tr["x"])
            fig.add_trace(go.Scatter(
                x=x_plot, y=tr["y"],
                name=tr.get("name"),
                mode=tr.get("mode", "lines"),
                line=dict(width=tr.get("width", 2), color=tr.get("color")),
                fill=tr.get("fill"),
                fillcolor=tr.get("fillcolor"),
                hovertemplate=tr.get("hovertemplate"),
                showlegend=tr.get("showlegend", True),
            ), row=r, col=1)
            animated.append({"index": idx, "x": np.asarray(tr["x"]), "y": np.asarray(tr["y"], dtype=float)})
        fig.update_xaxes(title_text=panel.get("x_title"), range=panel.get("x_range"), row=r, col=1)
        fig.update_yaxes(title_text=panel.get("y_title"), range=panel.get("y_range"), row=r, col=1)

    # --- Shared time progression: a single set of frames for ALL traces ---
    master_len = max(len(a["x"]) for a in animated)
    stride = max(1, master_len // n_frames)
    frame_positions = list(range(0, master_len, stride))
    if frame_positions[-1] != master_len - 1:
        frame_positions.append(master_len - 1)

    animated_indices = [a["index"] for a in animated]
    frames = []
    for i, k in enumerate(frame_positions):
        frac = k / (master_len - 1) if master_len > 1 else 1.0
        frame_data = []
        for a in animated:
            n = len(a["x"])
            j = min(n - 1, int(round(frac * (n - 1))))
            # Only 'y' is sent per frame: Plotly draws a trace up to the SHORTER
            # of x and y, so the full x stored once in the base trace is
            # enough. float32 halves the payload (more than enough precision
            # for euros and drawdown %), keeping the HTML report light.
            frame_data.append(go.Scatter(y=a["y"][:j + 1].astype(np.float32)))
        frames.append(go.Frame(data=frame_data, name=str(i), traces=animated_indices))

    # Slider labels based on the longest time series (the master "clock")
    master_x = max(animated, key=lambda a: len(a["x"]))["x"]
    slider_steps = []
    for i, k in enumerate(frame_positions):
        j = min(k, len(master_x) - 1)
        x_val = master_x[j]
        if isinstance(x_val, (np.datetime64, pd.Timestamp)):
            label = pd.Timestamp(x_val).strftime("%d-%m-%Y")
        else:
            label = f"{x_val:.2f}"
        slider_steps.append(dict(
            method="animate",
            args=[[str(i)], dict(mode="immediate", frame=dict(duration=0, redraw=True), transition=dict(duration=0))],
            label=label,
        ))

    fig.frames = frames
    fig.update_layout(
        template=DARK_TEMPLATE,
        height=height,
        showlegend=True,
        legend=dict(orientation="h", x=0.995, xanchor="right", y=1.13,
                    bgcolor="rgba(30,30,30,0.6)", bordercolor="#444444", borderwidth=1),
        margin=dict(l=55, r=30, t=90, b=100),
        hovermode="closest",
        updatemenus=[dict(
            type="buttons", direction="left", showactive=False,
            x=0.0, xanchor="left", y=1.08, yanchor="top",
            bgcolor="#2a2a2a", bordercolor="#444444", borderwidth=1,
            font=dict(color="#f0f0f0"),
            buttons=[
                dict(label="▶ Play", method="animate", args=[None, dict(
                    frame=dict(duration=frame_duration, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                dict(label="⏸ Pause", method="animate", args=[[None], dict(
                    frame=dict(duration=0, redraw=False), mode="immediate")]),
            ],
        )],
        sliders=[dict(
            active=len(slider_steps) - 1,
            x=0.04, len=0.92, y=-0.05,
            currentvalue=dict(prefix="⏱ Shared time: ", font=dict(color="#f0f0f0", size=12)),
            pad=dict(t=30),
            bgcolor="#2a2a2a", bordercolor="#444444",
            font=dict(color="#f0f0f0", size=10),
            steps=slider_steps,
        )],
    )
    return fig


def build_sections3_4_animated(dates, s, benchmark_norm, drawdown, drawdown_bench):
    """
    Sections 3 and 4 — Performance Comparison + Risk Analysis (ANIMATED).
    A single figure, one shared slider: Portfolio
    vs Benchmark (Section 3, top panel) and overlaid Portfolio + Benchmark
    Drawdown (Section 4, bottom panel) advance together. The time axis is
    the sequence of real dates from the CSV.

    The Benchmark drawdown is drawn FIRST (background), the Portfolio one
    AFTERWARDS (foreground): being the last trace added to the panel, the
    Portfolio always stays visible on top of the Benchmark, even where the
    two curves overlap.
    """
    y_min = min(s.min(), benchmark_norm.min())
    y_max = max(s.max(), benchmark_norm.max())
    dd_min = min(drawdown.min(), drawdown_bench.min())

    panels = [
        dict(
            title="Portfolio Vs Benchmark",
            row_height=0.58,
            x_title=None, y_title="Value (€)",
            x_range=[dates.min(), dates.max()], y_range=[y_min * 0.95, y_max * 1.05],
            traces=[
                dict(x=dates, y=s, name="Portfolio", color=COLOR_SECONDARY,
                     hovertemplate="%{x|%d-%m-%Y}<br>Value: €%{y:,.0f}<extra></extra>"),
                dict(x=dates, y=benchmark_norm, name="Benchmark", color=COLOR_PRIMARY,
                     hovertemplate="%{x|%d-%m-%Y}<br>Value: €%{y:,.0f}<extra></extra>"),
            ],
        ),
        dict(
            title="Drawdown: Portfolio vs Benchmark (overlaid)",
            row_height=0.42,
            x_title="Date", y_title="Drawdown (%)",
            x_range=[dates.min(), dates.max()], y_range=[dd_min * 100 * 1.05, 5],
            traces=[
                # Benchmark FIRST -> drawn underneath (background)
                dict(x=dates, y=drawdown_bench * 100, name="Benchmark Drawdown", color=COLOR_PRIMARY,
                     fill="tozeroy", fillcolor="rgba(79, 195, 247, 0.15)", showlegend=True,
                     hovertemplate="%{x|%d-%m-%Y}<br>Benchmark Drawdown: %{y:.2f}%<extra></extra>"),
                # Portfolio LAST -> drawn on top (foreground)
                dict(x=dates, y=drawdown * 100, name="Portfolio Drawdown", color=COLOR_SECONDARY,
                     fill="tozeroy", fillcolor="rgba(255, 107, 107, 0.20)", showlegend=True,
                     hovertemplate="%{x|%d-%m-%Y}<br>Portfolio Drawdown: %{y:.2f}%<extra></extra>"),
            ],
        ),
    ]
    return build_animated_dashboard(panels, height=750)


# =============================================================================
# 6. RENDER LAYER — STATIC CHARTS (Sections 6, 7, 8)
# =============================================================================

def build_section6_sharpe_charts(t_rets, roll_sharpe_vals, sharpe_exp_series):
    """Section 6 — Dynamic Sharpe Ratio Analysis (static): Rolling + Expanding."""
    fig = make_subplots(rows=1, cols=2,
                         subplot_titles=["Rolling Sharpe Ratio", "Expanding Sharpe Ratio"],
                         horizontal_spacing=0.10)

    fig.add_trace(go.Scatter(x=t_rets, y=roll_sharpe_vals, mode="lines", showlegend=False,
                              line=dict(color=COLOR_PRIMARY, width=1.8),
                              hovertemplate="%{x|%d-%m-%Y}<br>Sharpe: %{y:.2f}<extra></extra>"),
                  row=1, col=1)
    fig.update_xaxes(title_text="Date", row=1, col=1)
    fig.update_yaxes(title_text="Sharpe (ann.)", row=1, col=1)

    sharpe_final = sharpe_exp_series.iloc[-1]
    fig.add_trace(go.Scatter(x=sharpe_exp_series.index, y=sharpe_exp_series.values, mode="lines",
                              showlegend=False, line=dict(color=COLOR_PRIMARY, width=1.8),
                              hovertemplate="Period: %{x}<br>Sharpe: %{y:.4f}<extra></extra>"),
                  row=1, col=2)
    fig.add_hline(y=sharpe_final, row=1, col=2, line_dash="dash", line_color=COLOR_SECONDARY, line_width=1.5,
                  annotation_text=f"final = {sharpe_final:.3f}", annotation_font_color=COLOR_SECONDARY)
    fig.add_hline(y=0, row=1, col=2, line_dash="dot", line_color=COLOR_REF, line_width=1)
    fig.update_xaxes(title_text="No. of observations", row=1, col=2)
    fig.update_yaxes(title_text="Sharpe (ann.)", row=1, col=2)

    fig.update_layout(
        template=DARK_TEMPLATE, height=420,
        title=dict(text="Dynamic Sharpe Ratio Analysis", x=0.5, xanchor="center", font=dict(size=16)),
        margin=dict(l=50, r=30, t=80, b=60),
    )
    return fig


def build_section7_capm_chart(capm_stats, excess_bench, excess_port):
    """
    Section 7 — CAPM model chart (static): scatter of excess returns
    (portfolio vs benchmark) with the regression line. The numerical
    metrics (Alpha, Beta, R²) are rendered separately by
    render_section7_kpi_capm, right above this chart.
    """
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=excess_bench.to_numpy(), y=excess_port.to_numpy(), mode="markers",
        name="Excess returns",
        marker=dict(color=COLOR_PRIMARY, size=5, opacity=0.5, line=dict(width=0)),
        hovertemplate="Benchmark: %{x:.4%}<br>Portfolio: %{y:.4%}<extra></extra>",
    ))

    x_line = np.linspace(excess_bench.min(), excess_bench.max(), 100)
    y_line = capm_stats["alpha"] + capm_stats["beta"] * x_line
    fig.add_trace(go.Scatter(
        x=x_line, y=y_line, mode="lines", name="CAPM regression line",
        line=dict(color=COLOR_SECONDARY, width=2.5),
    ))

    fig.add_hline(y=0, line_dash="dash", line_color="#555555", line_width=0.8)
    fig.add_vline(x=0, line_dash="dash", line_color="#555555", line_width=0.8)

    fig.update_layout(
        template=DARK_TEMPLATE, height=420,
        title=dict(text=f"CAPM Regression (n = {capm_stats['n_obs']})", x=0.5, xanchor="center",
                    font=dict(size=16)),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=1.12),
        margin=dict(l=80, r=30, t=90, b=60),
        xaxis=dict(title_text="Excess Return Benchmark", tickformat=".2%"),
        yaxis=dict(title_text="Excess Return Portfolio", tickformat=".2%"),
    )
    return fig


def build_section8_beta_charts(beta_roll_series, beta_exp_series):
    """Section 8 — Dynamic Beta Analysis (static): Rolling + Expanding."""
    fig = make_subplots(rows=1, cols=2,
                         subplot_titles=["Rolling Beta", "Expanding Beta"],
                         horizontal_spacing=0.10)

    mean_beta = beta_roll_series.mean()
    fig.add_trace(go.Scatter(x=beta_roll_series.index, y=beta_roll_series.values, mode="lines",
                              showlegend=False, line=dict(color=COLOR_PRIMARY, width=2),
                              fill="tozeroy", fillcolor="rgba(79, 195, 247, 0.12)",
                              hovertemplate="%{x|%d-%m-%Y}<br>Beta: %{y:.3f}<extra></extra>"),
                  row=1, col=1)
    fig.add_hline(y=1, row=1, col=1, line_dash="dash", line_color=COLOR_SECONDARY, line_width=1.2,
                  annotation_text="β = 1", annotation_font_color=COLOR_SECONDARY)
    if np.isfinite(mean_beta):  # NaN when the history is shorter than the rolling window
        fig.add_hline(y=mean_beta, row=1, col=1, line_dash="dot", line_color=COLOR_REF, line_width=1,
                      annotation_text=f"mean = {mean_beta:.2f}", annotation_font_color=COLOR_REF_LIGHT)
    fig.update_xaxes(title_text="Date", row=1, col=1)
    fig.update_yaxes(title_text="Beta", row=1, col=1)

    beta_final = beta_exp_series.iloc[-1]
    fig.add_trace(go.Scatter(x=beta_exp_series.index, y=beta_exp_series.values, mode="lines",
                              showlegend=False, line=dict(color=COLOR_PRIMARY, width=2),
                              hovertemplate="Period: %{x}<br>Beta: %{y:.4f}<extra></extra>"),
                  row=1, col=2)
    fig.add_hline(y=beta_final, row=1, col=2, line_dash="dash", line_color=COLOR_SECONDARY, line_width=1.5,
                  annotation_text=f"final = {beta_final:.3f}", annotation_font_color=COLOR_SECONDARY)
    fig.update_xaxes(title_text="No. of observations", row=1, col=2)
    fig.update_yaxes(title_text="Beta", row=1, col=2)

    fig.update_layout(
        template=DARK_TEMPLATE, height=420,
        title=dict(text="Dynamic Beta Analysis", x=0.5, xanchor="center", font=dict(size=16)),
        margin=dict(l=50, r=30, t=80, b=60),
    )
    return fig


# =============================================================================
# 7. HTML REPORT — one self-contained page (Plotly JS embedded, works offline)
# =============================================================================

PLOTLY_CONFIG = {"displaylogo": False, "responsive": True,
                 "toImageButtonOptions": {"format": "png", "scale": 2}}

REPORT_CSS = """
:root { color-scheme: dark; }
* { box-sizing: border-box; }
body { margin: 0; background: #121212; color: #f0f0f0;
       font-family: Arial, "Segoe UI", sans-serif; line-height: 1.45; }
.page { max-width: 1240px; margin: 0 auto; padding: 24px 16px 48px; }
header { border-bottom: 1px solid #333333; padding-bottom: 14px; margin-bottom: 8px; }
h1 { font-size: 1.6rem; margin: 0 0 6px; }
.meta { display: flex; flex-wrap: wrap; gap: 6px 18px; color: #aaaaaa; font-size: 0.85rem; }
.meta b { color: #f0f0f0; font-weight: 600; }
nav { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 4px; }
nav a { color: #4FC3F7; text-decoration: none; font-size: 0.82rem; border: 1px solid #333333;
        border-radius: 999px; padding: 3px 11px; background: #1e1e1e; }
nav a:hover { border-color: #4FC3F7; }
section { background: #181818; border: 1px solid #2a2a2a; border-radius: 12px;
          padding: 16px; margin-top: 18px; scroll-margin-top: 12px; }
h2 { font-size: 1.1rem; margin: 0 0 12px; }
h2 .num { color: #888888; margin-right: 6px; }
.kpi-row-title { font-size: 0.78rem; color: #aaaaaa; text-transform: uppercase;
                 letter-spacing: 0.05em; margin: 10px 0 8px; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; }
.kpi { background: #1e1e1e; border: 1px solid #333333; border-radius: 10px;
       padding: 14px 8px; text-align: center; }
.kpi-label { font-size: 0.72rem; color: #aaaaaa; text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-value { font-size: 1.35rem; font-weight: bold; margin-top: 6px; font-variant-numeric: tabular-nums; }
.kpi-sub { font-size: 0.7rem; color: #888888; margin-top: 4px; }
.chart { margin-top: 12px; width: 100%; overflow-x: auto; }
.notes { color: #aaaaaa; font-size: 0.8rem; margin-top: 22px; }
.notes ul { margin: 6px 0 0; padding-left: 18px; }
@media print { nav { display: none; } section { break-inside: avoid; } }
"""


def _fig_html(fig, include_js):
    """Plotly figure -> HTML fragment. Plotly JS is embedded only once
    (include_js=True for the first figure) so the page works offline."""
    return fig.to_html(full_html=False, include_plotlyjs=include_js,
                       config=PLOTLY_CONFIG, auto_play=False)


def build_html_report(sections, meta, notes):
    """
    Assemble the full page.
    sections: list of (anchor, title, html_body), in display order
    meta    : list of (label, value) shown in the header
    notes   : list of methodology notes shown at the bottom
    """
    meta_html = "".join(f"<span>{html.escape(k)}: <b>{html.escape(str(v))}</b></span>" for k, v in meta)
    nav_html = "".join(f'<a href="#{a}">{html.escape(t)}</a>' for a, t, _ in sections)
    body_html = "".join(
        f'<section id="{a}"><h2><span class="num">{i}.</span>{html.escape(t)}</h2>{body}</section>'
        for i, (a, t, body) in enumerate(sections, start=1)
    )
    notes_html = "".join(f"<li>{n}</li>" for n in notes)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Portfolio Metrics</title>
<style>{REPORT_CSS}</style>
</head>
<body>
<div class="page">
<header>
  <h1>Portfolio Metrics</h1>
  <div class="meta">{meta_html}</div>
  <nav>{nav_html}</nav>
</header>
{body_html}
<div class="notes"><b>Methodology</b><ul>{notes_html}</ul></div>
</div>
</body>
</html>"""


def print_console_summary(r):
    """Short text summary in the terminal, alongside the HTML report."""
    mp, mb, c = r["metrics_portfolio"], r["metrics_benchmark"], r["capm_stats"]
    rows = [
        ("CAGR", f"{mp['cagr']*100:8.2f}%", f"{mb['cagr']*100:8.2f}%"),
        ("Volatility", f"{mp['vol_annual']*100:8.2f}%", f"{mb['vol_annual']*100:8.2f}%"),
        ("Max Drawdown", f"{r['mdd']*100:8.2f}%", f"{r['mdd_bench']*100:8.2f}%"),
        ("Sharpe", f"{mp['sharpe']:9.3f}", f"{mb['sharpe']:9.3f}"),
        ("Sortino", f"{r['sortino']:9.3f}", f"{r['sortino_bench']:9.3f}"),
    ]
    print(f"\n{'':14}{'Portfolio':>10}{'Benchmark':>11}")
    for name, a, b in rows:
        print(f"{name:14}{a:>10}{b:>11}")
    print(f"\nCAPM: alpha {c['alpha_annualized']*100:.2f}%/yr (p={c['alpha_pvalue']:.3f}), "
          f"beta {c['beta']:.3f} (p={c['beta_pvalue']:.3f}), R2 {c['r_squared']:.3f}")


# =============================================================================
# 8. MAIN — data computation + HTML report with the 8 sections in order
# =============================================================================

def compute_and_build(portfolio_csv, benchmark_csv, *, start_date=None, end_date=None,
                      close_column=CLOSE_COLUMN, initial_capital=S0, risk_free_rate=None):
    """
    Compute every metric and build the HTML page.

    start_date / end_date : optional analysis window, both inclusive. All
                            metrics and curves are recomputed on the window.
    risk_free_rate        : constant annual rate as a decimal; None downloads
                            the historical €STR from FRED.

    Returns (results dict, HTML page).
    """
    df_port = load_price_series(portfolio_csv, close_column)
    df_bench = load_price_series(benchmark_csv, close_column)

    # Keep only the dates common to both files, within the requested window.
    common_dates = df_port.index.intersection(df_bench.index).sort_values()
    if start_date is not None:
        common_dates = common_dates[common_dates >= pd.Timestamp(start_date)]
    if end_date is not None:
        common_dates = common_dates[common_dates <= pd.Timestamp(end_date)]
    min_dates = EXPANDING_MIN_PERIODS + 1
    if len(common_dates) < min_dates:
        raise ValueError(
            f"At least {min_dates} dates common to portfolio and benchmark are needed in the "
            f"window [{start_date or 'start'}, {end_date or 'end'}]; found {len(common_dates)}."
        )

    df_port = df_port.loc[common_dates]
    df_bench = df_bench.loc[common_dates]
    dates = df_port.index

    # Period returns recomputed from 'close' on the COMMON dates only: if a
    # date is missing in one file, the next return spans both days instead
    # of being lost. The first date of the window has no return (its close
    # is the starting point), so there are N-1 returns for N dates and no
    # return refers to a close outside the window.
    port_rets_s = df_port["close"].pct_change().iloc[1:].rename("port")
    bench_rets_s = df_bench["close"].pct_change().iloc[1:].rename("bench")
    t_rets = port_rets_s.index                      # dates of the N-1 returns
    port_rets = port_rets_s.to_numpy()
    bench_rets = bench_rets_s.to_numpy()

    # Value curves: exactly S0 on the first date, then compounded.
    s = build_value_series(port_rets, initial_capital)
    benchmark_norm = build_value_series(bench_rets, initial_capital)

    # Actual time horizon (years) = the N-1 intervals between first and last date.
    T = (dates[-1] - dates[0]).days / 365.25

    # Annual risk-free rate on each date and return of each of the N-1 periods.
    if risk_free_rate is None:
        api_key = os.environ.get(FRED_API_KEY_ENV, "").strip()
        if not api_key:
            raise ValueError(
                f"Set the {FRED_API_KEY_ENV} environment variable to download the €STR from FRED, "
                f"or pass --risk-free-rate to use a constant rate."
            )
        rf_annual = get_risk_free_series(api_key, FRED_SERIES_ID, dates)
        rf_label = "Risk-free (€STR) avg"
        rf_note = f"historical €STR from FRED ({FRED_SERIES_ID})"
    else:
        rf_annual = constant_risk_free_series(risk_free_rate, dates)
        rf_label = "Risk-free (constant)"
        rf_note = f"constant {risk_free_rate*100:.2f}% per year"
    rf_period = risk_free_period_returns(rf_annual)
    rf_vals = rf_period.to_numpy()
    excess_port_rets = port_rets - rf_vals

    # Same convention for portfolio and benchmark.
    metrics_portfolio = compute_annualized_metrics(port_rets, rf_vals, s, T)
    metrics_benchmark = compute_annualized_metrics(bench_rets, rf_vals, benchmark_norm, T)

    # Drawdowns on curves that include S0 on the first date, so a loss on
    # the very first period is captured. Benchmark drawdown computed with the
    # SAME max_drawdown() function used for the Portfolio.
    mdd, drawdown = max_drawdown(s)
    mdd_bench, drawdown_bench = max_drawdown(benchmark_norm)

    roll_sharpe_vals = rolling_sharpe(excess_port_rets, window=ROLLING_WINDOW_SHARPE)
    sharpe_exp_series = expanding_sharpe(excess_port_rets, min_periods=EXPANDING_MIN_PERIODS)

    sortino = compute_sortino(port_rets, rf_vals)
    sortino_bench = compute_sortino(bench_rets, rf_vals)

    capm_stats, excess_bench, excess_port = capm_regression(port_rets_s, bench_rets_s, rf_period)

    beta_roll_series = rolling_beta(port_rets_s, bench_rets_s, window=ROLLING_WINDOW_BETA)
    beta_exp_series = expanding_beta(port_rets_s, bench_rets_s, min_periods=EXPANDING_MIN_PERIODS)

    # --- Figures ------------------------------------------------------------
    fig34 = build_sections3_4_animated(dates, s, benchmark_norm, drawdown, drawdown_bench)
    fig6 = build_section6_sharpe_charts(t_rets, roll_sharpe_vals, sharpe_exp_series)
    fig7 = build_section7_capm_chart(capm_stats, excess_bench, excess_port)
    fig8 = build_section8_beta_charts(beta_roll_series, beta_exp_series)

    # --- Page: sections in display order -------------------------------
    sections = [
        ("returns-risk", "Returns & risk",
         render_section1_kpi_portfolio(metrics_portfolio, mdd)
         + render_section2_kpi_benchmark(metrics_benchmark, mdd_bench)),
        ("performance", "Performance & drawdown",
         f'<div class="chart">{_fig_html(fig34, include_js=True)}</div>'),
        ("ratios", "Risk-adjusted ratios",
         render_section5_kpi_ratios(metrics_portfolio, sortino, metrics_benchmark, sortino_bench)),
        ("sharpe", "Dynamic Sharpe ratio",
         f'<div class="chart">{_fig_html(fig6, include_js=False)}</div>'),
        ("capm", "CAPM model",
         render_section7_kpi_capm(capm_stats)
         + f'<div class="chart">{_fig_html(fig7, include_js=False)}</div>'),
        ("beta", "Dynamic beta",
         f'<div class="chart">{_fig_html(fig8, include_js=False)}</div>'),
    ]
    meta = [
        ("Window", f"{dates[0]:%d-%m-%Y} → {dates[-1]:%d-%m-%Y}"),
        ("Years", f"{T:.2f}"),
        ("Common dates", f"{len(dates):,}"),
        ("Initial capital", f"€{initial_capital:,.0f}"),
        (rf_label, f"{rf_annual.mean()*100:.2f}%"),
        ("Generated", datetime.now().strftime("%d-%m-%Y %H:%M")),
    ]
    notes = [
        f"Portfolio: {html.escape(Path(portfolio_csv).name)} &nbsp;·&nbsp; "
        f"Benchmark: {html.escape(Path(benchmark_csv).name)} (column '{html.escape(close_column)}').",
        "Returns recomputed from closes on the dates common to both files; both curves start at the "
        "initial capital on the first date.",
        f"Risk-free: {rf_note}, rate at the start of each period × "
        "calendar days / 360.",
        f"Sharpe = mean / std of excess returns × √{ANN_FACTOR} (same definition for the ratios, rolling "
        f"{ROLLING_WINDOW_SHARPE}d and expanding). Rolling beta window: {ROLLING_WINDOW_BETA}d.",
        "CAPM standard errors and p-values are HAC (Newey-West).",
        "The benchmark should be a total-return series (dividends reinvested), otherwise alpha is overstated.",
    ]
    page = build_html_report(sections, meta, notes)

    results = {
        "metrics_portfolio": metrics_portfolio, "metrics_benchmark": metrics_benchmark,
        "mdd": mdd, "mdd_bench": mdd_bench,
        "sortino": sortino, "sortino_bench": sortino_bench,
        "capm_stats": capm_stats,
        "rf_annual": rf_annual, "rf_period": rf_period,
        "figures": {"section3_4": fig34, "section6": fig6, "section7": fig7, "section8": fig8},
    }
    return results, page


def _parse_date(text):
    """argparse type: a YYYY-MM-DD date."""
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid date '{text}', expected YYYY-MM-DD") from None


def _positive_float(text):
    """argparse type: a finite number greater than zero."""
    value = float(text)
    if not (np.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError("must be a number greater than zero")
    return value


def build_parser():
    parser = argparse.ArgumentParser(description="Portfolio vs benchmark metrics -> HTML report.")
    parser.add_argument("--portfolio", "-p", type=Path, default=PORTFOLIO_CSV_PATH,
                        help="portfolio CSV (default: data/portfolio.csv)")
    parser.add_argument("--benchmark", "-b", type=Path, default=BENCHMARK_CSV_PATH,
                        help="benchmark CSV (default: data/benchmark.csv)")
    parser.add_argument("--close-column", default=CLOSE_COLUMN,
                        help="price column in both files (default: %(default)s)")
    parser.add_argument("--start", type=_parse_date, metavar="YYYY-MM-DD",
                        help="first date of the analysis window (default: full history)")
    parser.add_argument("--end", type=_parse_date, metavar="YYYY-MM-DD",
                        help="last date of the analysis window, inclusive (default: full history)")
    parser.add_argument("--capital", type=_positive_float, default=S0,
                        help="initial capital in euros of both curves (default: %(default)s)")
    parser.add_argument("--risk-free-rate", type=float, metavar="PERCENT",
                        help="constant annual risk-free rate in %%, e.g. 2.5; no FRED key needed "
                             "(default: historical €STR from FRED)")
    parser.add_argument("--output", "-o", type=Path, default=REPORT_PATH,
                        help=f"HTML file to write (default: {REPORT_PATH.name} next to this script)")
    parser.add_argument("--no-open", action="store_true", help="do not open the report in the browser")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        results, page = compute_and_build(
            args.portfolio, args.benchmark,
            start_date=args.start, end_date=args.end, close_column=args.close_column,
            initial_capital=args.capital,
            risk_free_rate=None if args.risk_free_rate is None else args.risk_free_rate / 100,
        )
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    out = args.output.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")

    print_console_summary(results)
    print(f"\nReport saved to: {out}")
    if not args.no_open:
        webbrowser.open(out.as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
