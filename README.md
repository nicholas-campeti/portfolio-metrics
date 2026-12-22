# Portfolio Metrics

A Python script that compares a portfolio with a benchmark and writes a single
HTML report with interactive charts. The report works offline.

![Report built from the synthetic sample data](docs/report.png)

## What it computes

- CAGR, annualized volatility and maximum drawdown
- Sharpe and Sortino ratios, plus rolling (63-day) and expanding Sharpe
- CAPM alpha, beta and R², with Newey-West (HAC) standard errors
- Rolling (63-day) and expanding beta
- Animated value and drawdown curves with a shared time slider

## Install

Requires Python 3.10 or later.

```
pip install -r requirements.txt
```

## Try it with the sample data

The files in `sample_data/` are synthetic: simulated prices, not market data.

```
python portfolio_metrics.py -p sample_data/portfolio.csv -b sample_data/benchmark.csv --risk-free-rate 2
```

## Use your own data

No market data is included in this repository. I use daily exports from
Interactive Brokers, which I can't redistribute, but any source works if the CSV
has these two columns:

```csv
datetime,close
20240102,100.00
20240103,100.85
```

- `datetime` is in `YYYYMMDD` format.
- `close` is the closing price or portfolio value. Other columns are ignored.
- Both series should be in the same currency and include dividends (an
  accumulating ETF or an adjusted close). If the benchmark leaves dividends out,
  alpha is overstated.

Save the files as `data/portfolio.csv` and `data/benchmark.csv`, then run:

```
python portfolio_metrics.py --start 2019-12-01
```

Git ignores the contents of `data/` and the generated HTML reports, which embed
the full value history.

### Risk-free rate

By default the script downloads the historical €STR from
[FRED](https://fred.stlouisfed.org/). This needs a free
[API key](https://fred.stlouisfed.org/docs/api/api_key.html) in the
`FRED_API_KEY` environment variable:

```powershell
$env:FRED_API_KEY = "your_key"     # Windows PowerShell
```

```bash
export FRED_API_KEY="your_key"     # Linux / macOS
```

€STR starts in October 2019. For earlier dates the script uses the first
available value and prints a warning. To skip FRED, pass a constant annual rate
in percent with `--risk-free-rate`.

## Options

| Option | Meaning | Default |
| --- | --- | --- |
| `-p`, `--portfolio` | Portfolio CSV | `data/portfolio.csv` |
| `-b`, `--benchmark` | Benchmark CSV | `data/benchmark.csv` |
| `--close-column` | Price column in both files | `close` |
| `--start`, `--end` | Analysis window, inclusive (`YYYY-MM-DD`) | full history |
| `--capital` | Initial capital of both curves, in euros | `100000` |
| `--risk-free-rate` | Constant annual rate in percent | €STR from FRED |
| `-o`, `--output` | HTML file to write | `portfolio_metrics_report.html` |
| `--no-open` | Do not open the report in the browser | off |

## Method

- Returns are computed only on the dates present in both files.
- The risk-free return of each period is the rate at its start × calendar days / 360.
- Ratios, volatility and alpha are annualized with 252 trading days.

## Tests

```
pip install pytest
python -m pytest
```

## Disclaimer

For information and study only. This is not investment advice.

## License

[MIT](LICENSE)
