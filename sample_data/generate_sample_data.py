"""
Generate the synthetic CSV files in this folder.

The prices are simulated (correlated geometric random walks with a fixed
seed): they are not market data and do not represent any real instrument.
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
START, END = "2020-01-01", "2024-12-31"
BETA = 1.05


def main():
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range(START, END)
    bench = rng.normal(0.0004, 0.010, len(dates))
    port = 0.0001 + BETA * bench + rng.normal(0.0, 0.006, len(dates))

    out_dir = Path(__file__).resolve().parent
    for name, returns in (("portfolio", port), ("benchmark", bench)):
        close = 100 * np.cumprod(1 + returns)
        df = pd.DataFrame({"datetime": dates.strftime("%Y%m%d"), "close": close.round(4)})
        df.to_csv(out_dir / f"{name}.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    main()
