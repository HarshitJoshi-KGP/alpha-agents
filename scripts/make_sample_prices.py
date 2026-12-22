#!/usr/bin/env python
"""Generate synthetic daily prices for the fictional ACME ticker (seeded geometric random walk)."""

import os
import sys

import numpy as np
import pandas as pd

out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "data", "sample", "ACME", "prices.csv")
rng = np.random.default_rng(42)
dates = pd.bdate_range(end="2026-11-20", periods=420)
ret = rng.normal(0.0006, 0.017, len(dates))
close = 100 * np.exp(np.cumsum(ret))
vol = rng.integers(8e5, 2e6, len(dates))
pd.DataFrame({"date": dates, "close": close.round(2), "volume": vol}).to_csv(out, index=False)
print("wrote", out, "rows:", len(dates))
