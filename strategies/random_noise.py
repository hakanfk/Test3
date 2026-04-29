"""
RandomNoise Strategy — for stress-testing the risk manager.

Emits uniform random forecasts in [-1, +1] every bar.  Combined with
tight `max_drawdown` / `daily_loss_limit` settings and short bar
granularity (1m), this should rapidly accumulate losses and trigger
the risk manager's CAUTION → WARNING → CRITICAL → SHUTDOWN ladder
within minutes — useful for verifying that flatten-on-shutdown actually
fires in production.

DO NOT USE FOR REAL TRADING.  This strategy has zero edge by design.
"""

import numpy as np
import pandas as pd
from typing import Dict, List

from core.alpha_base import AlphaStrategy


class RandomNoise(AlphaStrategy):
    """Aggressive random-position strategy.  Testing-only."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Optional seed for reproducibility — None means truly random.
        seed = self.portfolio_config.get('noise_seed')
        self._rng = np.random.default_rng(seed)
        print("Initialized RandomNoise — testing-only, NOT for real trading")

    def pre_compute(self, date_range: pd.DatetimeIndex):
        """No indicators."""
        print("RandomNoise: nothing to precompute.")

    def compute_forecasts(self, date, eligibles: List[str]) -> Dict[str, float]:
        """Uniform random signal in [-1, +1] for every eligible instrument."""
        return {
            inst: float(self._rng.uniform(-1.0, 1.0))
            for inst in eligibles
        }
