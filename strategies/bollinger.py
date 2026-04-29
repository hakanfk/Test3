"""
Bollinger Bands Mean Reversion Strategy.

Trades the assumption that prices revert toward their rolling mean.  Goes
long when price is significantly below the rolling mean (lower band) and
short when significantly above (upper band).  Exits as price returns to
the middle.
"""

import numpy as np
import pandas as pd
from typing import Dict, List

from core.alpha_base import AlphaStrategy
from utils.indicators import bollinger_bands

class bollingerMeanReversion(AlphaStrategy):
    """
    Bollinger Bands Mean Reversion Strategy (from Test2, adapted for crypto).

    Signal:
    - Long  when price < lower band (oversold)
    - Short when price > upper band (overbought)
    - Flat  when price is inside the bands
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.bb_period = self.portfolio_config.get('bb_period', 20)
        self.bb_std = self.portfolio_config.get('bb_std', 2.0)

        print(f"Initialized Bollinger Bands Mean Reversion with period="
              "{self.bb_period} and std={self.bb_std}")
        
    def pre_compute(self, date_range: pd.DatetimeIndex):
        """Pre-compute Bollinger Bands + z-score for every instrument."""
        print("Pre-computing Bollinger Bands for bollingerMeanReversion...")

        for inst in self.instruments:
            close_col = f'{inst} close'

            if close_col not in self.historical_df.columns:
                continue

            # Our bollinger_bands returns a DataFrame with columns
            # middle / upper / lower / pct_b.
            bands = bollinger_bands(
                self.historical_df[close_col],
                period=self.bb_period,
                num_std=self.bb_std
            )
            upper = bands['upper']
            middle = bands['middle']
            lower = bands['lower']

            # Store bands in historical_df for later use in signal generation.
            self.historical_df[f'{inst} bb_upper'] = upper
            self.historical_df[f'{inst} bb_middle'] = middle
            self.historical_df[f'{inst} bb_lower'] = lower
            # Optional: z-score How many std devs is price from middle?
            bb_range = upper - lower
            self.historical_df[f'{inst} bb_zscore'] = (
                (self.historical_df[close_col] - middle) / (bb_range / (2*self.bb_std))
            )
        
        print("Finished pre-computing Bollinger Bands.")

    def compute_forecasts(self, date, eligibles: List[str]) -> Dict[str, float]:
        """Compute mean-reversion forecasts from the Bollinger z-score."""
        forecasts = {}
        for inst in eligibles:
            zscore_col = f'{inst} bb_zscore'
            if zscore_col not in self.historical_df.columns:
                continue
            zscore = self.historical_df.at[date, zscore_col]
            
            if zscore < -1:
                signal = min(-zscore -1, 1.0) #Capped at +1
            elif zscore > 1:
                signal = -min(zscore -1, 1.0)
            else:
                signal = 0.0

            forecasts[inst] = signal

        return forecasts