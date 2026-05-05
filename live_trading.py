"""
Live Trading Engine
Event-driven architecture for real-time trading.

Replaces the backtest loop with continuous real-time event processing:
  - Periodic market data refresh
  - Async signal generation across enabled strategies
  - Risk manager integration on every order
  - Real order execution through the broker
"""

import asyncio
import json
import logging
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from brokers.hyperliquid import Hyperliquid
from risk.risk_manager import RiskManager
from utils.data_utils import extend_dataframe
from utils.metrics import metrics
from utils.secrets import resolve_credentials
from utils.timeframe import TimeFrame


# How many points / rows to keep in the rolling buffers that feed the dashboard.
STATE_FILE = Path("state/live_state.json")
EQUITY_HISTORY_LEN = 1440           # 24h of minute-bars
RECENT_TRADES_LEN = 100

logger = logging.getLogger(__name__)

class LiveTradingEngine:
    """
    Event-driven live trading engine.

    Architecture:
      1. Connect to Hyperliquid (live mode)
      2. Periodically fetch market data
      3. Generate signals from enabled strategies
      4. Pass signals through the risk manager
      5. Execute approved orders
      6. Monitor equity and positions
    """

    def __init__(self, config: Dict):
        """Initialize the live trading engine with config."""
        self.config = config
        self.broker : Optional[Hyperliquid] = None
        self.risk_manager : Optional[RiskManager] = None
        self.strategies : Dict[str, "AlphaStrategy"] = {}

        # Bar-frequency object — drives sleep duration, warmup granularity,
        # and is passed into every strategy.
        granularity = config['trading'].get('bar_granularity', '1d')
        self.timeframe = TimeFrame(granularity)
        logger.info(f"Live engine running on {self.timeframe!r}")

        # State tracking - populated after initialize()
        self.is_running = False
        self.positions : Dict[str, float] = {}
        self.current_equity = config['backtesting']['initial_capital']

        # Market data cache - refreshed every loop iteration
        self.market_data_cache : Dict[str, Dict] = {}
        self.ohlcv_history : Dict[str, pd.DataFrame] = {}

        # Performance counters
        self.trades_executed = 0
        self.signals_generated = 0

        # Subscribed instruments — populated in initialize() if ws_enabled.
        self._ws_subscriptions: List[str] = []

        # Rolling buffers for the dashboard.
        self._equity_history: deque = deque(maxlen=EQUITY_HISTORY_LEN)
        self._recent_trades: deque = deque(maxlen=RECENT_TRADES_LEN)
        self._recent_decisions: deque = deque(maxlen=RECENT_TRADES_LEN)
        self._iteration = 0

        # Profit-target / take-profit support.  None disables the feature.
        # When set (e.g. 0.10 for +10%), the loop flattens and exits as
        # soon as equity ≥ daily_start * (1 + target).
        self._daily_profit_target = self.config.get(
            'risk_management', {}
        ).get('daily_profit_target', None)
        self._daily_start_equity: float | None = None

        logger.info("Live Trading Engine Initialized")

    async def initialize(self):
        """Connect broker, build risk manager, pull starting state"""
        logger.info("Initializing live trading components...")

        # Build broker in live mode
        broker_config = self.config['broker']
        api_key, secret_key = resolve_credentials(broker_config)
        self.broker = Hyperliquid(
            api_key = api_key,
            secret_key = secret_key,
            testnet = broker_config.get('testnet', True),
            mode = 'live',
            ws_enabled = broker_config.get('ws_enabled', False),
        )
        await self.broker.init_client()

        # Risk manager
        self.risk_manager = RiskManager(self.config['risk_management'])

        # Pull starting equity
        try:
            self.current_equity = await self.broker.get_balance()
            self.risk_manager.update_equity(self.current_equity)
            logger.info(f"Starting equity: {self.current_equity:.2f}")
        except Exception as e:
            logger.error(f"Error fetching account balance: {e}")
            self.current_equity = self.config['backtesting']['initial_capital']

        # Pull starting positions
        try:
            self.positions = await self.broker.get_positions()
            logger.info(f"Starting positions: {self.positions}")

        except Exception as e:
            logger.error(f"Error fetching positions: {e}")
            self.positions = {}

        # Subscribe to WebSocket L2 book updates for every instrument
        # (only if ws_enabled).
        if self.broker._ws_enabled:
            for inst in self.config['trading']['instruments']:
                try:
                    self.broker.subscribe_l2(inst, self._on_l2_update)
                    self._ws_subscriptions.append(inst)
                    logger.info(f"Subscribed L2 stream for {inst}")
                except Exception as e:
                    logger.warning(
                        f"Could not subscribe to L2 for {inst}: {e} "
                        f"(falling back to HTTP polling)"
                    )
        else:
            logger.info("WebSocket subscriptions disabled — HTTP polling only")
    
    async def fetch_historical_warmup(self, lookback_days: int = 60):
        """Fetch lookback_days of OHLCV per instrument for strategy warmup."""
        logger.info(f"Fetching {lookback_days} days of historical data for strategy warmup...")

        instruments = self.config['trading']['instruments']
        end = datetime.now()
        start = end - timedelta(days=lookback_days)

        for inst in instruments:
            try:
                df = await self.broker.get_market_data(
                    symbol = inst,
                    start = start,
                    end = end,
                    granularity = self.timeframe.granularity,
                )

                if len(df) > 0:
                    self.ohlcv_history[inst] = df
                    logger.info(f"Fetched {len(df)} rows of historical data for {inst}")
                else:
                    logger.warning(f"No historical data returned for {inst}")
            except Exception as e:
                logger.error(f"Error fetching historical data for {inst}: {e}")

        # Combine + add indicator columns - same shape as backtest
        combined_df = self._combine_ohlcv_histories()
        extended_df = extend_dataframe(instruments, combined_df)

        return extended_df
    
    def _combine_ohlcv_histories(self) -> pd.DataFrame:
        """Combining per-instrument OHLCV DataFrames into one wide DataFrame."""
        if len(self.ohlcv_history) == 0:
            logger.warning("No OHLCV history to combine")
            return pd.DataFrame()
        
        # Use the first instrumentst's index as the reference timeline
        first_inst = list(self.ohlcv_history.keys())[0]
        df = pd.DataFrame(index=self.ohlcv_history[first_inst].index)

        for inst, inst_df in self.ohlcv_history.items():
            for col in inst_df.columns:
                df[f'{inst} {col}'] = inst_df[col]
        
        return df
    
    async def _initialize_strategies(self, historical_df : pd.DataFrame):
        """Build all enabled strategies with the warmup DataFrame."""
        logger.info("Initializing strategies...")

        # Lazy imports
        from strategies.crypto_momentum import CryptoMomentum
        from strategies.bollinger import bollingerMeanReversion
        from strategies.dual_momentum import DualMomentum
        from strategies.test_pingpong import TestPingPong

        instruments = self.config['trading']['instruments']
        vol_target = self.config['trading']['vol_target']
        start_date = (datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d")

        strategies_config = self.config['strategies']
        trading_config = self.config['trading']

        if strategies_config.get('crypto_momentum', {}).get('enabled'):
            self.strategies['crypto_momentum'] = CryptoMomentum(
                instruments = instruments,
                historical_df = historical_df,
                simulation_start=start_date,
                vol_target=vol_target,
                portfolio_config={
                    **trading_config,
                    **strategies_config['crypto_momentum'],
                },
                timeframe=self.timeframe,
            )

        if strategies_config.get('bollinger_reversion', {}).get('enabled'):
            self.strategies['bollinger_reversion'] = bollingerMeanReversion(
                instruments=instruments,
                historical_df=historical_df,
                simulation_start=start_date,
                vol_target=vol_target,
                portfolio_config={
                    **trading_config,
                    **strategies_config['bollinger_reversion'],
                },
                timeframe=self.timeframe,
            )

        if strategies_config.get('dual_momentum', {}).get('enabled'):
            self.strategies['dual_momentum'] = DualMomentum(
                instruments=instruments,
                historical_df=historical_df,
                simulation_start=start_date,
                vol_target=vol_target,
                portfolio_config={
                    **trading_config,
                    **strategies_config['dual_momentum'],
                },
                timeframe=self.timeframe,
            )

        if strategies_config.get('test_pingpong', {}).get('enabled'):
            self.strategies['test_pingpong'] = TestPingPong(
                instruments=instruments,
                historical_df=historical_df,
                simulation_start=start_date,
                vol_target=vol_target,
                portfolio_config={
                    **trading_config,
                    **strategies_config['test_pingpong'],
                },
                timeframe=self.timeframe,
            )

        logger.info(f"Initialized {len(self.strategies)} strategies ")

    async def _update_market_data(self):
        """
        Hybrid market-data refresh:

          - WS pushes bid/ask into self.market_data_cache asynchronously
            (when ws_enabled).  No work needed here.
          - HTTP polls L2 only for instruments whose WS data is missing or
            older than `ws_max_staleness_seconds` — safety net against WS
            stalls or disconnects.
          - Funding rate is always HTTP (changes every 8h; not worth a WS
            channel).

        Effect: WS gives sub-second freshness when healthy, HTTP fills any
        gaps without your event loop ever blocking on a missing quote.
        """
        instruments = self.config['trading']['instruments']
        max_age = self.config['broker'].get('ws_max_staleness_seconds', 30)
        now = datetime.now()

        for inst in instruments:
            cache = self.market_data_cache.setdefault(inst, {})
            last_ws = cache.get('timestamp')
            is_stale = (
                last_ws is None
                or (now - last_ws).total_seconds() > max_age
            )

            # Only poll L2 over HTTP if WS data is missing or stale.
            if is_stale:
                try:
                    l2 = await self.broker.get_l2_snapshot(inst, depth=5)
                    if l2['bids'] and l2['asks']:
                        bid = l2['bids'][0][0]
                        ask = l2['asks'][0][0]
                        mid = (bid + ask) / 2
                        cache['bid'] = bid
                        cache['ask'] = ask
                        cache['mid'] = mid
                        cache['price'] = mid     # alias the risk manager reads
                        cache['spread'] = ask - bid
                        cache['timestamp'] = now
                        cache['source'] = 'http'
                        # Mirror into the broker's cache so place_order
                        # can compute realized slippage.
                        self.broker.market_data_cache[inst] = {
                            'mid': mid, 'price': mid
                        }
                except Exception as e:
                    logger.error(f"L2 HTTP fallback failed for {inst}: {e}")

            # Funding rate — always HTTP, slow-moving by nature.
            try:
                funding = await self.broker.get_funding_rate(inst)
                cache['funding'] = funding
            except Exception as e:
                logger.error(f"Error updating funding for {inst}: {e}")

    def _on_l2_update(self, msg):
        """
        WebSocket callback — runs in the SDK's WS thread, NOT the asyncio
        loop.  Keep this fast: no awaits, no blocking I/O, no heavy compute.
        """
        try:
            if msg.get('channel') != 'l2Book':
                return
            data = msg.get('data') or {}
            coin = data.get('coin')
            levels = data.get('levels') or []
            if not coin or len(levels) < 2:
                return
            bids = levels[0]
            asks = levels[1]
            if not bids or not asks:
                return

            # HL levels are dicts {'px': '...', 'sz': '...', 'n': int}.
            bid = float(bids[0]['px'])
            ask = float(asks[0]['px'])

            cache = self.market_data_cache.setdefault(coin, {})
            mid = (bid + ask) / 2
            cache['bid'] = bid
            cache['ask'] = ask
            cache['mid'] = mid
            cache['price'] = mid          # alias the risk manager reads
            cache['spread'] = ask - bid
            cache['timestamp'] = datetime.now()
            cache['source'] = 'ws'
            # Mirror into the broker's cache so place_order can compute
            # realized slippage against this expected mid.
            self.broker.market_data_cache[coin] = {'mid': mid, 'price': mid}
        except Exception as e:
            logger.error(f"L2 WS callback error: {e}")

    async def _update_account_state(self):
        """Refresh positions + equity from the exchange, push to risk manager."""
        try:
            self.positions = await self.broker.get_positions()
            self.current_equity = await self.broker.get_balance()
            self.risk_manager.update_equity(self.current_equity)

            # Capture daily start equity on the first successful refresh.
            # (Used by the profit-target check in run_event_loop.)
            if self._daily_start_equity is None and self.current_equity > 0:
                self._daily_start_equity = self.current_equity
                logger.info(
                    f"Daily anchor set: ${self._daily_start_equity:.2f}"
                )

        except Exception as e:
            logger.error(f"Error updating account state: {e}")

    def _profit_target_hit(self) -> bool:
        """True iff daily gain ≥ configured target."""
        if (self._daily_profit_target is None
                or self._daily_start_equity is None
                or self._daily_start_equity <= 0):
            return False
        gain = self.current_equity / self._daily_start_equity - 1
        return gain >= self._daily_profit_target

    async def _generate_signals(self) -> Dict[str, Dict[str, float]]:
        """
        Run compute_forecasts on every strategy for the latest bar.

        Returns:
            {strategy_name: {instrument: signal}}
        """
        all_signals = {}

        for name, strategy in self.strategies.items():
            try:
               # Use the most recent bar of historical_df as "now".
               latest_date = strategy.historical_df.index[-1]
               eligibles = strategy.instruments

               forecasts = strategy.compute_forecasts(latest_date, eligibles)

               if forecasts:
                   all_signals[name] = forecasts
                   self.signals_generated += 1
            except Exception as e:
                logger.error(f"Error generating signals for {name}: {e}")

        return all_signals

    async def _risk_check_signals(self, signals: Dict) -> Dict:
        """
        Combine multi-strategy signals into one dict per instrument,
        then run them through the risk manager.

        Args:
            signals: {strategy_name: {instrument: signal}}

        Returns:
            Approved & modified {instrument: signal}, or {} if rejected.
        """

        if not signals:
            return {}

        # Combining signals across strategies via weighted average.
        # NOTE: iterating `signals` (the parameter), not `signal` — fixed
        # from earlier hand-typed version where the inner-loop variable
        # had been shadowing the outer name and causing a NameError.
        combined_signals: Dict[str, float] = {}
        weights = self.config['strategies']

        for strategy_name, strategy_signals in signals.items():
            weight = weights.get(strategy_name, {}).get('weight', 0.0)
            for inst, sig in strategy_signals.items():
                combined_signals[inst] = (
                    combined_signals.get(inst, 0.0) + sig * weight
                )

        # Run through the risk manager.
        approved, reason, modified_signals = self.risk_manager.evaluate_signal(
            signal=combined_signals,
            current_positions=self.positions,
            market_data=self.market_data_cache,
        )

        # Record the decision for the dashboard.
        if not approved:
            self._record_decision(
                "rejected", reason, combined_signals, None
            )
            logger.warning(f"Signals rejected: {reason}")
            return {}

        # Approved.  Did the risk manager scale anything?
        if modified_signals != combined_signals:
            self._record_decision(
                "scaled", reason, combined_signals, modified_signals
            )
        # else: clean approval, no need to log decision (would be noisy)

        logger.info(f"Signals approved: {modified_signals}")
        return modified_signals
        
    async def _execute_orders(self, signals: Dict[str, float]):
        """Submit a market order per instrument for the delta vs. current position."""
        # Don't bother placing orders below this notional ($).  Hyperliquid's
        # minimum is ~$10 anyway.  Notional-based, NOT unit-based — a 0.001
        # BTC trade is ~$80, but a 0.001 ETH trade is $2 (would get rejected).
        MIN_NOTIONAL_USD = self.config['broker'].get('min_trade_notional_usd', 10.0)

        for inst, target_size in signals.items():
            try:
                current_size = self.positions.get(inst, 0.0)
                required_change = target_size - current_size

                # Convert size delta to notional via cached mid price.
                mid = self.market_data_cache.get(inst, {}).get('mid', 0)
                notional_change = abs(required_change) * mid if mid > 0 else 0

                if notional_change > MIN_NOTIONAL_USD:
                    result = await self.broker.place_order(
                        symbol=inst,
                        size=required_change,
                        order_type='market',
                    )
                    side_label = 'buy' if required_change > 0 else 'sell'
                    logger.info(
                        f"Order executed {inst} {side_label} "
                        f"{abs(required_change):.5f} (~${notional_change:.2f})"
                    )
                    self.trades_executed += 1
                    self._record_trade(inst, required_change, side_label, "strategy")
                else:
                    logger.debug(
                        f"Skip dust trade {inst}: ${notional_change:.2f} < "
                        f"${MIN_NOTIONAL_USD} min"
                    )

            except Exception as e:
                logger.info("Meow")
    
    async def _log_status(self):
        """One-line status report — equity, risk, positions, counters."""
        risk_stats = self.risk_manager.get_statistics()

        logger.info("-" * 60)
        logger.info(f"Equity: ${self.current_equity:.2f}")
        logger.info(f"Risk Level: {risk_stats['risk_level']}")
        logger.info(f"Drawdown: {risk_stats['current_drawdown']:.2f}%")
        logger.info(f"Positions: {len(self.positions)}")
        logger.info(f"Signals Generated: {self.signals_generated}")
        logger.info(f"Trades Executed: {self.trades_executed}")
        logger.info("-" * 60)

    async def _flatten_all_positions(self):
        """Close every open position to zero.  Called when risk shutdown fires."""
        logger.critical("RISK SHUTDOWN - Flattening all positions")
        
        for inst, size in list(self.positions.items()):
            if size == 0:
                continue

            try:
                close_size = -size
                await self.broker.place_order(
                    symbol = inst,
                    size=close_size,
                    order_type="market",
                    # Why market? and not limit?
                )
                logger.critical(f"Flattened {inst}: closed {size:.4f} units")
                self.trades_executed += 1
                self._record_trade(inst, close_size, "flatten", "risk_shutdown")
            except Exception as e:
                logger.error(f"Failed to flatten {inst}: {e}")
        
    
    async def run_event_loop(self):
        """Continuous trading loop. For strategies need long term. Works every 60s"""
        logger.info("=" * 60)
        logger.info("STARTING LIVE TRADING EVENT LOOP")
        logger.info("=" * 60)

        self.is_running = True

        # Warmup historical data.
        historical_df = await self.fetch_historical_warmup(lookback_days=60)

        # INitialzie strategies with warmup data
        await self._initialize_strategies(historical_df)

        try:
            while self.is_running:
                loop_start = datetime.now()
                iter_t0 = time.perf_counter()
                self._iteration += 1

                # 1. Refresh market data
                with metrics.timer("loop.update_market_data"):
                    await self._update_market_data()

                # 2. Refresh equity + positions.  This pushes equity to risk_manager,
                #    which may flip risk_level to SHUTDOWN.
                with metrics.timer("loop.update_account_state"):
                    await self._update_account_state()

                # Profit target hit?  Flatten and exit cleanly.
                if self._profit_target_hit():
                    gain_pct = (
                        self.current_equity / self._daily_start_equity - 1
                    ) * 100
                    logger.critical(
                        f"PROFIT TARGET REACHED: +{gain_pct:.2f}% "
                        f"(${self._daily_start_equity:.2f} → "
                        f"${self.current_equity:.2f}) "
                        f"— flattening and stopping"
                    )
                    await self._flatten_all_positions()
                    self.is_running = False
                    await self._log_status()
                    self._write_state()
                    break

                # Flattening Positions
                if self.risk_manager.is_shutdown and self.positions:
                    await self._flatten_all_positions()
                    # Positions refresh next iteration via _update_account_state.
                    await self._log_status()
                    self._write_state()
                    await self._sleep_until_next_minute(loop_start)
                    continue

                # 3. Generate signals from every enable strategy
                with metrics.timer("loop.generate_signals"):
                    signals = await self._generate_signals()

                # 4. Risk-gate the signals (also blocked if shutdown)
                approved_signals = await self._risk_check_signals(signals)

                # 5. Execute approved orders
                if approved_signals:
                    with metrics.timer("loop.execute_orders"):
                        await self._execute_orders(approved_signals)
                # 6. Log heartbeat
                await self._log_status()

                # 7. Record total iteration time before snapshotting state.
                metrics.observe(
                    "loop.iter_seconds", time.perf_counter() - iter_t0
                )

                # 8. Snapshot state for the dashboard
                self._write_state()

                # 9. Sleep until the next minute
                await self._sleep_until_next_minute(loop_start)
        except KeyboardInterrupt:
            logger.info("Keyboard interrupt - shutting down")
            self.is_running = False

        except Exception as e:
            logger.critical(f"Fatal error in event loop: {e}", exc_info=True)
            self.is_running = False

        finally:
            await self.shutdown()
    
    async def _sleep_until_next_minute(self, loop_start: datetime):
        """Sleep just long enough that each iteration lasts ~one bar total."""
        loop_duration = (datetime.now() - loop_start).total_seconds()
        sleep_time = max(0, self.timeframe.seconds_per_bar - loop_duration)
        if sleep_time > 0:
            await asyncio.sleep(sleep_time)

    # ------------------------------------------------------------------
    # Dashboard state output
    # ------------------------------------------------------------------

    def _record_trade(self, symbol: str, size: float,
                      side: str, source: str) -> None:
        """Append to the rolling recent-trades buffer for the dashboard."""
        self._recent_trades.append({
            "time": datetime.now().isoformat(timespec="seconds"),
            "symbol": symbol,
            "size": float(size),
            "side": side,
            "source": source,
        })

    def _record_decision(
        self,
        decision_type: str,            # "rejected" | "scaled"
        reason: str,
        original: dict,
        modified: dict | None,
    ) -> None:
        """Log a non-trivial risk-manager decision so the dashboard can show it."""
        self._recent_decisions.append({
            "time": datetime.now().isoformat(timespec="seconds"),
            "type": decision_type,
            "reason": reason or "",
            "original": {k: float(v) for k, v in (original or {}).items()},
            "modified": (
                {k: float(v) for k, v in modified.items()}
                if modified else None
            ),
            "risk_level": (
                self.risk_manager.risk_level.value
                if self.risk_manager else "?"
            ),
        })

    def _write_state(self) -> None:
        """
        Snapshot current engine state into state/live_state.json so the
        Streamlit dashboard can read it.  Called once per loop iteration.
        Failures here MUST NOT take down the trading loop.
        """
        try:
            STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

            # Equity sample.
            self._equity_history.append({
                "time": datetime.now().isoformat(timespec="seconds"),
                "value": float(self.current_equity),
            })

            risk_stats = (
                self.risk_manager.get_statistics()
                if self.risk_manager else {}
            )

            # Serialize market_data — drop the datetime object, keep ISO string.
            market_data = {}
            for sym, cache in self.market_data_cache.items():
                entry = dict(cache)
                ts = entry.get('timestamp')
                if hasattr(ts, 'isoformat'):
                    entry['timestamp'] = ts.isoformat(timespec="seconds")
                market_data[sym] = entry

            state = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "iteration": self._iteration,
                "engine": {
                    "is_running": self.is_running,
                    "trades_executed": self.trades_executed,
                    "signals_generated": self.signals_generated,
                    "timeframe": self.timeframe.granularity,
                },
                "equity": {
                    "current": float(self.current_equity),
                    "history": list(self._equity_history),
                },
                "risk": risk_stats,
                "positions": {k: float(v) for k, v in self.positions.items()},
                "market_data": market_data,
                "recent_trades": list(self._recent_trades),
                "recent_decisions": list(self._recent_decisions),
                "strategies": list(self.strategies.keys()),
                "metrics": metrics.snapshot(),
            }

            tmp = STATE_FILE.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, indent=2, default=str))
            tmp.replace(STATE_FILE)  # atomic swap
        except Exception as e:
            logger.error(f"Failed to write dashboard state: {e}")

    async def shutdown(self):
        if self.broker:
            await self.broker.cleanup()
        logger.info("Shutdown complete")

# ---------------------------------------------------------------------------
# Module-level entry point
# ---------------------------------------------------------------------------

async def run_live_trading(config_path: str = 'config/config.json'):
    """Build the engine, initialize and run forever"""
    with open(config_path, 'r') as f:
        config = json.load(f)
        
    engine = LiveTradingEngine(config)
    await engine. initialize()
    await engine.run_event_loop()

if __name__ == "__main__":
    """Run live trading: python live_trading.py"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    )
    asyncio.run(run_live_trading())

    

 
