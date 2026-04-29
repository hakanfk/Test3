"""
Mainnet smoke test — round-trip $50 BUY/SELL on BTC + HYPE every 15s.

This is NOT a strategy.  It's an integration test that exercises the
order-placement path against a live Hyperliquid endpoint with very small
size, so you can confirm:
  - init_client connects cleanly
  - place_order accepts both directions
  - positions reconcile after each fill
  - get_balance reflects fees + slippage

Cycle:
  1. Buy ~$N of each instrument at market
  2. Hold for N seconds
  3. Sell back the exact units we received
  4. Wait N seconds
  5. Repeat

Default is TESTNET.  Pass --mainnet to use real money.  Even on mainnet,
size is tiny ($50 per leg) — but you WILL pay fees + spread on every
round trip, so don't run this hundreds of cycles.

Run from the from_scratch/ directory:
    python test_mainnet_smoke.py                         # testnet, 3 cycles
    python test_mainnet_smoke.py --mainnet --cycles 1    # mainnet, 1 cycle
    python test_mainnet_smoke.py --symbols BTC ETH       # different symbols
"""

import argparse
import asyncio
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import List

from brokers.hyperliquid import Hyperliquid
from utils.metrics import metrics
from utils.secrets import resolve_credentials


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
)
logger = logging.getLogger(__name__)


# --- defaults ---
DEFAULT_SYMBOLS = ['BTC', 'HYPE']
DEFAULT_NOMINAL_USD = 50.0
DEFAULT_INTERVAL_SECONDS = 15
DEFAULT_CYCLES = 3

# Shared dashboard state file — same shape live_trading.py writes.
STATE_FILE = Path("state/live_state.json")

# Mutable state captured across cycles for the dashboard.
_state = {
    "iteration": 0,
    "trades_executed": 0,
    "equity_history": [],   # [{time, value}]
    "recent_trades": [],    # [{time, symbol, side, size, source}]
    "starting_balance": None,
    "current_equity": 0.0,
    "is_running": False,
    "positions": {},
    "market_data": {},      # {symbol: {bid, ask, mid, spread, source, timestamp}}
}


def _write_state():
    """Mirror live_trading.py's _write_state shape so the dashboard renders us."""
    try:
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        snap = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "iteration": _state["iteration"],
            "engine": {
                "is_running": _state["is_running"],
                "trades_executed": _state["trades_executed"],
                "signals_generated": 0,
                "timeframe": "smoke_test",
            },
            "equity": {
                "current": float(_state["current_equity"]),
                "history": _state["equity_history"],
            },
            "risk": {},  # smoke test has no risk manager
            "positions": {k: float(v) for k, v in _state["positions"].items()},
            "market_data": _state["market_data"],
            "recent_trades": _state["recent_trades"][-100:],
            "strategies": ["smoke_test"],
            "metrics": metrics.snapshot(),
        }
        tmp = STATE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(snap, indent=2, default=str))
        tmp.replace(STATE_FILE)
    except Exception as e:
        logger.error(f"state write failed: {e}")


def _record_equity(value: float):
    _state["current_equity"] = value
    _state["equity_history"].append({
        "time": datetime.now().isoformat(timespec="seconds"),
        "value": float(value),
    })
    if _state["starting_balance"] is None:
        _state["starting_balance"] = value


def _record_trade(symbol: str, size: float, side: str):
    _state["recent_trades"].append({
        "time": datetime.now().isoformat(timespec="seconds"),
        "symbol": symbol,
        "side": side,
        "size": float(size),
        "source": "smoke_test",
    })
    _state["trades_executed"] += 1


# --------------------------------------------------------------------- helpers

async def get_mid_price(broker: Hyperliquid, symbol: str) -> float:
    """Top-of-book mid for sizing.  Also caches L2 into the dashboard state."""
    l2 = await broker.get_l2_snapshot(symbol, depth=1)
    if not l2.get('bids') or not l2.get('asks'):
        raise RuntimeError(f"No L2 levels for {symbol}")
    bid = l2['bids'][0][0]
    ask = l2['asks'][0][0]
    mid = (bid + ask) / 2

    # Capture for the dashboard's market-data table.
    _state["market_data"][symbol] = {
        "bid": bid,
        "ask": ask,
        "mid": mid,
        "price": mid,       # alias the risk manager reads
        "spread": ask - bid,
        "source": "http",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }
    return mid


async def buy_nominal(
    broker: Hyperliquid, symbol: str, usd: float
) -> float:
    """Place a market buy of ~$usd of `symbol`.  Returns the size submitted."""
    mid = await get_mid_price(broker, symbol)
    size = round(usd / mid, 5)
    if size <= 0:
        raise ValueError(f"computed size {size} <= 0 for {symbol}")
    logger.info(
        f"[BUY ] {symbol}: ~${usd:.2f} @ mid=${mid:.4f} → size={size}"
    )
    result = await broker.place_order(
        symbol, size=size, order_type='market'
    )
    logger.info(f"       result: {result}")
    _record_trade(symbol, size, "buy")
    return size


async def close_position(
    broker: Hyperliquid, symbol: str, current_size: float
) -> None:
    """Close a position of any direction by submitting the negation."""
    if current_size == 0:
        logger.info(f"[CLOSE] {symbol}: nothing held, skipping")
        return
    closing_order = -current_size
    logger.info(
        f"[CLOSE] {symbol}: holding={current_size}, closing={closing_order}"
    )
    result = await broker.place_order(
        symbol, size=closing_order, order_type='market'
    )
    logger.info(f"        result: {result}")
    side = "sell" if closing_order < 0 else "buy"
    _record_trade(symbol, closing_order, side)


async def run_cycle(
    broker: Hyperliquid,
    symbols: List[str],
    usd: float,
    hold_seconds: int,
) -> None:
    """One full round-trip: buy each → hold → close from exchange-reported size."""
    # 1. Buy phase.
    for inst in symbols:
        try:
            await buy_nominal(broker, inst, usd)
        except Exception as e:
            logger.error(f"BUY failed for {inst}: {e}")

    # Snapshot positions + equity for the dashboard.
    try:
        _state["positions"] = await broker.get_positions()
        _record_equity(await broker.get_balance())
    except Exception:
        pass
    _write_state()

    # 2. Hold.
    logger.info(f"Holding for {hold_seconds}s ...")
    await asyncio.sleep(hold_seconds)

    # 3. Read actual positions (handles rounding / partial fills) and close.
    try:
        positions = await broker.get_positions()
        _state["positions"] = positions
    except Exception as e:
        logger.error(f"Could not fetch positions: {e}")
        positions = {}

    for inst in symbols:
        actual = positions.get(inst, 0.0)
        try:
            await close_position(broker, inst, actual)
        except Exception as e:
            logger.error(f"CLOSE failed for {inst}: {e}")

    # Final snapshot after closes.
    try:
        _state["positions"] = await broker.get_positions()
        _record_equity(await broker.get_balance())
    except Exception:
        pass
    _write_state()


async def emergency_close(broker: Hyperliquid) -> None:
    """On Ctrl+C / fatal error, flatten any leftover positions."""
    logger.warning("EMERGENCY CLOSE — flattening any open positions")
    try:
        positions = await broker.get_positions()
    except Exception as e:
        logger.error(f"Could not fetch positions for emergency close: {e}")
        return
    for sym, size in positions.items():
        if size != 0:
            try:
                await broker.place_order(
                    sym, size=-size, order_type='market'
                )
                logger.info(f"  Closed {sym}: {-size}")
            except Exception as e:
                logger.error(f"  Failed to close {sym}: {e}")


# --------------------------------------------------------------------- main

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mainnet', action='store_true',
                   help='Use mainnet (default: testnet).  REAL MONEY.')
    p.add_argument('--cycles', type=int, default=DEFAULT_CYCLES,
                   help=f'Round-trip cycles (default {DEFAULT_CYCLES})')
    p.add_argument('--symbols', nargs='+', default=DEFAULT_SYMBOLS,
                   help=f'Instruments (default {DEFAULT_SYMBOLS})')
    p.add_argument('--usd', type=float, default=DEFAULT_NOMINAL_USD,
                   help=f'USD nominal per leg (default ${DEFAULT_NOMINAL_USD})')
    p.add_argument('--interval', type=int, default=DEFAULT_INTERVAL_SECONDS,
                   help=f'Hold/wait seconds (default {DEFAULT_INTERVAL_SECONDS})')
    p.add_argument('--config', default='config/config.json')
    return p.parse_args()


async def main():
    args = parse_args()

    with open(args.config) as f:
        config = json.load(f)
    broker_cfg = config['broker']

    # Loud warning before mainnet runs.
    if args.mainnet:
        banner = '=' * 60
        logger.warning(banner)
        logger.warning('MAINNET MODE — REAL MONEY AT STAKE')
        logger.warning(
            f'{args.cycles} cycles × {len(args.symbols)} symbols × '
            f'${args.usd} nominal = ~${args.cycles * len(args.symbols) * args.usd} '
            f'gross flow per cycle (round-tripped)'
        )
        logger.warning('Each round trip pays ~2× fees + ~1× spread')
        logger.warning('Ctrl+C now to abort — starting in 5 seconds...')
        logger.warning(banner)
        await asyncio.sleep(5)

    api_key, secret_key = resolve_credentials(broker_cfg)
    broker = Hyperliquid(
        api_key=api_key,
        secret_key=secret_key,
        testnet=not args.mainnet,
        rate_limit_per_second=broker_cfg.get('rate_limit_per_second', 10),
        mode='live',
    )

    try:
        await broker.init_client()

        starting_balance = await broker.get_balance()
        logger.info(
            f"Starting balance: ${starting_balance:.4f} "
            f"(testnet={not args.mainnet}, symbols={args.symbols})"
        )

        # Need enough collateral to actually open these positions.
        # ~5x cushion: each cycle opens (usd × num_symbols) gross notional.
        min_required = args.usd * len(args.symbols) * 1.5
        if starting_balance < min_required:
            logger.error(
                f"Balance ${starting_balance:.2f} is below minimum "
                f"${min_required:.2f} needed to round-trip "
                f"{len(args.symbols)} × ${args.usd}.  "
                f"Deposit USDC into your "
                f"{'mainnet' if args.mainnet else 'testnet'} wallet first."
            )
            return

        # Seed dashboard state.
        _state["is_running"] = True
        _record_equity(starting_balance)
        _write_state()

        for i in range(args.cycles):
            logger.info(f"\n===== Cycle {i + 1}/{args.cycles} =====")
            _state["iteration"] = i + 1
            await run_cycle(broker, args.symbols, args.usd, args.interval)
            if i < args.cycles - 1:
                logger.info(
                    f"Inter-cycle wait {args.interval}s ..."
                )
                await asyncio.sleep(args.interval)

        ending_balance = await broker.get_balance()
        pnl = ending_balance - starting_balance
        logger.info(
            f"\nDone.  Ending balance: ${ending_balance:.4f}  "
            f"(PnL: ${pnl:+.4f} after fees + slippage)"
        )
        _state["is_running"] = False
        _record_equity(ending_balance)
        _write_state()

    except KeyboardInterrupt:
        logger.warning("Interrupted by user (Ctrl+C)")
    except Exception as e:
        logger.critical(f"Fatal error: {e}", exc_info=True)
    finally:
        await emergency_close(broker)
        await broker.cleanup()


if __name__ == '__main__':
    asyncio.run(main())
