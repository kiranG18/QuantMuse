"""
main.py — QuantMuse Orchestrator
=================================
Author : Kiran
Project: QuantMuse

Ties together the Python alpha layer:
  1. Starts the FastAPI dashboard server in a background daemon thread.
  2. Fetches initial historical data for the configured symbol universe.
  3. Runs an immediate backtest and populates the dashboard.
  4. Starts the asyncio tick feed (real-time price polling).
  5. Recomputes alpha scores every ALPHA_REFRESH_SECONDS seconds and
     prints a live signal table to the console.

Usage
-----
    python main.py                     # use default symbol list
    python main.py AAPL MSFT NVDA      # custom symbols as CLI args

The C++ risk gateway runs independently; see backend/README or the
project README for build instructions.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from typing import List

import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_SYMBOLS: List[str] = ["AAPL", "TSLA", "NVDA", "MSFT", "AMZN"]
HISTORICAL_PERIOD: str = "6mo"
HISTORICAL_INTERVAL: str = "1d"
ALPHA_REFRESH_SECONDS: int = 30
TICK_INTERVAL_SECONDS: float = 5.0
SERVER_PORT: int = 8000

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("quantmuse.main")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _print_signal_table(signals: dict) -> None:
    """Print a rich ASCII signal table to stdout."""
    if not signals:
        print("  (no signals yet)")
        return

    header = f"  {'Symbol':<8}{'Momentum':>10}{'Volatility':>12}{'MeanRev':>10}{'Alpha':>10}"
    sep = "  " + "-" * (len(header) - 2)
    print(sep)
    print(header)
    print(sep)
    for sym, s in sorted(signals.items()):
        alpha = s.get("alpha", 0.5)
        bar = "#" * int(alpha * 10) + "." * (10 - int(alpha * 10))
        print(
            f"  {sym:<8}"
            f"{s.get('momentum', 0.5):>10.4f}"
            f"{s.get('volatility', 0.5):>12.4f}"
            f"{s.get('mean_reversion', 0.5):>10.4f}"
            f"{alpha:>10.4f}  {bar}"
        )
    print(sep)


# ---------------------------------------------------------------------------
# Main coroutine
# ---------------------------------------------------------------------------

async def main_loop(symbols: List[str]) -> None:
    """Primary async orchestration loop."""
    from quantmuse.data_service.fetchers.yahoo_fetcher import get_historical, DataFetchError
    from quantmuse.data_service.factors.factor_calculator import FactorCalculator
    from quantmuse.data_service.backtest.backtest_engine import BacktestEngine
    from quantmuse.data_service.realtime.websocket_client import TickFeed, get_all_ticks
    from quantmuse.data_service.web.api_server import (
        update_signals,
        update_backtest,
        set_symbols,
        start_server_thread,
    )

    # 1. Start API server
    set_symbols(symbols)
    server_thread = start_server_thread(port=SERVER_PORT)
    time.sleep(1.5)  # give uvicorn a moment to bind
    logger.info("Dashboard at http://localhost:%d", SERVER_PORT)

    # 2. Fetch historical data
    logger.info("Fetching %s months of daily OHLCV for: %s", HISTORICAL_PERIOD, symbols)
    try:
        frames = get_historical(symbols, period=HISTORICAL_PERIOD, interval=HISTORICAL_INTERVAL)
    except DataFetchError as exc:
        logger.error("Failed to fetch historical data: %s", exc)
        logger.error("Exiting — check your internet connection and try again.")
        return

    logger.info("Fetched data for: %s", list(frames.keys()))

    # 3. Initial factor computation
    calc = FactorCalculator()
    signals = calc.compute_all(frames)
    update_signals(signals)
    print("\n  -- Initial Alpha Signals --")
    _print_signal_table(signals)

    # 4. Initial backtest
    logger.info("Running initial backtest ...")
    try:
        engine = BacktestEngine()
        result = engine.run(frames)
        update_backtest(result.summary(), result.equity_curve)
        print("\n  -- Backtest Results --")
        for k, v in result.summary().items():
            print(f"  {k:<20} {v}")
        print()
    except Exception as exc:
        logger.error("Initial backtest failed: %s", exc)

    # 5. Start tick feed in background
    tick_feed = TickFeed(symbols, interval=TICK_INTERVAL_SECONDS)

    async def on_tick(event: dict) -> None:
        pass  # state is updated in shared _latest_ticks; dashboard polls /signals

    feed_task = asyncio.create_task(tick_feed.start(handler=on_tick))

    # 6. Periodic alpha recompute loop
    logger.info("Entering live loop - recomputing alpha every %ds ...", ALPHA_REFRESH_SECONDS)
    print(
        f"\n  Dashboard -> http://localhost:{SERVER_PORT}\n"
        f"  Press Ctrl-C to stop.\n"
    )

    try:
        cycle = 0
        while True:
            await asyncio.sleep(ALPHA_REFRESH_SECONDS)
            cycle += 1

            # Refresh historical window (re-fetch last 6 months)
            try:
                frames = get_historical(symbols, period=HISTORICAL_PERIOD, interval=HISTORICAL_INTERVAL)
            except DataFetchError as exc:
                logger.warning("Data refresh failed (cycle %d): %s", cycle, exc)
                continue

            signals = calc.compute_all(frames)
            update_signals(signals)

            print(f"\n  -- Alpha Signals (cycle {cycle}) --")
            _print_signal_table(signals)

    except asyncio.CancelledError:
        pass
    finally:
        tick_feed.stop()
        try:
            feed_task.cancel()
            await feed_task
        except asyncio.CancelledError:
            pass
        logger.info("QuantMuse orchestrator stopped.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    syms = sys.argv[1:] if len(sys.argv) > 1 else DEFAULT_SYMBOLS
    syms = [s.upper() for s in syms]

    print("""
  +---------------------------------------------------+
  |          Q u a n t M u s e   v0.1.0               |
  |   Python Alpha Layer  +  C++17 Risk Gateway       |
  |   Author: Kiran                                   |
  +---------------------------------------------------+
""")
    print(f"  Symbols: {syms}")

    try:
        asyncio.run(main_loop(syms))
    except KeyboardInterrupt:
        print("\n  Goodbye.")
