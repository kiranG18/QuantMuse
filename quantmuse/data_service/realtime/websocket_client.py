"""
quantmuse/data_service/realtime/websocket_client.py
====================================================
WebSocket client for real-time market data (Binance, Coinbase, Kraken)
along with simulated / poll-based TickFeed support.

Author : Kiran
Project: QuantMuse
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from datetime import datetime
from typing import Dict, List, Any, Optional, Callable, Coroutine
from dataclasses import dataclass, field
import websockets
import aiohttp

logger = logging.getLogger(__name__)

# Try optional imports
try:
    import yfinance as yf
    _YF_AVAILABLE = True
except ImportError:
    _YF_AVAILABLE = False
    logger.warning("yfinance not installed — TickFeed will emit synthetic ticks")

try:
    from quantmuse.data_service.storage.cache_manager import get_cache
    _CACHE_AVAILABLE = True
except ImportError:
    _CACHE_AVAILABLE = False

# ---------------------------------------------------------------------------
# Data classes and Shared state
# ---------------------------------------------------------------------------

@dataclass
class WebSocketMessage:
    """WebSocket message structure"""
    exchange: str
    symbol: str
    data_type: str
    data: Dict[str, Any]
    timestamp: datetime
    raw_message: str


TickEvent = Dict[str, Any]
TickHandler = Callable[[TickEvent], Coroutine[Any, Any, None]]

_latest_ticks: Dict[str, TickEvent] = {}


def get_latest_tick(symbol: str) -> Optional[TickEvent]:
    """Return the most recent tick event for symbol, or None."""
    return _latest_ticks.get(symbol)


def get_all_ticks() -> Dict[str, TickEvent]:
    """Return a snapshot of the latest tick for every tracked symbol."""
    return dict(_latest_ticks)


# ---------------------------------------------------------------------------
# WebSocketClient (Original Exchange WebSocket Client)
# ---------------------------------------------------------------------------

class WebSocketClient:
    """WebSocket client for real-time market data from exchanges."""
    
    def __init__(self, exchange: str = "binance"):
        self.exchange = exchange
        self.logger = logging.getLogger(__name__)
        self.websocket = None
        self.is_connected = False
        self.subscriptions = set()
        self.message_handlers: List[Callable] = []
        self.error_handlers: List[Callable] = []
        
        # Exchange-specific configurations
        self.exchange_configs = {
            "binance": {
                "ws_url": "wss://stream.binance.com:9443/ws/",
                "rest_url": "https://api.binance.com/api/v3/",
                "ping_interval": 30,
                "subscription_format": "{symbol}@ticker"
            },
            "coinbase": {
                "ws_url": "wss://ws-feed.pro.coinbase.com",
                "rest_url": "https://api.pro.coinbase.com/",
                "ping_interval": 30,
                "subscription_format": "{symbol}-USD"
            },
            "kraken": {
                "ws_url": "wss://ws.kraken.com",
                "rest_url": "https://api.kraken.com/0/public/",
                "ping_interval": 30,
                "subscription_format": "{symbol}/USD"
            }
        }
        
        self.config = self.exchange_configs.get(exchange, self.exchange_configs["binance"])
    
    async def connect(self, symbols: List[str] = None):
        """Connect to WebSocket and subscribe to symbols"""
        try:
            if self.exchange == "binance":
                await self._connect_binance(symbols)
            elif self.exchange == "coinbase":
                await self._connect_coinbase(symbols)
            elif self.exchange == "kraken":
                await self._connect_kraken(symbols)
            else:
                raise ValueError(f"Unsupported exchange: {self.exchange}")
        except Exception as e:
            self.logger.error(f"Failed to connect to {self.exchange}: {e}")
            raise
    
    async def _connect_binance(self, symbols: List[str] = None):
        """Connect to Binance WebSocket"""
        if symbols is None:
            symbols = ["btcusdt", "ethusdt", "adausdt"]
        
        # Create stream names
        streams = [f"{symbol.lower()}@ticker" for symbol in symbols]
        stream_url = f"{self.config['ws_url']}{'/'.join(streams)}"
        
        self.logger.info(f"Connecting to Binance WebSocket: {stream_url}")
        try:
            self.websocket = await websockets.connect(stream_url)
            self.is_connected = True
            
            # Start message processing
            asyncio.create_task(self._process_messages())
            self.logger.info(f"Successfully connected to Binance WebSocket")
        except Exception as e:
            self.logger.error(f"Failed to connect to Binance: {e}")
            raise
    
    async def _connect_coinbase(self, symbols: List[str] = None):
        """Connect to Coinbase WebSocket"""
        if symbols is None:
            symbols = ["BTC-USD", "ETH-USD"]
        
        self.logger.info(f"Connecting to Coinbase WebSocket")
        try:
            self.websocket = await websockets.connect(self.config["ws_url"])
            self.is_connected = True
            
            # Subscribe to channels
            subscribe_message = {
                "type": "subscribe",
                "product_ids": symbols,
                "channels": ["ticker", "level2"]
            }
            await self.websocket.send(json.dumps(subscribe_message))
            
            # Start message processing
            asyncio.create_task(self._process_messages())
            self.logger.info(f"Successfully connected to Coinbase WebSocket")
        except Exception as e:
            self.logger.error(f"Failed to connect to Coinbase: {e}")
            raise
    
    async def _connect_kraken(self, symbols: List[str] = None):
        """Connect to Kraken WebSocket"""
        if symbols is None:
            symbols = ["XBT/USD", "ETH/USD"]
        
        self.logger.info(f"Connecting to Kraken WebSocket")
        try:
            self.websocket = await websockets.connect(self.config["ws_url"])
            self.is_connected = True
            
            # Subscribe to channels
            subscribe_message = {
                "event": "subscribe",
                "pair": symbols,
                "subscription": {"name": "ticker"}
            }
            await self.websocket.send(json.dumps(subscribe_message))
            
            # Start message processing
            asyncio.create_task(self._process_messages())
            self.logger.info(f"Successfully connected to Kraken WebSocket")
        except Exception as e:
            self.logger.error(f"Failed to connect to Kraken: {e}")
            raise
    
    async def _process_messages(self):
        """Process incoming WebSocket messages"""
        try:
            async for message in self.websocket:
                try:
                    parsed_message = await self._parse_message(message)
                    if parsed_message:
                        for handler in self.message_handlers:
                            try:
                                if asyncio.iscoroutinefunction(handler):
                                    await handler(parsed_message)
                                else:
                                    handler(parsed_message)
                            except Exception as e:
                                self.logger.error(f"Handler error: {e}")
                except Exception as e:
                    self.logger.error(f"Error processing message: {e}")
        except websockets.exceptions.ConnectionClosed:
            self.logger.warning("WebSocket connection closed")
            self.is_connected = False
        except Exception as e:
            self.logger.error(f"WebSocket error: {e}")
            self.is_connected = False
    
    async def _parse_message(self, message: str) -> Optional[WebSocketMessage]:
        """Parse WebSocket message based on exchange"""
        try:
            data = json.loads(message)
            if self.exchange == "binance":
                return self._parse_binance_message(data)
            elif self.exchange == "coinbase":
                return self._parse_coinbase_message(data)
            elif self.exchange == "kraken":
                return self._parse_kraken_message(data)
            return None
        except json.JSONDecodeError:
            self.logger.warning(f"Invalid JSON message: {message}")
            return None
        except Exception as e:
            self.logger.error(f"Error parsing message: {e}")
            return None
    
    def _parse_binance_message(self, data: Dict[str, Any]) -> WebSocketMessage:
        """Parse Binance WebSocket message"""
        symbol = data.get('s', '').lower()
        return WebSocketMessage(
            exchange="binance",
            symbol=symbol,
            data_type="ticker",
            data={
                'price': float(data.get('c', 0)),
                'volume': float(data.get('v', 0)),
                'high': float(data.get('h', 0)),
                'low': float(data.get('l', 0)),
                'open': float(data.get('o', 0)),
                'change': float(data.get('P', 0)),
                'change_percent': float(data.get('P', 0))
            },
            timestamp=datetime.fromtimestamp(data.get('E', 0) / 1000),
            raw_message=json.dumps(data)
        )
    
    def _parse_coinbase_message(self, data: Dict[str, Any]) -> Optional[WebSocketMessage]:
        """Parse Coinbase WebSocket message"""
        if data.get('type') == 'ticker':
            product_id = data.get('product_id', '')
            symbol = product_id.lower().replace('-', '')
            return WebSocketMessage(
                exchange="coinbase",
                symbol=symbol,
                data_type="ticker",
                data={
                    'price': float(data.get('price', 0)),
                    'volume': float(data.get('volume', 0)),
                    'high': float(data.get('high_24h', 0)),
                    'low': float(data.get('low_24h', 0)),
                    'open': float(data.get('open_24h', 0)),
                    'change': float(data.get('price', 0)) - float(data.get('open_24h', 0)),
                    'change_percent': 0.0
                },
                timestamp=datetime.fromisoformat(data.get('time', '').replace('Z', '+00:00')),
                raw_message=json.dumps(data)
            )
        return None
    
    def _parse_kraken_message(self, data: List[Any]) -> Optional[WebSocketMessage]:
        """Parse Kraken WebSocket message"""
        if isinstance(data, list) and len(data) > 1:
            symbol = data[3].lower().replace('/', '')
            ticker_data = data[1]
            return WebSocketMessage(
                exchange="kraken",
                symbol=symbol,
                data_type="ticker",
                data={
                    'price': float(ticker_data.get('c', [0])[0]),
                    'volume': float(ticker_data.get('v', [0])[1]),
                    'high': float(ticker_data.get('h', [0])[1]),
                    'low': float(ticker_data.get('l', [0])[1]),
                    'open': float(ticker_data.get('o', 0)),
                    'change': 0.0,
                    'change_percent': 0.0
                },
                timestamp=datetime.now(),
                raw_message=json.dumps(data)
            )
        return None
    
    def add_message_handler(self, handler: Callable):
        self.message_handlers.append(handler)
    
    def add_error_handler(self, handler: Callable):
        self.error_handlers.append(handler)
    
    async def subscribe(self, symbol: str, data_type: str = "ticker"):
        if not self.is_connected:
            raise RuntimeError("WebSocket not connected")
        subscription = f"{symbol}@{data_type}"
        self.subscriptions.add(subscription)
        self.logger.info(f"Subscribed to {subscription}")
    
    async def unsubscribe(self, symbol: str, data_type: str = "ticker"):
        subscription = f"{symbol}@{data_type}"
        self.subscriptions.discard(subscription)
        self.logger.info(f"Unsubscribed from {subscription}")
    
    async def disconnect(self):
        if self.websocket:
            await self.websocket.close()
            self.is_connected = False
            self.logger.info("Disconnected from WebSocket")
    
    async def ping(self):
        if self.websocket and self.is_connected:
            try:
                await self.websocket.ping()
            except Exception as e:
                self.logger.error(f"Ping failed: {e}")
                self.is_connected = False


# ---------------------------------------------------------------------------
# Simulated/Poll-based TickFeed (Target interface)
# ---------------------------------------------------------------------------

def _fetch_tick_yfinance(symbol: str) -> Optional[TickEvent]:
    """Retrieve latest price from yfinance.fast_info."""
    try:
        ticker = yf.Ticker(symbol)
        fast = ticker.fast_info
        price: Optional[float] = getattr(fast, "last_price", None)

        if price is None or price <= 0:
            hist = ticker.history(period="2d", interval="1d", auto_adjust=True)
            if hist.empty:
                return None
            price = float(hist["Close"].iloc[-1])

        volume: Optional[float] = None
        raw_vol = getattr(fast, "three_month_average_volume", None)
        if raw_vol is not None:
            volume = float(raw_vol)

        return {
            "symbol": symbol,
            "price": float(price),
            "volume": volume,
            "timestamp": time.time(),
        }
    except Exception as exc:
        logger.warning("_fetch_tick error for '%s': %s", symbol, exc)
        return None


def _fetch_tick_synthetic(symbol: str, last_price: Optional[float]) -> TickEvent:
    """Generate a synthetic tick with Gaussian noise."""
    import random
    base = last_price if (last_price and last_price > 0) else 100.0
    noise = random.gauss(0, base * 0.001)
    return {
        "symbol": symbol,
        "price": round(base + noise, 4),
        "volume": float(random.randint(1_000, 100_000)),
        "timestamp": time.time(),
    }


async def _fetch_tick_async(symbol: str) -> Optional[TickEvent]:
    """Fetch tick asynchronously."""
    if _YF_AVAILABLE:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, _fetch_tick_yfinance, symbol)
    else:
        last = _latest_ticks.get(symbol)
        last_price = last["price"] if last else None
        return _fetch_tick_synthetic(symbol, last_price)


class TickFeed:
    """Poll-based TickFeed tracking symbols at intervals."""
    
    def __init__(
        self,
        symbols: List[str],
        interval: float = 5.0,
        write_to_cache: bool = True,
    ) -> None:
        if not symbols:
            raise ValueError("symbols list must not be empty")
        self._symbols = symbols
        self._interval = interval
        self._write_to_cache = write_to_cache
        self._running = False
        self._cache = get_cache() if (_CACHE_AVAILABLE and write_to_cache) else None

    def stop(self) -> None:
        self._running = False
        logger.info("TickFeed: stop requested")

    async def start(
        self,
        handler: Optional[TickHandler] = None,
        max_ticks: Optional[int] = None,
    ) -> None:
        self._running = True
        total = 0
        logger.info("TickFeed: starting for %s, interval=%.1fs", self._symbols, self._interval)

        try:
            while self._running:
                tasks = [self._poll_symbol(s, handler) for s in self._symbols]
                results = await asyncio.gather(*tasks, return_exceptions=True)

                for r in results:
                    if isinstance(r, Exception):
                        logger.error("TickFeed poll error: %s", r)
                    elif r is not None:
                        total += 1

                if max_ticks is not None and total >= max_ticks:
                    logger.info("TickFeed: reached max_ticks=%d, stopping", max_ticks)
                    break

                await asyncio.sleep(self._interval)
        except asyncio.CancelledError:
            logger.info("TickFeed: cancelled")
        finally:
            self._running = False
            logger.info("TickFeed: stopped after %d ticks", total)

    async def _poll_symbol(self, symbol: str, handler: Optional[TickHandler]) -> Optional[TickEvent]:
        event = await _fetch_tick_async(symbol)
        if event is None:
            return None

        _latest_ticks[symbol] = event
        if self._cache is not None:
            ttl = int(self._interval * 3)
            self._cache.set(f"tick:{symbol}", json.dumps(event), expire=ttl)

        if handler is not None:
            try:
                await handler(event)
            except Exception as exc:
                logger.error("TickFeed handler error for '%s': %s", symbol, exc)
        return event
