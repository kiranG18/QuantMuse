"""
quantmuse/data_service/fetchers/yahoo_fetcher.py
================================================
Market data fetcher backed by yfinance, including YahooFetcher class and module-level helpers.

Author : Kiran
Project: QuantMuse
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional, Union

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

class DataFetchError(RuntimeError):
    """Raised when market data cannot be retrieved for a symbol."""
    pass

class YahooFetcher:
    """Yahoo Finance data fetcher."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def fetch_historical_data(
        self,
        symbol: str,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        interval: str = '1d',
        period: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Fetch historical data
        :param symbol: Stock symbol (e.g. 'AAPL', 'MSFT')
        :param start_time: Start time
        :param end_time: End time
        :param interval: Time interval ('1d', '1wk', '1mo', '1m', etc.)
        :param period: yfinance period (e.g., '1mo', '6mo') - optional shorthand override
        :return: DataFrame containing OHLCV data
        """
        try:
            ticker = yf.Ticker(symbol)
            if period:
                df = ticker.history(period=period, interval=interval)
            else:
                if not start_time:
                    start_time = datetime.now() - timedelta(days=365)
                if not end_time:
                    end_time = datetime.now()
                df = ticker.history(start=start_time, end=end_time, interval=interval)

            if df.empty:
                raise DataFetchError(f"No data returned for '{symbol}'")

            # Rename columns to lowercase to maintain consistency
            df.columns = [x.lower() for x in df.columns]
            
            # Make sure required columns exist
            required = ["open", "high", "low", "close", "volume"]
            missing = [c for c in required if c not in df.columns]
            if missing:
                # Try locating title case equivalents if lowercase conversion didn't cover them
                for r in required:
                    if r not in df.columns and r.capitalize() in df.columns:
                        df[r] = df[r.capitalize()]
                missing = [c for c in required if c not in df.columns]
                if missing:
                    raise DataFetchError(f"Missing columns {missing} in yfinance response for '{symbol}'")

            # Clean and filter to required columns
            df = df[required].copy()
            df.dropna(how="all", inplace=True)

            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index, utc=True)
            elif df.index.tz is None:
                df.index = df.index.tz_localize("UTC")

            df["symbol"] = symbol
            self.logger.info(f"Successfully fetched {len(df)} records for {symbol}")
            return df

        except Exception as e:
            self.logger.error(f"Error fetching data for {symbol}: {str(e)}")
            raise DataFetchError(f"Failed to fetch historical data for {symbol}: {str(e)}") from e

    def get_company_info(self, symbol: str) -> dict:
        """Fetch company metadata."""
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            return {
                'name': info.get('longName'),
                'sector': info.get('sector'),
                'industry': info.get('industry'),
                'market_cap': info.get('marketCap'),
                'pe_ratio': info.get('trailingPE'),
                'dividend_yield': info.get('dividendYield'),
                'beta': info.get('beta')
            }
        except Exception as e:
            self.logger.error(f"Error fetching company info for {symbol}: {str(e)}")
            raise DataFetchError(f"Failed to fetch company info for {symbol}: {str(e)}") from e

    def get_financial_data(self, symbol: str) -> dict:
        """Fetch balance sheet, income statement, and cash flow data."""
        try:
            ticker = yf.Ticker(symbol)
            return {
                'balance_sheet': ticker.balance_sheet,
                'income_statement': ticker.financials,
                'cash_flow': ticker.cashflow
            }
        except Exception as e:
            self.logger.error(f"Error fetching financial data for {symbol}: {str(e)}")
            raise DataFetchError(f"Failed to fetch financial data for {symbol}: {str(e)}") from e

# ---------------------------------------------------------------------------
# Module-level convenience wrappers
# ---------------------------------------------------------------------------

_default_fetcher = YahooFetcher()

def get_historical(
    symbol: Union[str, list[str]],
    period: str = "6mo",
    interval: str = "1d",
) -> Union[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Download historical OHLCV data via yfinance convenience wrapper."""
    if isinstance(symbol, list):
        results: dict[str, pd.DataFrame] = {}
        for sym in symbol:
            try:
                results[sym] = _default_fetcher.fetch_historical_data(sym, period=period, interval=interval)
            except Exception as exc:
                logger.warning("Skipping '%s': %s", sym, exc)
        if not results:
            raise DataFetchError(f"All symbols failed to fetch: {symbol}")
        return results
    
    return _default_fetcher.fetch_historical_data(symbol, period=period, interval=interval)

def get_realtime_price(
    symbol: Union[str, list[str]]
) -> Union[float, dict[str, float]]:
    """Retrieve the latest traded price for one or more tickers."""
    if isinstance(symbol, list):
        results: dict[str, float] = {}
        for sym in symbol:
            try:
                results[sym] = get_realtime_price(sym)
            except Exception as exc:
                logger.warning("Skipping realtime price for '%s': %s", sym, exc)
        if not results:
            raise DataFetchError(f"Could not retrieve prices for any of: {symbol}")
        return results

    logger.info("Fetching realtime price: symbol=%s", symbol)
    try:
        ticker = yf.Ticker(symbol)
        fast = ticker.fast_info
        price: float | None = getattr(fast, "last_price", None)

        if price is not None and price > 0:
            return float(price)

        # Fallback to history
        logger.debug("fast_info.last_price unavailable for '%s'; falling back to history", symbol)
        hist = ticker.history(period="5d", interval="1d", auto_adjust=True)
        if hist.empty:
            raise DataFetchError(f"No price data available for '{symbol}' (fast_info and history both empty)")
        return float(hist["Close"].iloc[-1])
    except Exception as exc:
        raise DataFetchError(f"Failed to retrieve realtime price for '{symbol}': {exc}") from exc
