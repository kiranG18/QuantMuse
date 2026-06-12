"""
quantmuse/data_service/factors/factor_calculator.py
====================================================
Quantitative factor calculator and composite alpha score pipeline.
Supports full set of technical, momentum, fundamental and volatility factors.

Author : Kiran
Project: QuantMuse
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional, Union
import logging
import math
from datetime import datetime, timedelta
from dataclasses import dataclass

from quantmuse.data_service.storage.cache_manager import CacheManager, get_cache

logger = logging.getLogger(__name__)

# Constants for composite alpha
ALPHA_TTL = 60
MOMENTUM_WINDOW = 20
VOLATILITY_WINDOW = 20
MEAN_REV_WINDOW = 20
MIN_ROWS = 25

@dataclass
class FactorData:
    """Factor data structure"""
    symbol: str
    date: datetime
    factor_name: str
    factor_value: float
    rank: Optional[int] = None
    percentile: Optional[float] = None


# ---------------------------------------------------------------------------
# Composite alpha computation helpers
# ---------------------------------------------------------------------------

def _sigmoid(x: float, scale: float = 1.0) -> float:
    """Map any real value to (0, 1) via a scaled sigmoid."""
    try:
        return 1.0 / (1.0 + math.exp(-scale * x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0

def compute_momentum(prices: pd.Series, window: int = MOMENTUM_WINDOW) -> float:
    """Compute price momentum over window bars."""
    if len(prices) < window + 1:
        return 0.5
    p_now = prices.iloc[-1]
    p_prev = prices.iloc[-(window + 1)]
    if p_prev <= 0:
        return 0.5
    log_ret = math.log(p_now / p_prev)
    return _sigmoid(log_ret, scale=5.0)

def compute_volatility(returns: pd.Series, window: int = VOLATILITY_WINDOW) -> float:
    """Compute annualised rolling volatility as an inverted signal."""
    if len(returns) < window:
        return 0.5
    vol_daily = returns.iloc[-window:].std()
    vol_annual = vol_daily * math.sqrt(252)
    return _sigmoid(-vol_annual, scale=3.0)

def compute_mean_reversion(prices: pd.Series, window: int = MEAN_REV_WINDOW) -> float:
    """Compute a mean-reversion signal based on a z-score vs. rolling mean."""
    if len(prices) < window + 1:
        return 0.5
    rolling = prices.iloc[-(window + 1):-1]
    mu = rolling.mean()
    sigma = rolling.std()
    if sigma == 0:
        return 0.5
    z = (prices.iloc[-1] - mu) / sigma
    return _sigmoid(-z, scale=1.0)

def compute_composite_alpha(
    momentum: float,
    volatility: float,
    mean_reversion: float,
    w_mom: float = 0.40,
    w_vol: float = 0.30,
    w_mr: float = 0.30,
) -> float:
    """Combine individual factor scores into a single composite alpha in (0, 1)."""
    alpha = w_mom * momentum + w_vol * volatility + w_mr * mean_reversion
    return round(float(np.clip(alpha, 0.0, 1.0)), 4)


class FactorCalculator:
    """Quantitative factor calculator for stock analysis with caching."""
    
    def __init__(self, cache: Optional[CacheManager] = None):
        self.logger = logging.getLogger(__name__)
        self._cache = cache or get_cache()
        
        # Define factor categories
        self.factor_categories = {
            'momentum': ['price_momentum', 'volume_momentum', 'relative_strength'],
            'value': ['pe_ratio', 'pb_ratio', 'ps_ratio', 'dividend_yield'],
            'quality': ['roe', 'roa', 'debt_to_equity', 'current_ratio'],
            'size': ['market_cap', 'enterprise_value'],
            'volatility': ['price_volatility', 'beta', 'sharpe_ratio'],
            'technical': ['rsi', 'macd', 'bollinger_bands', 'moving_averages']
        }
    
    def calculate_price_momentum(self, prices: pd.Series, periods: List[int] = [20, 60, 252]) -> Dict[str, float]:
        """Calculate price momentum factors"""
        factors = {}
        for period in periods:
            if len(prices) >= period:
                # Simple momentum
                momentum = (prices.iloc[-1] / prices.iloc[-period] - 1) * 100
                factors[f'momentum_{period}d'] = momentum
                
                # Momentum acceleration
                if len(prices) >= period * 2:
                    momentum_1 = (prices.iloc[-period] / prices.iloc[-period*2] - 1) * 100
                    momentum_2 = (prices.iloc[-1] / prices.iloc[-period] - 1) * 100
                    acceleration = momentum_2 - momentum_1
                    factors[f'momentum_accel_{period}d'] = acceleration
        return factors
    
    def calculate_volume_momentum(self, prices: pd.Series, volumes: pd.Series, 
                                periods: List[int] = [20, 60]) -> Dict[str, float]:
        """Calculate volume momentum factors"""
        factors = {}
        for period in periods:
            if len(volumes) >= period:
                # Volume momentum
                volume_momentum = (volumes.iloc[-period:].mean() / volumes.iloc[-period*2:-period].mean() - 1) * 100
                factors[f'volume_momentum_{period}d'] = volume_momentum
                
                # Volume-price trend
                if len(prices) >= period:
                    price_change = (prices.iloc[-1] / prices.iloc[-period] - 1) * 100
                    volume_price_trend = volume_momentum * price_change
                    factors[f'volume_price_trend_{period}d'] = volume_price_trend
        return factors
    
    def calculate_relative_strength(self, prices: pd.Series, market_prices: pd.Series, 
                                  period: int = 252) -> float:
        """Calculate relative strength vs market"""
        if len(prices) >= period and len(market_prices) >= period:
            stock_return = (prices.iloc[-1] / prices.iloc[-period] - 1) * 100
            market_return = (market_prices.iloc[-1] / market_prices.iloc[-period] - 1) * 100
            relative_strength = stock_return - market_return
            return relative_strength
        return 0.0
    
    def calculate_value_factors(self, financial_data: Dict[str, float]) -> Dict[str, float]:
        """Calculate value factors from financial data"""
        factors = {}
        if financial_data.get('price') and financial_data.get('eps'):
            factors['pe_ratio'] = financial_data['price'] / financial_data['eps']
        if financial_data.get('price') and financial_data.get('book_value_per_share'):
            factors['pb_ratio'] = financial_data['price'] / financial_data['book_value_per_share']
        if financial_data.get('price') and financial_data.get('revenue_per_share'):
            factors['ps_ratio'] = financial_data['price'] / financial_data['revenue_per_share']
        if financial_data.get('price') and financial_data.get('dividend_per_share'):
            factors['dividend_yield'] = (financial_data['dividend_per_share'] / financial_data['price']) * 100
        if financial_data.get('enterprise_value') and financial_data.get('ebitda'):
            factors['ev_ebitda'] = financial_data['enterprise_value'] / financial_data['ebitda']
        return factors
    
    def calculate_quality_factors(self, financial_data: Dict[str, float]) -> Dict[str, float]:
        """Calculate quality factors from financial data"""
        factors = {}
        if financial_data.get('net_income') and financial_data.get('shareholders_equity'):
            factors['roe'] = (financial_data['net_income'] / financial_data['shareholders_equity']) * 100
        if financial_data.get('net_income') and financial_data.get('total_assets'):
            factors['roa'] = (financial_data['net_income'] / financial_data['total_assets']) * 100
        if financial_data.get('total_debt') and financial_data.get('shareholders_equity'):
            factors['debt_to_equity'] = financial_data['total_debt'] / financial_data['shareholders_equity']
        if financial_data.get('current_assets') and financial_data.get('current_liabilities'):
            factors['current_ratio'] = financial_data['current_assets'] / financial_data['current_liabilities']
        if financial_data.get('gross_profit') and financial_data.get('revenue'):
            factors['gross_margin'] = (financial_data['gross_profit'] / financial_data['revenue']) * 100
        if financial_data.get('operating_income') and financial_data.get('revenue'):
            factors['operating_margin'] = (financial_data['operating_income'] / financial_data['revenue']) * 100
        return factors
    
    def calculate_size_factors(self, market_data: Dict[str, float]) -> Dict[str, float]:
        """Calculate size factors"""
        factors = {}
        if market_data.get('market_cap'):
            factors['market_cap'] = market_data['market_cap']
            if market_data['market_cap'] > 10000000000:
                factors['market_cap_category'] = 'large'
            elif market_data['market_cap'] > 2000000000:
                factors['market_cap_category'] = 'mid'
            else:
                factors['market_cap_category'] = 'small'
        if market_data.get('enterprise_value'):
            factors['enterprise_value'] = market_data['enterprise_value']
        return factors
    
    def calculate_volatility_factors(self, prices: pd.Series, 
                                   risk_free_rate: float = 0.02) -> Dict[str, float]:
        """Calculate volatility and risk factors"""
        factors = {}
        if len(prices) < 30:
            return factors
        
        returns = prices.pct_change().dropna()
        volatility = returns.std() * np.sqrt(252) * 100
        factors['price_volatility'] = volatility
        
        if volatility > 0:
            excess_return = returns.mean() * 252 - risk_free_rate
            factors['sharpe_ratio'] = excess_return / volatility
        
        cumulative_returns = (1 + returns).cumprod()
        rolling_max = cumulative_returns.expanding().max()
        drawdown = (cumulative_returns - rolling_max) / rolling_max
        factors['max_drawdown'] = drawdown.min() * 100
        factors['var_95'] = np.percentile(returns, 5) * 100
        return factors
    
    def calculate_technical_factors(self, prices: pd.Series, 
                                  volumes: pd.Series = None) -> Dict[str, float]:
        """Calculate technical indicators"""
        factors = {}
        if len(prices) < 14:
            return factors
        
        factors['rsi'] = self._calculate_rsi(prices, period=14)
        macd, signal = self._calculate_macd(prices)
        factors['macd'] = macd
        factors['macd_signal'] = signal
        factors['macd_histogram'] = macd - signal
        
        ma_20 = prices.rolling(20).mean().iloc[-1]
        ma_50 = prices.rolling(50).mean().iloc[-1]
        ma_200 = prices.rolling(200).mean().iloc[-1]
        factors['ma_20'] = ma_20
        factors['ma_50'] = ma_50
        factors['ma_200'] = ma_200
        
        current_price = prices.iloc[-1]
        factors['price_vs_ma20'] = (current_price / ma_20 - 1) * 100
        factors['price_vs_ma50'] = (current_price / ma_50 - 1) * 100
        factors['price_vs_ma200'] = (current_price / ma_200 - 1) * 100
        
        bb_upper, bb_lower = self._calculate_bollinger_bands(prices)
        factors['bb_upper'] = bb_upper
        factors['bb_lower'] = bb_lower
        factors['bb_position'] = (current_price - bb_lower) / (bb_upper - bb_lower) if (bb_upper - bb_lower) != 0 else 0.5
        return factors
    
    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> float:
        """Calculate RSI indicator"""
        if len(prices) < period + 1:
            return 50.0
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi.iloc[-1]
    
    def _calculate_macd(self, prices: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> tuple:
        """Calculate MACD indicator"""
        if len(prices) < slow:
            return 0.0, 0.0
        ema_fast = prices.ewm(span=fast).mean()
        ema_slow = prices.ewm(span=slow).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal).mean()
        return macd_line.iloc[-1], signal_line.iloc[-1]
    
    def _calculate_bollinger_bands(self, prices: pd.Series, period: int = 20, std_dev: int = 2) -> tuple:
        """Calculate Bollinger Bands"""
        if len(prices) < period:
            return prices.iloc[-1], prices.iloc[-1]
        sma = prices.rolling(period).mean()
        std = prices.rolling(period).std()
        upper_band = sma + (std * std_dev)
        lower_band = sma - (std * std_dev)
        return upper_band.iloc[-1], lower_band.iloc[-1]
    
    def calculate_all_factors(self, symbol: str, 
                            prices: pd.Series,
                            volumes: pd.Series = None,
                            financial_data: Dict[str, float] = None,
                            market_data: Dict[str, float] = None,
                            market_prices: pd.Series = None) -> Dict[str, float]:
        """Calculate all available factors for a symbol"""
        all_factors = {}
        if prices is not None:
            all_factors.update(self.calculate_price_momentum(prices))
            all_factors.update(self.calculate_volatility_factors(prices))
            all_factors.update(self.calculate_technical_factors(prices, volumes))
            if volumes is not None:
                all_factors.update(self.calculate_volume_momentum(prices, volumes))
            if market_prices is not None:
                all_factors['relative_strength'] = self.calculate_relative_strength(prices, market_prices)
        
        if financial_data is not None:
            all_factors.update(self.calculate_value_factors(financial_data))
            all_factors.update(self.calculate_quality_factors(financial_data))
        
        if market_data is not None:
            all_factors.update(self.calculate_size_factors(market_data))
        
        all_factors['symbol'] = symbol
        all_factors['calculation_date'] = datetime.now()
        
        # Calculate composite alpha score for this symbol and cache it
        if prices is not None and len(prices) >= MIN_ROWS:
            try:
                log_rets = np.log(prices / prices.shift(1)).dropna()
                mom = compute_momentum(prices, MOMENTUM_WINDOW)
                vol = compute_volatility(log_rets, VOLATILITY_WINDOW)
                mr = compute_mean_reversion(prices, MEAN_REV_WINDOW)
                alpha = compute_composite_alpha(mom, vol, mr)
                all_factors['alpha'] = alpha
                self._cache.set(f"alpha:{symbol}", alpha, expire=ALPHA_TTL)
            except Exception as e:
                self.logger.error(f"Failed to calculate and cache composite alpha for {symbol}: {e}")
        
        return all_factors
    
    def rank_factors(self, factor_data: List[FactorData]) -> List[FactorData]:
        """Rank factors by value"""
        if not factor_data:
            return factor_data
        
        factor_groups = {}
        for data in factor_data:
            if data.factor_name not in factor_groups:
                factor_groups[data.factor_name] = []
            factor_groups[data.factor_name].append(data)
        
        ranked_data = []
        for factor_name, group in factor_groups.items():
            sorted_group = sorted(group, key=lambda x: x.factor_value, reverse=True)
            for i, data in enumerate(sorted_group):
                data.rank = i + 1
                data.percentile = (i + 1) / len(sorted_group) * 100
                ranked_data.append(data)
        return ranked_data

    # -----------------------------------------------------------------------
    # Compatibility interface with compute_single / compute_all / get_cached_alpha
    # -----------------------------------------------------------------------

    def compute_single(self, symbol: str, df: pd.DataFrame) -> dict[str, float]:
        """Compute composite factors for a single symbol and cache."""
        neutral = {
            "momentum": 0.5,
            "volatility": 0.5,
            "mean_reversion": 0.5,
            "alpha": 0.5,
        }
        
        # Accept column names in lowercase or titlecase
        close_col = "close" if "close" in df.columns else "Close"
        if df is None or df.empty or close_col not in df.columns:
            logger.warning("compute_single: no Close data for '%s'", symbol)
            return neutral

        if len(df) < MIN_ROWS:
            logger.warning("compute_single: only %d rows for '%s' (need %d)", len(df), symbol, MIN_ROWS)
            return neutral

        try:
            prices = df[close_col].dropna()
            log_rets = np.log(prices / prices.shift(1)).dropna()

            mom = compute_momentum(prices, MOMENTUM_WINDOW)
            vol = compute_volatility(log_rets, VOLATILITY_WINDOW)
            mr = compute_mean_reversion(prices, MEAN_REV_WINDOW)
            alpha = compute_composite_alpha(mom, vol, mr)

            result = {
                "momentum": round(mom, 4),
                "volatility": round(vol, 4),
                "mean_reversion": round(mr, 4),
                "alpha": alpha,
            }

            self._cache.set(f"alpha:{symbol}", alpha, expire=ALPHA_TTL)
            return result
        except Exception as exc:
            logger.error("compute_single error for '%s': %s", symbol, exc)
            return neutral

    def compute_all(self, frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, float]]:
        """Compute factors for all symbols in frames."""
        results: dict[str, dict[str, float]] = {}
        for symbol, df in frames.items():
            results[symbol] = self.compute_single(symbol, df)
            logger.info(
                "Factor scores for %-6s: mom=%.3f vol=%.3f mr=%.3f alpha=%.3f",
                symbol,
                results[symbol]["momentum"],
                results[symbol]["volatility"],
                results[symbol]["mean_reversion"],
                results[symbol]["alpha"],
            )
        return results

    def get_cached_alpha(self, symbol: str) -> Optional[float]:
        """Retrieve the last cached composite alpha for symbol."""
        raw = self._cache.get(f"alpha:{symbol}")
        if raw is None:
            return None
        try:
            return float(raw)
        except (TypeError, ValueError):
            return None
