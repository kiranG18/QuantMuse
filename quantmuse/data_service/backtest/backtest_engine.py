"""
quantmuse/data_service/backtest/backtest_engine.py
==================================================
Dual-mode Backtesting Engine (vectorized rank-based rebalance & event-driven step-by-step).

Author : Kiran
Project: QuantMuse
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
import numpy as np
import pandas as pd

from quantmuse.data_service.factors.factor_calculator import (
    FactorCalculator,
    compute_composite_alpha,
    compute_momentum,
    compute_volatility,
    compute_mean_reversion,
    MIN_ROWS,
)

logger = logging.getLogger(__name__)

# Constants for vectorized rank-based strategy
MAX_DRAWDOWN_CUTOFF = 0.10
TOP_N = 2
BOTTOM_N = 2
REBALANCE_FREQ = "ME"
INITIAL_CAPITAL = 100_000.0
RISK_FREE_RATE = 0.04

@dataclass
class Trade:
    """Trade record data structure."""
    symbol: str
    direction: str          # "BUY" or "SELL"
    entry_date: pd.Timestamp
    entry_price: float
    exit_date: Optional[pd.Timestamp] = None
    exit_price: Optional[float] = None
    quantity: float = 0.0
    timestamp: Optional[pd.Timestamp] = None  # source field compatibility
    side: Optional[str] = None               # source field compatibility
    price: Optional[float] = None            # source field compatibility
    order_id: Optional[str] = None           # source field compatibility
    status: str = 'filled'

    @property
    def is_closed(self) -> bool:
        return self.exit_date is not None

    @property
    def pnl(self) -> float:
        if not self.is_closed:
            return 0.0
        sign = 1.0 if self.direction.upper() == "BUY" else -1.0
        return sign * (self.exit_price - self.entry_price) * self.quantity


@dataclass
class Position:
    """Position data structure."""
    symbol: str
    quantity: float
    avg_price: float
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0


@dataclass
class BacktestResult:
    """Container for backtest output metrics."""
    total_return: float = 0.0
    sharpe_ratio: float = 0.0
    max_drawdown: float = 0.0
    win_rate: float = 0.0
    num_trades: int = 0
    equity_curve: List[Dict] = field(default_factory=list)
    trades: List[Trade] = field(default_factory=list)
    final_equity: float = 0.0

    def summary(self) -> dict:
        return {
            "total_return": round(self.total_return, 6),
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "max_drawdown": round(self.max_drawdown, 6),
            "win_rate": round(self.win_rate, 4),
            "num_trades": self.num_trades,
            "final_equity": round(self.final_equity, 2),
        }


class BacktestEngine:
    """
    Backtesting engine supporting both:
    1. Vectorized month-end rebalance long/short portfolio backtesting.
    2. Event-driven step-by-step custom strategy backtesting.
    """

    def __init__(
        self,
        initial_capital: float = INITIAL_CAPITAL,
        commission_rate: float = 0.001,
        max_drawdown_cutoff: float = MAX_DRAWDOWN_CUTOFF,
        top_n: int = TOP_N,
        bottom_n: int = BOTTOM_N,
        rebalance_freq: str = REBALANCE_FREQ,
        allow_short: bool = False,
    ) -> None:
        self.initial_capital = initial_capital
        self.current_capital = initial_capital
        self.commission_rate = commission_rate
        self.positions: Dict[str, Position] = {}
        self.trades: List[Trade] = []
        self.equity_curve: List[Dict[str, Any]] = []
        self.logger = logging.getLogger(__name__)

        # Vectorized rebalance params
        self._max_dd_cutoff = max_drawdown_cutoff
        self._top_n = top_n
        self._bottom_n = bottom_n
        self._rebalance_freq = rebalance_freq
        self._allow_short = allow_short

    def reset(self) -> None:
        """Reset backtest engine to initial state."""
        self.current_capital = self.initial_capital
        self.positions.clear()
        self.trades.clear()
        self.equity_curve.clear()

    # ------------------------------------------------------------------
    # Vectorized rank-based run mode (Target interface)
    # ------------------------------------------------------------------

    def run(self, frames: Dict[str, pd.DataFrame]) -> BacktestResult:
        """Execute rank-based monthly rebalancing strategy across frames."""
        if not frames:
            raise ValueError("frames dict is empty — nothing to backtest")

        close_prices = self._build_price_matrix(frames)
        if close_prices.empty:
            raise ValueError("No overlapping dates found across symbols")

        rebal_dates = self._rebalance_dates(close_prices.index)
        logger.info(
            "Backtest: %d symbols, %d bars, %d rebalance dates",
            len(frames), len(close_prices), len(rebal_dates),
        )

        cash = self.initial_capital
        positions_rebal: Dict[str, Dict] = {}
        eq_curve: List[Dict] = []
        trades_rebal: List[Trade] = []
        peak_equity = self.initial_capital

        for i, date in enumerate(close_prices.index):
            # 1. Mark to market
            mkt_value = cash + self._positions_value_rebal(positions_rebal, close_prices.loc[date])
            eq_curve.append({"date": str(date.date()), "value": round(mkt_value, 2)})

            # 2. Peak and drawdown cutoff
            peak_equity = max(peak_equity, mkt_value)
            current_dd = (peak_equity - mkt_value) / peak_equity if peak_equity > 0 else 0.0
            in_drawdown_cutoff = current_dd >= self._max_dd_cutoff

            if in_drawdown_cutoff:
                logger.warning(
                    "Drawdown cutoff triggered on %s (dd=%.2f%%) — liquidating all",
                    date.date(), current_dd * 100,
                )
                cash, closed = self._liquidate_all_rebal(positions_rebal, close_prices.loc[date], date)
                trades_rebal.extend(closed)
                positions_rebal = {}

            # 3. Rebalance
            if date in rebal_dates and not in_drawdown_cutoff:
                alpha_scores = self._compute_alphas(close_prices, date)
                if not alpha_scores:
                    continue

                ranked = sorted(alpha_scores.items(), key=lambda kv: kv[1], reverse=True)
                long_syms = [s for s, _ in ranked[: self._top_n]]
                exit_syms = [s for s, _ in ranked[-self._bottom_n :]]

                # Exit non-rebalance assets
                for sym in list(positions_rebal.keys()):
                    if sym in exit_syms or sym not in long_syms:
                        px = self._get_price(close_prices.loc[date], sym)
                        if px is None:
                            continue
                        pos = positions_rebal.pop(sym)
                        cash += pos["qty"] * px
                        trades_rebal.append(
                            Trade(
                                symbol=sym,
                                direction="SELL",
                                entry_date=pos["entry_date"],
                                entry_price=pos["entry_px"],
                                exit_date=date,
                                exit_price=px,
                                quantity=pos["qty"]
                            )
                        )

                # Enter new longs
                alloc_per_sym = (mkt_value * 0.9) / max(len(long_syms), 1)
                for sym in long_syms:
                    if sym in positions_rebal:
                        continue
                    px = self._get_price(close_prices.loc[date], sym)
                    if px is None or px <= 0:
                        continue
                    qty = alloc_per_sym / px
                    cost = qty * px
                    if cost > cash:
                        continue
                    cash -= cost
                    positions_rebal[sym] = {
                        "qty": qty,
                        "direction": "BUY",
                        "entry_px": px,
                        "entry_date": date
                    }

        # Liquidate leftovers at end
        last_date = close_prices.index[-1]
        last_prices = close_prices.iloc[-1]
        for sym, pos in list(positions_rebal.items()):
            px = self._get_price(last_prices, sym)
            if px is None:
                continue
            cash += pos["qty"] * px
            trades_rebal.append(
                Trade(
                    symbol=sym,
                    direction="SELL",
                    entry_date=pos["entry_date"],
                    entry_price=pos["entry_px"],
                    exit_date=last_date,
                    exit_price=px,
                    quantity=pos["qty"]
                )
            )

        final_equity = cash
        total_return = (final_equity - self.initial_capital) / self.initial_capital
        eq_series = pd.Series([e["value"] for e in eq_curve])
        sharpe = self._compute_sharpe(eq_series)
        max_dd = self._compute_max_drawdown(eq_series)
        closed_trades = [t for t in trades_rebal if t.is_closed]
        win_rate = (
            sum(1 for t in closed_trades if t.pnl > 0) / len(closed_trades)
            if closed_trades
            else 0.0
        )

        result = BacktestResult(
            total_return=total_return,
            sharpe_ratio=sharpe,
            max_drawdown=max_dd,
            win_rate=win_rate,
            num_trades=len(closed_trades),
            equity_curve=eq_curve,
            trades=trades_rebal,
            final_equity=round(final_equity, 2)
        )
        logger.info("Backtest complete: %s", result.summary())
        return result

    # ------------------------------------------------------------------
    # Event-driven step mode (Source interface)
    # ------------------------------------------------------------------

    def run_backtest(self, data: pd.DataFrame, strategy_func: Callable,
                    strategy_params: Dict[str, Any] = None) -> Dict[str, Any]:
        """Run step-by-step event backtest with custom strategy."""
        self.reset()
        if strategy_params is None:
            strategy_params = {}
        data = data.sort_index()
        strategy_func(data, self, **strategy_params)
        return self._calculate_results()

    def place_order(self, symbol: str, side: str, quantity: float, 
                   price: float, timestamp: datetime) -> bool:
        """Place custom buy/sell order."""
        try:
            commission = abs(quantity * price * self.commission_rate)
            if side.lower() == 'buy':
                total_cost = quantity * price + commission
                if total_cost > self.current_capital:
                    self.logger.warning(f"Insufficient capital for buy order: {symbol}")
                    return False
                self.current_capital -= total_cost
                if symbol in self.positions:
                    pos = self.positions[symbol]
                    total_qty = pos.quantity + quantity
                    total_cost_basis = pos.quantity * pos.avg_price + quantity * price
                    pos.avg_price = total_cost_basis / total_qty
                    pos.quantity = total_qty
                else:
                    self.positions[symbol] = Position(
                        symbol=symbol,
                        quantity=quantity,
                        avg_price=price
                    )
            elif side.lower() == 'sell':
                if symbol not in self.positions or self.positions[symbol].quantity < quantity:
                    self.logger.warning(f"Insufficient position for sell order: {symbol}")
                    return False
                self.current_capital += quantity * price - commission
                pos = self.positions[symbol]
                pos.quantity -= quantity
                realized_pnl = (price - pos.avg_price) * quantity - commission
                pos.realized_pnl += realized_pnl
                if pos.quantity <= 0:
                    del self.positions[symbol]

            # Record custom Trade (maps to Trade dataclass parameters)
            t = Trade(
                symbol=symbol,
                direction=side.upper(),
                entry_date=pd.Timestamp(timestamp),
                entry_price=price,
                exit_date=pd.Timestamp(timestamp),
                exit_price=price,
                quantity=quantity,
                timestamp=pd.Timestamp(timestamp),
                side=side,
                price=price,
                order_id=f"order_{len(self.trades)}"
            )
            self.trades.append(t)
            self._update_equity_curve(timestamp)
            self.logger.info(f"Order executed: {side} {quantity} {symbol} @ {price}")
            return True
        except Exception as e:
            self.logger.error(f"Order placement error: {e}")
            return False

    def _update_equity_curve(self, timestamp: datetime) -> None:
        total_value = self.current_capital
        for symbol, pos in self.positions.items():
            pos.unrealized_pnl = 0.0
            total_value += pos.quantity * pos.avg_price
        self.equity_curve.append({
            'timestamp': timestamp,
            'total_value': total_value,
            'cash': self.current_capital,
            'positions_value': total_value - self.current_capital
        })

    def _calculate_results(self) -> Dict[str, Any]:
        if not self.equity_curve:
            return {}
        equity_df = pd.DataFrame(self.equity_curve)
        equity_df.set_index('timestamp', inplace=True)
        equity_df['returns'] = equity_df['total_value'].pct_change()

        total_return = (equity_df['total_value'].iloc[-1] - self.initial_capital) / self.initial_capital
        annualized_return = self._calculate_annualized_return(equity_df)
        volatility = equity_df['returns'].std() * np.sqrt(252)
        sharpe_ratio = annualized_return / volatility if volatility > 0 else 0
        max_drawdown = self._calculate_max_drawdown(equity_df['total_value'])

        total_trades = len(self.trades)
        winning_trades = len([t for t in self.trades if t.direction.upper() == 'SELL'])
        win_rate = winning_trades / total_trades if total_trades > 0 else 0

        return {
            'initial_capital': self.initial_capital,
            'final_value': equity_df['total_value'].iloc[-1],
            'total_return': total_return,
            'annualized_return': annualized_return,
            'volatility': volatility,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown,
            'total_trades': total_trades,
            'win_rate': win_rate,
            'equity_curve': equity_df,
            'trades': self.trades,
            'final_positions': self.positions
        }

    def _calculate_annualized_return(self, equity_df: pd.DataFrame) -> float:
        if len(equity_df) < 2:
            return 0.0
        total_days = (equity_df.index[-1] - equity_df.index[0]).days
        if total_days == 0:
            return 0.0
        total_return = (equity_df['total_value'].iloc[-1] - self.initial_capital) / self.initial_capital
        return (1 + total_return) ** (365 / total_days) - 1

    def _calculate_max_drawdown(self, equity_series: pd.Series) -> float:
        peak = equity_series.expanding().max()
        drawdown = (equity_series - peak) / peak
        return drawdown.min()

    def get_current_positions(self) -> Dict[str, Position]:
        return self.positions.copy()

    def get_trade_history(self) -> List[Trade]:
        return self.trades.copy()

    # ------------------------------------------------------------------
    # Vectorized internal helper functions
    # ------------------------------------------------------------------

    def _build_price_matrix(self, frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
        series = {}
        for sym, df in frames.items():
            close_col = "close" if "close" in df.columns else "Close"
            if close_col in df.columns and not df.empty:
                s = df[close_col].copy()
                s.index = pd.to_datetime(s.index).tz_localize(None)
                series[sym] = s
        if not series:
            return pd.DataFrame()
        combined = pd.DataFrame(series).sort_index()
        combined.ffill(inplace=True)
        return combined

    def _rebalance_dates(self, index: pd.DatetimeIndex) -> set:
        freq_series = pd.Series(index=index, data=0).resample(self._rebalance_freq).last()
        return set(freq_series.index[freq_series.index.isin(index)])

    def _compute_alphas(self, close: pd.DataFrame, as_of: pd.Timestamp) -> Dict[str, float]:
        alphas: Dict[str, float] = {}
        hist = close.loc[:as_of]
        for sym in close.columns:
            prices = hist[sym].dropna()
            if len(prices) < MIN_ROWS:
                continue
            log_rets = np.log(prices / prices.shift(1)).dropna()
            mom = compute_momentum(prices)
            vol = compute_volatility(log_rets)
            mr = compute_mean_reversion(prices)
            alphas[sym] = compute_composite_alpha(mom, vol, mr)
        return alphas

    @staticmethod
    def _get_price(row: pd.Series, symbol: str) -> Optional[float]:
        if symbol not in row.index:
            return None
        val = row[symbol]
        if pd.isna(val) or val <= 0:
            return None
        return float(val)

    def _positions_value_rebal(self, positions: Dict[str, Dict], prices: pd.Series) -> float:
        total = 0.0
        for sym, pos in positions.items():
            px = self._get_price(prices, sym)
            if px is None:
                continue
            total += pos["qty"] * px
        return total

    def _liquidate_all_rebal(self, positions: Dict[str, Dict], prices: pd.Series, date: pd.Timestamp):
        cash = 0.0
        closed = []
        for sym, pos in positions.items():
            px = self._get_price(prices, sym)
            if px is None:
                continue
            cash += pos["qty"] * px
            closed.append(
                Trade(
                    symbol=sym,
                    direction=pos["direction"],
                    entry_date=pos["entry_date"],
                    entry_price=pos["entry_px"],
                    exit_date=date,
                    exit_price=px,
                    quantity=pos["qty"]
                )
            )
        return cash, closed

    @staticmethod
    def _compute_sharpe(equity: pd.Series) -> float:
        if len(equity) < 2:
            return 0.0
        daily_rets = equity.pct_change().dropna()
        if daily_rets.std() == 0:
            return 0.0
        excess = daily_rets - (RISK_FREE_RATE / 252)
        return float(excess.mean() / excess.std() * math.sqrt(252))

    @staticmethod
    def _compute_max_drawdown(equity: pd.Series) -> float:
        if len(equity) < 2:
            return 0.0
        roll_max = equity.cummax()
        drawdowns = (equity - roll_max) / roll_max
        return float(drawdowns.min())
