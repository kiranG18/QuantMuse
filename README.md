# QuantMuse

QuantMuse is a state-of-the-art dual-language (Python & C++17) quantitative trading dashboard and low-latency gateway designed for learning, analysis, and backtesting.

It integrates a high-performance Python analytics and factor model layer with a modular, thread-safe C++ execution and risk management gateway.

---

## Architecture Overview

```
                      +---------------------------------------+
                      |         FastAPI Web Dashboard         |
                      |        (HTML5 / Bootstrap / JS)       |
                      +-------------------+-------------------+
                                          |
                                          v
+------------------+          +-------------------+          +-------------------+
|  Yahoo Fetcher   |          |  Factor Engine    |          |  Backtest Engine  |
|  Binance / AV    +--------->| (Momentum/Vol/MR) +--------->|   (Rank Rebal /   |
|  Market Feeds    |          |  Composite Alpha  |          |   Event-driven)   |
+------------------+          +---------+---------+          +---------+---------+
                                        |
                                        | (Redis cache key: alpha:{SYMBOL})
                                        v
                              +-------------------+
                              |    Redis Cache    |
                              |  (Local Fallback) |
                              +---------+---------+
                                        |
                                        v
                              +-------------------+
                              |    C++ Backend    |
                              |  (Risk Gateway)   |
                              +-------------------+
```

- **Python Alpha & Visualization Layer**: Manages data ingestion (Yahoo Finance, Binance, Alpha Vantage), alpha factor computation (Sigmoid-normalized Momentum, Volatility, Mean Reversion), portfolio backtesting, and presents a modern interactive UI.
- **C++ Risk & Gateway Layer**: Monitors risk metrics (Position sizes, leverage, maximum drawdowns, daily losses) and manages order execution constraints. It retrieves alpha scores dynamically from the Redis cache.

---

## Features

### 1. Market Data Fetchers
- **Yahoo Finance**: Multi-ticker historical download and fast real-time price poll.
- **Binance (US/Global)**: REST endpoints and WebSockets tick streams.
- **Alpha Vantage**: Financial data statements (Balance sheets, Cash flows) and intraday feeds.

### 2. Alpha Factor Model & Calculator
- **Momentum Factors**: Simple momentum and acceleration over configurable look-backs.
- **Volatility Factors**: Annualized rolling volatility, Sharpe ratios, and drawdowns.
- **Fundamental & Technical Factors**: P/E, P/B, P/S ratios, gross margins, RSI, MACD, and Bollinger Bands.
- **Composite Alpha**: Normalized factors merged using custom weightings and cached to Redis.

### 3. Backtesting Engines
- **Rank-Based Portfolio Engine**: Monthly rebalancing long/short strategy taking the Top-N and Bottom-N alpha scores, including trailing drawdown cutoffs.
- **Event-Driven Backtest Engine**: Supports step-by-step custom strategy callbacks and computes Sortino/Calmar ratios, VaR, and CVaR metrics.

### 4. Interactive Web Dashboard
- Live dashboard displaying real-time alpha scores, system metrics, trade logs, and dynamic equity curves.

---

## Technical Stack

| Category | Technology |
|---|---|
| **Python Core** | Python 3.10+, Pandas, NumPy, FastAPI, Uvicorn, Pydantic |
| **C++ Core** | C++17, CMake, spdlog, nlohmann_json, Boost |
| **Caching** | Redis (with transparent in-memory dict fallback) |
| **Frontend** | Vanilla HTML5/CSS3, JavaScript (ES6+), Bootstrap 5, Chart.js, TradingView |

---

## Quick Start

### Python Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   pip install -e .
   ```

2. **Launch the platform**:
   ```bash
   python main.py
   ```
   Open your browser and navigate to `http://localhost:8000` to view the live dashboard.

---

## C++ Gateway Building

Ensure you have CMake, a C++17 compatible compiler, and Boost libraries installed.

```bash
cmake -B build backend
cmake --build build
```

The executable `quantmuse_gateway` will be compiled under the `build` directory.

---

*Author: Kiran*