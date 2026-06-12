"""
quantmuse/data_service/web/api_server.py
=========================================
FastAPI dashboard and REST API for QuantMuse.
Supports both programmatic APIServer class and uvicorn command-line execution.

Author : Kiran
Project: QuantMuse
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
import uvicorn
from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

# Import relative modules from data_service
from ..backtest.backtest_engine import BacktestEngine
from ..backtest.performance_analyzer import PerformanceAnalyzer
from ..factors.factor_calculator import FactorCalculator
from ..factors.factor_screener import FactorScreener
from ..factors.factor_backtest import FactorBacktest
from ..strategies.strategy_registry import StrategyRegistry
from ..ai.llm_integration import LLMIntegration
from ..ai.nlp_processor import NLPProcessor
from ..ai.sentiment_factor import SentimentFactorCalculator
from ..fetchers.yahoo_fetcher import YahooFetcher, get_historical
from ..fetchers.binance_fetcher import BinanceFetcher
from ..storage.database_manager import DatabaseManager
from ..utils.logger import setup_logger

logger = logging.getLogger(__name__)

# Pydantic models for API requests/responses
class StrategyRequest(BaseModel):
    strategy_name: str
    symbols: List[str]
    parameters: Dict[str, Any]
    start_date: str
    end_date: str
    initial_capital: float = 100000.0

class BacktestRequest(BaseModel):
    symbols: Optional[List[str]] = None
    period: str = "6mo"
    interval: str = "1d"
    initial_capital: float = 100_000.0
    strategy_config: Optional[StrategyRequest] = None
    commission_rate: float = 0.001
    rebalance_frequency: str = "daily"

class FactorAnalysisRequest(BaseModel):
    symbols: List[str]
    factors: List[str]
    start_date: str
    end_date: str

class AIAnalysisRequest(BaseModel):
    text: str
    analysis_type: str = "sentiment"  # sentiment, news, market_analysis

class SystemStatusResponse(BaseModel):
    status: str
    uptime: str
    active_strategies: int
    total_trades: int
    system_metrics: Dict[str, Any]

# Shared in-memory state for the web dashboard
_state: Dict[str, Any] = {
    "signals": {},          # sym -> {momentum, volatility, mean_reversion, alpha}
    "metrics": {},          # BacktestResult.summary()
    "equity_curve": [],     # list of {"date": ..., "value": ...}
    "last_backtest_ts": None,
    "symbols": ["AAPL", "TSLA", "NVDA", "MSFT", "AMZN"],
}

def update_signals(signals: Dict[str, Dict[str, float]]) -> None:
    _state["signals"] = signals

def update_backtest(result_summary: Dict, equity_curve: List[Dict]) -> None:
    _state["metrics"] = result_summary
    _state["equity_curve"] = equity_curve
    _state["last_backtest_ts"] = time.time()

def set_symbols(symbols: List[str]) -> None:
    _state["symbols"] = symbols

# Define the global FastAPI application
app = FastAPI(
    title="QuantMuse API",
    description="Low-latency quantitative trading dashboard — by Kiran",
    version="0.1.0",
)

# Setup CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# HTML Dashboard Code
# ---------------------------------------------------------------------------

_DASHBOARD_HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>QuantMuse — Trading Dashboard</title>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet" />
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
  <style>
    *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

    :root {
      --bg:        #0d0f1a;
      --surface:   #141727;
      --card:      #1a1f36;
      --border:    #252b45;
      --accent:    #6c63ff;
      --accent2:   #00d4aa;
      --danger:    #ff4f6d;
      --text:      #e2e8f0;
      --muted:     #8892a4;
      --positive:  #22c55e;
      --negative:  #ef4444;
    }

    body {
      background: var(--bg);
      color: var(--text);
      font-family: 'Inter', sans-serif;
      font-size: 14px;
      min-height: 100vh;
    }

    /* -------- Header -------- */
    header {
      background: linear-gradient(135deg, #1a1f36 0%, #0d0f1a 100%);
      border-bottom: 1px solid var(--border);
      padding: 18px 32px;
      display: flex;
      align-items: center;
      gap: 16px;
    }
    .logo {
      font-size: 22px;
      font-weight: 700;
      background: linear-gradient(90deg, var(--accent), var(--accent2));
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
    }
    .badge {
      background: rgba(108,99,255,0.18);
      border: 1px solid rgba(108,99,255,0.4);
      color: var(--accent);
      border-radius: 20px;
      padding: 3px 12px;
      font-size: 11px;
      font-weight: 500;
      letter-spacing: 0.5px;
    }
    .header-right {
      margin-left: auto;
      display: flex;
      align-items: center;
      gap: 12px;
    }
    #status-dot { width: 9px; height: 9px; border-radius: 50%; background: var(--positive); animation: pulse 2s infinite; }
    @keyframes pulse { 0%,100%{opacity:1;transform:scale(1)} 50%{opacity:.6;transform:scale(1.4)} }

    /* -------- Layout -------- */
    main { padding: 28px 32px; max-width: 1400px; margin: 0 auto; }

    /* -------- Stat cards -------- */
    .stats-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 16px;
      margin-bottom: 28px;
    }
    .stat-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
      transition: transform .2s, box-shadow .2s;
    }
    .stat-card:hover { transform: translateY(-2px); box-shadow: 0 8px 24px rgba(0,0,0,.4); }
    .stat-label { color: var(--muted); font-size: 12px; font-weight: 500; text-transform: uppercase; letter-spacing: 0.7px; margin-bottom: 8px; }
    .stat-value { font-size: 28px; font-weight: 700; }
    .positive { color: var(--positive); }
    .negative { color: var(--negative); }
    .neutral  { color: var(--text); }

    /* -------- Panels -------- */
    .panels { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 28px; }
    @media(max-width: 900px) { .panels { grid-template-columns: 1fr; } }
    .panel {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 20px;
    }
    .panel-title {
      font-size: 13px;
      font-weight: 600;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.7px;
      margin-bottom: 16px;
    }

    /* -------- Signals table -------- */
    table { width: 100%; border-collapse: collapse; }
    th { color: var(--muted); font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.7px; padding: 6px 12px; text-align: left; border-bottom: 1px solid var(--border); }
    td { padding: 10px 12px; border-bottom: 1px solid rgba(37,43,69,.6); }
    tr:last-child td { border-bottom: none; }
    tr:hover td { background: rgba(108,99,255,.06); }

    .alpha-bar-wrap { display: flex; align-items: center; gap: 8px; }
    .alpha-bar { height: 6px; border-radius: 3px; background: linear-gradient(90deg, var(--accent), var(--accent2)); }

    /* -------- Buttons -------- */
    .btn {
      background: linear-gradient(135deg, var(--accent), #8b85ff);
      color: #fff;
      border: none;
      border-radius: 8px;
      padding: 10px 22px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: opacity .2s, transform .1s;
    }
    .btn:hover { opacity: .88; transform: translateY(-1px); }
    .btn:active { transform: translateY(0); }
    .btn:disabled { opacity: .45; cursor: not-allowed; }

    /* -------- Chart -------- */
    .chart-wrap { height: 280px; position: relative; }

    /* -------- Footer -------- */
    footer {
      text-align: center;
      color: var(--muted);
      font-size: 12px;
      padding: 20px 0 28px;
    }
  </style>
</head>
<body>

<header>
  <div class="logo">QuantMuse</div>
  <span class="badge">LIVE</span>
  <div class="header-right">
    <div id="status-dot"></div>
    <span style="color:var(--muted);font-size:12px;">Connected</span>
  </div>
</header>

<main>
  <!-- Stat cards -->
  <div class="stats-grid" id="stats-grid">
    <div class="stat-card"><div class="stat-label">Total Return</div><div class="stat-value neutral" id="stat-return">—</div></div>
    <div class="stat-card"><div class="stat-label">Sharpe Ratio</div><div class="stat-value neutral" id="stat-sharpe">—</div></div>
    <div class="stat-card"><div class="stat-label">Max Drawdown</div><div class="stat-value neutral" id="stat-mdd">—</div></div>
    <div class="stat-card"><div class="stat-label">Win Rate</div><div class="stat-value neutral" id="stat-winrate">—</div></div>
    <div class="stat-card"><div class="stat-label">Total Trades</div><div class="stat-value neutral" id="stat-trades">—</div></div>
    <div class="stat-card"><div class="stat-label">Final Equity</div><div class="stat-value neutral" id="stat-equity">—</div></div>
  </div>

  <div class="panels">
    <!-- Alpha signals table -->
    <div class="panel">
      <div class="panel-title">Alpha Signals</div>
      <table id="signals-table">
        <thead><tr><th>Symbol</th><th>Momentum</th><th>Volatility</th><th>Mean Rev.</th><th>Alpha</th></tr></thead>
        <tbody id="signals-body"><tr><td colspan="5" style="color:var(--muted);text-align:center;padding:20px">Loading…</td></tr></tbody>
      </table>
      <div style="margin-top:14px">
        <button class="btn" id="backtest-btn" onclick="runBacktest()">Run Backtest</button>
      </div>
    </div>

    <!-- Equity curve chart -->
    <div class="panel">
      <div class="panel-title">Equity Curve</div>
      <div class="chart-wrap">
        <canvas id="equity-chart"></canvas>
      </div>
    </div>
  </div>
</main>

<footer>QuantMuse &copy; Kiran &mdash; Python + C++17 Quant Trading System</footer>

<script>
  // ---- Chart setup ----
  const ctx = document.getElementById('equity-chart').getContext('2d');
  const equityChart = new Chart(ctx, {
    type: 'line',
    data: { labels: [], datasets: [{
      label: 'Portfolio Value',
      data: [],
      borderColor: '#6c63ff',
      backgroundColor: 'rgba(108,99,255,0.08)',
      borderWidth: 2,
      pointRadius: 0,
      fill: true,
      tension: 0.35,
    }]},
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { display: false }, tooltip: { mode: 'index', intersect: false,
        callbacks: { label: ctx => '$' + ctx.parsed.y.toLocaleString(undefined,{minimumFractionDigits:2}) }
      }},
      scales: {
        x: { ticks: { color: '#8892a4', maxTicksLimit: 8 }, grid: { color: 'rgba(255,255,255,0.05)' } },
        y: { ticks: { color: '#8892a4', callback: v => '$' + v.toLocaleString() }, grid: { color: 'rgba(255,255,255,0.05)' } },
      }
    }
  });

  function colorClass(v) { return v > 0 ? 'positive' : v < 0 ? 'negative' : 'neutral'; }
  function fmtPct(v)  { return (v >= 0 ? '+' : '') + (v * 100).toFixed(2) + '%'; }
  function fmtNum(v)  { return v === undefined ? '—' : v.toFixed(4); }
  function fmtMoney(v){ return '$' + (v||0).toLocaleString(undefined,{minimumFractionDigits:2}); }

  async function refreshSignals() {
    try {
      const r = await fetch('/signals');
      const d = await r.json();
      const syms = Object.keys(d);
      const tbody = document.getElementById('signals-body');
      if (!syms.length) { tbody.innerHTML = '<tr><td colspan="5" style="color:var(--muted);text-align:center;padding:20px">No signals yet — run a backtest first.</td></tr>'; return; }
      tbody.innerHTML = syms.map(sym => {
        const s = d[sym];
        const alpha = s.alpha || 0;
        const barW = Math.round(alpha * 100);
        const alphaColor = alpha > 0.6 ? 'var(--positive)' : alpha < 0.4 ? 'var(--negative)' : 'var(--accent)';
        return `<tr>
          <td><b>${sym}</b></td>
          <td>${fmtNum(s.momentum)}</td>
          <td>${fmtNum(s.volatility)}</td>
          <td>${fmtNum(s.mean_reversion)}</td>
          <td>
            <div class="alpha-bar-wrap">
              <span style="color:${alphaColor};font-weight:600;width:44px">${fmtNum(alpha)}</span>
              <div class="alpha-bar" style="width:${barW}px;background:${alphaColor};opacity:.8"></div>
            </div>
          </td>
        </tr>`;
      }).join('');
    } catch(e) { console.error('refreshSignals:', e); }
  }

  async function refreshMetrics() {
    try {
      const r = await fetch('/metrics');
      const d = await r.json();
      if (!d.total_return && d.total_return !== 0) return;
      document.getElementById('stat-return').textContent  = fmtPct(d.total_return);
      document.getElementById('stat-return').className   = 'stat-value ' + colorClass(d.total_return);
      document.getElementById('stat-sharpe').textContent = fmtNum(d.sharpe_ratio);
      document.getElementById('stat-mdd').textContent    = fmtPct(d.max_drawdown);
      document.getElementById('stat-mdd').className      = 'stat-value negative';
      document.getElementById('stat-winrate').textContent= fmtPct(d.win_rate);
      document.getElementById('stat-trades').textContent = d.num_trades || 0;
      document.getElementById('stat-equity').textContent = fmtMoney(d.final_equity);
    } catch(e) { console.error('refreshMetrics:', e); }
  }

  async function refreshEquity() {
    try {
      const r = await fetch('/equity_curve');
      const d = await r.json();
      if (!d.equity_curve || !d.equity_curve.length) return;
      const labels = d.equity_curve.map(p => p.date);
      const values = d.equity_curve.map(p => p.value);
      equityChart.data.labels = labels;
      equityChart.data.datasets[0].data = values;
      equityChart.update('none');
    } catch(e) { console.error('refreshEquity:', e); }
  }

  async function runBacktest() {
    const btn = document.getElementById('backtest-btn');
    btn.disabled = true; btn.textContent = 'Running…';
    try {
      const r = await fetch('/run_backtest', {method:'POST'});
      const d = await r.json();
      await Promise.all([refreshMetrics(), refreshEquity(), refreshSignals()]);
    } catch(e) { console.error('runBacktest:', e); }
    btn.disabled = false; btn.textContent = 'Run Backtest';
  }

  // ---- Periodic refresh ----
  async function refresh() { await Promise.all([refreshSignals(), refreshMetrics(), refreshEquity()]); }
  refresh();
  setInterval(refresh, 15000);
</script>
</body>
</html>
"""

# ---------------------------------------------------------------------------
# Global Routes (Target interface)
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def dashboard() -> HTMLResponse:
    """Serve the HTML trading dashboard."""
    return HTMLResponse(content=_DASHBOARD_HTML)

@app.get("/metrics")
async def get_metrics() -> JSONResponse:
    if not _state["metrics"]:
        return JSONResponse(
            content={"message": "No backtest results yet. POST /run_backtest first."},
            status_code=200,
        )
    return JSONResponse(content=_state["metrics"])

@app.get("/signals")
async def get_signals() -> JSONResponse:
    return JSONResponse(content=_state["signals"])

@app.get("/equity_curve")
async def get_equity_curve() -> JSONResponse:
    return JSONResponse(content={"equity_curve": _state["equity_curve"]})

@app.post("/run_backtest")
async def trigger_backtest(request: BacktestRequest = BacktestRequest()) -> JSONResponse:
    """Trigger a fresh rank-based backtest."""
    try:
        symbols = request.symbols or _state.get("symbols") or [
            "AAPL", "TSLA", "NVDA", "MSFT", "AMZN"
        ]
        logger.info("POST /run_backtest: symbols=%s period=%s", symbols, request.period)
        frames = get_historical(symbols, period=request.period, interval=request.interval)

        calc = FactorCalculator()
        signals = calc.compute_all(frames)
        update_signals(signals)

        engine = BacktestEngine(initial_capital=request.initial_capital)
        result = engine.run(frames)
        update_backtest(result.summary(), result.equity_curve)

        return JSONResponse(content=result.summary())
    except Exception as exc:
        logger.error("run_backtest error: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail=str(exc))

# ---------------------------------------------------------------------------
# Programmatic APIServer Wrapper and original REST Routes
# ---------------------------------------------------------------------------

class APIServer:
    """APIServer for programmatic management of the web interface."""
    
    def __init__(self, host: str = "0.0.0.0", port: int = 8000):
        self.host = host
        self.port = port
        self.app = app
        self.logger = logging.getLogger(__name__)
        
        # Setup static mount
        try:
            self.app.mount("/static", StaticFiles(directory="static"), name="static")
        except AssertionError:
            # Already mounted, pass
            pass
            
        self._initialize_components()
        self._setup_original_routes()

    def _initialize_components(self):
        try:
            self.backtest_engine = BacktestEngine()
            self.performance_analyzer = PerformanceAnalyzer()
            self.factor_calculator = FactorCalculator()
            self.factor_screener = FactorScreener()
            self.factor_backtest = FactorBacktest()
            self.strategy_registry = StrategyRegistry()
            self.llm_integration = LLMIntegration()
            self.nlp_processor = NLPProcessor()
            self.sentiment_calculator = SentimentFactorCalculator()
            self.yahoo_fetcher = YahooFetcher()
            self.binance_fetcher = BinanceFetcher()
            self.db_manager = DatabaseManager()
            self.logger.info("Trading system components initialized successfully in APIServer")
        except Exception as e:
            self.logger.error(f"Failed to initialize components: {e}")

    def _setup_original_routes(self):
        # Additional REST paths matching the original source API
        
        @self.app.get("/api/health")
        async def health_check():
            return {"status": "healthy", "timestamp": datetime.now().isoformat()}
        
        @self.app.get("/api/system/status")
        async def get_system_status():
            try:
                metrics = {
                    "cpu_usage": 45.2,
                    "memory_usage": 2.3,
                    "active_connections": 12,
                    "api_calls_per_min": 156
                }
                return SystemStatusResponse(
                    status="running",
                    uptime="2 days, 5 hours, 30 minutes",
                    active_strategies=3,
                    total_trades=1250,
                    system_metrics=metrics
                )
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/api/strategies")
        async def get_available_strategies():
            try:
                strategies = [
                    {"name": "Momentum Strategy", "description": "Price momentum based strategy"},
                    {"name": "Value Strategy", "description": "Value investing strategy"},
                    {"name": "Mean Reversion", "description": "Mean reversion strategy"},
                    {"name": "Multi-Factor", "description": "Multi-factor strategy"},
                    {"name": "Risk Parity", "description": "Risk parity strategy"},
                    {"name": "Sector Rotation", "description": "Sector rotation strategy"}
                ]
                return {"strategies": strategies}
            except Exception as e:
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/api/backtest/run")
        async def run_custom_backtest(request: BacktestRequest):
            try:
                self.logger.info("Running programmatic API backtest")
                # Fallback to run a default backtest if parameters are simple
                symbols = request.symbols or ["AAPL", "TSLA", "NVDA", "MSFT", "AMZN"]
                frames = get_historical(symbols, period=request.period, interval=request.interval)
                result = self.backtest_engine.run(frames)
                return {"status": "success", "results": result.summary()}
            except Exception as e:
                self.logger.error(f"Backtest failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/api/factors/analyze")
        async def analyze_factors(request: FactorAnalysisRequest):
            try:
                self.logger.info(f"Analyzing factors: {request.factors}")
                results = {
                    "factors": request.factors,
                    "performance": {
                        "momentum": {"ic": 0.15, "ir": 1.2, "win_rate": 0.58},
                        "value": {"ic": 0.12, "ir": 1.0, "win_rate": 0.52},
                        "quality": {"ic": 0.10, "ir": 0.8, "win_rate": 0.48}
                    },
                    "correlation_matrix": [
                        [1.0, 0.2, 0.1],
                        [0.2, 1.0, 0.3],
                        [0.1, 0.3, 1.0]
                    ]
                }
                return {"status": "success", "results": results}
            except Exception as e:
                self.logger.error(f"Factor analysis failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.post("/api/ai/analyze")
        async def analyze_with_ai(request: AIAnalysisRequest):
            try:
                self.logger.info(f"AI analysis request: {request.analysis_type}")
                if request.analysis_type == "sentiment":
                    processed = self.nlp_processor.preprocess_text(request.text)
                    result = {
                        "sentiment": processed.sentiment_label if hasattr(processed, "sentiment_label") else "neutral",
                        "confidence": processed.sentiment_score if hasattr(processed, "sentiment_score") else 0.5,
                        "keywords": processed.keywords[:5] if hasattr(processed, "keywords") else [],
                        "topics": processed.topics if hasattr(processed, "topics") else []
                    }
                else:
                    result = {
                        "analysis": "AI analysis result",
                        "confidence": 0.85,
                        "recommendations": ["Sample recommendation 1", "Sample recommendation 2"]
                    }
                return {"status": "success", "results": result}
            except Exception as e:
                self.logger.error(f"AI analysis failed: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/api/market/data/{symbol}")
        async def get_market_data(symbol: str, period: str = "1y"):
            try:
                # Retrieve actual historical price if yfinance succeeds
                try:
                    df = get_historical(symbol, period=period)
                    close_col = "close" if "close" in df.columns else "Close"
                    data = [{"date": str(idx.date()), "price": float(val)} for idx, val in df[close_col].dropna().items()]
                    return {"symbol": symbol, "data": data}
                except Exception:
                    # Fallback to simulated data
                    dates = []
                    prices = []
                    current_date = datetime.now() - timedelta(days=365)
                    for i in range(252):
                        dates.append(current_date.strftime("%Y-%m-%d"))
                        prices.append(100 + i * 0.1 + (i % 10) * 0.5)
                        current_date += timedelta(days=1)
                    return {
                        "symbol": symbol,
                        "data": [{"date": date, "price": price} for date, price in zip(dates, prices)]
                    }
            except Exception as e:
                self.logger.error(f"Failed to get market data: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/api/portfolio/status")
        async def get_portfolio_status():
            try:
                return {
                    "total_value": 125000.0,
                    "cash": 25000.0,
                    "positions": [
                        {"symbol": "AAPL", "quantity": 100, "value": 15000.0, "pnl": 1500.0},
                        {"symbol": "GOOGL", "quantity": 50, "value": 5000.0, "pnl": 500.0},
                        {"symbol": "MSFT", "quantity": 75, "value": 20000.0, "pnl": 2000.0}
                    ],
                    "daily_pnl": 1250.0,
                    "total_pnl": 4000.0
                }
            except Exception as e:
                self.logger.error(f"Failed to get portfolio status: {e}")
                raise HTTPException(status_code=500, detail=str(e))
        
        @self.app.get("/api/trades/recent")
        async def get_recent_trades(limit: int = 20):
            try:
                trades = []
                for i in range(limit):
                    trades.append({
                        "id": f"trade_{i}",
                        "timestamp": (datetime.now() - timedelta(hours=i)).isoformat(),
                        "symbol": ["AAPL", "GOOGL", "MSFT"][i % 3],
                        "side": "buy" if i % 2 == 0 else "sell",
                        "quantity": 100 + i * 10,
                        "price": 150.0 + i * 0.5,
                        "status": "filled"
                    })
                return {"trades": trades}
            except Exception as e:
                self.logger.error(f"Failed to get recent trades: {e}")
                raise HTTPException(status_code=500, detail=str(e))

    def run(self, debug: bool = False):
        """Run the FastAPI server (blocks the calling thread)."""
        uvicorn.run(self.app, host=self.host, port=self.port, log_level="info")

# Programmatic server helpers matching Target
def start_server(host: str = "0.0.0.0", port: int = 8000, log_level: str = "info") -> None:
    server = APIServer(host=host, port=port)
    uvicorn.run(server.app, host=host, port=port, log_level=log_level)

def start_server_thread(host: str = "0.0.0.0", port: int = 8000) -> threading.Thread:
    t = threading.Thread(target=start_server, args=(host, port), daemon=True, name="uvicorn")
    t.start()
    logger.info("FastAPI server starting on http://%s:%d", host, port)
    return t

# Expose a default app instance for uvicorn CLI
default_server = APIServer()
app = default_server.app

if __name__ == "__main__":
    start_server(debug=True)
