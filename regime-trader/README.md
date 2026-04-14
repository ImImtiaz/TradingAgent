# regime-trader

HMM-based regime-adaptive algorithmic trading system.  
Detects market regimes in real time using a Gaussian Hidden Markov Model, routes signals through a volatility-ranked strategy layer, enforces multi-layer risk controls, and executes via the Alpaca paper / live API.

---

## Philosophy

Most systematic strategies are tuned to one market environment (bull, bear, high vol) and fail when that environment changes.  `regime-trader` continuously detects the current market regime and adapts position sizing, leverage, and strategy type accordingly.

Three core invariants are enforced unconditionally:

1. **No look-ahead bias.** The HMM uses the forward algorithm (filtered posterior) — never Viterbi (which is non-causal). Regime at bar T is computed only from data[0:T].
2. **Risk manager has absolute veto power.** No order reaches the broker without passing all 15 checks in `RiskManager.validate_signal()`.
3. **Defense in depth.** Circuit breakers fire on *actual P&L*, not on HMM confidence. Even if the HMM fails completely, drawdown halts work.

---

## Architecture

```
market data (Alpaca WebSocket / REST)
        │
        ▼
FeatureEngineer  ──►  HMMEngine.predict()
        │                     │
        │                regime_state
        │                     │
        ▼                     ▼
StrategyOrchestrator.generate_signals()
        │   (selects LowVolBull / MidVolCautious / HighVolDefensive
        │    by volatility rank of regime, not by label)
        │
        ▼
RiskManager.validate_signal()   ◄── CircuitBreaker (daily/weekly/peak DD)
        │   15-check pipeline:
        │   halt · stop-required · trade-count · dup-guard · concurrent
        │   spread · risk-sizing · gap-risk · single-pos · exposure
        │   min-dollars · leverage · sector · correlation · REDUCED haircut
        │
        ▼
OrderExecutor.execute()
        │   priority: CLOSE > SELL > REBALANCE > BUY
        │   limit orders with 30-s auto-cancel + market fallback
        │
        ▼
Alpaca broker  (paper or live)
        │
        ▼
PositionTracker  ──►  state_snapshot.json  (crash recovery)
        │
        ▼
monitoring/  (Rich terminal dashboard + Streamlit web UI + JSON logs)
```

---

## Quick Start

### 1. Install dependencies

```bash
cd regime-trader
pip install -r requirements.txt
pip install streamlit streamlit-autorefresh plotly   # optional: web dashboard
```

### 2. Set environment variables

Create a `.env` file in `regime-trader/`:

```env
ALPACA_API_KEY=your_paper_key_id
ALPACA_API_SECRET=your_paper_secret_key
ALPACA_BASE_URL=https://paper-api.alpaca.markets

# Optional alerts
ALERT_SMTP_HOST=smtp.gmail.com
ALERT_SMTP_USER=you@gmail.com
ALERT_SMTP_PASS=app_password
ALERT_RECIPIENTS=you@gmail.com
ALERT_WEBHOOK_URL=https://hooks.slack.com/services/...
```

### 3. Edit configuration

Copy and edit `config/settings.yaml`:

```bash
cp config/settings.yaml.example config/settings.yaml
# Edit symbols, risk limits, HMM parameters
```

### 4. Train the HMM model

```bash
python main.py --train-only
```

Fetches historical OHLCV, engineers features, selects the optimal number of hidden states via BIC, and saves the model to `models/hmm_model.pkl`.

### 5. Run in dry-run (paper) mode

```bash
python main.py --dry-run
```

Connects to Alpaca paper trading, runs the full live loop, but does not submit orders.  All signals and risk decisions are logged.

### 6. Launch the web dashboard

```bash
streamlit run monitoring/streamlit_app.py --server.port 8501
```

Open http://localhost:8501 in a browser.  The dashboard auto-refreshes every 5 seconds.

---

## CLI Reference

```
python main.py [MODE]

Modes (mutually exclusive):
  --dry-run         Paper trading — full loop, no orders submitted
  --backtest        Walk-forward backtest (see backtest/ for results)
  --train-only      Fit HMM on historical data and exit
  --stress-test     Run extreme-signal stress scenarios and print report
  --compare         Compare HMM+strategy vs buy-and-hold benchmark
  --dashboard       Launch Rich terminal dashboard only (no trading)

Options:
  --config PATH     Path to settings.yaml (default: config/settings.yaml)
  --log-level LEVEL Logging level: DEBUG | INFO | WARNING (default: INFO)
```

---

## Configuration Guide (`config/settings.yaml`)

| Section | Key | Default | Description |
|---------|-----|---------|-------------|
| `symbols` | `universe` | `[SPY, QQQ, AAPL, MSFT, AMZN]` | Tradeable universe |
| `hmm` | `n_candidates` | `[3,4,5,6,7]` | State counts evaluated during BIC selection |
| `hmm` | `min_train_bars` | `252` | Minimum bars before fitting |
| `hmm` | `stability_bars` | `3` | Bars a regime must hold before confirmed |
| `hmm` | `flicker_threshold` | `4` | Max regime changes per window before uncertainty mode |
| `hmm` | `refit_interval_bars` | `63` | Bars between automatic refits |
| `risk` | `max_risk_per_trade` | `0.01` | Max portfolio fraction risked per trade (1%) |
| `risk` | `max_exposure` | `0.80` | Max gross exposure (80%) |
| `risk` | `max_leverage` | `1.25` | Hard leverage ceiling |
| `risk` | `max_single_position` | `0.15` | Max single-symbol weight (15%) |
| `risk` | `daily_dd_halt` | `0.03` | Daily drawdown that halts trading (3%) |
| `risk` | `weekly_dd_halt` | `0.07` | Weekly drawdown that halts trading (7%) |
| `risk` | `max_dd_from_peak` | `0.10` | Peak drawdown that triggers permanent halt (10%) |
| `strategy` | `min_confidence` | `0.55` | HMM posterior below which uncertainty mode activates |
| `strategy` | `rebalance_threshold` | `0.10` | Min weight drift (10 pp) to trigger rebalance |

---

## Regime → Strategy Mapping

The orchestrator maps HMM states to strategies by **volatility rank**, not by label:

| Vol rank | Strategy | Allocation | Leverage | Stop logic |
|----------|----------|-----------|---------|------------|
| Low (0–33%) | `LowVolBullStrategy` | 95% | 1.25× | `max(close − 3×ATR, EMA50 − 0.5×ATR)` |
| Mid (33–67%) | `MidVolCautiousStrategy` | 95% (uptrend) / 60% (no trend) | 1.0× | `EMA50 − 1.0×ATR` |
| High (67–100%) | `HighVolDefensiveStrategy` | 60% | 1.0× | `close − 4×ATR` |

**Uncertainty mode** (confidence < threshold, regime not confirmed, or flickering): position size halved, leverage forced to 1.0×.

---

## Testing

```bash
# Run all non-paper tests (fast, no broker required)
pytest tests/ --ignore=tests/test_alpaca_paper.py -q

# Run paper trading tests (requires ALPACA_PAPER_KEY / SECRET)
pytest tests/test_alpaca_paper.py -m paper -v

# Run with coverage
pytest tests/ --ignore=tests/test_alpaca_paper.py --cov=. --cov-report=term-missing
```

### Test suite overview

| File | What it tests |
|------|---------------|
| `test_look_ahead.py` | Causal guarantee: regime at bar T uses only data[0:T] |
| `test_hmm.py` | HMM fit, predict, predict_sequence, flicker, save/load |
| `test_risk.py` | RiskManager validation, CircuitBreaker transitions |
| `test_strategies.py` | StrategyOrchestrator routing, allocation fractions, uncertainty scaling |
| `test_orders.py` | OrderExecutor priority sorting, retry logic, PositionTracker sync |
| `test_e2e.py` | Full pipeline: OHLCV → HMM → strategy → risk → mock execution |
| `test_risk_stress.py` | Extreme sizes capped, rapid-fire blocked, no-stop rejected |
| `test_alpaca_paper.py` | Live Alpaca paper API: order lifecycle, bracket, cancel |
| `test_recovery.py` | Snapshot roundtrip, stale detection, lock file persistence, no double-entry |

---

## Monitoring

### Rich terminal dashboard

Launched automatically with `main.py`.  Shows regime, equity, positions, recent signals, and risk status with 5-second refresh.

### Streamlit web dashboard

```bash
streamlit run monitoring/streamlit_app.py
```

Layout: metrics row → equity curve (regime-shaded) + confidence gauge → positions table → trades + alerts → regime history → P&L bar chart + drawdown chart.

### Structured JSON logs

All logs land in `logs/` as rotating JSON files (max 10 MB, 30 backups):

| File | Contents |
|------|----------|
| `main.log` | Per-bar equity, regime, P&L, position count |
| `trades.log` | Every order submission with symbol, side, qty, price |
| `alerts.log` | Regime changes, circuit-breaker events, large P&L moves |
| `regime.log` | Regime transition events with before/after labels |

---

## Circuit Breakers

Three independent drawdown monitors fire in order of severity:

1. **Daily reduce** (2%): position sizes halved, leverage forced to 1.0×
2. **Daily halt** (3%): all new entries blocked until next market open
3. **Weekly halt** (7%): all new entries blocked until Monday open
4. **Peak halt** (10%): writes `trading_halted.lock` — requires **manual deletion** to resume

The lock file is checked on every `validate_signal()` call and on restart — surviving crashes and reboots.

---

## State Recovery

The bot writes `state_snapshot.json` after every bar.  On restart:

1. Snapshot age is checked — if > 24 hours it is discarded (market may have moved significantly).
2. `bar_count`, `current_weights`, `regime`, `peak_equity`, and `daily_trade_count` are restored.
3. The HMM model is loaded from disk; refitting is skipped if the model is < 7 days old.
4. The rebalance threshold suppresses re-entry signals for positions already at target weight.

---

## FAQ

**Q: Why use the HMM forward algorithm instead of Viterbi?**  
A: Viterbi finds the globally optimal state sequence using all data, including future bars — introducing look-ahead bias. The forward algorithm computes the marginal posterior at bar T using only data[0:T], which is causal.

**Q: Can I add more symbols?**  
A: Yes — edit `symbols.universe` in `settings.yaml`. Each symbol needs OHLCV history for at least `hmm.min_train_bars` bars.

**Q: What if the HMM can't fit?**  
A: `main.py` will retry with `--train-only` semantics and log a `CRITICAL` alert. Trading is halted until a valid model is available.

**Q: How do I resume after a peak-drawdown halt?**  
A: Delete `trading_halted.lock` from the `regime-trader/` directory manually, then restart the bot.

**Q: Can I use this with a live account?**  
A: Set `ALPACA_BASE_URL=https://api.alpaca.markets` and replace the paper key/secret with live credentials. Remove `--dry-run`. Paper test thoroughly first.

---

## Disclaimer

This software is provided for **educational and research purposes only**.  
It is not financial advice.  Past performance is not indicative of future results.  
Algorithmic trading involves substantial risk of loss.  
Never trade with capital you cannot afford to lose.
