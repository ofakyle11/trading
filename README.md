# Crypto scalping system (paper trading)

29 agents trade Hyperliquid perpetuals long and short on live public data, with **simulated fills**.
No exchange account, no exchange keys, no real orders.

## Agents
- **Data (4)**: Universe, MarketData (Hyperliquid), ReferenceFeed (Binance futures, the leading venue), Derivatives.
- **Scanners (13)**: OrderBookImbalance, TradeFlow, MomentumBreakout, MeanReversion, Vwap, Oscillator, Trend,
  Squeeze, LiquiditySweep, FundingSkew, LeadLag, Liquidation, ResidualReversion.
- **Intel (7)**: Headline (Tree News + RSS), Listings (Binance/OKX/Bybit/Upbit/Coinbase/Hyperliquid),
  Whale, XFeed (off until keyed), Calendar (CPI/FOMC pauses), SentimentAnalyst (Claude Haiku), RegimeAnalyst (Claude Sonnet).
- **Trading (5)**: SignalAggregator (+ trade-rate controller), RiskManager, Execution, PositionManager,
  PerformanceAnalyst (Claude Sonnet).
- **Services**: PaperBroker, ScanScheduler, Recorder (SQLite), Supervisor, Dashboard, Reports.

Design and every parameter's rationale: see the plan; all tunables live in `bot/config/defaults.yaml`,
overridden by `config.yaml`.

## Machine notes
- Smart App Control blocks unsigned compiled Python extensions here, so the system is pure Python
  (no numpy/pydantic, Claude API called over raw HTTP).
- Runtime data lives in `%USERPROFILE%\TradingBotData` (venv, database, logs, raw capture), outside OneDrive.
  Reports are written to `reports\<run_id>\` in this folder.

## Setup (once)
1. Optional: put your Claude API key in `%USERPROFILE%\TradingBotData\.env` (see `.env.example`), and set a
   spend limit in the Anthropic console. Without a key the three Claude agents run in rule mode.
2. Power settings: on AC, sleep and hibernate off, Windows Update paused for the test. The bot also asks
   Windows to stay awake while it runs.

## Run
```
%USERPROFILE%\TradingBotData\venv\Scripts\python.exe -m bot preflight
powershell -ExecutionPolicy Bypass -File scripts\run_bot.ps1                 # continuous (default)
powershell -ExecutionPolicy Bypass -File scripts\run_bot.ps1 -Duration 24    # one fixed 24-hour run
```
Dashboard: http://127.0.0.1:8787 (control token in the log and in the run folder's `dashboard_token.txt`).
Stop at any time with Ctrl+C or by creating a file named `STOP` in `%USERPROFILE%\TradingBotData`;
open positions are flattened and a report is written.

## Self-learning mode
The bot keeps learning from its own results while it runs (paper trading only):
- **EdgeBook**: for every signal it compares the edge the scanner claimed with the price move that actually
  followed, per strategy / coin / regime / trend, and uses that realised edge (shrunk toward broader groups,
  older data decaying) instead of the raw claim.
- **Allocator**: Thompson-sampling exploration of uncertain setups and larger sizes only for setups with a
  proven positive record.
- **Exit profiles**: tries base / tight / wide / quick take-profit, stop and hold settings per strategy family
  and keeps whichever has worked best.
- **Variant lab**: runs shadow copies of the scanners with perturbed parameters (no orders), and promotes a
  challenger only when it beats the live version with statistical significance in both halves of the sample;
  promotions that then underperform live are rolled back.
- **Strategist** (needs a Claude key): every few hours Claude Sonnet reads the numeric tables and proposes new
  parameter variants and simple rule scanners; they enter the lab as shadows and must earn promotion like any other.

Learners never change risk limits, breakers, fees or the paper fill model.

The learned state lives in **`%USERPROFILE%\TradingBotData\brain.sqlite`** (saved every minute and at shutdown,
including a log of every change). It carries over between runs and restarts. To reset everything the bot has
learned, stop the bot and delete that file. Settings are under `learn:` in `bot/config/defaults.yaml`
(`learn.enabled: false` in `config.yaml` turns it off).

Start continuous mode (no end time):
```
powershell -ExecutionPolicy Bypass -File scripts\run_bot.ps1
```
The wrapper passes `--duration 0`, resumes the same run after a crash (exit code 3), and after any unexpected
exit waits 30 s and starts a new run id. Each run's console output goes to
`%USERPROFILE%\TradingBotData\logs\<run_id>.log`, wrapper events to `wrapper.log`. A `STOP` file stops it
for good; `-Continuous off -Duration 6` gives a fixed-length run instead.

To enable the Strategist, add your key to `%USERPROFILE%\TradingBotData\.env`:
```
ANTHROPIC_API_KEY=sk-ant-...
```
and restart. Without a key the Strategist stays idle (its status says so) and everything else still learns.

## Test
```
%USERPROFILE%\TradingBotData\venv\Scripts\python.exe -m pytest tests/unit -q
```

## Reading the results
Every report separates **core** trades (expected net edge above the floor) from **fill-in** trades
(admitted below the floor only to reach the 100 trades/hour target), and shows base, pessimistic and
optimistic fill models side by side. The final report ends with one verdict:
PASS / PASS-FRAGILE / FAIL-UNPROFITABLE / FAIL-ACTIVITY / INVALID.
Results are measurements of a simulation, not evidence of live profitability and not investment advice.
Going live is out of scope (Hyperliquid lists Ontario as a restricted jurisdiction for trading).
