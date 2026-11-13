PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, started_ms INT, ended_ms INT, status TEXT,
  config_hash TEXT, config TEXT, exit_code INT, verdict TEXT);
CREATE TABLE IF NOT EXISTS sessions(run_id TEXT, session INT, started_ms INT, ended_ms INT, exit_code INT,
  PRIMARY KEY(run_id, session));
CREATE TABLE IF NOT EXISTS universe_history(ts INT, version INT, coins TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS signals(id TEXT PRIMARY KEY, ts INT, coin TEXT, side INT, strategy TEXT, mode TEXT,
  family TEXT, role TEXT, strength REAL, edge_bps REAL, horizon_s REAL, ttl_ms INT, ref_px REAL, features TEXT);
CREATE INDEX IF NOT EXISTS ix_signals_ts ON signals(ts);
CREATE INDEX IF NOT EXISTS ix_signals_strat ON signals(strategy, ts);
CREATE TABLE IF NOT EXISTS intents(id TEXT PRIMARY KEY, ts INT, coin TEXT, side INT, notional REAL, e_gross_bps REAL,
  e_net_bps REAL, threshold_bps REAL, tp_bps REAL, sl_bps REAL, max_hold_s REAL, horizon_s REAL, dominant_family TEXT,
  regime TEXT, agreement REAL, explore INT, allow_taker INT, contributions TEXT,
  approved INT, approved_notional REAL, reason TEXT, checks_failed TEXT, decided_ms INT);
CREATE INDEX IF NOT EXISTS ix_intents_ts ON intents(ts);
CREATE TABLE IF NOT EXISTS orders(cloid TEXT PRIMARY KEY, ts INT, intent_id TEXT, coin TEXT, side INT, qty REAL,
  price REAL, tif TEXT, reduce_only INT, role TEXT, status TEXT, filled_qty REAL, avg_px REAL, reject_reason TEXT,
  cancel_reason TEXT, done_ms INT);
CREATE INDEX IF NOT EXISTS ix_orders_ts ON orders(ts);
CREATE TABLE IF NOT EXISTS order_events(seq INTEGER PRIMARY KEY AUTOINCREMENT, cloid TEXT, ts INT, status TEXT,
  filled_qty REAL, detail TEXT);
CREATE TABLE IF NOT EXISTS fills(fill_id TEXT PRIMARY KEY, ts INT, cloid TEXT, intent_id TEXT, coin TEXT, side INT,
  qty REAL, price REAL, fee_usd REAL, liquidity TEXT, kind TEXT, reason TEXT, role TEXT, mid_at_fill REAL,
  pess_confirmed INT, funding_usd REAL);
CREATE INDEX IF NOT EXISTS ix_fills_ts ON fills(ts);
CREATE TABLE IF NOT EXISTS markouts(fill_id TEXT, horizon_s INT, ts INT, coin TEXT, role TEXT, liquidity TEXT,
  markout_bps REAL, ref_markout_bps REAL, PRIMARY KEY(fill_id, horizon_s));
CREATE TABLE IF NOT EXISTS round_trips(position_id TEXT PRIMARY KEY, intent_id TEXT, coin TEXT, side INT, qty REAL,
  entry_vwap REAL, exit_vwap REAL, notional_usd REAL, open_ts INT, close_ts INT, hold_s REAL, gross_bps REAL,
  fees_bps REAL, funding_bps REAL, net_bps REAL, gross_usd REAL, fees_usd REAL, funding_usd REAL, net_usd REAL,
  mfe_bps REAL, mae_bps REAL, entry_liquidity TEXT, exit_liquidity TEXT, exit_reason TEXT, entry_tactic TEXT,
  regime TEXT, dominant_family TEXT, e_gross_bps REAL, e_net_bps REAL, threshold_bps REAL, explore INT,
  pess_entry_confirmed INT, pess_exit_confirmed INT, contributions TEXT);
CREATE INDEX IF NOT EXISTS ix_rt_close ON round_trips(close_ts);
CREATE TABLE IF NOT EXISTS account_snapshots(ts INT PRIMARY KEY, cash REAL, equity_mark REAL, equity_liq REAL,
  gross REAL, net REAL, leverage REAL, open_positions INT, open_orders INT, realized REAL, fees REAL, funding REAL);
CREATE TABLE IF NOT EXISTS risk_state(ts INT PRIMARY KEY, state TEXT, reasons TEXT, equity REAL, pnl_15m REAL,
  pnl_day REAL, drawdown REAL, loss_streak INT, gross REAL, net REAL, beta_net REAL, n_positions INT);
CREATE TABLE IF NOT EXISTS agent_health(ts INT, agent TEXT, state TEXT, progress_age_ms INT, msgs_in INT, msgs_out INT,
  errors INT, restarts INT, p99_ms REAL, detail TEXT, PRIMARY KEY(ts, agent));
CREATE TABLE IF NOT EXISTS md_quality(ts INT PRIMARY KEY, payload TEXT);
CREATE TABLE IF NOT EXISTS md_gaps(ts INT, coin TEXT, minute INT, dv REAL, dn REAL);
CREATE TABLE IF NOT EXISTS regime_history(ts INT PRIMARY KEY, mode TEXT, market_label TEXT, global_risk_mult REAL,
  summary TEXT, coins TEXT);
CREATE TABLE IF NOT EXISTS weights_history(ts INT PRIMARY KEY, mode TEXT, weights TEXT, benched TEXT, kappa TEXT,
  commentary TEXT);
CREATE TABLE IF NOT EXISTS perf_changes(ts INT, payload TEXT);
CREATE TABLE IF NOT EXISTS intel_items(id TEXT PRIMARY KEY, ts INT, source TEXT, domain TEXT, title TEXT, url TEXT,
  coins TEXT);
CREATE TABLE IF NOT EXISTS intel_scores(ts INT, item_id TEXT, coin TEXT, direction INT, magnitude REAL,
  confidence REAL, novelty REAL, half_life_s INT, event_risk INT, category TEXT, scored_by TEXT, rationale TEXT);
CREATE TABLE IF NOT EXISTS halts(ts INT, scope TEXT, coin TEXT, mode TEXT, until_ts INT, reason TEXT,
  provisional INT, scheduled INT, PRIMARY KEY(ts, scope, coin, reason));
CREATE TABLE IF NOT EXISTS llm_calls(id INTEGER PRIMARY KEY AUTOINCREMENT, ts INT, agent TEXT, model TEXT,
  purpose TEXT, in_tok INT, out_tok INT, cache_read_tok INT, cache_write_tok INT, cost_usd REAL, latency_ms INT,
  ok INT, error TEXT);
CREATE TABLE IF NOT EXISTS incidents(id INTEGER PRIMARY KEY AUTOINCREMENT, ts INT, severity TEXT, source TEXT,
  code TEXT, message TEXT, detail TEXT);
CREATE TABLE IF NOT EXISTS kv_state(key TEXT PRIMARY KEY, value TEXT, updated_ms INT);
CREATE TABLE IF NOT EXISTS signal_outcomes(signal_id TEXT, ts INT, strategy TEXT, mode TEXT, family TEXT, variant TEXT,
  shadow INT, coin TEXT, side INT, regime TEXT, trend TEXT, claimed_bps REAL, horizon_s REAL, realised_half_bps REAL,
  realised_bps REAL, realised_double_bps REAL, touch_fill INT);
CREATE INDEX IF NOT EXISTS ix_so_strat ON signal_outcomes(strategy, ts);
CREATE INDEX IF NOT EXISTS ix_so_variant ON signal_outcomes(variant);
CREATE TABLE IF NOT EXISTS learn_changes(ts INT, payload TEXT);
