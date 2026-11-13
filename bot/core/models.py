"""Message contracts shared by every agent.

Conventions: ``ts`` is epoch milliseconds; ``side`` is +1 (buy/long) or -1
(sell/short); edges, costs and PnL are in basis points of entry notional unless
the name ends in ``_usd``. Market-data objects are mutable-free snapshots.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


# --------------------------------------------------------------- market data
@dataclass(slots=True, frozen=True)
class Level:
    px: float
    sz: float
    n: int = 0


@dataclass(slots=True, frozen=True)
class BookSnapshot:
    coin: str
    ts: int
    recv_ms: int
    bids: tuple[Level, ...]  # best (highest) first
    asks: tuple[Level, ...]  # best (lowest) first
    depth: str = "fast"      # "fast" (5 levels) | "full" (20 levels)


@dataclass(slots=True, frozen=True)
class Bbo:
    coin: str
    ts: int
    recv_ms: int
    bid_px: float
    bid_sz: float
    ask_px: float
    ask_sz: float

    @property
    def mid(self) -> float:
        return (self.bid_px + self.ask_px) / 2.0

    @property
    def spread_bps(self) -> float:
        m = self.mid
        return (self.ask_px - self.bid_px) / m * 1e4 if m > 0 else float("inf")

    @property
    def microprice(self) -> float:
        tot = self.bid_sz + self.ask_sz
        if tot <= 0:
            return self.mid
        return (self.ask_px * self.bid_sz + self.bid_px * self.ask_sz) / tot


@dataclass(slots=True, frozen=True)
class Trade:
    coin: str
    ts: int
    recv_ms: int
    px: float
    sz: float
    side: int               # +1 aggressor bought, -1 aggressor sold
    tid: int
    backfill: bool = False
    buyer: str | None = None
    seller: str | None = None


@dataclass(slots=True, frozen=True)
class TradeBatch:
    coin: str
    recv_ms: int
    trades: tuple[Trade, ...]
    venue: str = "hyperliquid"


@dataclass(slots=True, frozen=True)
class Candle:
    coin: str
    interval: str
    t_open: int
    t_close: int
    o: float
    h: float
    l: float
    c: float
    v: float
    n: int
    closed: bool = True
    source: str = "ws"


@dataclass(slots=True, frozen=True)
class AssetCtx:
    coin: str
    ts: int
    source: str
    mark_px: float
    oracle_px: float
    mid_px: float | None
    funding_hr: float
    premium: float | None
    open_interest: float
    day_ntl_vlm: float
    prev_day_px: float

    @property
    def oi_usd(self) -> float:
        return self.open_interest * self.mark_px


@dataclass(slots=True, frozen=True)
class FundingInfo:
    coin: str
    ts: int
    funding_hr: float
    funding_z: float
    predicted_hl: float | None
    predicted_bin: float | None
    next_funding_ms: int
    oi_chg_5m: float
    oi_chg_1h: float
    at_oi_cap: bool


@dataclass(slots=True, frozen=True)
class CoinStatus:
    coin: str
    ts: int
    state: str          # WARMING | OK | STALE | DRAINING | REMOVED
    book_age_ms: int
    reason: str = ""


@dataclass(slots=True, frozen=True)
class RefLiquidation:
    coin: str
    ts: int
    side: int           # side of the liquidation ORDER: -1 = longs liquidated (sell)
    px: float
    sz: float
    notional: float


# --------------------------------------------------------------- universe
@dataclass(slots=True, frozen=True)
class UniverseMember:
    coin: str
    score: float
    rank: int
    state: str          # ACTIVE | DRAINING
    components: Mapping[str, float] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class Universe:
    ts: int
    version: int
    members: tuple[UniverseMember, ...]
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()

    def active(self) -> list[str]:
        return [m.coin for m in self.members if m.state == "ACTIVE"]

    def all(self) -> list[str]:
        return [m.coin for m in self.members]


# --------------------------------------------------------------- signals
@dataclass(slots=True, frozen=True)
class Signal:
    id: str
    ts: int
    coin: str
    side: int
    strength: float
    edge_bps: float
    horizon_s: float
    ttl_ms: int
    strategy: str
    family: str
    role: str = "primary"            # primary | confirm
    mode: str = ""
    ref_px: float = 0.0
    md_ts: int = 0
    features: Mapping[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------- intel
@dataclass(slots=True, frozen=True)
class IntelItem:
    id: str
    ts: int
    source: str          # news | listings | x | whale | calendar
    title: str
    body: str = ""
    url: str = ""
    coins_hint: tuple[str, ...] = ()
    domain: str = ""
    published_ms: int = 0


@dataclass(slots=True, frozen=True)
class CoinNewsEvent:
    item_id: str
    coin: str
    direction: int
    magnitude: float
    confidence: float
    novelty: float
    half_life_s: int
    event_risk: bool
    category: str
    source: str
    scored_by: str
    ts: int
    rationale: str = ""


@dataclass(slots=True, frozen=True)
class NewsHalt:
    scope: str           # COIN | GLOBAL
    coin: str | None
    mode: str            # HALT_NEW | FLATTEN
    until_ts: int
    reason: str
    item_id: str
    provisional: bool = False
    scheduled: bool = False


@dataclass(slots=True, frozen=True)
class IntelScore:
    ts: int
    seq: int
    news_bias: Mapping[str, float]
    events: tuple[CoinNewsEvent, ...]
    halts: tuple[NewsHalt, ...]
    mode: str


# --------------------------------------------------------------- regime
@dataclass(slots=True, frozen=True)
class CoinRegime:
    coin: str
    regime: str          # TREND_UP|TREND_DOWN|RANGE|CHOP|HIGH_VOL_EVENT
    confidence: float
    long_bias: float
    short_bias: float
    family_mult: Mapping[str, float]
    trend_score: float
    sigma_1m_bps: float
    beta_btc: float
    vol_ratio: float
    since_ts: int
    source: str = "baseline"


@dataclass(slots=True, frozen=True)
class RegimeState:
    ts: int
    seq: int
    coins: Mapping[str, CoinRegime]
    market_label: str
    global_risk_mult: float
    sigma_median_bps: float
    mode: str
    summary: str = ""


@dataclass(slots=True, frozen=True)
class PerfWeights:
    ts: int
    seq: int
    strategy_weight: Mapping[str, float]
    strategy_kappa: Mapping[str, float]
    strategy_size_mult: Mapping[str, float]
    benched: Mapping[str, int]
    coin_threshold_addon_bps: Mapping[str, float]
    coin_benched: Mapping[str, int]
    mode: str
    commentary: str = ""


# --------------------------------------------------------------- trading
@dataclass(slots=True, frozen=True)
class Contribution:
    signal_id: str
    strategy: str
    family: str
    side: int
    x_bps: float
    eff_bps: float
    share: float
    pivotal: bool
    role: str = "primary"


@dataclass(slots=True, frozen=True)
class TradeIntent:
    id: str
    ts: int
    kind: str            # ENTRY | SCORE
    coin: str
    side: int
    ref_mid: float
    spread_bps: float
    e_gross_bps: float
    e_net_bps: float
    e_net_taker_bps: float
    threshold_bps: float
    notional_usd: float
    tp_bps: float
    sl_bps: float
    max_hold_s: float
    horizon_s: float
    entry_ttl_ms: int
    allow_taker: bool
    dominant_family: str
    regime: str
    news_bias: float
    trend_score: float
    agreement: float
    explore: bool
    contributions: tuple[Contribution, ...] = ()


@dataclass(slots=True, frozen=True)
class RiskDecision:
    intent_id: str
    ts: int
    approved: bool
    notional_usd: float
    reason: str
    checks_failed: tuple[str, ...]
    risk_state: str
    intent: TradeIntent


@dataclass(slots=True, frozen=True)
class OrderRequest:
    action: str          # NEW | CANCEL
    cloid: str           # "{intent}:{E|TP|X|F}:{seq}"
    coin: str
    side: int
    qty: float
    price: float | None  # None for market
    tif: str             # ALO | IOC | GTC
    reduce_only: bool
    ts: int
    intent_id: str = ""
    role: str = "ENTRY"  # ENTRY | TP | EXIT | STOP | FLATTEN
    max_slippage_bps: float | None = None
    target_cloid: str | None = None
    strategy: str = ""


@dataclass(slots=True, frozen=True)
class OrderUpdate:
    cloid: str
    coin: str
    status: str          # ACK|REJECTED|PARTIAL|FILLED|CANCELED
    filled_qty: float
    remaining_qty: float
    avg_px: float
    ts: int
    reject_reason: str | None = None
    cancel_reason: str | None = None
    role: str = "ENTRY"


@dataclass(slots=True, frozen=True)
class Fill:
    fill_id: str
    cloid: str
    coin: str
    side: int
    qty: float
    price: float
    fee_usd: float
    liquidity: str       # MAKER | TAKER | NONE (funding)
    kind: str            # TRADE | FUNDING
    reason: str          # QUEUE | TRADE_THROUGH | BOOK_CROSS | TAKER_WALK | FUNDING
    mid_at_fill: float
    ts: int
    role: str = "ENTRY"
    pess_confirmed: bool | None = None
    intent_id: str = ""
    funding_usd: float = 0.0


@dataclass(slots=True, frozen=True)
class FillMarkout:
    fill_id: str
    cloid: str
    coin: str
    role: str
    liquidity: str
    horizon_s: int
    markout_bps: float | None
    ref_markout_bps: float | None
    ts: int


@dataclass(slots=True, frozen=True)
class PositionState:
    position_id: str
    coin: str
    side: int
    qty: float
    entry_vwap: float
    notional_usd: float
    opened_ts: int
    ts: int
    status: str          # OPEN | EXITING | CLOSED
    exit_stage: str
    tp_px: float
    stop_px: float
    deadline_ts: int
    upnl_bps: float
    mfe_bps: float
    mae_bps: float
    intent_id: str
    recon_ok: bool = True


@dataclass(slots=True, frozen=True)
class RoundTrip:
    position_id: str
    intent_id: str
    coin: str
    side: int
    qty: float
    entry_vwap: float
    exit_vwap: float
    notional_usd: float
    open_ts: int
    close_ts: int
    hold_s: float
    gross_bps: float
    fees_bps: float
    funding_bps: float
    net_bps: float
    gross_usd: float
    fees_usd: float
    funding_usd: float
    net_usd: float
    mfe_bps: float
    mae_bps: float
    entry_liquidity: str
    exit_liquidity: str
    exit_reason: str
    entry_tactic: str
    regime: str
    dominant_family: str
    e_gross_bps: float
    e_net_bps: float
    threshold_bps: float
    explore: bool
    pess_entry_confirmed: bool
    pess_exit_confirmed: bool | None
    contributions: tuple[Contribution, ...] = ()


@dataclass(slots=True, frozen=True)
class ExecStats:
    ts: int
    p_fill: Mapping[str, float]
    as_bps: Mapping[str, float]
    taker_slip_bps: Mapping[str, float]
    regret_bps: Mapping[str, float]
    entry_fill_ratio_50: float
    taker_entry_share_1h: float
    reject_ratio_50: float
    entry_markout5_50: float


@dataclass(slots=True, frozen=True)
class CoinHalt:
    mode: str            # HALT_NEW | FLATTEN | COOLDOWN
    until_ts: int
    reason: str


@dataclass(slots=True, frozen=True)
class RiskState:
    ts: int
    seq: int
    state: str           # NORMAL | REDUCED | HALTED | FLATTEN
    since_ts: int
    reasons: tuple[str, ...]
    terminal: bool
    size_mult: float
    max_positions: int
    threshold_addon_bps: float
    coin_halts: Mapping[str, CoinHalt]
    global_halt_until_ts: int
    flatten_coins: tuple[str, ...]
    equity_usd: float
    peak_equity_usd: float
    pnl_15m_usd: float
    pnl_day_usd: float
    drawdown_usd: float
    loss_streak: int
    gross_usd: float
    net_usd: float
    beta_net_usd: float
    n_positions: int
    limits_hash: str


@dataclass(slots=True, frozen=True)
class AccountState:
    ts: int
    cash: float
    equity_mark: float
    equity_liq: float
    gross_notional: float
    net_notional: float
    leverage: float
    maint_margin: float
    open_orders: int
    open_positions: int
    realized_pnl: float
    fees_usd: float
    funding_usd: float
    positions: Mapping[str, float] = field(default_factory=dict)


# --------------------------------------------------------------- system
@dataclass(slots=True, frozen=True)
class Health:
    ts: int
    agent: str
    state: str
    critical: bool
    progress_age_ms: int
    msgs_in: int
    msgs_out: int
    errors: int
    restarts: int
    handler_p99_ms: float
    detail: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class ControlMsg:
    ts: int
    kind: str            # PAUSE | RESUME | FLATTEN | SHUTDOWN | INCIDENT | MODE
    source: str
    reason: str
    payload: Mapping[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class LlmCall:
    ts: int
    agent: str
    model: str
    purpose: str
    in_tok: int
    out_tok: int
    cache_read_tok: int
    cache_write_tok: int
    cost_usd: float
    latency_ms: int
    ok: bool
    error: str = ""


FAMILIES = ("MICRO", "MOMO", "REVERT", "SWEEP", "XASSET", "CARRY")
REGIMES = ("TREND_UP", "TREND_DOWN", "RANGE", "CHOP", "HIGH_VOL_EVENT")
STRATEGIES = (
    "OrderBookImbalance", "TradeFlow", "MomentumBreakout", "MeanReversion", "Vwap",
    "Oscillator", "Trend", "Squeeze", "LiquiditySweep", "FundingSkew", "LeadLag",
    "Liquidation", "ResidualReversion",
)
