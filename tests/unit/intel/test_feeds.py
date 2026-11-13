"""Feed-agent parsing / logic tests. No live network."""
from __future__ import annotations

import asyncio
from datetime import datetime

from bot.core.bus import Bus
from bot.core.clock import ReplayClock
from bot.core.agent import AgentContext
from bot.core.config import load_config
from bot.core.models import Trade, TradeBatch
from bot.intel import calendar as cal
from bot.intel import listings as L
from bot.intel.headline import SeenLRU, SourceTracker, parse_rss, parse_treenews, tickers_from_title
from bot.intel.whale import WhaleAgent, WhaleDetector, median_1m_notional
from bot.intel.xfeed import XFeedAgent, build_rules, load_handles, parse_official, parse_twapi

NOW = 1_794_000_000_000

TREE = [{"_id": "2119911401414377958", "source": "Twitter", "title": "Offchain: Congrats to Kinetiq (HYPE)",
         "url": "https://x.com/Offchain/status/1", "time": 1794261239919,
         "suggestions": [{"found": ["ARB"], "coin": "ARB", "symbols": [{"exchange": "binance", "symbol": "ARBUSDT"}]}]},
        {"_id": "2", "source": "Blogs", "title": "", "time": 1},
        {"title": "BINANCE: listing XYZ", "symbols": ["XYZUSDT"], "time": 5}]

RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>t</title>
<item><title>Bitcoin hits record (BTC)</title><link>https://ex.com/a?utm=1</link><guid>https://ex.com/a</guid>
<pubDate>Mon, 09 Nov 2026 21:00:00 +0000</pubDate><description>&lt;p&gt;Body&lt;/p&gt;</description></item>
<item><title>Second</title><link>https://ex.com/b</link></item></channel></rss>"""

BINANCE = {"code": "000000", "data": {"catalogs": [{"catalogId": 48, "articles": [
    {"id": 288627, "code": "a259", "title": "Binance Will List Predict (PREDICT) with Seed Tag Applied",
     "type": 1, "releaseDate": 1793274532329}]}]}}
OKX = {"code": "0", "data": [{"details": [{"annType": "announcements-new-listings",
       "title": "OKX to list Jupiter (JUP) for spot trading", "url": "https://www.okx.com/help/x",
       "pTime": "1794214810571"}], "totalPage": "1"}]}
BYBIT = {"retCode": 0, "result": {"list": [{"title": "New listing: FOO (FOO) perpetual", "type": {"key": "new_crypto"},
         "url": "https://announcements.bybit.com/a", "dateTimestamp": 1793957194000, "publishTime": 1793957509000}]}}
UPBIT = {"success": True, "data": {"notices": [
    {"listed_at": "2026-11-06T15:00:02+09:00", "id": 6744, "title": "하이브달러(HBD) 거래지원 종료 안내 (12/7 15:00)"},
    {"listed_at": "2026-11-05T15:00:00+09:00", "id": 6740, "title": "주피터(JUP) 신규 거래지원 안내 (KRW 마켓)"}]}}
FF = [{"title": "CPI m/m", "country": "USD", "date": "2026-11-10T08:30:00-05:00", "impact": "High"},
      {"title": "CPI y/y", "country": "CNY", "date": "2026-11-08T20:30:00-05:00", "impact": "High"},
      {"title": "Retail", "country": "USD", "date": "2026-11-10T08:30:00-05:00", "impact": "Low"}]


def _z(s: str) -> int:
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp() * 1000)


# ------------------------------------------------------------ headline
def test_treenews_parse():
    out = parse_treenews(TREE, NOW)
    assert len(out) == 2
    k, it = out[0]
    assert k == "2119911401414377958" and it.source == "news" and it.domain == "Twitter"
    assert it.coins_hint[:2] == ("ARB", "HYPE") and it.published_ms == 1794261239919
    assert out[1][1].coins_hint == ("XYZ",)


def test_rss_parse():
    out = parse_rss(RSS, "coindesk", NOW)
    assert [k for k, _ in out] == ["https://ex.com/a", "https://ex.com/b"]
    it = out[0][1]
    assert it.domain == "coindesk" and it.coins_hint == ("BTC",) and it.body == "Body"
    assert it.published_ms == _z("2026-11-09T21:00:00Z")


def test_first_poll_seeds_and_dedupe():
    tr = SourceTracker(SeenLRU(10))
    assert tr.filter_new(parse_treenews(TREE, NOW)) == []          # seeding poll publishes nothing
    assert tr.filter_new(parse_treenews(TREE, NOW)) == []          # duplicates
    new = tr.filter_new(parse_treenews(TREE + [{"_id": "9", "title": "fresh"}], NOW))
    assert [i.title for i in new] == ["fresh"]


def test_lru_bounded():
    lru = SeenLRU(3)
    for k in "abcd":
        lru.add(k)
    assert len(lru) == 3 and "a" not in lru


# ------------------------------------------------------------ listings
def test_listing_parsers():
    b = L.parse_binance(BINANCE, NOW)
    assert b[0][1].coins_hint == ("PREDICT",) and b[0][1].source == "listings"
    assert L.parse_binance({"data": {"articles": BINANCE["data"]["catalogs"][0]["articles"]}}, NOW)
    assert L.parse_okx(OKX, NOW)[0][1].coins_hint == ("JUP",)
    assert L.parse_bybit(BYBIT, NOW)[0][1].published_ms == 1793957509000
    u = L.parse_upbit(UPBIT, NOW)
    assert u[0][1].title.startswith("[UPBIT DELISTING]") and u[0][1].coins_hint == ("HBD",)
    assert u[1][1].title.startswith("[UPBIT LISTING]") and u[1][1].coins_hint == ("JUP",)
    assert L.parse_okx({}, NOW) == [] and L.parse_upbit(None, NOW) == []


def test_tickers_regex():
    assert tickers_from_title("Will List Jupiter (JUP) and Foo (FOO) (2026-10-29)") == ("JUP", "FOO")


def test_coinbase_and_hl_diff():
    p = L.coinbase_snapshot([{"id": "BTC-USD", "status": "online", "trading_disabled": False}])
    assert L.diff_coinbase(None, p, NOW) == []
    c = L.coinbase_snapshot([{"id": "BTC-USD", "status": "delisted", "trading_disabled": True},
                             {"id": "JUP-USD", "status": "online", "trading_disabled": False}])
    d = L.diff_coinbase(p, c, NOW)
    assert {x[1].coins_hint for x in d} == {("BTC",), ("JUP",)}
    h0 = L.hl_snapshot({"universe": [{"name": "BTC"}, {"name": "OLD"}]})
    h1 = L.hl_snapshot({"universe": [{"name": "BTC"}, {"name": "OLD", "isDelisted": True}, {"name": "NEW"}]})
    titles = sorted(x[1].title for x in L.diff_hl(h0, h1, NOW))
    assert titles[0].startswith("[HYPERLIQUID DELISTED] OLD") and "New perp NEW" in titles[1]
    assert L.diff_hl(None, h1, NOW) == []


# ------------------------------------------------------------ whale
def _t(ts, px, sz, side, buyer=None, seller=None, tid=1, coin="BTC"):
    return Trade(coin, ts, ts, px, sz, side, tid, buyer=buyer, seller=seller)


def test_whale_single_print_threshold():
    d = WhaleDetector(250_000, 5, 5)
    assert d.on_trade(_t(NOW, 100, 2000, 1, buyer="0xa"), 0.0) is None           # 200k < 250k
    ev = d.on_trade(_t(NOW, 100, 3000, 1, buyer="0xb"), 0.0)
    assert ev and ev["side"] == "BUY" and ev["kind"] == "print" and ev["address"] == "0xb"
    # vol-scaled threshold: median 1m vol 100k*... -> 5 * 200k = 1M
    assert d.on_trade(_t(NOW, 100, 5000, -1, seller="0xc"), 200_000) is None
    assert d.threshold(200_000) == 1_000_000


def test_whale_cluster_cooldown_repeat():
    d = WhaleDetector(250_000, 5, 5)
    assert d.on_trade(_t(NOW, 100, 1000, -1, seller="0xs"), 0) is None
    assert d.on_trade(_t(NOW + 2000, 100, 1000, -1, seller="0xs"), 0) is None
    ev = d.on_trade(_t(NOW + 4000, 100, 1000, -1, seller="0xs"), 0)                 # 300k in 4 s
    assert ev and ev["kind"] == "cluster" and ev["n"] == 3 and ev["side"] == "SELL" and ev["repeat"] == 1
    assert d.on_trade(_t(NOW + 10_000, 100, 5000, -1, seller="0xs"), 0) is None     # cooldown
    ev2 = d.on_trade(_t(NOW + 70_000, 100, 5000, -1, seller="0xs"), 0)
    assert ev2["repeat"] == 2
    # prints outside the window don't cluster
    d2 = WhaleDetector(250_000, 5, 5)
    d2.on_trade(_t(NOW, 100, 1500, 1, buyer="0xz"), 0)
    assert d2.on_trade(_t(NOW + 6000, 100, 1500, 1, buyer="0xz"), 0) is None


def test_median_1m():
    assert median_1m_notional([1.0] * 59) == 0.0
    assert median_1m_notional([1.0] * 60 + [2.0] * 60 + [10.0] * 60) == 120.0


def test_whale_agent_body_parseable():
    cfg, _ = load_config(None, [])
    ctx = AgentContext(Bus(), ReplayClock(NOW), cfg, type("M", (), {"states": {}})())
    a = WhaleAgent(ctx)
    asyncio.run(_start_stop(a))
    items = a.handle_batch(TradeBatch("ETH", NOW, (_t(NOW, 3000, 100, 1, buyer="0xw", coin="ETH"),)))
    kv = dict(p.split("=", 1) for p in items[0].body.split())
    assert kv["side"] == "BUY" and kv["notional"] == "300000" and kv["coin"] == "ETH"
    assert kv["address"] == "0xw" and kv["repeat"] == "1" and items[0].source == "whale"


async def _start_stop(a):
    await a.on_start()
    for t in a._tasks:
        t.cancel()


# ------------------------------------------------------------ calendar
def test_calendar_cpi_window():
    ev = cal.parse_ff(FF)
    now = _z("2026-11-09T22:00:00Z")
    cfgd = {"pre_s": 60, "post_s": 120, "countries": ["USD"], "impact": ["High"]}
    w = cal.windows_from_events(ev, now, cfgd)
    assert len(w) == 1
    assert w[0]["start_ts"] == _z("2026-11-10T13:29:00Z")
    h = w[0]["halt"]
    assert h.until_ts == _z("2026-11-10T13:32:00Z") and h.scope == "GLOBAL" and h.mode == "HALT_NEW"
    assert h.scheduled and h.coin is None and h.reason == "calendar:CPI m/m"
    assert cal.windows_from_events(ev, _z("2026-11-10T13:33:00Z"), cfgd) == ()


def test_calendar_fomc():
    f = cal.fomc_events(["2026-12-09", "2027-06-09"], "14:00")
    assert f[0]["ts"] == _z("2026-12-09T19:00:00Z")      # EST
    assert f[1]["ts"] == _z("2027-06-09T18:00:00Z")      # EDT
    w = cal.windows_from_events(f, NOW, {"pre_s": 60, "post_s": 120, "countries": [], "impact": []})
    assert len(w) == 2


# ------------------------------------------------------------ xfeed
def test_xfeed_disabled_without_key(monkeypatch):
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    monkeypatch.delenv("TWITTERAPI_IO_KEY", raising=False)
    cfg, _ = load_config(None, [])
    a = XFeedAgent(AgentContext(Bus(), ReplayClock(NOW), cfg, None))
    asyncio.run(a.on_start())
    assert a.gauges["state"] == "disabled_no_key" and a._tasks == []


def test_xfeed_handles_and_parsers():
    g = load_handles("bot/intel/x_accounts.yaml")
    assert set(g) == {"wires", "onchain", "exchanges", "founders", "macro", "traders"}
    n = sum(len(v) for v in g.values())
    assert 70 <= n <= 85
    rules = build_rules([h for v in g.values() for h in v])
    assert all(len(r) <= 512 for r in rules)
    it = parse_official({"data": {"id": "1", "text": "Listing (ABC)", "author_id": "9",
                                  "created_at": "2026-11-09T12:00:00.000Z"},
                         "includes": {"users": [{"id": "9", "username": "binance"}]}}, NOW)
    assert it.domain == "x.com/binance" and it.coins_hint == ("ABC",) and it.source == "x"
    its = parse_twapi({"event_type": "tweet", "tweets": [{"id": "2", "text": "hi", "author": {"userName": "cz_binance"}}]}, NOW)
    assert its[0].domain == "x.com/cz_binance"
