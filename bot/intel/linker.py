"""Entity linker: text -> {coin: link score} (spec 8.2).

Scores: cashtag ($LINK) 1.0; full project name 1.0; feed hint 0.9; bare
upper-case ticker (>= 3 chars, not ambiguous) 0.8; ambiguous ticker (common
English word or very short) 0.6 only when a crypto context word sits within
``window`` tokens, otherwise no link. ``kPEPE`` is reachable as "PEPE".
"""
from __future__ import annotations

import re
from typing import Iterable, Mapping

AMBIGUOUS = frozenset("""
LINK OP NEAR ARB UNI ONE GAS AI ME W S MOVE HYPE TRUMP SUN TON IO ZK BLUR MAGIC ACE ID
SAND MASK GALA APE BOME POPCAT DOG CAT PEOPLE BANANA MEME GOAT PENGU NOT TAO STRK SUPER
TURBO ALT PIXEL PORTAL BIGTIME BLAST MAV MINA ORDI SAGA ZETA ENA ETHFI REZ IP PUMP USUAL
VIRTUAL TRUTH STABLE FORM BERA INIT RENDER CAKE XAI ANIME JUP WIF LAYER KAITO SOPH YZY
""".split())

CONTEXT_WORDS = frozenset("""
crypto token tokens coin coins price prices staking stake protocol chain blockchain network mainnet
testnet defi airdrop listing listed lists delisting exchange perp perps futures binance coinbase okx
bybit upbit hyperliquid holders wallet wallets onchain on-chain tvl dex cex trading traders rally
surges surge jumps plunges drops falls slips soars rallies bullish bearish whale whales market cap
marketcap ecosystem layer l1 l2 rollup validator validators governance dao unlock unlocks hack
exploit bridge memecoin altcoin altcoins usdt usdc
""".split())

DEFAULT_NAMES: dict[str, str] = {
    "BTC": "Bitcoin", "ETH": "Ethereum", "SOL": "Solana", "XRP": "Ripple", "DOGE": "Dogecoin",
    "LINK": "Chainlink", "ARB": "Arbitrum", "OP": "Optimism", "NEAR": "NEAR Protocol",
    "AVAX": "Avalanche", "ADA": "Cardano", "DOT": "Polkadot", "LTC": "Litecoin", "SUI": "Sui Network",
    "UNI": "Uniswap", "AAVE": "Aave", "TON": "Toncoin", "BNB": "BNB Chain", "TRX": "Tron",
    "HYPE": "Hyperliquid", "kPEPE": "Pepecoin", "PEPE": "Pepecoin", "WIF": "dogwifhat",
    "ENA": "Ethena", "TIA": "Celestia", "INJ": "Injective", "APT": "Aptos", "SEI": "Sei Network",
    "FIL": "Filecoin", "ATOM": "Cosmos Hub", "MKR": "MakerDAO", "LDO": "Lido DAO",
    "JUP": "Jupiter Exchange", "ONDO": "Ondo Finance", "WLD": "Worldcoin", "TAO": "Bittensor",
    "ZK": "zkSync", "STRK": "Starknet", "BERA": "Berachain", "PENGU": "Pudgy Penguins",
}

_TOKEN = re.compile(r"\$?[A-Za-z][A-Za-z0-9]*|\d+")


def base_ticker(coin: str) -> str:
    """kPEPE -> PEPE, kBONK -> BONK; others unchanged (upper-cased)."""
    if len(coin) > 2 and coin[0] == "k" and coin[1:].isupper():
        return coin[1:]
    return coin.upper()


class EntityLinker:
    def __init__(self, coins: Iterable[str], names: Mapping[str, str] | None = None,
                 window: int = 6, min_score: float = 0.5):
        self.window = window
        self.min_score = min_score
        self.ticker: dict[str, str] = {}       # upper-case ticker -> coin
        self.names: list[tuple[re.Pattern, str]] = []
        self.set_coins(coins, names)

    def set_coins(self, coins: Iterable[str], names: Mapping[str, str] | None = None) -> None:
        self.ticker.clear()
        coins = list(coins)
        nm = dict(DEFAULT_NAMES)
        if names:
            nm.update(names)
        for c in coins:
            self.ticker[c.upper()] = c
            self.ticker.setdefault(base_ticker(c), c)
        self.names = []
        for c in coins:
            name = nm.get(c) or nm.get(base_ticker(c))
            if name and len(name) >= 4 and name.upper() != base_ticker(c):
                self.names.append((re.compile(r"(?<![A-Za-z0-9])" + re.escape(name) + r"(?![A-Za-z0-9])",
                                              re.IGNORECASE), c))

    def coins(self) -> list[str]:
        return sorted(set(self.ticker.values()))

    def resolve(self, sym: str) -> str | None:
        return self.ticker.get(sym.upper()) or self.ticker.get(base_ticker(sym))

    def link(self, text: str, hints: Iterable[str] = ()) -> dict[str, float]:
        out: dict[str, float] = {}

        def put(c: str, s: float) -> None:
            if s > out.get(c, 0.0):
                out[c] = s

        for h in hints or ():
            c = self.resolve(h)
            if c:
                put(c, 0.9)
        for pat, c in self.names:
            if pat.search(text):
                put(c, 1.0)
        toks = _TOKEN.findall(text)
        low = [t.lstrip("$").lower() for t in toks]
        for i, tok in enumerate(toks):
            if tok.startswith("$"):
                c = self.resolve(tok[1:])
                if c:
                    put(c, 1.0)
                continue
            if not tok.isupper() or not any(ch.isalpha() for ch in tok):
                continue
            c = self.ticker.get(tok)
            if c is None:
                continue
            bt = base_ticker(c)
            ambiguous = tok in AMBIGUOUS or bt in AMBIGUOUS or len(tok) < 3
            if not ambiguous:
                put(c, 0.8)
                continue
            lo, hi = max(0, i - self.window), min(len(toks), i + self.window + 1)
            if any(low[j] in CONTEXT_WORDS for j in range(lo, hi) if j != i):
                put(c, 0.6)
        return {c: s for c, s in out.items() if s >= self.min_score}
