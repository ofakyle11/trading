"""Keyword-rule scorer: fallback when the LLM is unavailable and the no-key mode.

Three tiers (spec 8.2): T1 event words (bear / neutral / bull, magnitude
0.7-0.8, event risk), T2 material news (magnitude 0.4), T3 price-recap words
(magnitude 0.1). Confidence 0.4 (0.5 for the listings source). A negation word
within 3 tokens before a keyword cancels that hit. Rules never produce FLATTEN
or global halts (the SentimentAnalyst enforces that in rule mode).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

CATEGORIES = ("listing", "delisting", "hack", "depeg", "outage", "regulatory", "legal", "macro",
              "partnership", "product", "tokenomics", "funding", "whale", "price_action",
              "opinion", "other")

TIER1_RE = re.compile(
    r"\b(hack(?:ed|er|ers)?|exploit(?:ed)?|drain(?:ed)?|depeg(?:ged|s)?|de-peg|delist(?:s|ed|ing)?|"
    r"halt(?:s|ed)?|insolven\w*|bankrupt\w*|SEC|lawsuit|indict\w*|sanction\w*|outage|CPI|FOMC|"
    r"rate decision|nonfarm|payrolls|listing|will list|lists)\b", re.IGNORECASE)

NEGATORS = frozenset("no not never denies denied deny false fake unconfirmed debunked without rumor rumour".split())


@dataclass(frozen=True, slots=True)
class Rule:
    pattern: re.Pattern
    direction: int
    magnitude: float
    event_risk: bool
    category: str
    half_life_s: int
    market_wide: bool = False


def _r(p: str) -> re.Pattern:
    return re.compile(p, re.IGNORECASE)


TIERS: tuple[tuple[str, tuple[Rule, ...]], ...] = (
    ("T1", (
        Rule(_r(r"\b(hack(ed)?|exploit(ed)?|drain(ed)?|attacker)\b"), -1, 0.8, True, "hack", 3600),
        Rule(_r(r"\b(depeg(ged|s)?|de-peg|loses? peg)\b"), -1, 0.8, True, "depeg", 3600),
        Rule(_r(r"\b(delist(s|ed|ing)?|removal of trading)\b"), -1, 0.8, True, "delisting", 14400),
        Rule(_r(r"\b(insolven\w*|bankrupt\w*)\b"), -1, 0.8, True, "legal", 14400),
        Rule(_r(r"\b(outage|halts? (withdrawals|deposits|trading)|network halt(ed)?|chain halt(ed)?)\b"),
             -1, 0.7, True, "outage", 900),
        Rule(re.compile(r"\b(SEC (sues|charges)|lawsuit|indict\w*|sanction\w*)\b"), -1, 0.7, True, "regulatory", 3600),
        Rule(re.compile(r"\b(CPI|FOMC|rate decision|nonfarm payrolls|NFP|Fed (hikes|cuts|holds))\b"),
             0, 0.7, True, "macro", 900, True),
        Rule(_r(r"\b(will list|lists|listing|to list|adds trading for|launches perpetual)\b"),
             1, 0.7, True, "listing", 3600),
        Rule(_r(r"\b(etf approv\w*|approves? .{0,20}etf)\b"), 1, 0.8, True, "regulatory", 14400),
    )),
    ("T2", (
        Rule(_r(r"\b(partner(s|ship)?|integrat(es|ion)|mainnet|upgrade|launch(es)?|acquir(es|ed))\b"),
             1, 0.4, False, "product", 900),
        Rule(_r(r"\b(raises|funding round|treasury (buy|purchase)|buyback)\b"), 1, 0.4, False, "funding", 900),
        Rule(_r(r"\b(investigat\w*|probe|unlock(s)?|selloff|sell-off|liquidat\w*|outflows?)\b"),
             -1, 0.4, False, "tokenomics", 900),
    )),
    ("T3", (
        Rule(_r(r"\b(surges?|jumps?|rall(y|ies)|soars?|climbs?|gains?)\b"), 1, 0.1, False, "price_action", 300),
        Rule(_r(r"\b(drops?|falls?|slips?|plunges?|slides?|tumbles?|sinks?)\b"), -1, 0.1, False, "price_action", 300),
    )),
)


@dataclass(frozen=True, slots=True)
class RuleHit:
    tier: str
    direction: int
    magnitude: float
    confidence: float
    event_risk: bool
    category: str
    half_life_s: int
    market_wide: bool


def _negated(text: str, start: int) -> bool:
    before = re.findall(r"[A-Za-z']+", text[:start])[-3:]
    return any(w.lower().strip("'") in NEGATORS or w.lower().endswith("n't") for w in before)


def tier1_hit(text: str) -> bool:
    for m in TIER1_RE.finditer(text):
        if not _negated(text, m.start()):
            return True
    return False


def score_text(text: str, source: str = "news") -> RuleHit | None:
    """Return the first (highest-tier) non-negated hit, or None."""
    conf = 0.5 if source == "listings" else 0.4
    for tier, rules in TIERS:
        for rule in rules:
            for m in rule.pattern.finditer(text):
                if _negated(text, m.start()):
                    continue
                return RuleHit(tier, rule.direction, rule.magnitude, conf, rule.event_risk,
                               rule.category, rule.half_life_s, rule.market_wide)
    return None
