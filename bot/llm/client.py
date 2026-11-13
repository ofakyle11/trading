"""LLMClient: Claude Messages API over raw HTTP (httpx).

The anthropic SDK cannot be imported on this machine (Smart App Control blocks
pydantic_core), so the request is built by hand:

  POST {api_url}
  headers: x-api-key, anthropic-version, content-type
  body: model, max_tokens,
        system=[{type:text, text:<prompt file>, cache_control:{type:ephemeral, ttl:1h}}],
        messages=[{role:user, content:<volatile data>}],
        output_config={effort, format:{type:json_schema, schema}},
        thinking: Haiku 5.5 -> {type: disabled} (accepted at effort <= high);
                  Sonnet 5.5 -> omitted (adaptive; "disabled" is a 400 there).

Only ``stop_reason == "end_turn"`` is accepted; the first text block is parsed
as JSON. One retry; 429 honours retry-after. Per-agent circuit breaker. Every
attempt is published as an ``LlmCall`` on "llm.call".
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable

import httpx

from ..core.models import LlmCall
from .budget import BudgetGuard

log = logging.getLogger("bot.llm")

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"
_prompt_cache: dict[str, str] = {}


def load_prompt(name: str) -> str:
    """Load bot/prompts/<name>.txt byte-identically (no strip, no newline
    translation) so the cached prefix never changes between calls."""
    if name not in _prompt_cache:
        raw = (PROMPT_DIR / f"{name}.txt").read_bytes()
        _prompt_cache[name] = raw.decode("utf-8")
    return _prompt_cache[name]


class _Circuit:
    __slots__ = ("fails", "open_until")

    def __init__(self) -> None:
        self.fails = 0
        self.open_until = 0


class LLMClient:
    def __init__(self, cfg: Any, bus: Any, clock: Any, budget: BudgetGuard | None = None,
                 transport: httpx.AsyncBaseTransport | None = None, api_key: str | None = None,
                 sleep: Callable[[float], Any] | None = None):
        self.cfg = cfg
        self.lc = cfg.llm
        self.bus = bus
        self.clock = clock
        self.budget = budget or BudgetGuard(self.lc, clock)
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        self.enabled = bool(self.lc.enabled)
        self._transport = transport
        self._http: httpx.AsyncClient | None = None
        self._sleep = sleep or asyncio.sleep
        circ = self.lc.circuit
        self.fail_to_open = int(circ.failures_to_open)
        self.open_s = float(circ.open_s)
        self._circ: dict[str, _Circuit] = {}
        self._calls: dict[str, int] = {}
        self._zero_cache_run: dict[str, int] = {}
        self.attempts = 0          # HTTP attempts made (tests assert 0 in no-key mode)

    # ------------------------------------------------------------ state
    @property
    def available(self) -> bool:
        return self.enabled and bool(self.api_key)

    def circuit_open(self, agent: str) -> bool:
        c = self._circ.get(agent)
        return bool(c) and self.clock.now_ms() < c.open_until

    def usable(self, agent: str) -> bool:
        return self.available and not self.circuit_open(agent) and not self.budget.exhausted(agent)

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(transport=self._transport)
        return self._http

    async def close(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None

    # ------------------------------------------------------------ request
    def build_body(self, model: str, system_text: str, user_text: str, schema: dict,
                   max_tokens: int, effort: str) -> dict:
        body: dict[str, Any] = {
            "model": model,
            "max_tokens": int(max_tokens),
            "system": [{"type": "text", "text": system_text,
                        "cache_control": {"type": "ephemeral", "ttl": "1h"}}],
            "messages": [{"role": "user", "content": user_text}],
            "output_config": {"effort": effort,
                              "format": {"type": "json_schema", "schema": schema}},
        }
        if "haiku" in model:
            body["thinking"] = {"type": "disabled"}
        # Sonnet 5.5: thinking omitted -> adaptive (it cannot be disabled).
        return body

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self.api_key, "anthropic-version": str(self.lc.api_version),
                "content-type": "application/json"}

    def _publish(self, agent: str, model: str, purpose: str, usage: dict | None, cost: float,
                 lat_ms: int, ok: bool, err: str) -> None:
        u = usage or {}
        msg = LlmCall(ts=self.clock.now_ms(), agent=agent, model=model, purpose=purpose,
                      in_tok=int(u.get("input_tokens") or 0), out_tok=int(u.get("output_tokens") or 0),
                      cache_read_tok=int(u.get("cache_read_input_tokens") or 0),
                      cache_write_tok=int(u.get("cache_creation_input_tokens") or 0),
                      cost_usd=round(cost, 6), latency_ms=lat_ms, ok=ok, error=err[:300])
        try:
            self.bus.publish("llm.call", msg)
        except Exception:  # pragma: no cover
            pass

    def _cache_check(self, agent: str, usage: dict | None) -> None:
        n = self._calls.get(agent, 0) + 1
        self._calls[agent] = n
        if n < 2 or usage is None:
            return
        if int(usage.get("cache_read_input_tokens") or 0) == 0:
            run = self._zero_cache_run.get(agent, 0) + 1
            self._zero_cache_run[agent] = run
            if run >= 3 and run % 3 == 0:
                log.warning("%s: cache_read_input_tokens == 0 for %d calls in a row; "
                            "the system prompt prefix is not being cached", agent, run)
        else:
            self._zero_cache_run[agent] = 0

    def _fail(self, agent: str) -> None:
        c = self._circ.setdefault(agent, _Circuit())
        c.fails += 1
        if c.fails >= self.fail_to_open:
            c.open_until = self.clock.now_ms() + int(self.open_s * 1000)
            c.fails = 0
            log.warning("%s: LLM circuit open for %.0f s", agent, self.open_s)

    def _ok(self, agent: str) -> None:
        c = self._circ.get(agent)
        if c:
            c.fails = 0

    async def call(self, agent: str, model: str, system_text: str, user_text: str, schema: dict,
                   max_tokens: int, timeout_s: float, purpose: str, effort: str = "low") -> dict | None:
        if not self.available or self.circuit_open(agent):
            return None
        est_in = (len(system_text) + len(user_text)) // 3 + 50
        if not self.budget.allow(agent, self.budget.worst_case(model, est_in, max_tokens)):
            return None
        body = self.build_body(model, system_text, user_text, schema, max_tokens, effort)
        result: dict | None = None
        for attempt in range(2):
            self.attempts += 1
            t0 = time.perf_counter()
            usage: dict | None = None
            cost = 0.0
            err = ""
            retry_wait = 0.5
            try:
                r = await self._client().post(str(self.lc.api_url), json=body, headers=self._headers(),
                                              timeout=timeout_s)
                lat = int((time.perf_counter() - t0) * 1000)
                if r.status_code == 200:
                    data = r.json()
                    usage = data.get("usage") or {}
                    cost = self.budget.cost(model, usage)
                    self.budget.record(agent, cost)
                    self._cache_check(agent, usage)
                    stop = data.get("stop_reason")
                    if stop != "end_turn":
                        err = f"stop_reason={stop}"
                    else:
                        text = next((b.get("text", "") for b in data.get("content") or []
                                     if b.get("type") == "text"), None)
                        if text is None:
                            err = "no text block"
                        else:
                            try:
                                parsed = json.loads(text)
                                if isinstance(parsed, dict):
                                    result = parsed
                                else:
                                    err = "json not an object"
                            except json.JSONDecodeError as e:
                                err = f"json: {e}"
                else:
                    err = f"http {r.status_code}: {r.text[:200]}"
                    if r.status_code == 429 or r.status_code >= 500:
                        ra = r.headers.get("retry-after")
                        try:
                            retry_wait = float(ra) if ra is not None else 1.0
                        except ValueError:
                            retry_wait = 1.0
                    elif r.status_code in (400, 401, 403, 404, 413):
                        self._publish(agent, model, purpose, None, 0.0, lat, False, err)
                        break   # not retryable
            except (httpx.HTTPError, ValueError) as e:
                lat = int((time.perf_counter() - t0) * 1000)
                err = f"{type(e).__name__}: {e}"
            self._publish(agent, model, purpose, usage, cost, lat, result is not None, err)
            if result is not None:
                self._ok(agent)
                return result
            log.info("%s %s attempt %d failed: %s", agent, purpose, attempt + 1, err)
            if attempt == 0:
                if retry_wait > timeout_s:
                    break
                await self._sleep(retry_wait)
        self._fail(agent)
        return None
