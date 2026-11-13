"""Incremental indicators, pure Python, O(1) per update unless noted.

Time-aware EW updates use alpha = 1 - exp(-dt / tau) so irregular sampling is
handled correctly. All classes expose ``ready`` and never return NaN from
degenerate input (constant series, zero variance).
"""
from __future__ import annotations

import bisect
import math
from collections import deque
from typing import Iterable

LN2 = math.log(2.0)


def clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else hi if x > hi else x


def sign(x: float) -> int:
    return 1 if x > 0 else -1 if x < 0 else 0


# ======================================================================= containers
class Ring:
    """Fixed-capacity FIFO of arbitrary items with O(1) append."""

    __slots__ = ("buf", "cap")

    def __init__(self, cap: int):
        self.buf: deque = deque(maxlen=cap)
        self.cap = cap

    def append(self, x) -> None:
        self.buf.append(x)

    def __len__(self) -> int:
        return len(self.buf)

    def __iter__(self):
        return iter(self.buf)

    def __getitem__(self, i):
        return self.buf[i]

    def last(self, n: int) -> list:
        if n >= len(self.buf):
            return list(self.buf)
        return list(self.buf)[-n:]

    def since(self, ts: int, key=lambda x: x[0]) -> list:
        out = []
        for x in reversed(self.buf):
            if key(x) < ts:
                break
            out.append(x)
        out.reverse()
        return out


class TimeBucketSum:
    """Rolling sums over several windows using fixed 1 s buckets."""

    __slots__ = ("bucket_ms", "nb", "vals", "cur_b", "fields")

    def __init__(self, max_window_s: int, fields: int = 1, bucket_ms: int = 1000):
        self.bucket_ms = bucket_ms
        self.nb = max(1, int(max_window_s * 1000 // bucket_ms)) + 1
        self.fields = fields
        self.vals: deque[list[float]] = deque(maxlen=self.nb)
        self.cur_b = -1

    def _roll(self, ts: int) -> None:
        b = ts // self.bucket_ms
        if self.cur_b < 0:
            self.cur_b = b
            self.vals.append([0.0] * self.fields)
            return
        gap = b - self.cur_b
        if gap <= 0:
            return
        for _ in range(min(gap, self.nb)):
            self.vals.append([0.0] * self.fields)
        self.cur_b = b

    def add(self, ts: int, *xs: float) -> None:
        self._roll(ts)
        v = self.vals[-1]
        for i, x in enumerate(xs):
            v[i] += x

    def advance(self, ts: int) -> None:
        self._roll(ts)

    def sum(self, window_s: float, field: int = 0) -> float:
        n = min(len(self.vals), max(1, int(window_s * 1000 // self.bucket_ms)))
        s = 0.0
        for i in range(1, n + 1):
            s += self.vals[-i][field]
        return s

    def buckets(self, window_s: float, field: int = 0) -> list[float]:
        n = min(len(self.vals), max(1, int(window_s * 1000 // self.bucket_ms)))
        return [self.vals[-i][field] for i in range(n, 0, -1)]


class MonoMinMax:
    """Sliding-window min and max over (ts, value) with monotonic deques."""

    __slots__ = ("win_ms", "mx", "mn")

    def __init__(self, window_s: float):
        self.win_ms = int(window_s * 1000)
        self.mx: deque[tuple[int, float]] = deque()
        self.mn: deque[tuple[int, float]] = deque()

    def add(self, ts: int, v: float) -> None:
        while self.mx and self.mx[-1][1] <= v:
            self.mx.pop()
        self.mx.append((ts, v))
        while self.mn and self.mn[-1][1] >= v:
            self.mn.pop()
        self.mn.append((ts, v))
        cut = ts - self.win_ms
        while self.mx and self.mx[0][0] < cut:
            self.mx.popleft()
        while self.mn and self.mn[0][0] < cut:
            self.mn.popleft()

    @property
    def max(self) -> float:
        return self.mx[0][1] if self.mx else float("nan")

    @property
    def min(self) -> float:
        return self.mn[0][1] if self.mn else float("nan")


class RollingQuantile:
    """Exact quantile over the last ``cap`` samples (sorted list, O(log n) + O(n) memmove)."""

    __slots__ = ("cap", "fifo", "sorted")

    def __init__(self, cap: int = 2048):
        self.cap = cap
        self.fifo: deque[float] = deque()
        self.sorted: list[float] = []

    def add(self, x: float) -> None:
        if not math.isfinite(x):
            return
        self.fifo.append(x)
        bisect.insort(self.sorted, x)
        if len(self.fifo) > self.cap:
            old = self.fifo.popleft()
            i = bisect.bisect_left(self.sorted, old)
            if i < len(self.sorted):
                self.sorted.pop(i)

    def __len__(self) -> int:
        return len(self.sorted)

    def q(self, p: float, default: float = float("nan")) -> float:
        n = len(self.sorted)
        if n == 0:
            return default
        i = clip(p, 0, 1) * (n - 1)
        lo = int(i)
        hi = min(n - 1, lo + 1)
        return self.sorted[lo] + (self.sorted[hi] - self.sorted[lo]) * (i - lo)

    def cdf(self, x: float) -> float:
        n = len(self.sorted)
        if n == 0:
            return 0.5
        return bisect.bisect_right(self.sorted, x) / n

    def median(self) -> float:
        return self.q(0.5)

    def mad(self) -> float:
        n = len(self.sorted)
        if n == 0:
            return 0.0
        m = self.median()
        devs = sorted(abs(x - m) for x in self.sorted)
        return devs[len(devs) // 2]


# ======================================================================= moments
class EWMean:
    __slots__ = ("tau", "m", "last_ts", "n")

    def __init__(self, half_life_s: float):
        self.tau = half_life_s / LN2
        self.m = 0.0
        self.last_ts: int | None = None
        self.n = 0

    def add(self, x: float, ts: int | None = None) -> float:
        if not math.isfinite(x):
            return self.m
        if self.n == 0:
            self.m = x
        else:
            a = 1.0 - math.exp(-((ts - self.last_ts) / 1000.0) / self.tau) if ts is not None and self.last_ts is not None else 1.0 - math.exp(-1.0 / self.tau)
            self.m += a * (x - self.m)
        self.last_ts = ts
        self.n += 1
        return self.m

    @property
    def ready(self) -> bool:
        return self.n > 0


class EWVar:
    """EW mean and variance (West's incremental form)."""

    __slots__ = ("tau", "m", "v", "last_ts", "n")

    def __init__(self, half_life_s: float):
        self.tau = half_life_s / LN2
        self.m = 0.0
        self.v = 0.0
        self.last_ts: int | None = None
        self.n = 0

    def _alpha(self, ts: int | None) -> float:
        if ts is not None and self.last_ts is not None:
            return 1.0 - math.exp(-max(0.0, (ts - self.last_ts) / 1000.0) / self.tau)
        return 1.0 - math.exp(-1.0 / self.tau)

    def add(self, x: float, ts: int | None = None) -> None:
        if not math.isfinite(x):
            return
        if self.n == 0:
            self.m, self.v = x, 0.0
        else:
            a = self._alpha(ts)
            d = x - self.m
            self.m += a * d
            self.v = (1 - a) * (self.v + a * d * d)
        self.last_ts = ts
        self.n += 1

    @property
    def std(self) -> float:
        return math.sqrt(max(self.v, 0.0))

    def z(self, x: float, floor: float = 1e-12) -> float:
        s = self.std
        return (x - self.m) / s if s > floor else 0.0


class EWZero:
    """EW root-mean-square around zero (for return volatility)."""

    __slots__ = ("tau", "ms", "last_ts", "n")

    def __init__(self, half_life_s: float):
        self.tau = half_life_s / LN2
        self.ms = 0.0
        self.last_ts: int | None = None
        self.n = 0

    def add(self, x: float, ts: int | None = None) -> None:
        if not math.isfinite(x):
            return
        if self.n == 0:
            self.ms = x * x
        else:
            dt = (ts - self.last_ts) / 1000.0 if ts is not None and self.last_ts is not None else 1.0
            a = 1.0 - math.exp(-max(dt, 0.0) / self.tau)
            self.ms += a * (x * x - self.ms)
        self.last_ts = ts
        self.n += 1

    @property
    def rms(self) -> float:
        return math.sqrt(max(self.ms, 0.0))


class RollingMeanStd:
    """Exact mean/std over the last n samples (Welford add/remove)."""

    __slots__ = ("n", "buf", "mean", "m2")

    def __init__(self, n: int):
        self.n = n
        self.buf: deque[float] = deque()
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, x: float) -> None:
        self.buf.append(x)
        k = len(self.buf)
        d = x - self.mean
        self.mean += d / k
        self.m2 += d * (x - self.mean)
        if k > self.n:
            old = self.buf.popleft()
            k -= 1
            d = old - self.mean
            self.mean -= d / k
            self.m2 -= d * (old - self.mean)

    @property
    def ready(self) -> bool:
        return len(self.buf) >= self.n

    @property
    def std(self) -> float:
        k = len(self.buf)
        return math.sqrt(max(self.m2 / (k - 1), 0.0)) if k > 1 else 0.0

    def z(self, x: float) -> float:
        s = self.std
        return (x - self.mean) / s if s > 1e-12 else 0.0


class EWRegression:
    """EW regression of y on x: beta = cov/var."""

    __slots__ = ("tau", "mx", "my", "cxy", "vx", "vy", "n")

    def __init__(self, half_life_s: float):
        self.tau = half_life_s / LN2
        self.mx = self.my = self.cxy = self.vx = self.vy = 0.0
        self.n = 0

    def add(self, x: float, y: float, dt_s: float = 1.0) -> None:
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        if self.n == 0:
            self.mx, self.my = x, y
            self.n = 1
            return
        a = 1.0 - math.exp(-dt_s / self.tau)
        dx, dy = x - self.mx, y - self.my
        self.mx += a * dx
        self.my += a * dy
        self.cxy = (1 - a) * (self.cxy + a * dx * dy)
        self.vx = (1 - a) * (self.vx + a * dx * dx)
        self.vy = (1 - a) * (self.vy + a * dy * dy)
        self.n += 1

    @property
    def beta(self) -> float:
        return self.cxy / self.vx if self.vx > 1e-18 else 0.0

    @property
    def corr(self) -> float:
        d = math.sqrt(self.vx * self.vy)
        return self.cxy / d if d > 1e-18 else 0.0


class EWCrossCorr:
    """EW correlation between a leader series and lagged follower (lags in steps)."""

    def __init__(self, lags: Iterable[int], half_life_s: float):
        self.lags = list(lags)
        self.maxlag = max(self.lags)
        self.hist: deque[float] = deque(maxlen=self.maxlag + 1)
        self.regs = {k: EWRegression(half_life_s) for k in self.lags}

    def add(self, leader_ret: float, follower_ret: float, dt_s: float = 1.0) -> None:
        self.hist.append(leader_ret)
        for k in self.lags:
            if len(self.hist) > k:
                self.regs[k].add(self.hist[-1 - k], follower_ret, dt_s)

    def best(self) -> tuple[int, float]:
        best_k, best_r = 0, 0.0
        for k, r in self.regs.items():
            c = r.corr
            if c > best_r:
                best_k, best_r = k, c
        return best_k, best_r


# ======================================================================= classic
class EMA:
    __slots__ = ("a", "v", "n", "period")

    def __init__(self, period: int):
        self.period = period
        self.a = 2.0 / (period + 1.0)
        self.v = 0.0
        self.n = 0

    def add(self, x: float) -> float:
        self.v = x if self.n == 0 else self.v + self.a * (x - self.v)
        self.n += 1
        return self.v

    @property
    def ready(self) -> bool:
        return self.n >= self.period


class SMA:
    __slots__ = ("buf", "s", "period")

    def __init__(self, period: int):
        self.period = period
        self.buf: deque[float] = deque()
        self.s = 0.0

    def add(self, x: float) -> float:
        self.buf.append(x)
        self.s += x
        if len(self.buf) > self.period:
            self.s -= self.buf.popleft()
        return self.v

    @property
    def v(self) -> float:
        return self.s / len(self.buf) if self.buf else 0.0

    @property
    def ready(self) -> bool:
        return len(self.buf) >= self.period


class Wilder:
    __slots__ = ("period", "v", "n", "acc")

    def __init__(self, period: int):
        self.period = period
        self.v = 0.0
        self.n = 0
        self.acc = 0.0

    def add(self, x: float) -> float:
        self.n += 1
        if self.n <= self.period:
            self.acc += x
            self.v = self.acc / self.n
        else:
            self.v += (x - self.v) / self.period
        return self.v


class RSI:
    __slots__ = ("up", "dn", "prev", "period")

    def __init__(self, period: int = 14):
        self.period = period
        self.up = Wilder(period)
        self.dn = Wilder(period)
        self.prev: float | None = None

    def add(self, close: float) -> float:
        if self.prev is not None:
            d = close - self.prev
            self.up.add(max(d, 0.0))
            self.dn.add(max(-d, 0.0))
        self.prev = close
        return self.v

    @property
    def v(self) -> float:
        u, d = self.up.v, self.dn.v
        if u + d <= 1e-15:
            return 50.0
        if d <= 1e-15:
            return 100.0
        return 100.0 - 100.0 / (1.0 + u / d)

    @property
    def ready(self) -> bool:
        return self.up.n >= self.period


class ATR:
    __slots__ = ("w", "prev_c")

    def __init__(self, period: int = 14):
        self.w = Wilder(period)
        self.prev_c: float | None = None

    def add(self, h: float, l: float, c: float) -> float:
        tr = h - l if self.prev_c is None else max(h, self.prev_c) - min(l, self.prev_c)
        self.prev_c = c
        return self.w.add(tr)

    @property
    def v(self) -> float:
        return self.w.v

    @property
    def ready(self) -> bool:
        return self.w.n >= self.w.period


class Stochastic:
    def __init__(self, k: int = 14, smooth: int = 3, d: int = 3):
        self.hi: deque[float] = deque(maxlen=k)
        self.lo: deque[float] = deque(maxlen=k)
        self.k_sma = SMA(smooth)
        self.d_sma = SMA(d)
        self.k = 50.0
        self.d = 50.0

    def add(self, h: float, l: float, c: float) -> None:
        self.hi.append(h)
        self.lo.append(l)
        H, L = max(self.hi), min(self.lo)
        raw = 50.0 if H - L <= 1e-15 else 100.0 * (c - L) / (H - L)
        self.k = self.k_sma.add(raw)
        self.d = self.d_sma.add(self.k)

    @property
    def ready(self) -> bool:
        return self.d_sma.ready and len(self.hi) == self.hi.maxlen


class ADX:
    def __init__(self, period: int = 14):
        self.p = period
        self.tr = Wilder(period)
        self.pdm = Wilder(period)
        self.ndm = Wilder(period)
        self.adx = Wilder(period)
        self.prev: tuple[float, float, float] | None = None

    def add(self, h: float, l: float, c: float) -> float:
        if self.prev is not None:
            ph, pl, pc = self.prev
            up, dn = h - ph, pl - l
            pdm = up if up > dn and up > 0 else 0.0
            ndm = dn if dn > up and dn > 0 else 0.0
            tr = max(h, pc) - min(l, pc)
            self.tr.add(tr)
            self.pdm.add(pdm)
            self.ndm.add(ndm)
            t = self.tr.v
            if t > 1e-15:
                pdi, ndi = 100 * self.pdm.v / t, 100 * self.ndm.v / t
                dx = 100 * abs(pdi - ndi) / (pdi + ndi) if pdi + ndi > 1e-15 else 0.0
                self.adx.add(dx)
        self.prev = (h, l, c)
        return self.v

    @property
    def v(self) -> float:
        return self.adx.v

    @property
    def ready(self) -> bool:
        return self.adx.n >= self.p


class KaufmanER:
    def __init__(self, n: int):
        self.buf: deque[float] = deque(maxlen=n + 1)

    def add(self, x: float) -> float:
        self.buf.append(x)
        return self.v

    @property
    def v(self) -> float:
        if len(self.buf) < 2:
            return 0.0
        b = self.buf
        path = sum(abs(b[i] - b[i - 1]) for i in range(1, len(b)))
        return abs(b[-1] - b[0]) / path if path > 1e-15 else 0.0

    @property
    def ready(self) -> bool:
        return len(self.buf) == self.buf.maxlen


def linreg(ys: list[float]) -> tuple[float, float, float]:
    """OLS of ys on 0..n-1 -> (slope, intercept, t_stat of slope)."""
    n = len(ys)
    if n < 3:
        return 0.0, ys[-1] if ys else 0.0, 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    sxy = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    b = sxy / sxx
    a = my - b * mx
    sse = sum((y - (a + b * i)) ** 2 for i, y in enumerate(ys))
    se = math.sqrt(sse / (n - 2) / sxx) if sse > 0 else 0.0
    t = b / se if se > 1e-18 else (0.0 if abs(b) < 1e-18 else math.copysign(50.0, b))
    return b, a, t


def bollinger(vals: list[float], k: float = 2.0) -> tuple[float, float, float]:
    n = len(vals)
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / n)
    return m - k * sd, m, m + k * sd


def variance_ratio(rets_1: list[float], k: int) -> float:
    """Var(k-period sums)/(k*Var(1-period)) using non-overlapping sums."""
    n = len(rets_1)
    if n < 4 * k:
        return 1.0
    v1 = sum(r * r for r in rets_1) / n
    sums = [sum(rets_1[i:i + k]) for i in range(0, n - k + 1, k)]
    vk = sum(s * s for s in sums) / len(sums)
    return vk / (k * v1) if v1 > 1e-18 else 1.0


# ======================================================================= microstructure
def depth_weighted_imbalance(bids, asks, mid: float, delta_bps: float, levels: int = 5) -> float:
    wb = wa = 0.0
    for lv in bids[:levels]:
        d = (mid - lv.px) / mid * 1e4
        wb += math.exp(-max(d, 0.0) / delta_bps) * lv.sz
    for lv in asks[:levels]:
        d = (lv.px - mid) / mid * 1e4
        wa += math.exp(-max(d, 0.0) / delta_bps) * lv.sz
    tot = wb + wa
    return (wb - wa) / tot if tot > 0 else 0.0


class OFI:
    """Cont-Kukanov-Stoikov order-flow imbalance from successive best quotes."""

    __slots__ = ("prev",)

    def __init__(self):
        self.prev: tuple[float, float, float, float] | None = None

    def update(self, bp: float, bs: float, ap: float, as_: float) -> float:
        if self.prev is None:
            self.prev = (bp, bs, ap, as_)
            return 0.0
        pbp, pbs, pap, pas = self.prev
        e = 0.0
        if bp >= pbp:
            e += bs
        if bp <= pbp:
            e -= pbs
        if ap <= pap:
            e -= as_
        if ap >= pap:
            e += pas
        self.prev = (bp, bs, ap, as_)
        return e


class SchmittTrigger:
    """Arm above ``on`` (in absolute value), re-arm below ``off``."""

    __slots__ = ("armed",)

    def __init__(self):
        self.armed = True

    def check(self, x: float, on: float, off: float) -> bool:
        if self.armed and abs(x) >= on:
            self.armed = False
            return True
        if not self.armed and abs(x) < off:
            self.armed = True
        return False


class PivotDetector:
    """Fractal pivots: bar i is a high pivot if its high exceeds k bars each side."""

    def __init__(self, k: int = 3):
        self.k = k
        self.bars: deque[tuple[int, float, float, float]] = deque(maxlen=2 * k + 1)

    def add(self, ts: int, h: float, l: float, extra: float = 0.0) -> tuple[tuple | None, tuple | None]:
        """Returns (high_pivot, low_pivot) as (ts, px, extra) when confirmed."""
        self.bars.append((ts, h, l, extra))
        if len(self.bars) < 2 * self.k + 1:
            return None, None
        mid = self.bars[self.k]
        others = [b for i, b in enumerate(self.bars) if i != self.k]
        hp = (mid[0], mid[1], mid[3]) if all(mid[1] > b[1] for b in others) else None
        lp = (mid[0], mid[2], mid[3]) if all(mid[2] < b[2] for b in others) else None
        return hp, lp


class BarBuilder:
    """Time bars from mid samples and trades: OHLC of mid, volume split by aggressor."""

    __slots__ = ("ms", "cur", "on_close")

    def __init__(self, interval_ms: int, on_close):
        self.ms = interval_ms
        self.cur: list | None = None   # [t_open, o, h, l, c, vol, buy, sell, n]
        self.on_close = on_close

    def _roll(self, ts: int, px: float) -> None:
        t = ts - ts % self.ms
        if self.cur is None:
            self.cur = [t, px, px, px, px, 0.0, 0.0, 0.0, 0]
            return
        while t > self.cur[0]:
            self.on_close(tuple(self.cur))
            c = self.cur[4]
            nt = self.cur[0] + self.ms
            if t - nt > 3600_000:  # long gap: jump
                nt = t
            self.cur = [nt, c, c, c, c, 0.0, 0.0, 0.0, 0]

    def mid(self, ts: int, px: float) -> None:
        self._roll(ts, px)
        b = self.cur
        b[2] = max(b[2], px)
        b[3] = min(b[3], px)
        b[4] = px

    def trade(self, ts: int, px: float, notional: float, side: int) -> None:
        self._roll(ts, px)
        b = self.cur
        b[5] += notional
        if side > 0:
            b[6] += notional
        else:
            b[7] += notional
        b[8] += 1

    def tick(self, ts: int) -> None:
        if self.cur is not None:
            self._roll(ts, self.cur[4])
