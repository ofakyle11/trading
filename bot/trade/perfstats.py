"""Pure statistics for the PerformanceAnalyst (spec 9.7). No I/O, pure Python.

Accuracy notes
- ``phi`` uses math.erf (double precision).
- ``inv_phi`` is Acklam's rational approximation (relative error < 1.2e-9).
- ``t_quantile`` uses the Cornish-Fisher (Hill 1970) expansion of the Student-t
  quantile around the normal quantile, 4 correction terms. For the 0.975 point the
  absolute error is < 2e-4 for df >= 5 and < 0.02 for df 2-4; we never compute a
  CI below n_eff 10, so the error is irrelevant in use.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

SQRT2 = math.sqrt(2.0)


# ------------------------------------------------------------------ distributions
def phi(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(x / SQRT2))


_A = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
_B = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01)
_C = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
_D = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00)


def inv_phi(p: float) -> float:
    """Inverse standard normal CDF (Acklam)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    lo = 0.02425
    if p < lo:
        q = math.sqrt(-2 * math.log(p))
        return (((((_C[0]*q+_C[1])*q+_C[2])*q+_C[3])*q+_C[4])*q+_C[5]) / \
               ((((_D[0]*q+_D[1])*q+_D[2])*q+_D[3])*q+1)
    if p > 1 - lo:
        return -inv_phi(1 - p)
    q = p - 0.5
    r = q * q
    return (((((_A[0]*r+_A[1])*r+_A[2])*r+_A[3])*r+_A[4])*r+_A[5])*q / \
           (((((_B[0]*r+_B[1])*r+_B[2])*r+_B[3])*r+_B[4])*r+1)


def t_quantile(p: float, df: float) -> float:
    """Student-t quantile via Cornish-Fisher expansion (see module docstring)."""
    z = inv_phi(p)
    if df <= 0 or math.isinf(df):
        return z
    z2 = z * z
    g1 = (z2 + 1) * z / 4
    g2 = ((5 * z2 + 16) * z2 + 3) * z / 96
    g3 = (((3 * z2 + 19) * z2 + 17) * z2 - 15) * z / 384
    g4 = ((((79 * z2 + 776) * z2 + 1482) * z2 - 1920) * z2 - 945) * z / 92160
    return z + g1 / df + g2 / df ** 2 + g3 / df ** 3 + g4 / df ** 4


# ------------------------------------------------------------------ weighted stats
@dataclass(slots=True)
class WStats:
    n: float          # sum of weights (decayed, share-weighted count)
    n_eff: float      # Kish effective sample size
    mean: float
    sd: float

    def ci(self, level: float = 0.95, min_n_eff: float = 10.0):
        return mean_ci(self.mean, self.sd, self.n_eff, level, min_n_eff)


def weighted_stats(values: Sequence[float], weights: Sequence[float] | None = None) -> WStats:
    if weights is None:
        weights = [1.0] * len(values)
    sw = sum(weights)
    if sw <= 0 or not values:
        return WStats(0.0, 0.0, 0.0, 0.0)
    sw2 = sum(w * w for w in weights)
    n_eff = sw * sw / sw2 if sw2 > 0 else 0.0
    m = sum(w * x for w, x in zip(weights, values)) / sw
    var_b = sum(w * (x - m) ** 2 for w, x in zip(weights, values)) / sw
    var = var_b * n_eff / (n_eff - 1) if n_eff > 1 else 0.0
    return WStats(sw, n_eff, m, math.sqrt(max(var, 0.0)))


def mean_ci(mean: float, sd: float, n_eff: float, level: float = 0.95,
            min_n_eff: float = 10.0) -> tuple[float, float] | None:
    """t-based CI of the mean; None below ``min_n_eff``."""
    if n_eff < min_n_eff or n_eff <= 1:
        return None
    t = t_quantile(0.5 + level / 2, n_eff - 1)
    h = t * sd / math.sqrt(n_eff)
    return (mean - h, mean + h)


def median(xs: Iterable[float]) -> float:
    s = sorted(xs)
    if not s:
        return 0.0
    k = len(s) // 2
    return s[k] if len(s) % 2 else 0.5 * (s[k - 1] + s[k])


# ------------------------------------------------------------------ posterior / weights
def posterior(n: float, m: float, s: float, mu0: float = 0.0, n0: float = 50.0,
              s_floor: float = 8.0) -> tuple[float, float, float]:
    """Skeptical-prior posterior of the mean edge: returns (mu, tau, P(mu > 0))."""
    s = max(s, s_floor)
    mu = (n * m + n0 * mu0) / (n + n0)
    tau = s / math.sqrt(n + n0)
    return mu, tau, phi(mu / tau)


def family_prior(n: float, m: float, pool: float = 0.5, clamp_bps: float = 1.0,
                 n0: float = 50.0) -> float:
    """mu0 for a strategy = pool * family posterior mean (prior 0), clamped."""
    mu_f = (n * m) / (n + n0) if n + n0 > 0 else 0.0
    return max(-clamp_bps, min(clamp_bps, pool * mu_f))


def weight_target(p_pos: float) -> float:
    return 0.25 + 1.5 * p_pos


def weight_step(w: float, w_star: float, gain: float = 0.3, max_step: float = 0.10,
                dead_band: float = 0.05) -> float:
    if abs(w_star - w) < dead_band:
        return 0.0
    return max(-max_step, min(max_step, gain * (w_star - w)))


def apply_turnover_cap(steps: Mapping[str, float], cap: float = 0.6) -> dict[str, float]:
    tot = sum(abs(v) for v in steps.values())
    if tot <= cap or tot <= 0:
        return dict(steps)
    k = cap / tot
    return {s: v * k for s, v in steps.items()}


# ------------------------------------------------------------------ tests / benching
def one_sided_p(m: float, s: float, n: float, s_floor: float = 8.0) -> float:
    """p-value of H0 'mean >= 0' against 'mean < 0' (small when clearly negative)."""
    if n <= 1:
        return 1.0
    return phi(m / (max(s, s_floor) / math.sqrt(n)))


def benjamini_hochberg(pvals: Mapping[str, float], q: float = 0.10) -> set[str]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    k_max = 0
    for i, (_, p) in enumerate(items, 1):
        if p <= q * i / m:
            k_max = i
    return {k for k, _ in items[:k_max]}


def split_half(values: Sequence[float], weights: Sequence[float] | None = None) -> tuple[float, float]:
    """Means of the first and second half (by weight) of a time-ordered sample."""
    if weights is None:
        weights = [1.0] * len(values)
    tot = sum(weights)
    acc, h1v, h1w, h2v, h2w = 0.0, 0.0, 0.0, 0.0, 0.0
    for x, w in zip(values, weights):
        if acc + w / 2 <= tot / 2:
            h1v += w * x
            h1w += w
        else:
            h2v += w * x
            h2w += w
        acc += w
    return (h1v / h1w if h1w else 0.0, h2v / h2w if h2w else 0.0)


@dataclass(slots=True)
class BenchInput:
    n: float
    mean: float
    sd: float
    half1: float
    half2: float


def bench_decide(stats: Mapping[str, BenchInput], already_benched: int = 0, *,
                 min_n: float = 40, p_pos_max: float = 0.10, bh_q: float = 0.10,
                 max_benched: int = 6, mu0: Mapping[str, float] | None = None,
                 n0: float = 50, s_floor: float = 8.0) -> tuple[list[str], list[str]]:
    """Return (to_bench, refused_by_cap). BH runs across every strategy with n >= min_n."""
    mu0 = mu0 or {}
    tested = {k: v for k, v in stats.items() if v.n >= min_n}
    pv = {k: one_sided_p(v.mean, v.sd, v.n, s_floor) for k, v in tested.items()}
    passed = benjamini_hochberg(pv, bh_q) if pv else set()
    cands = []
    for k in passed:
        v = tested[k]
        _, _, p_pos = posterior(v.n, v.mean, v.sd, mu0.get(k, 0.0), n0, s_floor)
        if p_pos < p_pos_max and v.half1 < 0 and v.half2 < 0:
            cands.append(k)
    cands.sort(key=lambda k: pv[k])
    room = max(0, max_benched - already_benched)
    return cands[:room], cands[room:]


# ------------------------------------------------------------------ attribution
def attribute(rt) -> list[dict]:
    """Fractional credit of a round trip to its contributing strategies.

    Shares are renormalised to sum 1. Each row carries ``share`` (the sample weight),
    ``credit_bps = share * net_bps``, and the solo / pivotal flags.
    """
    cons = list(getattr(rt, "contributions", ()) or ())
    tot = sum(max(c.share, 0.0) for c in cons)
    if not cons or tot <= 0:
        return []
    rows = []
    for c in cons:
        sh = max(c.share, 0.0) / tot
        rows.append({"strategy": c.strategy, "family": c.family, "share": sh,
                     "net_bps": rt.net_bps, "credit_bps": sh * rt.net_bps,
                     "solo": sh >= 0.6, "pivotal": bool(c.pivotal)})
    return rows


def solo_view(rows: Iterable[dict], strategy: str) -> list[float]:
    return [r["net_bps"] for r in rows if r["strategy"] == strategy and r["solo"]]


def pivotal_view(rows: Iterable[dict], strategy: str) -> list[float]:
    return [r["net_bps"] for r in rows if r["strategy"] == strategy and r["pivotal"]]


# ------------------------------------------------------------------ signal markouts
def signal_markout_bps(side: int, ref_px: float, px: float) -> float:
    return side * (px - ref_px) / ref_px * 1e4 if ref_px > 0 else 0.0


def aggregate_markouts(records: Iterable[tuple[float, float]]) -> dict:
    """records: (claimed_bps, realised_bps) -> n, sums, mean realised, hit rate."""
    n, sc, sr, hits = 0, 0.0, 0.0, 0
    for c, r in records:
        n += 1
        sc += c
        sr += r
        hits += r > 0
    return {"n": n, "claimed_sum": sc, "realised_sum": sr,
            "claimed_mean": sc / n if n else 0.0, "realised_mean": sr / n if n else 0.0,
            "hit_rate": hits / n if n else 0.0}


def kappa_update(n: int, claimed_sum: float, realised_sum: float, current: float, *,
                 prior: float = 0.6, prior_n: float = 300, min_signals: int = 200,
                 max_step: float = 0.10, lo: float = 0.25, hi: float = 1.25
                 ) -> tuple[float | None, float | None, float]:
    """Returns (raw, shrunk, new_kappa). raw = realised/claimed."""
    if n < min_signals or claimed_sum <= 0:
        return None, None, current
    raw = realised_sum / claimed_sum
    shrunk = (n * raw + prior_n * prior) / (n + prior_n)
    target = max(lo, min(hi, shrunk))
    new = current + max(-max_step, min(max_step, target - current))
    return raw, shrunk, max(lo, min(hi, new))


# ------------------------------------------------------------------ group summary
def summarize(rows: Sequence[dict], weights: Sequence[float] | None = None) -> dict:
    """rows carry net_bps, gross_bps, fees_bps, funding_bps, mfe_bps, mae_bps."""
    if not rows:
        return {"n": 0}
    if weights is None:
        weights = [1.0] * len(rows)
    net = [r["net_bps"] for r in rows]
    ws = weighted_stats(net, weights)
    sw = ws.n or 1.0

    def wm(key: str) -> float:
        return sum(w * r.get(key, 0.0) for w, r in zip(weights, rows)) / sw

    mfe = wm("mfe_bps")
    out = {"n": round(ws.n, 2), "n_eff": round(ws.n_eff, 2), "mean": round(ws.mean, 3),
           "sd": round(ws.sd, 3), "median": round(median(net), 3),
           "win": round(sum(w for w, x in zip(weights, net) if x > 0) / sw, 3),
           "gross": round(wm("gross_bps"), 3), "fees": round(wm("fees_bps"), 3),
           "funding": round(wm("funding_bps"), 3), "mfe": round(mfe, 3), "mae": round(wm("mae_bps"), 3),
           "capture": round(wm("gross_bps") / mfe, 3) if mfe > 0 else None}
    ci = ws.ci()
    if ci:
        out["ci95"] = [round(ci[0], 3), round(ci[1], 3)]
    return out
