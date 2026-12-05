"""Scalar polynomial optimization in signed logarithmic coordinates.

The default Adam recurrence is uncorrected, with moments initialized from
the first gradient and epsilon=0. Bias correction and epsilon are optional.
All logarithms in the numerical engine are natural logarithms.
"""
from dataclasses import dataclass
import math

import numpy as np
from numba import njit

COLUMNS = ("iteration", "log_loss", "log_abs_x", "sign_x", "log_abs_g",
           "log_abs_m", "log_v", "log_coupling", "effective_step")
NEG_INF = -math.inf


@njit(cache=True)
def _logadd(a, b):
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    return max(a, b) + math.log1p(math.exp(min(a, b) - max(a, b)))


@njit(cache=True)
def signed_add(a, sa, b, sb):
    """Add two signed log-magnitude numbers without underflow."""
    if sa == 0:
        return b, sb
    if sb == 0:
        return a, sa
    if sa == sb:
        return _logadd(a, b), sa
    if a == b:
        return NEG_INF, 0
    if a < b:
        return b + math.log(-math.expm1(a - b)), sb
    return a + math.log(-math.expm1(b - a)), sa


@njit(cache=True)
def _simulate(k, eta, b1, b2, x0, steps, method, eps, bias, record):
    x = math.log(abs(x0))
    sx = 1 if x0 > 0 else -1
    m = (k - 1) * x if method == 0 and not bias else NEG_INF
    sm = sx if method == 0 and not bias else 0
    v = 2 * (k - 1) * x if not bias and method == 0 else NEG_INF
    le = math.log(eta)
    l1 = math.log(b1) if b1 > 0 else NEG_INF
    l2 = math.log(b2) if b2 > 0 else NEG_INF
    l1c, l2c = math.log1p(-b1), math.log1p(-b2)
    log_eps = math.log(eps) if eps > 0 else NEG_INF
    rows = np.empty((steps + 1 if record else 1, 9), dtype=np.float64)
    best, max_ratio = math.inf, NEG_INF
    increasing = 0
    for t in range(steps + 1):
        g = (k - 1) * x
        loss = k * x - math.log(k)
        if method == 0:
            m, sm = signed_add(m + l1, sm if b1 else 0, g + l1c, sx)
            v = _logadd(v + l2, 2 * g + l2c)
        elif method == 1:
            m, sm = g, sx
        else:
            m, sm = signed_add(m + l1, sm if b1 else 0, g, sx)
        ratio = v - 2 * g if method == 0 and sx != 0 else math.nan
        mh, vh = m, v
        if bias and method == 0:
            mh -= math.log1p(-(b1 ** (t + 1)))
            vh -= math.log1p(-(b2 ** (t + 1)))
        denom = _logadd(vh / 2, log_eps) if method == 0 else 0.
        delta = NEG_INF if sm == 0 else le + mh - denom
        u = sm * sx * math.exp(delta - x) if sx != 0 else math.nan
        best = min(best, loss)
        if math.isfinite(ratio):
            max_ratio = max(max_ratio, ratio)
        if t < steps and (u < 0 or u > 2):
            increasing += 1
        i = t if record else 0
        rows[i, 0] = t
        rows[i, 1] = loss
        rows[i, 2] = x
        rows[i, 3] = sx
        rows[i, 4] = g
        rows[i, 5] = m
        rows[i, 6] = v
        rows[i, 7] = ratio
        rows[i, 8] = u
        if t < steps:
            x, sx = signed_add(x, sx, delta, -sm)
    return rows, best, max_ratio, increasing


@dataclass(frozen=True)
class Run:
    rows: np.ndarray
    min_log_loss: float
    max_log_coupling: float
    increasing_steps: int

    def column(self, name: str) -> np.ndarray:
        return self.rows[:, COLUMNS.index(name)]

    @property
    def final_log_loss(self) -> float:
        return float(self.rows[-1, 1])


def simulate(*, k: int = 4, eta: float = .001, b1: float = .9,
             b2: float = .93, x0: float = 1., steps: int = 6000,
             method: str = "adam", eps: float = 0., bias: bool = False,
             record: bool = True) -> Run:
    """Run exactly steps updates on L(x)=x**k/k; include iteration zero."""
    methods = {"adam": 0, "gd": 1, "momentum": 2}
    if (not isinstance(k, int) or k < 2 or k % 2
            or not isinstance(steps, int) or steps < 1
            or not all(math.isfinite(z) for z in (eta, b1, b2, x0, eps))
            or eta <= 0 or not 0 <= b1 < 1 or not 0 <= b2 < 1
            or x0 == 0 or eps < 0 or method not in methods):
        raise ValueError("Invalid optimizer configuration")
    return Run(*_simulate(k, eta, b1, b2, x0, steps, methods[method],
                          eps, bias, record))


@dataclass(frozen=True)
class Theory:
    exists: bool
    stable: bool
    rate: float
    lower: float
    upper: float


def theory(k: int, b1: float, b2: float) -> Theory:
    """Fixed-point existence, local stability, and natural-log loss slope."""
    if k <= 2 or k % 2 or not (0 <= b1 < 1 and 0 <= b2 < 1):
        raise ValueError("Theory requires even k > 2 and valid betas")
    if b2 == 0:
        return Theory(False, False, math.nan, math.nan, math.nan)
    exists = b1 < b2 ** ((k - 1) / (2 * (k - 2)))
    upper = b2 ** (k / (2 * (k - 2)))
    r = b2 ** (1 / (2 * (k - 2)))
    lower = ((k - 2) / r - k) / ((k - (k - 2) * r) / upper)
    rate = k * math.log(b2) / (2 * (k - 2))
    return Theory(exists, exists and lower < b1 < upper, rate, lower, upper)


def slope(run: Run, lo: int, hi: int, key: str = "log_loss") -> float:
    t, y = run.column("iteration"), run.column(key)
    keep = (t >= lo) & (t <= hi) & np.isfinite(y)
    if np.count_nonzero(keep) < 2:
        raise ValueError("At least two finite observations are required")
    t, y = t[keep], y[keep]
    t = t - t.mean()
    return float(np.dot(t, y - y.mean()) / np.dot(t, t))
