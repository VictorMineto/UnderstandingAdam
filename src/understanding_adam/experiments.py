"""Deterministic CPU experiments and machine-readable outputs."""
import csv
import json
import math
from pathlib import Path

import numpy as np

from .dynamics import COLUMNS, simulate, slope, theory

LN10 = math.log(10.)
METHODS = ("gd", "momentum", "adam")
REGIMES = (.91, .895, .8)
EPSILONS = (0., 1e-16, 1e-8)
LANDSCAPES = ("Quadratic", "Axis-aligned mixed", "Rotated mixed", "Rotated quartic")


def write_csv(path, headers, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def grid(k: int, n: int, steps: int):
    """Sweep beta1 and beta2. Theoretical local stability is not a global label."""
    betas = np.linspace(.03, .99, n)
    for b1 in betas:
        for b2 in betas:
            p = theory(k, b1, b2)
            a = simulate(k=k, b1=b1, b2=b2, steps=steps, record=False)
            yield (k, b1, b2, int(p.stable), int(p.exists),
                   a.min_log_loss / LN10, a.final_log_loss / LN10,
                   a.max_log_coupling / LN10, a.column("log_coupling")[-1] / LN10)


GRID_COLUMNS = ("k", "beta1", "beta2", "local_stable", "fixed_point_exists",
                "min_log10_loss", "final_log10_loss", "max_log10_coupling",
                "final_log10_coupling")


def objective(kind, x, y):
    """Return analytic objective and both gradient components; accepts arrays."""
    u, v = x - y, x + y
    if kind == 0:
        return (x*x + y*y)/2, x, y
    if kind == 1:
        return x*x/4 + y**4/16, x/2, y**3/4
    if kind == 2:
        return u*u/4 + v**4/16, u/2 + v**3/4, -u/2 + v**3/4
    if kind == 3:
        return (u**4 + v**4)/16, (u**3 + v**3)/4, (-u**3 + v**3)/4
    raise ValueError("Unknown landscape")


def mixed_trajectory(kind, method, steps=4000):
    """Direct double precision 2D experiment, with epsilon=1e-30 for Adam."""
    x = np.array([.8, 1.1])
    m = np.zeros(2)
    v = np.zeros(2)
    rows = np.empty((steps + 1, 4))
    for t in range(steps + 1):
        loss, gx, gy = objective(kind, *x)
        g = np.array([gx, gy])
        rows[t] = t, *x, np.log10(max(loss, np.finfo(float).tiny))
        if t == steps:
            break
        if method == "adam":
            if t == 0:
                m, v = g.copy(), g*g
            m = .9*m + .1*g
            v = .93*v + .07*g*g
            x -= .001*m/(np.sqrt(v) + 1e-30)
        elif method == "momentum":
            m = .9*m + g
            x -= .001*m
        elif method == "gd":
            x -= .001*g
        else:
            raise ValueError("Unknown optimizer")
    return rows


def bifurcation(gamma_max=16., samples=800):
    """Iterate u_next = gamma*u*(1-u)^2 and flag trajectories leaving [0,2]."""
    points, escaped = [], []
    for gamma in np.linspace(1., gamma_max, samples):
        u, tail = .001, []
        for t in range(650):
            u = gamma*u*(1-u)**2
            if not math.isfinite(u) or u > 2:
                escaped.append(gamma)
                break
            if t >= 600:
                tail.append((gamma, u))
        else:
            points.extend(tail)
    return np.asarray(points).reshape(-1, 2), np.asarray(escaped)


def run_experiments(root: Path, profile: str = "standard"):
    """Generate all data and figures, without modifying historical snapshots."""
    from . import plotting as p
    if profile not in ("smoke", "standard", "full"):
        raise ValueError("Unknown experiment profile")
    results, figures = root / "results", root / "figures"
    results.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    summary = {"engine": "Python / Numba float64", "profile": profile,
               "rates": [], "regimes": [], "epsilon": [], "phase": []}
    rates = {k: simulate(k=k) for k in (4, 6, 8)}
    for k, a in rates.items():
        predicted = theory(k, .9, .93).rate
        measured = slope(a, 4000, 6000)
        summary["rates"].append(dict(k=k, predicted=predicted, observed=measured,
                                     relative_error=abs(measured/predicted-1)))
    p.rates(rates, figures)
    comparisons = {(k, m): simulate(k=k, method=m, b2=.99)
                   for k in (2, 4) for m in METHODS}
    p.convergence(comparisons, figures)
    regimes = {b: simulate(b2=b) for b in REGIMES}
    for b, a in regimes.items():
        summary["regimes"].append(dict(beta2=b, local_stable=theory(4,.9,b).stable,
             min_log10_loss=a.min_log_loss/LN10, final_log10_loss=a.final_log_loss/LN10,
             max_log10_coupling=a.max_log_coupling/LN10, increasing_steps=a.increasing_steps))
    write_csv(results/"regimes.csv", ("beta2", *COLUMNS),
              ([b, *row] for b, a in regimes.items() for row in a.rows))
    p.regimes(regimes, figures)
    eps_runs = {e: simulate(eps=e) for e in EPSILONS}
    for e, a in eps_runs.items():
        summary["epsilon"].append(dict(epsilon=e, final_log10_loss=a.final_log_loss/LN10,
                                        late_slope=slope(a,4000,6000)))
    p.epsilon(eps_runs, figures)
    if profile == "smoke":
        sweeps = (("phase", 5, 200), ("horizon", 5, 400))
    elif profile == "full":
        sweeps = (("phase", 31, 10000), ("horizon", 50, 100000))
    else:
        sweeps = (("phase", 31, 10000), ("horizon", 21, 100000))
    for label, n, steps in sweeps:
        for k in (4, 6):
            rows = np.array(list(grid(k, n, steps)))
            write_csv(results/f"{label}_k{k}.csv", GRID_COLUMNS, rows)
            stable, deep = rows[:,3].astype(bool), rows[:,6] < -40
            summary["phase"].append(dict(label=label,k=k,n=n,steps=steps,
                total=len(rows),stable=int(stable.sum()),stable_deep=int((stable & deep).sum()),
                other_deep=int((~stable & deep).sum()),nonfinite=int((~np.isfinite(rows[:,6])).sum())))
            p.phase(rows, n, steps, k, label, figures)
    for max_gamma, samples, name in ((7.,500,"bifurcation"),(16.,800,"bifurcation_extended")):
        points, escaped = bifurcation(max_gamma, samples)
        write_csv(results/f"{name}.csv", ("gamma","u"), points)
        write_csv(results/f"{name}_escaped.csv", ("gamma",), ((x,) for x in escaped))
        p.bifurcation(points, escaped, max_gamma, name, figures)
    trajectories = {(k,m):mixed_trajectory(k,m) for k in range(4) for m in METHODS}
    write_csv(results/"mixed.csv", ("landscape","method","iteration","x","y","log10_loss"),
              ([k,m,*r] for (k,m), a in trajectories.items() for r in a))
    p.mixed(trajectories, figures)
    p.trajectories(trajectories, figures)
    write_json(results/"summary.json", summary)
    return summary
