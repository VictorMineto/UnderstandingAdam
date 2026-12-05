# Understanding Adam

Independent numerical investigation of [Towards Understanding Adam Convergence on Highly Degenerate Polynomials](https://arxiv.org/abs/2603.09581), presented at ICML 2026 ([paper](https://proceedings.mlr.press/v306/bai26m.html)).

![Convergence regimes](figures/regimes.svg)

## Approach

For the polynomial objective $L(x)=x^k/k$ (even $k$), the implementation compares gradient descent, heavy-ball momentum and Adam. The main experiments use the uncorrected Adam recurrence with moments initialized at the first gradient:

$$m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\qquad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$$

$$x_{t+1}=x_t-\eta\frac{m_t}{\sqrt{v_t}+\epsilon}.$$

A signed logarithmic representation avoids floating-point underflow even when the loss drops below the usual double-precision range. Numba compiles the scalar recurrence; NumPy handles analysis and Matplotlib generates all figures.

## Experiments

| Study | Protocol |
|---|---|
| Convergence | GD, momentum and Adam on quadratic and quartic objectives |
| Theoretical rate | Degrees 4, 6 and 8; slope fitted over iterations 4,000–6,000 |
| Stability | Three representative beta2 values; moment/gradient decoupling |
| Phase diagrams | 31 × 31 grid, 10,000 updates; 21 × 21 grid, 100,000 updates (standard) |
| Bifurcation | Scalar effective-step map, fixed points and escape |
| Mixed curvature | Four analytic 2D landscapes and optimizer trajectories |
| Extension | Effect of a nonzero denominator epsilon |

### Convergence and theory

![Loss slope](figures/rates.svg)

### Stability and hyperparameters

![Quartic phase diagram](figures/phase_k4.svg)

![Bifurcation](figures/bifurcation_extended.svg)

### Optimization trajectories

![Two-dimensional trajectories](figures/trajectories.svg)

## Numerical reference

The committed figures and CSV/JSON outputs were regenerated independently with the Python pipeline using the standard profile. Numerical measurements and environment metadata are available in [results/summary.json](results/summary.json) and [results/environment.json](results/environment.json).

Reference natural-log slopes at beta1 = 0.9 and beta2 = 0.93:

| Degree | Predicted | Python measured |
|---:|---:|---:|
| 4 | -0.07257069 | -0.07257069 |
| 6 | -0.05442802 | -0.05442802 |
| 8 | -0.04838046 | -0.04838046 |

The long-horizon sweep covers 882 configurations; see the phase entries in the JSON summary for empirical counts. Local fixed-point stability is not a global convergence guarantee.

## Reproduce

Python 3.10–3.12 recommended. No GPU or external datasets required.

```bash
git clone https://github.com/VictorMineto/UnderstandingAdam.git
cd UnderstandingAdam
python -m venv .venv
# Activate the virtual environment before installing.
python -m pip install -e ".[dev]"
python -m pytest -q
python -m understanding_adam --profile standard
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. On Linux/macOS, use `source .venv/bin/activate`.

| Profile | Purpose |
|---|---|
| `smoke` | Small grids; exercises every experiment and plot |
| `standard` | Reproduces the previous sweep sizes and horizons |
| `full` | Denser 50 × 50 long-horizon sweep |

Use `--output PATH` to change the default output directory (`runs/`). Each run exports SVG figures, CSV tables and a JSON summary. CI exercises the smoke profile and publishes its output as a downloadable workflow artifact.

## Repository layout

```text
src/understanding_adam/
    dynamics.py       # Signed-log optimizer and local theory
    experiments.py    # Sweeps, objectives and numerical diagnostics
    plotting.py       # Matplotlib figures
    __main__.py       # CLI
tests/                # Numerical regression and end-to-end checks
figures/              # Python reference figures
results/              # Python reference data
runs/                 # Newly generated outputs (gitignored)
```

## Scope

This is an independent, reduced-scale reproduction of the central polynomial experiments, not a complete replication of the publication. The neural-network benchmarks (CIFAR-10 and GPT-2) are outside the current scope. Nonzero epsilon and bias correction are supported but alter the idealized recurrence. The two-dimensional objectives are independent illustrative experiments; the fixed-point formulas apply to the scalar polynomial setting.
