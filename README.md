# Uncertainty Pro

Uncertainty Pro explores how uncertainty in measurements affects calculations. It keeps the original two-input calculator from [Achilles-1A/Uncertainty-Pro](https://github.com/Achilles-1A/Uncertainty-Pro) and adds an expression calculator, correlations, an experimental Monte Carlo comparison, and an optional local browser interface.

**Educational and exploratory use only.** First-order results are approximations to *standard uncertainty*, not confidence intervals or guarantees. Neither the software nor the simulation has been independently validated for clinical, safety-critical, or other consequential decisions. The existence of tests does not establish fitness for those uses.

## Quick start

Python 3.10 or later; no third-party runtime dependencies. From the **repository root** (the folder that contains `uncertainty_pro/`):

```bash
# Basic interface; omit arguments for interactive prompts
python -m uncertainty_pro basic --a '10.5 +/- 0.2' --b '2.0 +/- 0.1' --op '*'

# Expression interface
python -m uncertainty_pro advanced 'x*y' \
  --var 'x=10.5+/-0.2' --var 'y=2.0+/-0.1'

# Reuse a name for the same measurement
python -m uncertainty_pro advanced 'x-x' --var 'x=10+/-0.5'

# Correlation 0.5; other unspecified pairs are zero
python -m uncertainty_pro advanced 'x-y' \
  --var 'x=5+/-2' --var 'y=8+/-3' --corr 'x,y=0.5' --json

# Nonlinearity demonstration: first-order uncertainty is zero at x=0
python -m uncertainty_pro advanced 'x*x' --var 'x=0+/-1' \
  --monte-carlo 10000 --seed 42

# Local browser UI: opens a browser at 127.0.0.1 on this machine
python -m uncertainty_pro.web
```

Stop the browser server with Ctrl+C. It binds only to the local machine, runs no cloud service, and does not save calculation history. It is intended for a **trusted single-user machine**, not public deployment or use across a network; a browser on a different machine cannot reach it. The browser interface limits simulation to 5,000 draws to keep interactions responsive; the command line supports 100–100,000. Closing the page does not stop the server.

The direct commands `python uncertainty_pro/project.py ...` and `python uncertainty_pro/expressions.py ...` also work. To install from the repository root, run `python -m pip install ./uncertainty_pro`; the `uncertainty-pro` command then accepts the same `basic` and `advanced` modes. Installing build requirements may require internet access. Run `python -m uncertainty_pro --help`, or add `--help` after a mode, for options.

For the product example, the nominal value is 21 and the first-order standard uncertainty is approximately 1.12361. For correlated subtraction the variance is `2² + 3² - 2(0.5)(2)(3) = 7`.

## Expressions and assumptions

Supported: numerical constants; named variables; parentheses; unary `+`/`-`; `+`, `-`, `*`, `/`, `**`; `sin`, `cos`, `tan`, `exp`, `log` (natural logarithm), `sqrt`; constants `pi` and `e`. Trigonometric arguments are **radians**. Measurements use `NAME=value+/-uncertainty`, `NAME=value ± uncertainty`, or `NAME=value uncertainty`. Quote shell arguments. Give each variable exactly once, including exact variables with zero uncertainty; variable names cannot shadow functions or constants. Use the same name for repeated use of the same measurement. Expression syntax is restricted using an AST, not `eval`; length, complexity, and variable count are bounded.

The first-order result evaluates the model `f` and gradient `g` at the nominal inputs, then computes variance `gᵀ C g` with `Cᵢⱼ = correlationᵢⱼ × uncertaintyᵢ × uncertaintyⱼ`. The result's standard uncertainty is the square root of that variance. Unspecified correlations are assumed zero, which does not establish independence. The correlation matrix must be positive semidefinite; the numerical check uses tolerance `1e-12`. JSON includes derivatives, diagonal variance contributions, signed covariance contributions, and warnings. Covariance terms can be negative and are not independent percentage allocations.

When any uncertain input has zero local sensitivity, the tool warns that nonlinearity or cancellation can make a first-order result misleading. This is a useful warning, **not a complete test** of whether the approximation is adequate. Formatting uses half-even rounding, normally one or two significant figures for uncertainty (or `--sig 1` through `--sig 15`). If rounding carries the uncertainty into the next decimal place, the nominal value is rounded to that new place. For example, `2.39 ± 0.999` at one significant figure displays as `2 ± 1`. Formatting may switch to scientific notation at extreme magnitudes. Use raw values for subsequent calculations; formatted output cannot create precision.

## Experimental simulation

`--monte-carlo N` draws independent normal inputs with the specified means and standard uncertainties. `--seed` defaults to 0 for reproducibility within the implementation. It reports the sample mean, sample standard deviation, and empirical 2.5th and 97.5th percentiles (linearly interpolated). These are a comparison under a **chosen probabilistic model**, not a guarantee, a confidence interval for the mean, or a replacement for model validation. Simulation results vary with sample count and seed, particularly in the tails.

Correlation options are rejected with simulation; uncorrelated does not always mean independent. Normal distributions may give physically impossible values, especially for positive-only quantities. If any draw is outside the function's real domain or numeric range, the calculation stops; invalid samples are never silently discarded. The nominal first-order computation must also be valid before simulation can run. The simulation is exploratory, not a claim of compliance with the [GUM Monte Carlo supplement](https://www.bipm.org/documents/20126/2071204/JCGM_101_2008_E.pdf).

## Limits and numerical caveats

- First-order propagation can be inaccurate for nonlinear models, large uncertainties, boundaries, and stationary points. Some undefined derivatives cause rejection even if a function value exists at the nominal point.
- Supply standard uncertainties in the same units as their corresponding inputs. No units, dimensional analysis, model error, or measurement bias are inferred.
- Floating-point precision and range are finite. Tiny nonzero literals such as `1e-999` in an expression are rejected if they would be silently parsed as zero; some other extreme inputs are also rejected. Rescaling units may help. Underflow, cancellation, ill-conditioning, and other numerical error are **not comprehensively detected**. Check critical results independently.
- `sqrt` at a variable's nominal zero and variable powers with nonpositive bases can be rejected where derivatives are undefined or conservatively restricted. The local simulation evaluates sample values without requiring derivatives at each sampled point, but still requires a valid nominal first-order computation.
- The browser's controls and local-only binding reduce accidental exposure but are not a security audit. Don't use it for sensitive data on an untrusted machine.

## Python API

```python
from uncertainty_pro.expressions import Measurement, propagate, monte_carlo

inputs = {'x': Measurement(10.5, .2), 'y': Measurement(2, .1)}
result = propagate('x*y', inputs, {('x', 'y'): .3})
print(result['value'], result['standard_uncertainty'], result['gradient'])
comparison = monte_carlo('x*y', inputs, samples=10000, seed=42)  # independent inputs only
```

## Tests

From the repository root, install pytest (`python -m pip install pytest`) and run:

```bash
python -m pytest uncertainty_pro/ -q
python -m unittest uncertainty_pro.test_expressions -v
```

Tests include analytic propagation, correlations, finite-difference derivatives, domain and unsafe-syntax rejection, simulation checks against known normal and squared-normal moments, seeded reproducibility, CLI behavior, local HTTP requests and several numeric extremes. They do not exhaust all models, browser environments or possible floating-point failures.

## Provenance and development

- `uncertainty_pro/project-original.py` and `uncertainty_pro/README-original.md` are the original calculator and its documentation, preserved from [Achilles-1A/Uncertainty-Pro](https://github.com/Achilles-1A/Uncertainty-Pro) at commit `cb5355f79be321e7730886b3ef96c6e428d9532a`.
- The expression calculator, correlations, simulation, browser interface, and tests were developed by the repository owner. AI tools were used to help finish the implementation and to explain how to extend the ideas. The git history records the changes.
- `uncertainty_pro/reports/` contains an exploratory pilot. It is AI-assisted and is not a physical experiment or validation study. See `uncertainty_pro/reports/radius-approximation-assistant-pilot.md`.

## License

MIT. See [LICENSE](LICENSE).
