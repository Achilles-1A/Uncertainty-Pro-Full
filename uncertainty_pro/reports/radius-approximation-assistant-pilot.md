# Radius uncertainty: assistant-run computational pilot

Status: exploratory, AI-assisted work. The assistant designed and ran this comparison; it is not an experiment personally performed by Aquiles, physical measurement, independent validation, or clinical evidence. No claim is made that the full software is scientifically validated.

## Question and assumptions

For the mathematical model A = πR², how does first-order propagated standard uncertainty compare with the exact standard deviation and a Monte Carlo estimate as radius uncertainty increases? R is assumed normally distributed with mean μ = 2 and standard deviation σ. This normal model assigns some probability to negative radii and may be physically unsuitable, particularly at higher σ. No actual object was measured.

The exact normal-model mean is π(μ² + σ²); its exact standard deviation is π√(4μ²σ² + 2σ⁴). First-order propagation estimates standard uncertainty as 2π|μ|σ, evaluated at μ. The nominal value πμ² is not the expected area when σ > 0.

## Reproduction

From the repository root, run this command for each σ in 0.2, 1.0, 2.0, 4.0 and each seed in 1, 42, 99, substituting the values:

```sh
python -m uncertainty_pro advanced 'pi*r**2' --var 'r=2+/-0.2' --monte-carlo 10000 --seed 42 --json
```

Alternatively, reproduce all 12 comparisons and exact normal-model benchmarks as JSON with:

```sh
python -m uncertainty_pro.reports.radius_pilot
```

The script was written by the assistant and accepts `--samples` and `--seeds`; it prints results rather than writing over files. Each default run uses 10,000 draws. The implementation reports sample standard deviation; simulations fluctuate with seed. Values below are rounded for display. Python and local implementation versions can affect reproductions.

## Results

| σ/μ | σ | Analytic mean | Exact SD | First-order SD | Underestimate vs exact | P(R < 0) | Simulated mean / SD, seed 1 | Seed 42 | Seed 99 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10% | 0.2 | 12.692 | 2.520 | 2.513 | 0.25% | 0.000% | 12.698 / 2.500 | 12.662 / 2.518 | 12.714 / 2.527 |
| 50% | 1.0 | 15.708 | 13.329 | 12.566 | 5.72% | 2.275% | 15.698 / 13.205 | 15.558 / 13.290 | 15.824 / 13.475 |
| 100% | 2.0 | 25.133 | 30.781 | 25.133 | 18.35% | 15.866% | 25.015 / 30.362 | 24.828 / 30.615 | 25.375 / 31.350 |
| 200% | 4.0 | 62.832 | 87.062 | 50.265 | 42.26% | 30.854% | 62.207 / 85.249 | 62.204 / 86.377 | 63.357 / 89.095 |

## Interpretation and limits

- In this specific model, first-order propagation underestimates the exact standard deviation, increasingly so as σ/μ grows. That does not establish the direction of error for other functions or input distributions.
- The growing negative-radius probability is a warning that the normal model can become unrealistic; these larger-σ rows are mathematical stress tests, not realistic radius measurements. A different input distribution would change the exact benchmark and require a different simulation.
- Agreement with this analytic benchmark checks one modeled case and the observed runs; it does not demonstrate general correctness, real-world calibration, clinical validity, or the validity of the input assumptions.
- This comparison was generated using the full Uncertainty Pro edition in this repository, which contains substantial assistant-generated work.

## Test status

The test suite was run separately: `python -m pytest uncertainty_pro/ -q` reported 67 passed and 15 subtests passed in the final check before publication. Tests cover selected behavior and are not scientific validation.

## Next human review

A useful review is to reproduce a row, explain why R² curves rather than changes at a constant rate, and check the normal-input assumption. No activity, independent authorship, or outside review is claimed until it actually occurs.
