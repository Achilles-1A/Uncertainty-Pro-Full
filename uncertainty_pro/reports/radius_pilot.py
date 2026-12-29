"""Reproduce an assistant-designed normal-radius stress test (not measurements).

Run from the repository root: python -m uncertainty_pro.reports.radius_pilot
The model allows negative radii and can be physically inappropriate. The
first-order and Monte Carlo tools are educational, not independently validated.
"""
import argparse
import json
import math

from uncertainty_pro.expressions import Measurement, monte_carlo, propagate


def compare(mu: float, sigma: float, samples: int, seeds: list[int]) -> dict:
    """Compare exact normal-model moments, first-order propagation and draws."""
    if not math.isfinite(mu) or mu <= 0 or not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("mu and sigma must be positive and finite")
    if not seeds:
        raise ValueError("provide at least one seed")
    measurements = {"r": Measurement(mu, sigma)}
    exact_mean = math.pi * (mu * mu + sigma * sigma)
    exact_sd = math.pi * math.hypot(2 * mu * sigma, math.sqrt(2) * sigma * sigma)
    linear = propagate("pi*r**2", measurements)
    values = [exact_mean, exact_sd]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("normal-model moments exceed floating-point range")
    simulations = []
    for seed in seeds:
        sim = monte_carlo("pi*r**2", measurements, samples=samples, seed=seed)
        simulations.append({"seed": seed, "mean": sim["mean"],
                            "standard_deviation": sim["standard_deviation"]})
    return {
        "mu": mu,
        "sigma": sigma,
        "sigma_over_mu": sigma / mu,
        "negative_radius_probability": .5 * math.erfc(mu / (sigma * math.sqrt(2))),
        "exact_mean": exact_mean,
        "exact_standard_deviation": exact_sd,
        "first_order_standard_uncertainty": linear["standard_uncertainty"],
        "first_order_underestimate_fraction": 1 - linear["standard_uncertainty"] / exact_sd,
        "samples_per_seed": samples,
        "simulations": simulations,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10000, help="draws per seed (100–100000)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 42, 99])
    args = parser.parse_args()
    try:
        rows = [compare(2.0, sigma, args.samples, args.seeds) for sigma in (.2, 1., 2., 4.)]
        print(json.dumps({"status": "assistant-designed computational stress test, not measurements",
                          "assumptions": "independent normal radius; negative values allowed",
                          "results": rows}, indent=2, allow_nan=False))
    except (ValueError, OverflowError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    main()
