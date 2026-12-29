"""Regression and independent statistical checks for the full edition."""
import json
import math
from pathlib import Path
import subprocess
import sys

import pytest
from uncertainty_pro.project import format_result, parse_input, propagate_operation
from uncertainty_pro.expressions import Measurement, monte_carlo, propagate

CLI = Path(__file__).with_name("expressions.py")
LEGACY = Path(__file__).with_name("project.py")


@pytest.mark.parametrize("text", ["nan 1", "inf 2", "1 nan", "1e999 +/- 2", "2 +/- 1e999", "1 -0.1"])
def test_invalid_measurements(text):
    with pytest.raises(ValueError):
        parse_input(text)


@pytest.mark.parametrize("values", [(1, -1, 2, .1), (math.nan, 0, 2, 1), (1, 0, math.inf, 1)])
def test_direct_operations_validate_inputs(values):
    with pytest.raises(ValueError):
        propagate_operation(*values, "+")


def test_hypot_avoids_premature_square_overflow():
    value, uncertainty = propagate_operation(1, 1e200, 2, 1e200, "+")
    assert value == 3
    assert math.isclose(uncertainty, math.sqrt(2) * 1e200)


def test_partial_cli_arguments_error_without_prompt():
    result = subprocess.run([sys.executable, str(LEGACY), "--a", "1 +/- 0.1"], capture_output=True, text=True, timeout=3)
    assert result.returncode == 2
    assert "must be supplied together" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("sig", [0, -1, 16, True, 2.5])
def test_invalid_significant_figures_rejected_even_with_zero_error(sig):
    with pytest.raises(ValueError):
        format_result(1, 0, sig)


def test_format_boundaries():
    assert format_result(1.235, .12, 2) == "1.24 ± 0.12"
    assert format_result(1234, 125, 2) == "1230 ± 120"
    assert "e-" in format_result(1, 1e-200)
    assert len(format_result(1, 1e-200)) < 80


@pytest.mark.parametrize("value,error,sig,expected", [
    (2.39, .999, 1, "2 ± 1"),
    (123.4, 9.99, 1, "120 ± 10"),
    (1.234, .0999, 1, "1.2 ± 0.1"),
    (12.36, .999, 2, "12.4 ± 1.0"),
    (12.36, .987, 2, "12.36 ± 0.99"),
])
def test_rounding_carry_uses_rounded_uncertainty_place(value, error, sig, expected):
    assert format_result(value, error, sig) == expected


@pytest.mark.parametrize("expression", ["1e-999*x", "-1e-999*x", "(1e-324)*x"])
def test_underflowing_expression_literals_are_rejected(expression):
    with pytest.raises(ValueError, match="underflow"):
        propagate(expression, {"x": Measurement(1, 1)})


def test_zero_expression_literals_are_still_allowed():
    for expression in ["0.0*x", "0e-999*x", "-0.0*x"]:
        assert propagate(expression, {"x": Measurement(1, 1)})["value"] == 0


def test_underflow_expression_cli_fails_without_traceback():
    result = subprocess.run([sys.executable, "-m", "uncertainty_pro", "advanced", "1e-999*x",
                             "--var", "x=1+/-1"], capture_output=True, text=True)
    assert result.returncode == 2
    assert "underflow" in result.stderr
    assert "Traceback" not in result.stderr


def test_tiny_division_no_spurious_zero_division():
    result = propagate("x/y", {"x": Measurement(1e-160, 0), "y": Measurement(1e-160, 0)})
    assert result["value"] == 1
    assert result["gradient"]["x"] == pytest.approx(1e160)
    assert result["gradient"]["y"] == pytest.approx(-1e160)
    assert result["standard_uncertainty"] == 0


def test_linear_simulation_matches_analytic_result():
    values = {"x": Measurement(2, .1), "y": Measurement(3, .2)}
    sim = monte_carlo("2*x-y", values, samples=30000, seed=47)
    assert sim == monte_carlo("2*x-y", values, samples=30000, seed=47)
    assert sim["mean"] == pytest.approx(1, abs=.01)
    assert sim["standard_deviation"] == pytest.approx(math.sqrt(.08), rel=.025)
    assert sim["interval_95_equal_tail"][0] < 1 < sim["interval_95_equal_tail"][1]


def test_stationary_point_first_order_and_nonlinear_simulation():
    x = {"x": Measurement(0, 1)}
    linear = propagate("x*x", x)
    sim = monte_carlo("x*x", x, samples=30000, seed=42)
    assert linear["standard_uncertainty"] == 0
    assert "Zero local sensitivity" in linear["warnings"][0]
    # For X ~ N(0,1), E[X²] = 1 and SD[X²] = sqrt(2).
    assert sim["mean"] == pytest.approx(1, abs=.04)
    assert sim["standard_deviation"] == pytest.approx(math.sqrt(2), abs=.07)
    assert sim["interval_95_equal_tail"][0] >= 0


def test_simulation_does_not_silently_discard_invalid_values():
    with pytest.raises(ValueError, match="No samples were discarded"):
        monte_carlo("log(x)", {"x": Measurement(.01, 1)}, samples=100, seed=1)
    with pytest.raises(ValueError, match="100 and 100000"):
        monte_carlo("x", {"x": Measurement(1, .1)}, samples=1)


def test_cli_simulation_json_and_correlation_rejection():
    cmd = [sys.executable, str(CLI), "x+y", "--var", "x=1+/-0.1", "--var", "y=2+/-0.2"]
    result = subprocess.run(cmd + ["--monte-carlo", "300", "--seed", "8", "--json"], text=True, capture_output=True, check=True)
    assert json.loads(result.stdout)["monte_carlo"]["seed"] == 8
    bad = subprocess.run(cmd + ["--corr", "x,y=.5", "--monte-carlo", "300"], text=True, capture_output=True)
    assert bad.returncode == 2
    assert "independent inputs only" in bad.stderr
    assert "Traceback" not in bad.stderr


def test_underflow_measurement_is_not_silently_zero():
    with pytest.raises(ValueError, match="underflow"):
        parse_input("1e-999 +/- 0.1")


def test_package_cli_modes():
    basic = subprocess.run([sys.executable, "-m", "uncertainty_pro", "basic", "--a", "1 +/- .1", "--b", "2 +/- .2", "--op", "+"],
                           capture_output=True, text=True, check=True)
    assert "Raw Result" in basic.stdout
    advanced = subprocess.run([sys.executable, "-m", "uncertainty_pro", "advanced", "x*x", "--var", "x=0+/-1", "--sig", "3"],
                              capture_output=True, text=True, check=True)
    assert "Zero local sensitivity" in advanced.stdout
    bad = subprocess.run([sys.executable, "-m", "uncertainty_pro", "advanced", "x", "--var", "x=1+/-.1", "--sig", "99"], capture_output=True, text=True)
    assert bad.returncode == 2
    assert "between 1 and 15" in bad.stderr


def test_monte_carlo_constant_inputs_and_limits():
    sim = monte_carlo("x*x", {"x": Measurement(2, 0)}, samples=100, seed=0)
    assert sim["mean"] == 4
    assert sim["standard_deviation"] == 0
    assert sim["interval_95_equal_tail"] == [4, 4]
    with pytest.raises(ValueError):
        monte_carlo("x", {"x": Measurement(1, 1)}, samples=100001)


def test_weighted_derivative_underflow_is_reported():
    with pytest.raises(ValueError, match="underflow"):
        propagate("1e-200*x", {"x": Measurement(1, 1e-200)})


def test_sample_evaluation_does_not_require_defined_derivative():
    import ast
    from uncertainty_pro.expressions import _evaluate_sample
    # sqrt(0) is a valid function value even though its derivative is singular.
    assert _evaluate_sample(ast.parse("sqrt(x)", mode="eval").body, {"x": 0.0}) == 0
    assert _evaluate_sample(ast.parse("x**0.5", mode="eval").body, {"x": 0.0}) == 0
    with pytest.raises(ValueError):
        _evaluate_sample(ast.parse("x**0.5", mode="eval").body, {"x": -1.0})


def test_basic_division_avoids_unnecessary_intermediate_overflow():
    value, uncertainty = propagate_operation(1, 0, 1e-200, 1e-200, "/")
    assert value == pytest.approx(1e200)
    assert uncertainty == pytest.approx(1e200)


def test_basic_underflow_is_not_silent():
    with pytest.raises(ValueError, match="underflow"):
        propagate_operation(1e-200, 0, 1e-200, 0, "*")


@pytest.mark.parametrize("op", ["+", "-", "*", "/"])
def test_basic_and_expression_engines_agree_across_seeded_inputs(op):
    import random
    rng = random.Random(20261218)
    for _ in range(250):
        a, b = rng.uniform(-50, 50), rng.uniform(.5, 50)
        ua, ub = rng.uniform(0, 2), rng.uniform(0, 2)
        value, uncertainty = propagate_operation(a, ua, b, ub, op)
        expression = propagate(f"a{op}b", {"a": Measurement(a, ua), "b": Measurement(b, ub)})
        assert expression["value"] == pytest.approx(value, rel=1e-12, abs=1e-12)
        assert expression["standard_uncertainty"] == pytest.approx(uncertainty, rel=1e-12, abs=1e-12)


def test_radius_pilot_reproducibility_and_exact_benchmark():
    from uncertainty_pro.reports.radius_pilot import compare
    result = compare(2, 1, 200, [1, 42])
    assert result == compare(2, 1, 200, [1, 42])
    assert result["exact_mean"] == pytest.approx(5 * math.pi)
    assert result["exact_standard_deviation"] == pytest.approx(math.pi * math.sqrt(18))
    assert result["first_order_standard_uncertainty"] == pytest.approx(4 * math.pi)
    assert result["negative_radius_probability"] == pytest.approx(.0227501319)
    assert len(result["simulations"]) == 2
    with pytest.raises(ValueError):
        compare(2, 0, 200, [1])


def test_area_simulation_matches_exact_normal_moments():
    mu, sigma = 2.0, 0.2
    sim = monte_carlo("pi*r**2", {"r": Measurement(mu, sigma)}, samples=30000, seed=42)
    exact_mean = math.pi * (mu**2 + sigma**2)
    exact_sd = math.pi * math.sqrt(4 * mu**2 * sigma**2 + 2 * sigma**4)
    assert sim["mean"] == pytest.approx(exact_mean, rel=.006)
    assert sim["standard_deviation"] == pytest.approx(exact_sd, rel=.025)
