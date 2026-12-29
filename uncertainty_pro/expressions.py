"""First-order uncertainty propagation for safe mathematical expressions.

Run `python expressions.py --help`. No external runtime dependencies.
This is a local linear approximation, not a confidence interval or diagnosis.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import json
import keyword
import math
import random
import statistics
from typing import Mapping

if __package__:
    from .project import _parse_number, parse_input, format_result
else:
    from project import _parse_number, parse_input, format_result

MAX_VARIABLES = 32
MAX_EXPRESSION_LENGTH = 512
MAX_NODES = 160
CONSTANTS = {"pi": math.pi, "e": math.e}
FUNCTION_NAMES = {"sin", "cos", "tan", "exp", "log", "sqrt"}


@dataclass(frozen=True)
class Measurement:
    value: float
    uncertainty: float

    def __post_init__(self):
        if not math.isfinite(self.value) or not math.isfinite(self.uncertainty):
            raise ValueError("Measurements and uncertainties must be finite")
        if self.uncertainty < 0:
            raise ValueError("Uncertainty must be non-negative")


@dataclass
class Dual:
    value: float
    gradient: dict[str, float]


def _combine(left: dict[str, float], right: dict[str, float], a: float, b: float) -> dict[str, float]:
    return {key: a * left.get(key, 0.0) + b * right.get(key, 0.0)
            for key in left.keys() | right.keys()}


def _checked(result: Dual) -> Dual:
    if not math.isfinite(result.value) or not all(math.isfinite(v) for v in result.gradient.values()):
        raise ValueError("The expression produced a non-finite result or derivative")
    return result


def _evaluate(node: ast.AST, measurements: Mapping[str, Measurement], used: set[str]) -> Dual:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return _checked(Dual(float(node.value), {}))
    if isinstance(node, ast.Name):
        if node.id in measurements:
            used.add(node.id)
            return Dual(measurements[node.id].value, {node.id: 1.0})
        if node.id in CONSTANTS:
            return Dual(CONSTANTS[node.id], {})
        raise ValueError(f"Unknown variable: {node.id}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        x = _evaluate(node.operand, measurements, used)
        factor = -1.0 if isinstance(node.op, ast.USub) else 1.0
        return _checked(Dual(factor * x.value, {k: factor * v for k, v in x.gradient.items()}))
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
        x = _evaluate(node.left, measurements, used)
        y = _evaluate(node.right, measurements, used)
        if isinstance(node.op, ast.Add):
            return _checked(Dual(x.value + y.value, _combine(x.gradient, y.gradient, 1, 1)))
        if isinstance(node.op, ast.Sub):
            return _checked(Dual(x.value - y.value, _combine(x.gradient, y.gradient, 1, -1)))
        if isinstance(node.op, ast.Mult):
            return _checked(Dual(x.value * y.value, _combine(x.gradient, y.gradient, y.value, x.value)))
        if isinstance(node.op, ast.Div):
            if y.value == 0:
                raise ValueError("Division by zero")
            quotient = x.value / y.value
            return _checked(Dual(quotient, _combine(x.gradient, y.gradient, 1 / y.value, -quotient / y.value)))
        # Variable exponents require a positive base for real-valued derivatives.
        if y.gradient:
            if x.value <= 0:
                raise ValueError("A variable exponent requires a positive base")
            value = x.value ** y.value
            return _checked(Dual(value, _combine(x.gradient, y.gradient, value * y.value / x.value, value * math.log(x.value))))
        exponent = y.value
        if x.value < 0 and not exponent.is_integer():
            raise ValueError("A negative base requires an integer exponent")
        if x.value == 0 and exponent <= 0:
            raise ValueError("Zero cannot be raised to a non-positive power")
        if x.value == 0 and exponent < 1 and x.gradient:
            raise ValueError("Power derivative is undefined at zero")
        value = x.value ** exponent
        derivative = 0.0 if exponent == 0 or not x.gradient else exponent * (x.value ** (exponent - 1))
        return _checked(Dual(value, {k: derivative * v for k, v in x.gradient.items()}))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTION_NAMES:
        if len(node.args) != 1 or node.keywords:
            raise ValueError("Functions take exactly one positional argument")
        x = _evaluate(node.args[0], measurements, used)
        value = x.value
        name = node.func.id
        if name == "sin":
            output, derivative = math.sin(value), math.cos(value)
        elif name == "cos":
            output, derivative = math.cos(value), -math.sin(value)
        elif name == "tan":
            cosine = math.cos(value)
            if abs(cosine) < 1e-15:
                raise ValueError("tan is undefined at this value")
            output, derivative = math.tan(value), 1 / cosine**2
        elif name == "exp":
            output = derivative = math.exp(value)
        elif name == "log":
            if value <= 0:
                raise ValueError("log requires a positive argument")
            output, derivative = math.log(value), 1 / value
        else:
            if value < 0 or (value == 0 and x.gradient):
                raise ValueError("sqrt requires a non-negative argument and a defined derivative")
            output = math.sqrt(value)
            derivative = 0.0 if value == 0 else 0.5 / output
        return _checked(Dual(output, {k: derivative * v for k, v in x.gradient.items()}))
    raise ValueError("Unsupported expression syntax; only arithmetic, variables and listed functions are allowed")


def _correlation_matrix(names: list[str], correlations: Mapping[tuple[str, str], float]) -> list[list[float]]:
    n = len(names)
    indices = {name: i for i, name in enumerate(names)}
    matrix = [[float(i == j) for j in range(n)] for i in range(n)]
    seen = set()
    for (a, b), coefficient in correlations.items():
        if a not in indices or b not in indices or a == b:
            raise ValueError(f"Correlation needs two distinct defined variables: {a}, {b}")
        key = frozenset((a, b))
        if key in seen:
            raise ValueError(f"Repeated correlation pair: {a}, {b}")
        seen.add(key)
        if not math.isfinite(coefficient) or not -1 <= coefficient <= 1:
            raise ValueError("Correlation coefficients must be finite and between -1 and 1")
        i, j = indices[a], indices[b]
        matrix[i][j] = matrix[j][i] = float(coefficient)
    # Cholesky-like PSD check supports singular correlation matrices.
    lower = [[0.0] * n for _ in range(n)]
    tolerance = 1e-12
    for i in range(n):
        for j in range(i + 1):
            remainder = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if remainder < -tolerance:
                    raise ValueError("Correlation matrix is not positive semidefinite")
                lower[i][j] = math.sqrt(max(0.0, remainder))
            elif lower[j][j] > tolerance:
                lower[i][j] = remainder / lower[j][j]
            elif abs(remainder) > tolerance:
                raise ValueError("Correlation matrix is not positive semidefinite")
    return matrix


def propagate(expression: str, measurements: Mapping[str, Measurement],
              correlations: Mapping[tuple[str, str], float] | None = None) -> dict:
    """Compute f, gradient and variance g^T C g with optional correlations.

    Input uncertainties are standard uncertainties (one sigma), not arbitrary
    confidence interval widths. Correlations not specified are assumed zero.
    """
    if not 1 <= len(measurements) <= MAX_VARIABLES:
        raise ValueError(f"Provide between 1 and {MAX_VARIABLES} variables")
    for name, value in measurements.items():
        if not name.isidentifier() or keyword.iskeyword(name) or name in CONSTANTS or name in FUNCTION_NAMES:
            raise ValueError(f"Invalid or reserved variable name: {name}")
        if not isinstance(value, Measurement):
            raise ValueError(f"{name} must be a Measurement")
    if not expression or len(expression) > MAX_EXPRESSION_LENGTH:
        raise ValueError(f"Expression must be 1 to {MAX_EXPRESSION_LENGTH} characters")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Invalid expression syntax") from exc
    if sum(1 for _ in ast.walk(tree)) > MAX_NODES:
        raise ValueError("Expression is too complex")
    # Python parses tiny float literals to 0.0 before evaluation. Check the
    # original spelling so a nonzero coefficient is never silently lost.
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is float and node.value == 0.0:
            spelling = ast.get_source_segment(expression, node)
            if spelling is not None:
                _parse_number(spelling)
    used: set[str] = set()
    try:
        result = _evaluate(tree.body, measurements, used)
    except (OverflowError, ZeroDivisionError, RecursionError) as exc:
        raise ValueError("Expression cannot be evaluated at these values") from exc
    unused = set(measurements) - used
    if unused:
        raise ValueError(f"Unused variables: {', '.join(sorted(unused))}")
    names = sorted(measurements)
    matrix = _correlation_matrix(names, correlations or {})
    gradient = {name: result.gradient.get(name, 0.0) for name in names}
    try:
        weighted = [gradient[name] * measurements[name].uncertainty for name in names]
        if not all(math.isfinite(item) for item in weighted):
            raise ValueError("Weighted derivatives exceed floating-point range")
        if any(gradient[name] != 0 and measurements[name].uncertainty != 0 and weighted[i] == 0
               for i, name in enumerate(names)):
            raise ValueError("Weighted derivatives underflow floating-point range; rescale units")
        diagonal = {name: weighted[i] ** 2 for i, name in enumerate(names)}
        if any(weighted[i] != 0 and diagonal[name] == 0 for i, name in enumerate(names)):
            raise ValueError("Variance contributions underflow floating-point range; rescale units")
        cross = {f"{names[i]},{names[j]}": 2 * matrix[i][j] * weighted[i] * weighted[j]
                 for i in range(len(names)) for j in range(i + 1, len(names)) if matrix[i][j] != 0}
        if not all(math.isfinite(v) for v in [*diagonal.values(), *cross.values()]):
            raise ValueError("Variance contributions exceed floating-point range")
        variance = math.fsum([*diagonal.values(), *cross.values()])
        scale = math.fsum(abs(v) for v in diagonal.values()) + math.fsum(abs(v) for v in cross.values())
        if not math.isfinite(variance) or not math.isfinite(scale):
            raise ValueError("Propagated variance exceeds floating-point range")
    except OverflowError as exc:
        raise ValueError("Variance contributions exceed floating-point range; rescale units") from exc
    if variance < -1e-12 * scale:
        raise ValueError("Propagated variance is negative")
    variance = max(0.0, variance)
    zero_sensitivity = [name for name in names if measurements[name].uncertainty > 0 and gradient[name] == 0]
    warnings = []
    if zero_sensitivity:
        warnings.append("Zero local sensitivity for " + ", ".join(zero_sensitivity) +
                        "; cancellation or nonlinearity may make first-order uncertainty misleading.")
    return {"expression": expression, "value": result.value, "standard_uncertainty": math.sqrt(variance),
            "warnings": warnings, "gradient": gradient, "variance_contributions": diagonal,
            "covariance_contributions": cross, "variance": variance,
            "assumptions": ["first-order linear propagation", "inputs are standard uncertainties",
                            "unspecified correlations are zero"]}




def _evaluate_sample(node: ast.AST, values: Mapping[str, float]) -> float:
    """Evaluate an already validated expression without requiring derivatives."""
    if isinstance(node, ast.Constant):
        value = float(node.value)
    elif isinstance(node, ast.Name):
        value = values[node.id] if node.id in values else CONSTANTS[node.id]
    elif isinstance(node, ast.UnaryOp):
        x = _evaluate_sample(node.operand, values)
        value = -x if isinstance(node.op, ast.USub) else x
    elif isinstance(node, ast.BinOp):
        x = _evaluate_sample(node.left, values)
        y = _evaluate_sample(node.right, values)
        if isinstance(node.op, ast.Add):
            value = x + y
        elif isinstance(node.op, ast.Sub):
            value = x - y
        elif isinstance(node.op, ast.Mult):
            value = x * y
        elif isinstance(node.op, ast.Div):
            value = x / y
        else:
            value = x ** y
    elif isinstance(node, ast.Call):
        x = _evaluate_sample(node.args[0], values)
        name = node.func.id
        if name == "tan" and abs(math.cos(x)) < 1e-15:
            raise ValueError("tan is undefined at this value")
        value = getattr(math, name)(x)
    else:
        raise ValueError("Unsupported expression syntax")
    if isinstance(value, complex) or not math.isfinite(value):
        raise ValueError("Sample is outside the real-valued numeric range")
    return value


def monte_carlo(expression: str, measurements: Mapping[str, Measurement], *, samples: int = 10000,
                seed: int = 0) -> dict:
    """Propagate independent normal inputs by sampling; fail on any invalid draw.

    This experimental comparison is not a complete implementation of the GUM
    Monte Carlo guidance. Gaussian inputs can be physically inappropriate, and
    finite-sample intervals have sampling error. No correlations are modeled.
    """
    if type(samples) is not int or not 100 <= samples <= 100000:
        raise ValueError("Monte Carlo samples must be an integer between 100 and 100000")
    if type(seed) is not int:
        raise ValueError("Monte Carlo seed must be an integer")
    # Check all syntax, nominal domains, variable usage, and finite inputs once.
    propagate(expression, measurements)
    tree = ast.parse(expression, mode="eval")
    generator = random.Random(seed)
    names = sorted(measurements)
    outputs = []
    for index in range(samples):
        draws = {}
        for name in names:
            measurement = measurements[name]
            draw = (measurement.value if measurement.uncertainty == 0 else
                    generator.gauss(measurement.value, measurement.uncertainty))
            if not math.isfinite(draw):
                raise ValueError("A simulated input exceeds floating-point range; rescale inputs")
            draws[name] = draw
        try:
            output = _evaluate_sample(tree.body, draws)
        except (ValueError, OverflowError, ZeroDivisionError, RecursionError) as exc:
            raise ValueError(f"Monte Carlo draw {index + 1} is outside the model's domain or numeric range. "
                             "No samples were discarded; reconsider the input distributions or model.") from exc
        outputs.append(output)
    try:
        average = statistics.fmean(outputs)
        sd = statistics.stdev(outputs, xbar=average)
    except (OverflowError, ValueError) as exc:
        raise ValueError("Simulated results exceed floating-point range; rescale inputs") from exc
    if not math.isfinite(average) or not math.isfinite(sd):
        raise ValueError("Simulated results exceed floating-point range; rescale inputs")
    ordered = sorted(outputs)
    def percentile(p):
        position = p * (samples - 1)
        lo = math.floor(position)
        hi = math.ceil(position)
        # Convex combination avoids overflow of (upper - lower).
        return ordered[lo] * (hi - position) + ordered[hi] * (position - lo) if lo != hi else ordered[lo]
    return {"samples": samples, "seed": seed, "mean": average, "standard_deviation": sd,
            "interval_95_equal_tail": [percentile(.025), percentile(.975)],
            "assumptions": ["independent normally distributed inputs", "no invalid draws discarded",
                            "sample interval includes Monte Carlo sampling error"]}


def _parse_vars(entries: list[str]) -> dict[str, Measurement]:
    result = {}
    for item in entries:
        if "=" not in item:
            raise ValueError("Each --var must be NAME=VALUE+/-UNCERTAINTY")
        name, raw = item.split("=", 1)
        name = name.strip()
        if name in result:
            raise ValueError(f"Duplicate variable: {name}")
        value, error = parse_input(raw)
        result[name] = Measurement(value, error)
    return result


def _parse_corr(entries: list[str]) -> dict[tuple[str, str], float]:
    result = {}
    seen = set()
    for item in entries:
        if "=" not in item:
            raise ValueError("Each --corr must be NAME,NAME=COEFFICIENT")
        pair, coefficient = item.split("=", 1)
        names = [name.strip() for name in pair.split(",")]
        if len(names) != 2 or not all(names):
            raise ValueError("Each --corr must be NAME,NAME=COEFFICIENT")
        key = frozenset(names)
        if key in seen:
            raise ValueError(f"Duplicate correlation: {pair}")
        seen.add(key)
        result[tuple(names)] = float(coefficient)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("expression", help='expression such as "x*y + sin(theta)"')
    parser.add_argument("--var", action="append", default=[], metavar="NAME=VALUE+/-UNCERTAINTY", help="repeat for each variable")
    parser.add_argument("--corr", action="append", default=[], metavar="X,Y=R", help="optional correlation; repeat for each pair")
    parser.add_argument("--json", action="store_true", help="machine-readable result including gradient and contributions")
    parser.add_argument("--monte-carlo", type=int, metavar="N", help="compare with N independent normal draws (100 to 100000)")
    parser.add_argument("--seed", type=int, default=0, help="simulation seed (default: 0)")
    parser.add_argument("--sig", type=int, help="uncertainty significant figures (1 to 15; text output only)")
    args = parser.parse_args(argv)
    try:
        if args.sig is not None and not 1 <= args.sig <= 15:
            raise ValueError("Significant figures must be between 1 and 15")
        variables = _parse_vars(args.var)
        correlations = _parse_corr(args.corr)
        result = propagate(args.expression, variables, correlations)
        if args.monte_carlo is not None:
            if correlations:
                raise ValueError("Monte Carlo supports independent inputs only; remove --corr or omit --monte-carlo")
            result["monte_carlo"] = monte_carlo(args.expression, variables, samples=args.monte_carlo, seed=args.seed)
    except ValueError as exc:
        parser.exit(2, f"error: {exc}\n")
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print("Value:", result["value"])
        print("Standard uncertainty:", result["standard_uncertainty"])
        try:
            print("Formatted:", format_result(result["value"], result["standard_uncertainty"], args.sig))
        except (OverflowError, ValueError):
            print("Formatted:", f"{result['value']:.6g} ± {result['standard_uncertainty']:.6g}", "(scientific notation; see raw values)")
        print("Assumptions: first-order approximation; unspecified correlations are zero.")
        for warning in result["warnings"]:
            print("Warning:", warning)
        if "monte_carlo" in result:
            mc = result["monte_carlo"]
            print(f"Monte Carlo ({mc['samples']} independent normal draws, seed {mc['seed']}):")
            print("  Mean:", mc["mean"], "sample standard deviation:", mc["standard_deviation"])
            print("  Empirical 95% equal-tail interval:", mc["interval_95_equal_tail"])
            print("  Warning: distribution assumptions and finite sampling affect results.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
