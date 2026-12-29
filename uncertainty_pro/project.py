import re
import sys
import argparse
import math
from decimal import Decimal, InvalidOperation, localcontext, ROUND_HALF_EVEN


def _finite_measurement(value: float, uncertainty: float) -> tuple[float, float]:
    if not math.isfinite(value) or not math.isfinite(uncertainty):
        raise ValueError("Measurement and uncertainty must be finite")
    if uncertainty < 0:
        raise ValueError("Uncertainty must be non-negative")
    return value, uncertainty


def _parse_number(token: str) -> float:
    value = float(token)
    try:
        exact = Decimal(token)
    except InvalidOperation as exc:
        raise ValueError("Invalid numeric input") from exc
    if value == 0 and exact.is_finite() and not exact.is_zero():
        raise ValueError("Input underflows floating-point range; rescale units")
    return value


def parse_input(measurements: str) -> tuple[float, float]:
    """Read a nominal value and a non-negative standard uncertainty."""
    s = measurements.strip()
    num = r"[\+\-]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][\+\-]?\d+)?"
    match = re.fullmatch(rf"\s*({num})\s*(?:\+/-|±)\s*({num})\s*", s)
    if match:
        return _finite_measurement(*map(_parse_number, match.groups()))
    parts = s.split()
    if len(parts) == 2:
        try:
            tuple(map(float, parts))
        except ValueError:
            pass
        else:
            return _finite_measurement(*map(_parse_number, parts))
    raise ValueError(f"Could not parse measurement: {measurements!r}. Expected e.g. '10.5 +/- 0.2'")



def _scaled_product_ratio(a: float, b: float, divisor: float = 1.0) -> float:
    """Compute a*b/divisor without unnecessary intermediate over/underflow."""
    if a == 0 or b == 0:
        return 0.0
    ma, ea = math.frexp(a)
    mb, eb = math.frexp(b)
    md, ed = math.frexp(divisor)
    try:
        result = math.ldexp(ma * mb / md, ea + eb - ed)
    except OverflowError as exc:
        raise ValueError("Result exceeds floating-point range; rescale inputs") from exc
    if result == 0:
        raise ValueError("Result underflows floating-point range; rescale inputs")
    return result


def propagate_operation(a_val: float, a_err: float, b_val: float, b_err: float, op: str) -> tuple[float, float]:
    """First-order standard uncertainty for two independent inputs."""
    _finite_measurement(a_val, a_err)
    _finite_measurement(b_val, b_err)
    op = op.strip()
    try:
        if op == "+":
            value, error = a_val + b_val, math.hypot(a_err, b_err)
        elif op == "-":
            value, error = a_val - b_val, math.hypot(a_err, b_err)
        elif op == "*":
            value = _scaled_product_ratio(a_val, b_val)
            error = math.hypot(_scaled_product_ratio(b_val, a_err), _scaled_product_ratio(a_val, b_err))
        elif op == "/":
            if b_val == 0:
                raise ZeroDivisionError("Division by Zero")
            value = _scaled_product_ratio(a_val, 1.0, b_val)
            error = math.hypot(_scaled_product_ratio(a_err, 1.0, b_val),
                               _scaled_product_ratio(value, b_err, b_val))
        else:
            raise ValueError(f"Unsupported operation: {op!r}")
    except OverflowError as exc:
        raise ValueError("Result exceeds floating-point range; rescale inputs") from exc
    if not math.isfinite(value) or not math.isfinite(error):
        raise ValueError("Result exceeds floating-point range; rescale inputs")
    return float(value), float(error)


def format_result(value: float, error: float, sig_figs=None) -> str:
    """Format an uncertainty and round the value to the corresponding place.

    Uses half-even rounding; for extreme magnitudes returns compact notation.
    Numerical calculations still use floating-point inputs; formatting does not
    add precision or establish a coverage probability.
    """
    _finite_measurement(value, error)
    if sig_figs is not None and (type(sig_figs) is not int or not 1 <= sig_figs <= 15):
        raise ValueError("Significant figures must be an integer between 1 and 15")
    if error == 0:
        return f"{value} ± 0"
    derror = Decimal(str(error))
    exponent = derror.adjusted()
    sig = sig_figs if sig_figs is not None else (2 if derror.scaleb(-exponent) < 2 else 1)
    place = exponent - sig + 1
    # A rounding carry (e.g. 9.99 -> 10 at one significant figure)
    # changes the uncertainty's decimal place; round the value to that
    # new place rather than displaying a spurious extra significant digit.
    with localcontext() as ctx:
        ctx.prec = 34
        rounded = derror.quantize(Decimal(1).scaleb(place), rounding=ROUND_HALF_EVEN)
    place = rounded.adjusted() - sig + 1
    # Fixed-point output becomes misleadingly long for extreme or widely
    # separated magnitudes.  Scientific notation is explicitly labelled by e.
    digits_needed = max(1, Decimal(str(abs(value))).adjusted() - place + 1) if value else 1
    if place < -12 or digits_needed > 30 or exponent >= 15:
        # Retain enough float precision to avoid hiding the nominal value.
        # Separate exponents mean the two values do not share decimal places.
        return f"{value:.15g} ± {error:.{sig}g}"
    quantum = Decimal(1).scaleb(place)
    with localcontext() as ctx:
        ctx.prec = max(34, digits_needed + 2)
        rounded_value = Decimal(str(value)).quantize(quantum, rounding=ROUND_HALF_EVEN)
        rounded_error = derror.quantize(quantum, rounding=ROUND_HALF_EVEN)
    decimals = max(0, -place)
    return f"{rounded_value:.{decimals}f} ± {rounded_error:.{decimals}f}"


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="UncertaintyPro", description="Propagate measurement uncertainties."
    )
    parser.add_argument("--a", help='First measurement, e.g. "10.5 +/- 0.2"')
    parser.add_argument("--b", help='Second measurement, e.g. "2.0 +/- 0.1"')
    parser.add_argument("--op", help="Operation: one of +, -, *, /")
    parser.add_argument(
        "--sig", help="Number of significant figures for the uncertainty(optional)"
    )
    args = parser.parse_args(argv)

    # Reject partial command-line input rather than waiting for an interactive prompt.
    supplied = [args.a is not None, args.b is not None, args.op is not None]
    if any(supplied) and not all(supplied):
        parser.error("--a, --b and --op must be supplied together")
    if all(supplied):
        a_str = args.a
        b_str = args.b
        op = args.op
        sig_in = "" if args.sig is None else str(args.sig)
    else:
        # Interactive Mode
        print("=== Uncertainty Pro ===")
        print("Supports: +, -, *, /")
        try:
            a_str = input("Enter first measurement (e.g., 10.5 +/- 0.2): ").strip()
            b_str = input("Enter second measurement (e.g., 2.0 +/- 0.1): ").strip()
            op = input("Choose operation (+, -, *, /): ").strip()
            sig_in = input(
                "Enter the amount of desired significant figures for uncertainty (press Enter for default): "
            ).strip()
        except (EOFError, KeyboardInterrupt) as e:
            sys.exit(f"\nInput aborted. {e}")
    # Validates operator early on
    if op not in ["+", "-", "*", "/"]:
        sys.exit(
            f"Error: Unsupported operation: {op!r}. Use one of these- '+', '-', '*', '/'"
        )
    # Parse inputs and compute
    try:
        a_val, a_err = parse_input(a_str)
    except ValueError as e:
        sys.exit(f"Error parsing first measurement {e}")

    try:
        b_val, b_err = parse_input(b_str)
    except ValueError as e:
        sys.exit(f"Error parsing second measurement {e}")
    # Checks for significant figures
    sig_figs = None
    if sig_in != "":
        try:
            sig_figs = int(sig_in)
            if not 1 <= sig_figs <= 15:
                print(
                    "Significant figures must be between 1 and 15. Using default behavior"
                )
                sig_figs = None
        except ValueError:
            print("Invalid sig-fig input. Using default behavior")
            sig_figs = None
    # Call the math engine
    try:
        result_val, result_err = propagate_operation(a_val, a_err, b_val, b_err, op)
    except ZeroDivisionError as e:
        sys.exit(f"Math Error: {e}")
    except ValueError as e:
        sys.exit(f"Math Error: {e}")

    # Format the result
    try:
        formatted = format_result(result_val, result_err, sig_figs)
    except ValueError as e:
        sys.exit(f"Formatting error: {e}")

    # Present Results
    print("\nRaw Result:    ", result_val, "±", result_err)
    print("Formatted:    ", formatted)


if __name__ == "__main__":
    main()
