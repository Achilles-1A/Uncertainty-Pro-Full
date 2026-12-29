import re
import sys
import argparse
import math


def parse_input(measurements: str) -> tuple[float, float]:
    s = measurements.strip()
    # Number Pattern: optional sign, digits, optional decimal, optional exponent
    num = r"[\+\-]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][\+\-]?\d+)?"
    # Full Pattern: Number Pattern, optional space, (+/- or ±), optional space, Number Pattern
    pattern = rf"^\s*({num})\s*(?:\+/-|±)\s*({num})\s*$"
    m = re.fullmatch(pattern, s)
    if m:
        value, uncertainty = map(float, m.groups())
        if uncertainty < 0:
            raise ValueError("Uncertainty must be non-negative")
        return value, uncertainty
    # Fallback: if they are separated by a space instead (e.g. 4.0 0.2)
    parts = s.split()
    if len(parts) == 2:
        try:
            value = float(parts[0])
            uncertainty = float(parts[1])
            if uncertainty < 0:
                raise ValueError("Uncertainty must be non-negative")
            return value, uncertainty
        except ValueError:
            pass
    # If we get here, then the input could not be parsed
    raise ValueError(
        f"Could not parse measurement: {measurements!r}. Expected e.g. '10.5 +/- 0.2'"
    )


def propagate_operation(
    a_val: float, a_err: float, b_val: float, b_err: float, op: str
) -> tuple[float, float]:
    op = op.strip()
    if op == "+":
        z = a_val + b_val
        dz = math.sqrt(a_err**2 + b_err**2)
    elif op == "-":
        z = a_val - b_val
        dz = math.sqrt(a_err**2 + b_err**2)
    elif op == "*":
        z = a_val * b_val
        dz = math.sqrt((b_val * a_err) ** 2 + (a_val * b_err) ** 2)
    elif op == "/":
        if b_val == 0:
            raise ZeroDivisionError("Division by Zero")
        z = a_val / b_val
        dz = math.sqrt((a_err / b_val) ** 2 + ((a_val * b_err) / (b_val**2)) ** 2)
    else:
        raise ValueError(f"Unsupported operation: {op!r}")
    return float(z), float(dz)


def format_result(value: float, error: float, sig_figs=None) -> str:
    if error < 0:
        raise ValueError("Uncertainty must be non-negative")
    # Handle exact-zero uncertainty
    if error == 0:
        # Show same number of decimals as value's natural representation would show
        return f"{value} ± 0"

    # Order of magnitude of the uncertainty
    exponent = math.floor(math.log10(abs(error)))
    normalized = error / (10**exponent)  # between 1 and 10 approximately

    # Determine sig figs to use
    if sig_figs is None:
        # automatic convention: 1 sig fig, but 2 if leading digit is 1
        sig = 1
        if int(normalized) == 1:
            sig = 2
    else:
        if not isinstance(sig_figs, int) or sig_figs <= 0:
            raise ValueError("Significant Figures must be a positive intenger or None")
        sig = sig_figs

    # ndigits = number of decimal places to pass to round()
    ndigits = -exponent + (sig - 1)
    ndigits = int(ndigits)

    rounded_error = round(error, ndigits)
    rounded_value = round(value, ndigits)

    decimals = max(0, ndigits)
    return f"{rounded_value:.{decimals}f} ± {rounded_error:.{decimals}f}"


def main():
    parser = argparse.ArgumentParser(
        prog="UncertaintyPro", description="Propagate measurement uncertainties."
    )
    parser.add_argument("--a", help='First measurement, e.g. "10.5 +/- 0.2"')
    parser.add_argument("--b", help='Second measurement, e.g. "2.0 +/- 0.1"')
    parser.add_argument("--op", help="Operation: one of +, -, *, /")
    parser.add_argument(
        "--sig", help="Number of significant figures for the uncertainty(optional)"
    )
    args = parser.parse_args()

    # Decide interactive vs CLI mode
    if args.a and args.b and args.op:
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
            if sig_figs <= 0:
                print(
                    "Significant Figures must be a positive integer. Using default behavior"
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
    formatted = format_result(result_val, result_err, sig_figs)

    # Present Results
    print("\nRaw Result:    ", result_val, "±", result_err)
    print("Formatted:    ", formatted)


if __name__ == "__main__":
    main()
