"""Run the basic or expression-based Uncertainty Pro interface."""
import sys

from . import expressions, project


def main():
    args = sys.argv[1:]
    if not args or args[0] in ("-h", "--help"):
        print("Uncertainty Pro: first-order measurement uncertainty\n")
        print("  python -m uncertainty_pro basic --help      Two-input calculator")
        print("  python -m uncertainty_pro advanced --help   Expressions and simulation")
        print("\nSee uncertainty_pro/README.md for examples and limitations.")
        return 0
    command, *rest = args
    if command == "basic":
        return project.main(rest) or 0
    if command == "advanced":
        return expressions.main(rest)
    print(f"Unknown mode: {command}. Use basic or advanced; see --help.", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
