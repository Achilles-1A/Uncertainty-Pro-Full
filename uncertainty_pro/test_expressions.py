import json
import math
from pathlib import Path
import subprocess
import sys
import unittest

from uncertainty_pro.expressions import Measurement, propagate


class PropagationTests(unittest.TestCase):
    def assertClose(self, value, expected):
        self.assertTrue(math.isclose(value, expected, rel_tol=1e-11, abs_tol=1e-13), (value, expected))

    def test_product_matches_manual_formula(self):
        r = propagate("x*y", {"x": Measurement(10.5, .2), "y": Measurement(2, .1)})
        self.assertClose(r["value"], 21)
        self.assertClose(r["standard_uncertainty"], math.sqrt((2*.2)**2 + (10.5*.1)**2))
        self.assertEqual(r["gradient"], {"x": 2, "y": 10.5})

    def test_repeated_variable_is_same_measurement(self):
        x = {"x": Measurement(3, .2)}
        self.assertClose(propagate("x-x", x)["standard_uncertainty"], 0)
        self.assertClose(propagate("x*x", x)["standard_uncertainty"], 1.2)
        self.assertClose(propagate("x/x", x)["standard_uncertainty"], 0)

    def test_correlations_and_covariance_sign(self):
        values = {"x": Measurement(5, 2), "y": Measurement(8, 3)}
        r = propagate("x-y", values, {("x", "y"): .5})
        self.assertClose(r["variance"], 4 + 9 - 6)
        self.assertClose(r["covariance_contributions"]["x,y"], -6)
        self.assertClose(propagate("x+y", values, {("x", "y"): 1})["standard_uncertainty"], 5)
        self.assertClose(propagate("x+y", values, {("x", "y"): -1})["standard_uncertainty"], 1)

    def test_correlation_matrix_must_be_psd(self):
        values = {k: Measurement(1, 1) for k in "xyz"}
        with self.assertRaisesRegex(ValueError, "semidefinite"):
            propagate("x+y+z", values, {("x", "y"): .9, ("x", "z"): .9, ("y", "z"): -.9})
        with self.assertRaisesRegex(ValueError, "between"):
            propagate("x+y+z", values, {("x", "y"): 1.1})
        with self.assertRaisesRegex(ValueError, "Repeated"):
            propagate("x+y+z", values, {("x", "y"): .2, ("y", "x"): .2})

    def test_scientific_functions_and_constants(self):
        theta = .6
        r = propagate("sin(theta) + cos(theta) + tan(theta) + log(theta) + exp(theta) + sqrt(theta) + pi + e",
                      {"theta": Measurement(theta, .01)})
        expected = (math.cos(theta) - math.sin(theta) + 1/math.cos(theta)**2 + 1/theta
                    + math.exp(theta) + .5/math.sqrt(theta))
        self.assertClose(r["gradient"]["theta"], expected)
        self.assertClose(r["standard_uncertainty"], expected * .01)

    def test_gradient_finite_difference_independent_check(self):
        f = lambda x, y: math.sin(x*y) + math.log(x) + x**y
        x, y, step = 2.1, 1.4, 1e-6
        r = propagate("sin(x*y)+log(x)+x**y", {"x": Measurement(x, .1), "y": Measurement(y, .2)})
        for name, numerical in {"x": (f(x+step,y)-f(x-step,y))/(2*step),
                                "y": (f(x,y+step)-f(x,y-step))/(2*step)}.items():
            self.assertTrue(math.isclose(r["gradient"][name], numerical, rel_tol=1e-8))

    def test_power_domain(self):
        self.assertClose(propagate("x**2", {"x": Measurement(-2, .2)})["standard_uncertainty"], .8)
        self.assertClose(propagate("x**2", {"x": Measurement(0, .2)})["standard_uncertainty"], 0)
        with self.assertRaises(ValueError):
            propagate("x**0.5", {"x": Measurement(-1, .2)})
        with self.assertRaises(ValueError):
            propagate("x**0.5", {"x": Measurement(0, .2)})
        with self.assertRaises(ValueError):
            propagate("x**y", {"x": Measurement(-2, .2), "y": Measurement(2, .1)})

    def test_domains_and_validation(self):
        for expr, value in [("1/x", 0), ("sqrt(x)", -1), ("sqrt(x)", 0), ("log(x)", 0)]:
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                propagate(expr, {"x": Measurement(value, .1)})
        for args in [(1, -1), (math.inf, 1), (1, math.nan)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                Measurement(*args)
        with self.assertRaisesRegex(ValueError, "Unused"):
            propagate("x", {"x": Measurement(1, .1), "y": Measurement(2, .1)})
        with self.assertRaisesRegex(ValueError, "Unknown"):
            propagate("x + z", {"x": Measurement(1, .1)})

    def test_extreme_inputs_fail_cleanly(self):
        for sigma in (1e200, 1e-200):
            with self.subTest(sigma=sigma), self.assertRaisesRegex(ValueError, "range"):
                propagate("x", {"x": Measurement(1, sigma)})
        with self.assertRaisesRegex(ValueError, "Invalid or reserved"):
            propagate("x", {"x": Measurement(1, .1), "class": Measurement(2, .2)})
        cli = str(Path(__file__).with_name("expressions.py"))
        p = subprocess.run([sys.executable, cli, "x", "--var", "x=1+/-1e200"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertNotIn("Traceback", p.stderr)

    def test_rejects_unsafe_expression(self):
        for expr in ["__import__('os').system('echo bad')", "x.__class__", "[x][0]", "x > 2", "sin(x, x)", "x//2"]:
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                propagate(expr, {"x": Measurement(3, .1)})

    def test_cli_json_and_error(self):
        cli = str(Path(__file__).with_name("expressions.py"))
        command = [sys.executable, cli, "x+y", "--var", "x=2+/-0.1", "--var", "y=3+/-0.2", "--json"]
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        self.assertClose(json.loads(result.stdout)["standard_uncertainty"], math.sqrt(.05))
        bad = subprocess.run([sys.executable, cli, "x/0", "--var", "x=1+/-0.1"], capture_output=True, text=True)
        self.assertEqual(bad.returncode, 2)
        self.assertIn("Division by zero", bad.stderr)
        self.assertNotIn("Traceback", bad.stderr)

    def test_cli_duplicate_correlation(self):
        cli = str(Path(__file__).with_name("expressions.py"))
        p = subprocess.run([sys.executable, cli, "x+y", "--var", "x=1 0.1", "--var", "y=1 0.1",
                            "--corr", "x,y=0.1", "--corr", "y,x=0.2"], capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("Duplicate correlation", p.stderr)


if __name__ == "__main__":
    unittest.main()
