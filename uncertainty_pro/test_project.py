import pytest
from uncertainty_pro.project import parse_input
from uncertainty_pro.project import propagate_operation
from uncertainty_pro.project import format_result
import math


def test_parse_basic():
    assert parse_input("10.5 +/- 0.2") == (10.5, 0.2)
    assert parse_input("10.5+/-0.2") == (10.5, 0.2)
    assert parse_input("5.0 ± 0.1") == (5.0, 0.1)
    assert parse_input(".5 +/- .01") == (0.5, 0.01)
    assert parse_input("-.5+/-0.02") == (-0.5, 0.02)
    assert parse_input("1e3 +/- 2e1") == (1000.0, 20.0)
    assert parse_input("4.5 0.2") == (4.5, 0.2)


def test_parse_errors():
    with pytest.raises(ValueError):
        parse_input("10.0 +/- -0.1")
    with pytest.raises(ValueError):
        parse_input("not a measurement")


def test_propagate_addition():
    val, err = propagate_operation(5.0, 0.1, 3.0, 0.05, "+")
    assert val == pytest.approx(8.0)
    assert err == pytest.approx(math.sqrt(0.1**2 + 0.05**2))


def test_propagate_multiplication():
    val, err = propagate_operation(10.5, 0.2, 2.0, 0.1, "*")
    assert val == pytest.approx(21.0)
    expected = math.sqrt((2.0 * 0.2) ** 2 + (10.5 * 0.1) ** 2)
    assert err == pytest.approx(expected)


def test_propagate_division_and_zero():
    val, err = propagate_operation(10.0, 0.2, 2.0, 0.1, "/")
    assert val == pytest.approx(5.0)
    expected = math.sqrt((0.2 / 2.0) ** 2 + ((10.0 * 0.1) / (2.0**2)) ** 2)
    assert err == pytest.approx(expected)
    with pytest.raises(ZeroDivisionError):
        propagate_operation(1.0, 0.1, 0.0, 0.0, "/")


def test_unsupported_operator():
    with pytest.raises(ValueError):
        propagate_operation(1.0, 0.1, 2.0, 0.1, "^")


def test_format_default_leading_one():
    assert format_result(21.0, 1.19500625) == "21.0 ± 1.2"


def test_format_default_nonleading_one():
    assert format_result(8.0, 0.111803) == "8.00 ± 0.11"
