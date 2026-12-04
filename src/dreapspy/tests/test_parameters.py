import warnings
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

from dreapspy.fit.parameter import (
    Bound,
    BoundArray,
    DynamicParameter,
    FitArray,
    FitResult,
    Parameter,
)


def test_parameter_defaults() -> None:
    parameter = Parameter()
    assert parameter.guess == 0.0
    assert parameter.bound == Bound(-np.inf, np.inf)
    assert np.isnan(parameter.fit.value)
    assert np.isnan(parameter.fit.stderr)
    assert parameter.fixed_value is None
    assert not parameter.is_fixed


@pytest.mark.parametrize("fixed_value", [0.0, -1.5, 2.0])
def test_parameter_is_fixed_for_any_value(fixed_value: float) -> None:
    assert Parameter(fixed_value=fixed_value).is_fixed


def test_parameter_is_frozen() -> None:
    parameter = Parameter()
    with pytest.raises(FrozenInstanceError):
        parameter.guess = 1.0  # type: ignore[misc]


def test_parameter_replace_sets_fit_result() -> None:
    parameter = replace(Parameter(guess=2.0), fit=FitResult(1.0, 0.1))
    assert parameter.fit == FitResult(1.0, 0.1)
    assert parameter.guess == 2.0


def test_fit_result_defaults_to_nan() -> None:
    result = FitResult()
    assert np.isnan(result.value)
    assert np.isnan(result.stderr)


def test_bound_array_as_tuple() -> None:
    lower, upper = BoundArray(np.zeros(2), np.ones(2)).as_tuple()
    assert np.array_equal(lower, [0.0, 0.0])
    assert np.array_equal(upper, [1.0, 1.0])


@pytest.mark.parametrize("npts", [None, 0])
def test_dynamic_parameter_requires_npts_or_guess(npts: int | None) -> None:
    with pytest.raises(ValueError, match="or guess must be given"):
        DynamicParameter(npts=npts)


def test_dynamic_parameter_defaults() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parameter = DynamicParameter(npts=3)
    assert isinstance(parameter, Parameter)
    assert np.array_equal(parameter.guess, np.zeros(3))
    assert np.array_equal(parameter.bound.lower, np.full(3, -np.inf))
    assert np.array_equal(parameter.bound.upper, np.full(3, np.inf))
    assert np.isnan(parameter.fit.value).all()
    assert np.isnan(parameter.fit.stderr).all()
    assert not parameter.is_fixed


def test_dynamic_parameter_takes_size_from_guess() -> None:
    parameter = DynamicParameter(guess=[1, 2])
    assert parameter.guess.dtype == np.float64
    assert np.array_equal(parameter.guess, [1.0, 2.0])
    assert parameter.bound.lower.shape == (2,)
    assert parameter.fit.value.shape == (2,)
    assert np.isnan(parameter.fit.value).all()
    assert not parameter.is_fixed


def test_dynamic_parameter_guess_without_npts_does_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DynamicParameter(guess=[1.0, 2.0])


def test_dynamic_parameter_keeps_bounds_and_fit() -> None:
    parameter = DynamicParameter(
        guess=np.zeros(2),
        bound=[[0.0, -1.0], [4.0, 5.0]],
        fit=[[1.0, 2.0], [0.1, 0.2]],
    )
    assert np.array_equal(parameter.bound.lower, [0.0, -1.0])
    assert np.array_equal(parameter.bound.upper, [4.0, 5.0])
    assert np.array_equal(parameter.fit.value, [1.0, 2.0])
    assert np.array_equal(parameter.fit.stderr, [0.1, 0.2])


def test_dynamic_parameter_replace_sets_fit_array() -> None:
    fit = FitArray(np.ones(2), np.full(2, 0.1))
    parameter = replace(DynamicParameter(guess=[1.0, 2.0]), fit=fit)
    assert np.array_equal(parameter.fit.value, fit.value)
    assert np.array_equal(parameter.guess, [1.0, 2.0])


def test_dynamic_parameter_accepts_bound_and_fit_arrays() -> None:
    bound = BoundArray(np.zeros(2), np.ones(2))
    fit = FitArray(np.ones(2), np.full(2, 0.1))
    parameter = DynamicParameter(guess=np.zeros(2), bound=bound, fit=fit)
    assert parameter.bound is bound
    assert parameter.fit is fit
    assert (bound.size, fit.size) == (2, 2)


@pytest.mark.parametrize("bound", [(0.0, 5.0), (5.0, 0.0)])
def test_dynamic_parameter_repeats_single_bound_pair(
    bound: tuple[float, float],
) -> None:
    parameter = DynamicParameter(guess=np.zeros(3), bound=bound)
    assert np.array_equal(parameter.bound.lower, np.zeros(3))
    assert np.array_equal(parameter.bound.upper, np.full(3, 5.0))


def test_dynamic_parameter_scalar_guess_without_npts() -> None:
    assert np.array_equal(DynamicParameter(guess=1.5).guess, [1.5])


def test_dynamic_parameter_repeats_scalar_guess() -> None:
    assert np.array_equal(DynamicParameter(npts=3, guess=1.5).guess, np.full(3, 1.5))


def test_dynamic_parameter_scalar_guess_with_npts_does_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DynamicParameter(npts=3, guess=1.5)


def test_dynamic_parameter_warns_and_uses_guess_when_npts_does_not_match() -> None:
    with pytest.warns(UserWarning, match="npts"):
        parameter = DynamicParameter(npts=3, guess=[1.0, 2.0])
    assert np.array_equal(parameter.guess, [1.0, 2.0])
    assert parameter.bound.size == 2


def test_dynamic_parameter_rejects_fit_of_other_length() -> None:
    with pytest.raises(ValueError, match="Inconsistent"):
        DynamicParameter(guess=np.zeros(2), fit=[[1.0, 2.0, 3.0], [0.1, 0.2, 0.3]])


def test_dynamic_parameter_rejects_bound_of_other_size() -> None:
    with pytest.raises(ValueError, match="Inconsistent"):
        DynamicParameter(guess=np.zeros(2), bound=[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])


@pytest.mark.parametrize(
    ("bound", "lower", "upper"),
    [
        ([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]], [0.0, 1.0, 2.0], [3.0, 4.0, 5.0]),
        ([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        ([[0.0, 5.0], [1.0, 6.0], [2.0, 7.0]], [0.0, 1.0, 2.0], [5.0, 6.0, 7.0]),
        ([[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]], [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
    ],
    ids=["valid", "valid-equal", "transposed", "transposed-equal"],
)
def test_dynamic_parameter_keeps_bounds_in_either_layout(
    bound: list[list[float]], lower: list[float], upper: list[float]
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parameter = DynamicParameter(guess=np.zeros(3), bound=bound)
    assert np.array_equal(parameter.bound.lower, lower)
    assert np.array_equal(parameter.bound.upper, upper)


@pytest.mark.parametrize(
    ("bound", "lower", "upper"),
    [
        ([[0.0, 1.0], [2.0, 3.0]], [0.0, 1.0], [2.0, 3.0]),
        ([[0.0, 5.0], [-1.0, 4.0]], [0.0, -1.0], [5.0, 4.0]),
    ],
    ids=["valid", "transposed"],
)
def test_dynamic_parameter_reads_square_bounds_from_lower_below_upper(
    bound: list[list[float]], lower: list[float], upper: list[float]
) -> None:
    parameter = DynamicParameter(guess=np.zeros(2), bound=bound)
    assert np.array_equal(parameter.bound.lower, lower)
    assert np.array_equal(parameter.bound.upper, upper)


@pytest.mark.parametrize(
    ("guess", "bound"),
    [
        (np.zeros(3), [0.0, 1.0, 2.0]),
        (np.zeros(2), [[5.0, 0.0], [4.0, -1.0]]),
    ],
    ids=["one-dimensional", "lower-above-upper"],
)
def test_dynamic_parameter_warns_and_uses_default_bounds_for_invalid_bound(
    guess: np.ndarray, bound: list[float] | list[list[float]]
) -> None:
    with pytest.warns(UserWarning, match="bounds"):
        parameter = DynamicParameter(guess=guess, bound=bound)
    assert np.array_equal(parameter.bound.lower, np.full(guess.size, -np.inf))
    assert np.array_equal(parameter.bound.upper, np.full(guess.size, np.inf))


def test_dynamic_parameter_npts_sets_size_of_bound_pair() -> None:
    parameter = DynamicParameter(npts=3, bound=(0.0, 1.0))
    assert np.array_equal(parameter.guess, np.zeros(3))
    assert np.array_equal(parameter.bound.lower, np.zeros(3))
    assert np.array_equal(parameter.bound.upper, np.ones(3))
