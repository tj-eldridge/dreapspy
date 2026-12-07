import warnings
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from dreapspy.fit.parameter import (
    DynamicParameter,
    FittedDynamicParameter,
    FittedParameter,
    Parameter,
)


def test_parameter_defaults() -> None:
    parameter = Parameter()
    assert parameter.guess == 0.0
    assert parameter.lower_bound == -np.inf
    assert parameter.upper_bound == np.inf
    assert parameter.fixed_value is None
    assert not parameter.is_fixed


@pytest.mark.parametrize("fixed_value", [0.0, -1.5, 2.0])
def test_parameter_is_fixed_for_any_value(fixed_value: float) -> None:
    assert Parameter(fixed_value=fixed_value).is_fixed


def test_parameter_is_frozen() -> None:
    parameter = Parameter()
    with pytest.raises(FrozenInstanceError):
        parameter.guess = 1.0  # type: ignore[misc]


def test_fitted_parameter_keeps_constraints() -> None:
    constraints = Parameter(guess=2.0, lower_bound=0.0, upper_bound=5.0)
    fitted = FittedParameter(value=1.0, stderr=0.1, constraints=constraints)
    assert (fitted.value, fitted.stderr) == (1.0, 0.1)
    assert fitted.constraints is constraints
    with pytest.raises(FrozenInstanceError):
        fitted.value = 2.0  # type: ignore[misc]


def test_fitted_dynamic_parameter_keeps_constraints() -> None:
    constraints = DynamicParameter(guess=[1.0, 2.0])
    fitted = FittedDynamicParameter(
        value=np.ones(2), stderr=np.full(2, 0.1), constraints=constraints
    )
    assert np.array_equal(fitted.value, [1.0, 1.0])
    assert np.array_equal(fitted.stderr, [0.1, 0.1])
    assert fitted.constraints is constraints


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
    assert parameter.lower_bound == -np.inf
    assert parameter.upper_bound == np.inf
    assert parameter.bounds == (parameter.lower_bound, parameter.upper_bound)
    assert not parameter.is_fixed


def test_dynamic_parameter_takes_size_from_guess() -> None:
    parameter = DynamicParameter(guess=[1, 2])
    assert parameter.guess.dtype == np.float64
    assert np.array_equal(parameter.guess, [1.0, 2.0])
    assert not parameter.is_fixed


def test_dynamic_parameter_guess_without_npts_does_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DynamicParameter(guess=[1.0, 2.0])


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


@pytest.mark.parametrize(
    ("lower_bound", "upper_bound", "lower", "upper"),
    [
        (0.0, 5.0, 0.0, 5.0),
        ([0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [0.0, 1.0, 2.0], [3.0, 4.0, 5.0]),
        ([0.0], [5.0], [0.0], [5.0]),
        (0.0, [1.0, 2.0, 3.0], 0.0, [1.0, 2.0, 3.0]),
        ([-3.0, -2.0, -1.0], 0.0, [-3.0, -2.0, -1.0], 0.0),
        (0.0, (), 0.0, np.inf),
        ((), 0.0, -np.inf, 0.0),
    ],
    ids=[
        "scalars",
        "arrays",
        "size-one",
        "scalar-lower",
        "scalar-upper",
        "lower-only",
        "upper-only",
    ],
)
def test_dynamic_parameter_keeps_valid_bounds(
    lower_bound: float | list[float],
    upper_bound: float | list[float],
    lower: float | list[float],
    upper: float | list[float],
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parameter = DynamicParameter(
            guess=np.zeros(3), lower_bound=lower_bound, upper_bound=upper_bound
        )
    assert parameter.lower_bound.dtype == np.float64
    assert np.array_equal(parameter.lower_bound, lower)
    assert np.array_equal(parameter.upper_bound, upper)


@pytest.mark.parametrize(
    ("lower_bound", "upper_bound"),
    [(5.0, 0.0), ([3.0, 4.0, 5.0], [0.0, 1.0, 2.0])],
    ids=["scalars", "arrays"],
)
def test_dynamic_parameter_swaps_bounds_when_all_lower_above_upper(
    lower_bound: float | list[float], upper_bound: float | list[float]
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        parameter = DynamicParameter(
            guess=np.zeros(3), lower_bound=lower_bound, upper_bound=upper_bound
        )
    assert np.array_equal(parameter.lower_bound, upper_bound)
    assert np.array_equal(parameter.upper_bound, lower_bound)


@pytest.mark.parametrize(
    ("lower_bound", "upper_bound"),
    [
        ([0.0, 4.0, 2.0], [3.0, 1.0, 5.0]),
        (1.0, 1.0),
        ([0.0, 1.0, 2.0], [0.0, 4.0, 5.0]),
        ([0.0, 1.0], [3.0, 4.0, 5.0]),
    ],
    ids=["mixed-order", "equal-scalars", "one-equal-pair", "different-sizes"],
)
def test_dynamic_parameter_warns_and_uses_default_bounds_for_invalid_bounds(
    lower_bound: float | list[float], upper_bound: float | list[float]
) -> None:
    with pytest.warns(UserWarning, match="bounds"):
        parameter = DynamicParameter(
            guess=np.zeros(3), lower_bound=lower_bound, upper_bound=upper_bound
        )
    assert parameter.lower_bound == -np.inf
    assert parameter.upper_bound == np.inf


@pytest.mark.parametrize(
    ("lower_bound", "upper_bound"),
    [
        ([0.0, 1.0], [3.0, 4.0]),
        (0.0, [1.0, 2.0]),
        ([-2.0, -1.0], 0.0),
        ([0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0]),
    ],
    ids=["shorter-arrays", "shorter-upper", "shorter-lower", "longer-arrays"],
)
def test_dynamic_parameter_rejects_bounds_of_other_size_than_guess(
    lower_bound: float | list[float], upper_bound: float | list[float]
) -> None:
    with pytest.raises(ValueError, match="should match guess"):
        DynamicParameter(
            guess=np.zeros(3), lower_bound=lower_bound, upper_bound=upper_bound
        )


def test_dynamic_parameter_compares_bounds_with_npts_when_guess_is_not_given() -> None:
    with pytest.raises(ValueError, match="should match guess"):
        DynamicParameter(npts=3, lower_bound=[0.0, 1.0], upper_bound=[3.0, 4.0])


def test_dynamic_parameter_compares_bounds_with_guess_when_npts_does_not_match() -> (
    None
):
    with pytest.warns(UserWarning, match="npts"):
        parameter = DynamicParameter(
            npts=3, guess=[0.0, 0.0], lower_bound=[0.0, 1.0], upper_bound=[3.0, 4.0]
        )
    assert np.array_equal(parameter.lower_bound, [0.0, 1.0])
    with (
        pytest.warns(UserWarning, match="npts"),
        pytest.raises(ValueError, match="should match guess"),
    ):
        DynamicParameter(
            npts=3,
            guess=[0.0, 0.0],
            lower_bound=[0.0, 1.0, 2.0],
            upper_bound=[3.0, 4.0, 5.0],
        )
