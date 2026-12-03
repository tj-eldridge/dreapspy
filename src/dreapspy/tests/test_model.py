from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from dreapspy.fit.linear import LinearModel
from dreapspy.fit.model import Model, Parameter, Result
from dreapspy.utils import XY


def test_parameter_defaults() -> None:
    parameter = Parameter()
    assert np.isnan(parameter.value)
    assert np.isnan(parameter.stderr)
    assert parameter.guess == 0.0
    assert parameter.lower == -np.inf
    assert parameter.upper == np.inf


def test_parameter_is_frozen() -> None:
    parameter = Parameter()
    with pytest.raises(FrozenInstanceError):
        parameter.value = 1.0  # type: ignore[misc]


def test_result_stores_fields() -> None:
    fit = OptimizeResult(x=np.array([1.0]))
    data = XY(x=[0.0, 1.0], y=[2.0, 3.0])
    parameters = {"a": Parameter(value=1.0)}
    result = Result(fit=fit, redchi=0.5, data=data, parameters=parameters)
    assert result.fit is fit
    assert result.redchi == 0.5
    assert result.data is data
    assert result.parameters == parameters
    with pytest.raises(FrozenInstanceError):
        result.redchi = 1.0  # type: ignore[misc]


def test_model_is_abstract() -> None:
    with pytest.raises(TypeError):
        Model()  # type: ignore[abstract]


def test_model_iterates_parameter_names_in_field_order() -> None:
    assert list(p.name for p in LinearModel()) == ["slope", "intercept"]


def test_model_parameters() -> None:
    slope = Parameter(guess=2.0)
    intercept = Parameter(guess=-1.0)
    model = LinearModel(slope=slope, intercept=intercept)
    assert model.parameters == {"slope": slope, "intercept": intercept}
    assert list(model.parameters) == ["slope", "intercept"]


def test_model_default_parameters() -> None:
    model = LinearModel()
    assert model.guess == (0.0, 0.0)
    assert model.bounds == ((-np.inf, -np.inf), (np.inf, np.inf))
    assert all(np.isnan(value) for value in model.values)


def test_model_guess_bounds_and_values() -> None:
    model = LinearModel(
        slope=Parameter(value=1.5, guess=2.0, lower=0.0, upper=5.0),
        intercept=Parameter(value=-0.5, guess=-1.0, lower=-3.0, upper=3.0),
    )
    assert model.guess == (2.0, -1.0)
    assert model.bounds == ((0.0, -3.0), (5.0, 3.0))
    assert model.values == (1.5, -0.5)


def test_model_is_frozen() -> None:
    model = LinearModel()
    with pytest.raises(FrozenInstanceError):
        model.slope = Parameter()  # type: ignore[misc]


def test_model_call() -> None:
    x = np.array([-1.0, 0.0, 2.0])
    assert np.allclose(LinearModel()(x, 3.0, 1.0), [-2.0, 1.0, 7.0])


def test_objective_unweighted() -> None:
    data = XY(x=[0.0, 1.0, 2.0], y=[1.0, 4.0, 4.0])
    residuals = LinearModel().objective((2.0, 1.0), data)
    assert np.allclose(residuals, [0.0, -1.0, 1.0])


def test_objective_weighted() -> None:
    data = XY(x=[0.0, 1.0, 2.0], y=[1.0, 4.0, 4.0], sigma=[1.0, 2.0, 0.5])
    residuals = LinearModel().objective((2.0, 1.0), data)
    assert np.allclose(residuals, [0.0, -0.5, 2.0])
