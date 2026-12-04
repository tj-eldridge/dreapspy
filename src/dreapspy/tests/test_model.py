from dataclasses import FrozenInstanceError, dataclass, field

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from dreapspy.data import XYData
from dreapspy.fit.generic.linear import LinearModel
from dreapspy.fit.model import (
    DynamicModel,
    Model,
    Result,
)
from dreapspy.fit.parameter import DynamicParameter, Parameter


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
    data = XYData(x=[0.0, 1.0], y=[2.0, 3.0])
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
    assert [p.name for p in LinearModel()] == ["slope", "intercept"]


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


def test_model_guess_bounds_and_values() -> None:
    model = LinearModel(
        slope=Parameter(value=1.5, guess=2.0, lower=0.0, upper=5.0),
        intercept=Parameter(value=-0.5, guess=-1.0, lower=-3.0, upper=3.0),
    )
    assert model.guess == (2.0, -1.0)
    assert model.bounds == ((0.0, -3.0), (5.0, 3.0))


def test_model_is_frozen() -> None:
    model = LinearModel()
    with pytest.raises(FrozenInstanceError):
        model.slope = Parameter()  # type: ignore[misc]


def test_model_call() -> None:
    x = np.array([-1.0, 0.0, 2.0])
    assert np.allclose(LinearModel()(x, 3.0, 1.0), [-2.0, 1.0, 7.0])


def test_objective_unweighted() -> None:
    data = XYData(x=[0.0, 1.0, 2.0], y=[1.0, 4.0, 4.0])
    residuals = LinearModel().objective((2.0, 1.0), data)
    assert np.allclose(residuals, [0.0, -1.0, 1.0])


def test_objective_weighted() -> None:
    data = XYData(x=[0.0, 1.0, 2.0], y=[1.0, 4.0, 4.0], sigma=[1.0, 2.0, 0.5])
    residuals = LinearModel().objective((2.0, 1.0), data)
    assert np.allclose(residuals, [0.0, -0.5, 2.0])


def test_dynamic_parameter_defaults() -> None:
    parameter = DynamicParameter(npts=3)
    assert isinstance(parameter, Parameter)
    assert np.isnan(parameter.value).all()
    assert np.isnan(parameter.stderr).all()
    assert np.array_equal(parameter.guess, np.zeros(3))
    assert np.array_equal(parameter.lower, np.full(3, -np.inf))
    assert np.array_equal(parameter.upper, np.full(3, np.inf))
    for array in (parameter.value, parameter.stderr):
        assert array.shape == (3,)


def test_dynamic_parameter_keeps_sequence_settings() -> None:
    parameter = DynamicParameter(
        npts=2, guess=[1.0, 2.0], lower=[0.0, 0.0], upper=[5.0, 6.0]
    )
    assert np.array_equal(parameter.guess, [1.0, 2.0])
    assert np.array_equal(parameter.lower, [0.0, 0.0])
    assert np.array_equal(parameter.upper, [5.0, 6.0])


def test_dynamic_parameter_accepts_array_settings() -> None:
    parameter = DynamicParameter(npts=2, guess=np.array([1.0, 2.0]))
    assert np.array_equal(parameter.guess, [1.0, 2.0])


def test_dynamic_parameter_takes_size_from_guess() -> None:
    parameter = DynamicParameter(guess=[1.0, 2.0])
    for array in (parameter.value, parameter.stderr, parameter.lower):
        assert array.shape == (2,)


def test_dynamic_parameter_requires_npts_or_guess() -> None:
    with pytest.raises(ValueError, match="npts"):
        DynamicParameter()


def test_dynamic_parameter_converts_guess_to_float_array() -> None:
    parameter = DynamicParameter(guess=[1, 2])
    assert isinstance(parameter.guess, np.ndarray)
    assert parameter.guess.dtype == np.float64


def test_dynamic_parameter_is_frozen() -> None:
    parameter = DynamicParameter(guess=[0.0, 0.0])
    with pytest.raises(FrozenInstanceError):
        parameter.value = np.ones(2)  # type: ignore[misc]


def test_dynamic_model_is_abstract() -> None:
    with pytest.raises(TypeError):
        DynamicModel(DynamicParameter(guess=[0.0, 0.0]))  # type: ignore[abstract]


def test_dynamic_model_guess_and_bounds(component_model: type[DynamicModel]) -> None:
    model = component_model(
        DynamicParameter(npts=2, guess=[1.0, 2.0], lower=[0.0, -1.0], upper=[4.0, 5.0])
    )
    assert model.guess == (1.0, 2.0)
    assert model.bounds == ((0.0, -1.0), (4.0, 5.0))


def test_dynamic_model_default_guess_and_bounds(
    component_model: type[DynamicModel],
) -> None:
    model = component_model(DynamicParameter(npts=3))
    assert model.guess == (0.0, 0.0, 0.0)
    assert model.bounds == ((-np.inf,) * 3, (np.inf,) * 3)


def test_model_rejects_dynamic_parameter_field() -> None:
    @dataclass(slots=True, frozen=True)
    class MixedModel(Model):
        weights: DynamicParameter

        def __call__(self, x: np.ndarray, *weights: float) -> np.ndarray:
            return x

    with pytest.raises(ValueError, match="cannot have a DynamicParameter"):
        MixedModel(DynamicParameter(guess=[0.0, 0.0]))


def test_dynamic_model_rejects_parameter_field() -> None:
    @dataclass(slots=True, frozen=True)
    class OffsetModel(DynamicModel):
        offset: Parameter = Parameter()

        def __call__(self, x: np.ndarray, *weights: float) -> np.ndarray:
            return x

    with pytest.raises(ValueError, match="cannot have a base Parameter"):
        OffsetModel(DynamicParameter(guess=[0.0, 0.0]))


def test_dynamic_model_rejects_second_dynamic_parameter() -> None:
    @dataclass(slots=True, frozen=True)
    class TwoWeightsModel(DynamicModel):
        other: DynamicParameter = DynamicParameter(guess=[0.0, 0.0])

        def __call__(self, x: np.ndarray, *weights: float) -> np.ndarray:
            return x

    with pytest.raises(ValueError, match="only one DynamicParameter"):
        TwoWeightsModel(DynamicParameter(guess=[0.0, 0.0]))


def test_dynamic_model_accepts_component_data_field() -> None:
    @dataclass(slots=True, frozen=True)
    class ComponentDataModel(DynamicModel):
        components: np.ndarray = field(default_factory=lambda: np.eye(2))

        def __call__(self, x: np.ndarray, *weights: float) -> np.ndarray:
            return np.asarray(weights) @ self.components

    model = ComponentDataModel(DynamicParameter(npts=2, guess=[1.0, 2.0]))
    assert model.guess == (1.0, 2.0)
    assert np.allclose(model(np.zeros(2), 1.0, 2.0), [1.0, 2.0])


def test_dynamic_model_objective(component_model: type[DynamicModel]) -> None:
    data = XYData(x=[0.0, 1.0, 2.0], y=[0.0, 5.0, 17.0])
    residuals = component_model(DynamicParameter(guess=[0.0, 0.0])).objective(
        (2.0, 3.0), data
    )
    assert np.allclose(residuals, [0.0, 0.0, -1.0])


def test_objective_flattens_2d_residuals() -> None:
    data = XYData(x=[0.0, 1.0, 2.0], y=[[1.0, 4.0, 4.0], [0.0, 3.0, 6.0]])
    residuals = LinearModel().objective((2.0, 1.0), data)
    assert np.allclose(residuals, [0.0, -1.0, 1.0, 1.0, 0.0, -1.0])
