from dataclasses import FrozenInstanceError, dataclass, field

import numpy as np
import pytest
from scipy.optimize import OptimizeResult

from dreapspy.data.xy import XYData
from dreapspy.fit.model import DynamicModel, Model, Result
from dreapspy.fit.parameter import (
    DynamicParameter,
    FittedDynamicParameter,
    FittedParameter,
    Parameter,
)

_X = np.linspace(-2.0, 2.0, 21)
_Y = 1.0 + 2.0 * _X + 3.0 * _X**2


def test_result_stores_fields() -> None:
    fit = OptimizeResult(x=np.array([1.0]))
    data = XYData(x=[0.0, 1.0], y=[2.0, 3.0])
    parameters = {
        "a": FittedParameter(value=1.0, stderr=0.1, constraints=Parameter(guess=1.0))
    }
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


def test_model_is_frozen(quadratic_model: type[Model]) -> None:
    model = quadratic_model()
    with pytest.raises(FrozenInstanceError):
        model.a = Parameter()  # type: ignore[misc]


def test_model_parameters_keep_field_order(quadratic_model: type[Model]) -> None:
    b = Parameter(fixed_value=2.0)
    model = quadratic_model(b=b)
    assert [f.name for f in model] == ["a", "b", "c"]
    assert list(model.parameters) == ["a", "b", "c"]
    assert model.parameters["b"] is b


def test_model_splits_fitted_and_fixed_parameters(
    quadratic_model: type[Model],
) -> None:
    model = quadratic_model(b=Parameter(fixed_value=2.0))
    assert list(model.fitted_parameters) == ["a", "c"]
    assert list(model.fixed_parameters) == ["b"]


def test_model_default_guess_and_bounds(quadratic_model: type[Model]) -> None:
    model = quadratic_model()
    assert model.guess == (0.0, 0.0, 0.0)
    assert model.bounds == ((-np.inf,) * 3, (np.inf,) * 3)


def test_model_guess_and_bounds_skip_fixed_parameters(
    quadratic_model: type[Model],
) -> None:
    model = quadratic_model(
        a=Parameter(guess=1.0, lower_bound=0.0, upper_bound=5.0),
        b=Parameter(guess=9.0, lower_bound=8.0, upper_bound=10.0, fixed_value=2.0),
        c=Parameter(guess=3.0, lower_bound=-1.0, upper_bound=4.0),
    )
    assert model.guess == (1.0, 3.0)
    assert model.bounds == ((0.0, -1.0), (5.0, 4.0))


def test_objective_unweighted(quadratic_model: type[Model]) -> None:
    data = XYData(x=[0.0, 1.0, 2.0], y=[1.0, 4.0, 4.0])
    residuals = quadratic_model().objective((1.0, 2.0, 0.0), data)
    assert np.allclose(residuals, [0.0, -1.0, 1.0])


def test_objective_weighted(quadratic_model: type[Model]) -> None:
    data = XYData(x=[0.0, 1.0, 2.0], y=[1.0, 4.0, 4.0], sigma=[1.0, 2.0, 0.5])
    residuals = quadratic_model().objective((1.0, 2.0, 0.0), data)
    assert np.allclose(residuals, [0.0, -0.5, 2.0])


def test_objective_flattens_2d_residuals(quadratic_model: type[Model]) -> None:
    data = XYData(x=[0.0, 1.0, 2.0], y=[[1.0, 4.0, 4.0], [0.0, 3.0, 6.0]])
    residuals = quadratic_model().objective((1.0, 2.0, 0.0), data)
    assert np.allclose(residuals, [0.0, -1.0, 1.0, 1.0, 0.0, -1.0])


def test_objective_puts_fixed_value_in_field_position(
    quadratic_model: type[Model],
) -> None:
    data = XYData(x=[0.0, 1.0, 2.0], y=[1.0, 6.0, 17.0])
    model = quadratic_model(b=Parameter(fixed_value=2.0))
    residuals = model.objective((1.0, 3.0), data)
    assert np.allclose(residuals, [0.0, 0.0, 0.0])


def test_fit_with_fixed_parameter(quadratic_model: type[Model]) -> None:
    model = quadratic_model(b=Parameter(fixed_value=2.0))
    result = model.fit(XYData(x=_X, y=_Y))
    assert result.parameters["a"].value == pytest.approx(1.0)
    assert result.parameters["c"].value == pytest.approx(3.0)
    assert result.parameters["b"].constraints.fixed_value == 2.0
    assert result.parameters["b"].value == 2.0
    assert np.isnan(result.parameters["b"].stderr)
    assert result.fit.x.size == 2


def test_fit_result_keeps_field_order(quadratic_model: type[Model]) -> None:
    model = quadratic_model(b=Parameter(fixed_value=2.0))
    result = model.fit(XYData(x=_X, y=_Y))
    assert list(result.parameters) == ["a", "b", "c"]


def test_model_rejects_dynamic_parameter_field() -> None:
    @dataclass(slots=True, frozen=True)
    class MixedModel(Model):
        weights: DynamicParameter

        def __call__(self, x: np.ndarray, *weights: float) -> np.ndarray:
            return x

    with pytest.raises(ValueError, match="cannot have a DynamicParameter"):
        MixedModel(DynamicParameter(guess=[0.0, 0.0]))


def test_dynamic_model_is_abstract() -> None:
    with pytest.raises(TypeError):
        DynamicModel(DynamicParameter(guess=[0.0, 0.0]))  # type: ignore[abstract]


def test_dynamic_model_guess_and_bounds(component_model: type[DynamicModel]) -> None:
    model = component_model(DynamicParameter(guess=[1.0, 2.0]))
    assert model.guess == (1.0, 2.0)
    assert model.bounds == (-np.inf, np.inf)


def test_dynamic_model_bounds_come_from_parameter(
    component_model: type[DynamicModel],
) -> None:
    parameter = DynamicParameter(
        guess=[1.0, 2.0], lower_bound=[0.0, 1.0], upper_bound=[5.0, 6.0]
    )
    lower, upper = component_model(parameter).bounds
    assert np.array_equal(lower, [0.0, 1.0])
    assert np.array_equal(upper, [5.0, 6.0])


def test_dynamic_model_parameters(component_model: type[DynamicModel]) -> None:
    parameter = DynamicParameter(guess=[0.0, 0.0])
    model = component_model(parameter)
    assert model.parameters == {"dynamic_parameter": parameter}
    assert model.fixed_parameters == {}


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
        other: DynamicParameter

        def __call__(self, x: np.ndarray, *weights: float) -> np.ndarray:
            return x

    with pytest.raises(ValueError, match="only one DynamicParameter"):
        TwoWeightsModel(
            DynamicParameter(guess=[0.0, 0.0]), DynamicParameter(guess=[0.0, 0.0])
        )


def test_dynamic_model_accepts_component_data_field() -> None:
    @dataclass(slots=True, frozen=True)
    class ComponentDataModel(DynamicModel):
        components: np.ndarray = field(default_factory=lambda: np.eye(2))

        def __call__(self, x: np.ndarray, *weights: float) -> np.ndarray:
            return np.asarray(weights) @ self.components

    model = ComponentDataModel(DynamicParameter(guess=[1.0, 2.0]))
    assert model.guess == (1.0, 2.0)
    assert np.allclose(model(np.zeros(2), 1.0, 2.0), [1.0, 2.0])


def test_dynamic_model_objective(component_model: type[DynamicModel]) -> None:
    data = XYData(x=[0.0, 1.0, 2.0], y=[0.0, 5.0, 17.0])
    model = component_model(DynamicParameter(guess=[0.0, 0.0]))
    residuals = model.objective((2.0, 3.0), data)
    assert np.allclose(residuals, [0.0, 0.0, -1.0])


def test_dynamic_model_fit(component_model: type[DynamicModel]) -> None:
    data = XYData(x=_X, y=2 * _X + 3 * _X**2)

    result = component_model(DynamicParameter(guess=[0.0, 0.0])).fit(data)

    weights = result.parameters["dynamic_parameter"]
    assert isinstance(weights, FittedDynamicParameter)
    assert np.array_equal(weights.constraints.guess, [0.0, 0.0])
    assert np.allclose(weights.value, [2.0, 3.0])
    assert weights.stderr == pytest.approx([0.0, 0.0], abs=1e-8)


def test_dynamic_model_fit_respects_bounds(
    component_model: type[DynamicModel],
) -> None:
    data = XYData(x=_X, y=2 * _X + 3 * _X**2)
    parameter = DynamicParameter(
        guess=[0.0, 0.0], lower_bound=[-np.inf, -np.inf], upper_bound=[np.inf, 2.5]
    )

    weights = component_model(parameter).fit(data).parameters["dynamic_parameter"]

    assert weights.value[1] == pytest.approx(2.5, abs=1e-6)
    assert weights.value[0] == pytest.approx(2.0, abs=1e-6)
