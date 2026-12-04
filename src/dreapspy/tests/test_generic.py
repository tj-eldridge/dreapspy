from typing import TYPE_CHECKING

import numpy as np
import pytest

from dreapspy.data import XYData
from dreapspy.fit.generic.linear import LinearModel
from dreapspy.fit.parameter import Bound, Parameter

if TYPE_CHECKING:
    from dreapspy.fit.model import Result


def _assert_fit(
    result: Result,
    values: tuple[float, float],
    stderrs: tuple[float, float],
    redchi: float,
    rel: float = 1e-7,
) -> None:
    slope = result.parameters["slope"].fit
    intercept = result.parameters["intercept"].fit
    assert (slope.value, intercept.value) == pytest.approx(values, rel=rel)
    assert (slope.stderr, intercept.stderr) == pytest.approx(stderrs, rel=rel)
    assert result.redchi == pytest.approx(redchi, rel=rel)


def test_linear_model_parameter_order() -> None:
    assert list(LinearModel().parameters) == ["slope", "intercept"]


def test_linear_model_default_guess_and_bounds() -> None:
    model = LinearModel()
    assert model.guess == (0.0, 0.0)
    assert model.bounds == ((-np.inf, -np.inf), (np.inf, np.inf))


def test_linear_model_call() -> None:
    x = np.array([-1.0, 0.0, 2.0])
    assert np.allclose(LinearModel()(x, 3.0, 1.0), [-2.0, 1.0, 7.0])


def test_fit_noiseless_line() -> None:
    model = LinearModel()
    x = np.linspace(-5, 5, 100)
    data = XYData(x=x, y=model(x, slope=10, intercept=5.5))

    result = model.fit(data)

    slope = result.parameters["slope"].fit
    intercept = result.parameters["intercept"].fit
    assert (slope.value, intercept.value) == pytest.approx((10, 5.5))
    assert (slope.stderr, intercept.stderr) == pytest.approx((0, 0), abs=1e-10)
    assert result.redchi == pytest.approx(0, abs=1e-20)


def test_fit_unweighted_known_answer(small_data: XYData) -> None:
    result = LinearModel().fit(small_data)
    _assert_fit(
        result,
        values=(0.8, 1.4),
        stderrs=(np.sqrt(0.12), np.sqrt(0.72)),
        redchi=1.2,
    )


def test_fit_weighted_uniform_sigma_known_answer(small_data: XYData) -> None:
    data = XYData(x=small_data.x, y=small_data.y, sigma=np.full(5, 2.0))
    result = LinearModel().fit(data)
    _assert_fit(
        result,
        values=(0.8, 1.4),
        stderrs=(np.sqrt(0.4), np.sqrt(2.4)),
        redchi=0.3,
    )


def test_fit_weighted_known_answer(weighted_small_data: XYData) -> None:
    result = LinearModel().fit(weighted_small_data)
    _assert_fit(
        result,
        values=(355 / 509, 784 / 509),
        stderrs=(np.sqrt(56 / 509), np.sqrt(324 / 509)),
        redchi=283 / 509,
    )


def test_fit_norris_certified_values(norris_data: XYData) -> None:
    result = LinearModel().fit(norris_data)
    _assert_fit(
        result,
        values=(1.00211681802045, -0.262323073774029),
        stderrs=(0.429796848199937e-03, 0.232818234301152),
        redchi=0.782864662630069,
        rel=1e-6,
    )
    assert np.sum(result.fit.fun**2) == pytest.approx(26.6173985294224, rel=1e-6)


def test_fit_weighted_stderr_does_not_depend_on_y(weighted_small_data: XYData) -> None:
    other = XYData(
        x=weighted_small_data.x,
        y=(9.0, -2.0, 4.0, 0.0, 7.0),
        sigma=weighted_small_data.sigma,
    )
    first = LinearModel().fit(weighted_small_data)
    second = LinearModel().fit(other)
    for name in ("slope", "intercept"):
        assert first.parameters[name].fit.stderr == pytest.approx(
            second.parameters[name].fit.stderr
        )


def test_fit_weighted_stderr_scales_with_sigma(weighted_small_data: XYData) -> None:
    scaled = XYData(
        x=weighted_small_data.x,
        y=weighted_small_data.y,
        sigma=3 * weighted_small_data.sigma,
    )
    first = LinearModel().fit(weighted_small_data)
    second = LinearModel().fit(scaled)
    for name in ("slope", "intercept"):
        assert second.parameters[name].fit.value == pytest.approx(
            first.parameters[name].fit.value
        )
        assert second.parameters[name].fit.stderr == pytest.approx(
            3 * first.parameters[name].fit.stderr
        )
    assert second.redchi == pytest.approx(first.redchi / 9)


def test_fit_result_keeps_data_and_parameter_settings(small_data: XYData) -> None:
    model = LinearModel(
        slope=Parameter(guess=1.0, bound=Bound(-10.0, 10.0)),
        intercept=Parameter(guess=2.0),
    )

    result = model.fit(small_data)

    assert result.data is small_data
    assert list(result.parameters) == ["slope", "intercept"]
    slope = result.parameters["slope"]
    assert (slope.guess, slope.bound) == (1.0, Bound(-10.0, 10.0))
    assert result.parameters["intercept"].guess == 2.0
    assert np.isnan(model.slope.fit.value)


def test_fit_respects_bounds(small_data: XYData) -> None:
    model = LinearModel(slope=Parameter(bound=Bound(-np.inf, 0.5)))
    result = model.fit(small_data)
    assert result.parameters["slope"].fit.value == pytest.approx(0.5, abs=1e-6)
    assert result.parameters["intercept"].fit.value == pytest.approx(2.0, abs=1e-5)


def test_fit_fixed_slope_known_answer(small_data: XYData) -> None:
    model = LinearModel(slope=Parameter(fixed_value=0.8))
    result = model.fit(small_data)
    intercept = result.parameters["intercept"].fit
    assert intercept.value == pytest.approx(1.4)
    assert intercept.stderr == pytest.approx(np.sqrt(0.18))
    assert result.redchi == pytest.approx(0.9)
    assert result.parameters["slope"].fit.value == 0.8


def test_fit_fixed_intercept_changes_slope(small_data: XYData) -> None:
    model = LinearModel(intercept=Parameter(fixed_value=0.0))
    result = model.fit(small_data)
    assert result.parameters["slope"].fit.value == pytest.approx(38 / 30)


def test_fit_2d_y_shares_parameters_across_datasets() -> None:
    x = np.linspace(0.0, 2.0, 20)
    data = XYData(x=x, y=np.vstack([2 * x + 1.0, 2 * x + 1.5]))
    result = LinearModel().fit(data)
    slope = result.parameters["slope"].fit
    intercept = result.parameters["intercept"].fit
    assert (slope.value, intercept.value) == pytest.approx((2.0, 1.25))
    assert result.fit.fun.size == 40


def test_fit_2d_y_with_2d_sigma_matches_stacked_1d_fit() -> None:
    x = np.linspace(0.0, 2.0, 5)
    y = np.array([[1.0, 2.2, 2.9, 4.1, 5.0], [1.2, 1.9, 3.1, 3.8, 5.2]])
    sigma = np.array([[1.0, 2.0, 1.0, 2.0, 1.0], [2.0, 1.0, 2.0, 1.0, 2.0]])
    stacked = XYData(x=np.tile(x, 2), y=y.ravel(), sigma=sigma.ravel())
    first = LinearModel().fit(XYData(x=x, y=y, sigma=sigma))
    second = LinearModel().fit(stacked)
    for name in ("slope", "intercept"):
        assert first.parameters[name].fit.value == pytest.approx(
            second.parameters[name].fit.value
        )
        assert first.parameters[name].fit.stderr == pytest.approx(
            second.parameters[name].fit.stderr
        )
