from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from dreapspy.data.xy import XYData

_POINTS = np.linspace(0.0, 1.0, 10)
_DATASETS = np.vstack([_POINTS, 2 * _POINTS, 3 * _POINTS])
_SIGMA = np.array(
    [
        [2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 1.0],
        [1.0, 3.0, 2.0, 4.0, 1.0, 3.0, 2.0, 4.0, 1.0, 3.0],
        [3.0, 2.0, 1.0, 2.0, 3.0, 2.0, 1.0, 2.0, 3.0, 2.0],
    ]
)


def test_converts_sequences_to_float_arrays() -> None:
    data = XYData(x=(0, 1, 2), y=[1, 2, 3], sigma=(1, 1, 2))
    for array in (data.x, data.y, data.sigma):
        assert isinstance(array, np.ndarray)
        assert array.dtype == np.float64
    assert np.array_equal(data.y, [1.0, 2.0, 3.0])


def test_sigma_defaults_to_none() -> None:
    assert XYData(x=(0.0, 1.0), y=(1.0, 2.0)).sigma is None


@pytest.mark.parametrize("shape", [(1, 10), (10, 1)])
def test_flattens_single_row_or_column_x(shape: tuple[int, int]) -> None:
    data = XYData(x=_POINTS.reshape(shape), y=_POINTS)
    assert data.x.shape == (10,)
    assert np.array_equal(data.x, _POINTS)


def test_squeezes_single_dataset_y() -> None:
    data = XYData(x=_POINTS, y=_DATASETS[:1])
    assert data.y.shape == (10,)


def test_rejects_more_than_2_dimensions() -> None:
    with pytest.raises(ValueError, match="more than 2"):
        XYData(x=np.ones((2, 3, 4)), y=np.ones((2, 3, 4)))


def test_is_frozen() -> None:
    data = XYData(x=(0.0, 1.0), y=(1.0, 2.0))
    with pytest.raises(FrozenInstanceError):
        data.x = np.zeros(2)  # type: ignore[misc]


def test_rejects_non_iterable() -> None:
    with pytest.raises(TypeError, match="not iterable"):
        XYData(x=1.0, y=1.0)  # type: ignore[arg-type]


@pytest.mark.parametrize("y", [np.ones(9), np.ones((3, 9))])
def test_rejects_y_that_does_not_match_x(y: np.ndarray) -> None:
    with pytest.raises(ValueError, match="incompatible shapes"):
        XYData(x=_POINTS, y=y)


def test_rejects_sigma_that_does_not_match_y() -> None:
    with pytest.raises(ValueError, match="sigma"):
        XYData(x=_POINTS, y=_POINTS, sigma=np.ones(9))


def test_keeps_1d_x_with_y_by_dataset() -> None:
    data = XYData(x=_POINTS, y=_DATASETS)
    assert data.x.shape == (10,)
    assert np.array_equal(data.y, _DATASETS)


def test_transposes_y_by_point_to_y_by_dataset() -> None:
    data = XYData(x=_POINTS, y=_DATASETS.T)
    assert np.array_equal(data.y, _DATASETS)


def test_keeps_2d_x_with_shifted_grids_by_dataset() -> None:
    x = np.vstack([_POINTS, _POINTS + 0.01])
    data = XYData(x=x, y=_DATASETS[:2])
    assert np.array_equal(data.x, x)
    assert np.array_equal(data.y, _DATASETS[:2])


def test_keeps_2d_x_with_identical_grids_by_dataset() -> None:
    x = np.tile(_POINTS, (3, 1))
    data = XYData(x=x, y=_DATASETS)
    assert np.array_equal(data.x, x)
    assert np.array_equal(data.y, _DATASETS)


def test_transposes_2d_x_and_y_by_point_to_by_dataset() -> None:
    x = np.tile(_POINTS, (3, 1))
    data = XYData(x=x.T, y=_DATASETS.T)
    assert np.array_equal(data.x, x)
    assert np.array_equal(data.y, _DATASETS)


def test_transposes_2d_x_with_shifted_grids_by_point() -> None:
    x = np.vstack([_POINTS, _POINTS + 0.02, _POINTS + 0.01])
    data = XYData(x=x.T, y=_DATASETS.T)
    assert np.array_equal(data.x, x)
    assert np.array_equal(data.y, _DATASETS)


def test_transposes_2_shifted_grids_by_point() -> None:
    x = np.vstack([_POINTS, _POINTS + 0.01])
    data = XYData(x=x.T, y=_DATASETS[:2].T)
    assert np.array_equal(data.x, x)
    assert np.array_equal(data.y, _DATASETS[:2])


def test_rejects_2d_x_with_1d_y() -> None:
    with pytest.raises(ValueError, match="incompatible shapes"):
        XYData(x=np.tile(_POINTS, (3, 1)), y=_POINTS)


def test_keeps_2d_sigma_by_dataset() -> None:
    data = XYData(x=_POINTS, y=_DATASETS, sigma=_SIGMA)
    assert np.array_equal(data.sigma, _SIGMA)


def test_transposes_2d_sigma_by_point_to_match_y() -> None:
    data = XYData(x=_POINTS, y=_DATASETS, sigma=_SIGMA.T)
    assert np.array_equal(data.sigma, _SIGMA)


def test_keeps_2d_sigma_with_monotonic_rows_by_dataset() -> None:
    sigma = np.tile(np.linspace(1.0, 2.0, 10), (3, 1))
    data = XYData(x=_POINTS, y=_DATASETS, sigma=sigma)
    assert np.array_equal(data.sigma, sigma)


@pytest.mark.parametrize("shape", [(30,), (5, 6)])
def test_rejects_sigma_with_same_size_but_other_shape(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError, match="sigma"):
        XYData(x=_POINTS, y=_DATASETS, sigma=np.ones(shape))


def test_repeats_1d_sigma_for_each_dataset() -> None:
    sigma = _SIGMA[0]
    data = XYData(x=_POINTS, y=_DATASETS, sigma=sigma)
    assert np.array_equal(data.sigma, np.tile(sigma, (3, 1)))
