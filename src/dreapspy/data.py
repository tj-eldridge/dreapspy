from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

ArrayF64 = npt.NDArray[np.float64]


@dataclass(slots=True, frozen=True)
class XYData:
    x: ArrayF64
    y: ArrayF64
    sigma: ArrayF64 | None = None

    def __post_init__(self) -> None:
        x, y = _order_data(self.x, self.y, name1="x", name2="y")
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        if self.sigma is None:
            return
        sigma, _ = _order_data(self.sigma, self.y, name1="sigma", name2="y")
        object.__setattr__(self, "sigma", sigma)


def _as_array(array_like: Iterable[float]) -> ArrayF64:
    if not isinstance(array_like, Iterable):
        raise TypeError("array-like object is not iterable.")
    return np.asarray(array_like, dtype=np.float64)


def _is_1d(array: ArrayF64) -> bool:
    return 1.0 in array.shape or array.ndim == 1.0


def _is_monotonic(array: ArrayF64) -> bool:
    d = np.diff(array)
    return bool((d > 0).all() or (d < 0).all())


def _ensure_order_by_row(array: Iterable[float]) -> ArrayF64:
    array = _as_array(array)
    if _is_1d(array):
        return array.ravel()
    ordered_axes: tuple[bool, bool] = (
        _is_monotonic(array[0]),
        _is_monotonic(array[:, 0]),
    )
    if not any(ordered_axes) or not ordered_axes[0]:
        return array
    if not ordered_axes[1]:
        return array.T
    axes_ratio = 0.5
    if axes_ratio < np.divide(*array.shape) < (1 / axes_ratio):
        return array
    return array if np.divide(*array.shape) < axes_ratio else array.T


def _order_data(
    ref_array: Iterable[float],
    array: Iterable[float],
    *,
    name1: str = "reference array",
    name2: str = "array",
) -> tuple[ArrayF64, ArrayF64]:
    ref_array = _ensure_order_by_row(ref_array)
    array = _as_array(array)
    if ref_array.shape == array.shape:
        return ref_array, array
    if ref_array.shape == array.T.shape:
        return ref_array, array.T
    if _is_1d(ref_array) and ref_array.size in array.shape:
        array = array if ref_array.size == array.shape[1] else array.T
        return ref_array.ravel(), array
    raise ValueError(
        f"{name1} {ref_array.shape} and {name2} {array.shape} differ in shape."
    )
