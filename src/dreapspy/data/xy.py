from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from dreapspy.data import ArrayF64


@dataclass(slots=True, frozen=True)
class XYData:
    x: ArrayF64
    y: ArrayF64
    sigma: ArrayF64 | None = None

    def __post_init__(self) -> None:
        x, y = _orient_by_x(self.x, self.y)
        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)
        if self.sigma is None:
            return
        _, sigma = _orient_sigma(self.y, self.sigma)
        object.__setattr__(self, "sigma", sigma)


def _as_array(array_like: Iterable[float]) -> ArrayF64:
    if not isinstance(array_like, Iterable):
        raise TypeError("array-like object is not iterable.")
    array = np.asarray(array_like, dtype=np.float64).squeeze()
    if array.ndim > 2:
        raise ValueError("array-like object has more than 2 dimensions.")
    return array


def _is_1d(array: ArrayF64) -> bool:
    return 1 in array.shape or array.ndim == 1


def _is_monotonic(array: ArrayF64) -> bool:
    minimum_array_size: int = 3
    if array.size < minimum_array_size:
        return False
    d = np.diff(array)
    return bool((d > 0).all() or (d < 0).all())


def _orient_x_by_row(x: Iterable[float]) -> ArrayF64:
    x = _as_array(x)
    if _is_1d(x):
        return x.ravel()
    ordered_axes: tuple[bool, bool] = (
        _is_monotonic(x[0]),
        _is_monotonic(x[:, 0]),
    )
    if not any(ordered_axes) or not ordered_axes[1]:
        return x
    if not ordered_axes[0]:
        return x.T
    axes_ratio = 0.5
    if axes_ratio < np.divide(*x.shape) < (1 / axes_ratio):
        return x
    return x if np.divide(*x.shape) < axes_ratio else x.T


def _orient_by_x(x: Iterable[float], y: Iterable[float]) -> tuple[ArrayF64, ArrayF64]:
    x = _orient_x_by_row(x)
    y = _as_array(y)
    if x.shape == y.shape:
        return x, y
    if x.shape == y.T.shape:
        return x, y.T
    if _is_1d(x) and x.size in y.shape:
        y = y if x.size == y.shape[1] else y.T
        return x.ravel(), y
    raise ValueError(f"x {x.shape} and y {y.shape} have incompatible shapes.")


def _orient_sigma(
    y: Iterable[float],
    sigma: Iterable[float],
) -> tuple[ArrayF64, ArrayF64]:
    y = _as_array(y)
    sigma = _as_array(sigma)
    if y.shape == sigma.shape:
        return y, sigma
    if y.shape == sigma.T.shape:
        return y, sigma.T
    if _is_1d(sigma) and sigma.size in y.shape:
        return y, np.stack([sigma] * (y.size // sigma.size))
    raise ValueError(f"sigma {sigma.shape} and y {y.shape} have incompatible shapes.")
