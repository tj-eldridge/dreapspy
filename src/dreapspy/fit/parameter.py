from dataclasses import dataclass
from typing import TYPE_CHECKING
from warnings import warn

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

    from dreapspy.data import ArrayF64


@dataclass(slots=True, frozen=True)
class Parameter:
    guess: float = 0.0
    lower_bound: float = -np.inf
    upper_bound: float = np.inf
    fixed_value: float | None = None

    @property
    def is_fixed(self) -> bool:
        return self.fixed_value is not None


@dataclass(slots=True, frozen=True)
class FittedParameter:
    value: float
    stderr: float
    constraints: Parameter


@dataclass(slots=True, frozen=True)
class DynamicParameter(Parameter):
    guess: ArrayF64
    lower_bound: ArrayF64
    upper_bound: ArrayF64
    fixed_value: None

    def __init__(
        self,
        *,
        npts: int | None = None,
        guess: Iterable[float] = (),
        lower_bound: Iterable[float] = (),
        upper_bound: Iterable[float] = (),
        fixed_value: None = None,
    ) -> None:
        guess = np.asarray(guess, dtype=np.float64)
        npts: int = _parse_npts(npts, guess)
        guess: ArrayF64 = _parse_guess(npts, guess)
        lower, upper = _parse_bounds(lower_bound, upper_bound)
        if max(lower.size, upper.size) not in (1, guess.size):
            raise ValueError(
                f"Either lower {lower.shape} or upper {upper.shape} bound arrays "
                f"should match guess {guess.shape} shape or be a scalar value."
            )
        super().__init__(
            guess=guess, lower_bound=lower, upper_bound=upper, fixed_value=fixed_value
        )

    @property
    def bounds(self) -> tuple[ArrayF64, ArrayF64]:
        return self.lower_bound, self.upper_bound


@dataclass(slots=True, frozen=True)
class FittedDynamicParameter:
    value: ArrayF64
    stderr: ArrayF64
    constraints: DynamicParameter


def _parse_npts(npts: int | None, guess: ArrayF64) -> int:
    if not npts and not guess.size:
        raise ValueError("npts > 0 or guess must be given.")
    if not npts:
        return guess.size
    if not guess.ndim or not guess.size:
        return npts
    if guess.size != npts:
        warn(
            stacklevel=3,
            category=UserWarning,
            message=f"guess {guess.shape} does not match npts ({npts}) input.",
        )
    return guess.size


def _parse_guess(npts: int, guess: Iterable[float]) -> ArrayF64:
    guess = np.asarray(guess, dtype=np.float64)
    if guess.size and not guess.ndim:
        return np.full(npts, guess)
    if guess.ndim > 1:
        raise ValueError(f"guess {guess.shape} must have 1 dimension.")
    return guess if guess.size else np.zeros(npts)


def _parse_bounds(
    lower: Iterable[float], upper: Iterable[float]
) -> tuple[ArrayF64, ArrayF64]:
    lower = np.asarray(lower, dtype=np.float64)
    upper = np.asarray(upper, dtype=np.float64)
    lower = lower.squeeze() if lower.size else np.asarray(-np.inf)
    upper = upper.squeeze() if upper.size else np.asarray(np.inf)

    valid_sizes = len({lower.size, upper.size} - {1}) <= 1
    valid_ndims = max(lower.ndim, upper.ndim) < 2
    if valid_sizes and valid_ndims and np.all(upper > lower):
        return lower, upper
    warn(
        stacklevel=3,
        category=UserWarning,
        message=(
            "lower and upper bounds are invalid or have incompatible shapes, "
            "default bounds (lower=-np.inf, upper=np.inf) applied."
        ),
    )
    return np.asarray(-np.inf), np.asarray(np.inf)
