from dataclasses import astuple, dataclass
from enum import StrEnum
from typing import TYPE_CHECKING
from warnings import warn

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

    from dreapspy.data import ArrayF64


@dataclass(slots=True, frozen=True)
class Bound:
    lower: float
    upper: float


@dataclass(slots=True, frozen=True)
class FitResult:
    value: float = np.nan
    stderr: float = np.nan


@dataclass(slots=True, frozen=True)
class Parameter:
    guess: float = 0.0
    bound: Bound = Bound(-np.inf, np.inf)
    fit: FitResult = FitResult()
    fixed_value: float | None = None

    @property
    def is_fixed(self) -> bool:
        return self.fixed_value is not None


@dataclass(slots=True, frozen=True)
class BoundArray:
    lower: ArrayF64
    upper: ArrayF64

    def as_tuple(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return astuple(self)

    @property
    def size(self) -> int:
        return self.lower.size


@dataclass(slots=True, frozen=True)
class FitArray:
    value: ArrayF64
    stderr: ArrayF64

    @property
    def size(self) -> int:
        return self.value.size


@dataclass(slots=True, frozen=True)
class DynamicParameter(Parameter):
    guess: ArrayF64
    bound: BoundArray
    fit: FitArray
    fixed_value: None

    def __init__(
        self,
        *,
        npts: int | None = None,
        guess: Iterable[float] = (),
        bound: Iterable[Iterable[float]] | BoundArray = (),
        fit: Iterable[Iterable[float]] | FitArray = (),
        fixed_value: None = None,
    ) -> None:
        guess = np.asarray(guess, dtype=np.float64)
        npts: int = _parse_npts(npts, guess)
        guess: ArrayF64 = _parse_guess(npts, guess)
        bound: BoundArray = _parse_bound(npts, bound)
        fit: FitArray = _parse_fit(npts, fit)
        if not (guess.size == bound.size == fit.size):
            raise ValueError("Inconsistent input length for DynamicParameters")
        super().__init__(guess=guess, bound=bound, fit=fit, fixed_value=fixed_value)


def _parse_npts(npts: int | None, guess: ArrayF64) -> int:
    if not npts and not guess.size:
        raise ValueError("npts > 0 or guess must be given.")
    if not npts:
        return guess.size
    if not guess.ndim or not guess.size:
        return npts
    if guess.size != npts:
        warn(
            stacklevel=2,
            category=UserWarning,
            message=f"guess {guess.shape} does not match npts ({npts}) input.",
        )
    return guess.size


def _parse_guess(npts: int, guess: Iterable[float]) -> ArrayF64:
    guess = np.asarray(guess, dtype=np.float64)
    if guess.size and not guess.ndim:
        return np.full(npts, guess)
    return guess if guess.size else np.zeros(npts)


class BoundStatus(StrEnum):
    VALID = "valid"
    INVALID = "invalid"
    TRANSPOSED = "transposed"
    PAIR = "pair"
    NA = "na"


def _validate_bounds(bound: ArrayF64) -> BoundStatus:
    n_bounds: int = 2
    bound = np.atleast_2d(bound)
    if not bound.size:
        return BoundStatus.NA
    if bound.size == n_bounds:
        return BoundStatus.PAIR
    if np.all(np.diff(bound, axis=0) > 0) and bound.shape[0] == 2:
        return BoundStatus.VALID
    if np.all(np.diff(bound) > 0) and bound.shape[1] == 2:
        return BoundStatus.TRANSPOSED
    return BoundStatus.INVALID


def _parse_bound(
    npts: int, bound: Iterable[Iterable[float]] | BoundArray
) -> BoundArray:
    if isinstance(bound, BoundArray):
        return bound
    bound = np.asarray(bound, dtype=np.float64)
    bound_status: BoundStatus = _validate_bounds(bound)
    match bound_status:
        case BoundStatus.PAIR:
            return BoundArray(
                lower=np.full(npts, bound.min(), dtype=np.float64),
                upper=np.full(npts, bound.max(), dtype=np.float64),
            )
        case BoundStatus.VALID:
            return BoundArray(*bound)
        case BoundStatus.TRANSPOSED:
            return BoundArray(*bound.T)
        case BoundStatus.INVALID:
            warn(
                stacklevel=2,
                category=UserWarning,
                message=(
                    f"bounds {bound.shape} are incompatible with guess ({npts}, ), "
                    f"default bounds (lower=-np.inf, upper=np.inf) applied."
                ),
            )
        case BoundStatus.NA:
            pass
    return BoundArray(
        lower=np.full(npts, -np.inf, dtype=np.float64),
        upper=np.full(npts, np.inf, dtype=np.float64),
    )


def _parse_fit(npts: int, fit: Iterable[Iterable[float]] | FitArray) -> FitArray:
    if isinstance(fit, FitArray):
        return fit
    fit = np.asarray(fit, dtype=np.float64)
    if fit.size:
        return FitArray(*fit)
    return FitArray(
        value=np.full(npts, np.nan, dtype=np.float64),
        stderr=np.full(npts, np.nan, dtype=np.float64),
    )
