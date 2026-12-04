from dataclasses import astuple, dataclass
from typing import TYPE_CHECKING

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


@dataclass(slots=True, frozen=True)
class FitArray:
    value: ArrayF64
    stderr: ArrayF64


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
        bound: Iterable[Iterable[float]] = (),
        fit: Iterable[Iterable[float]] = (),
    ) -> None:
        guess = np.asarray(guess, dtype=np.float64)
        npts = _parse_npts(npts, guess)
        guess = _parse_guess(npts, guess)
        bound = _parse_bound(npts, bound)
        fit = _parse_fit(npts, fit)
        super().__init__(guess=guess, bound=bound, fit=fit, fixed_value=None)


def _parse_npts(npts: int | None, guess: ArrayF64) -> int:
    if npts is None and not guess.size:
        raise ValueError("npts or guess must be given.")
    if not guess.size:
        return npts
    return guess.size


def _parse_guess(npts: int, guess: Iterable[float]) -> ArrayF64:
    guess = np.asarray(guess, dtype=np.float64)
    return guess if guess.size else np.zeros(npts)


def _parse_bound(npts: int, bound: Iterable[Iterable[float]]) -> BoundArray:
    bound = np.asarray(bound, dtype=np.float64)
    if bound.size:
        return BoundArray(*bound)
    return BoundArray(
        lower=np.full(npts, -np.inf, dtype=np.float64),
        upper=np.full(npts, np.inf, dtype=np.float64),
    )


def _parse_fit(npts: int, fit: Iterable[Iterable[float]]) -> FitArray:
    fit = np.asarray(fit, dtype=np.float64)
    if fit.size:
        return FitArray(*fit)
    return FitArray(
        value=np.full(npts, np.nan, dtype=np.float64),
        stderr=np.full(npts, np.nan, dtype=np.float64),
    )
