from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import OptimizeResult, least_squares

from dreapspy.utils import XY, ArrayF64

if TYPE_CHECKING:
    from collections.abc import Iterator


@dataclass(slots=True, frozen=True)
class Parameter:
    value: float = np.nan
    stderr: float = np.nan
    guess: float = 0.0
    lower: float = -np.inf
    upper: float = np.inf


@dataclass(slots=True, frozen=True)
class Result:
    fit: OptimizeResult
    redchi: float
    data: XY
    parameters: dict[str, Parameter]


@dataclass(slots=True, frozen=True)
class Model(ABC):
    """Base class for models that the fit can use.

    A subclass is a dataclass. Each field is a fit parameter, in field order.
    """

    @abstractmethod
    def __call__(self, x: ArrayF64, *args: np.float64) -> ArrayF64: ...

    def __iter__(self) -> Iterator[str]:
        return (name for name in self.__slots__)

    @property
    def parameters(self) -> dict[str, Parameter]:
        return {name: getattr(self, name) for name in self}

    @property
    def guess(self) -> tuple[np.float64, ...]:
        return tuple(p.guess for p in self.parameters.values())

    @property
    def bounds(self) -> tuple[tuple[np.float64, ...], tuple[np.float64, ...]]:
        lower = tuple(p.lower for p in self.parameters.values())
        upper = tuple(p.upper for p in self.parameters.values())
        return lower, upper

    @property
    def values(self) -> tuple[np.float64, ...]:
        return tuple(p.value for p in self.parameters.values())

    def objective(self, parameters: tuple[np.float64, ...], data: XY) -> ArrayF64:
        if data.sigma is None:
            return self(data.x, *parameters) - data.y
        return (self(data.x, *parameters) - data.y) / data.sigma

    def fit(self, data: XY) -> Result:
        fit = least_squares(
            self.objective, self.guess, args=(data,), bounds=self.bounds
        )
        weighted: bool = data.sigma is not None
        std_err = _stderr(fit, weighted)
        results = zip(fit.x, std_err, self.parameters.items(), strict=True)

        fitted_parameters = {
            name: replace(parameter, value=value, stderr=stderr)
            for value, stderr, (name, parameter) in results
        }
        return Result(
            fit=fit, redchi=_redchi(fit), data=data, parameters=fitted_parameters
        )


def _redchi(fit: OptimizeResult) -> float:
    return np.sum(np.power(fit.fun, 2) / (fit.fun.size - fit.x.size))


def _stderr(fit: OptimizeResult, weighted: bool = False) -> ArrayF64:
    J = fit.jac
    if not weighted:
        return np.sqrt(np.diag(np.linalg.inv(J.T @ J)) * _redchi(fit))
    return np.sqrt(np.diag(np.linalg.inv(J.T @ J)))
