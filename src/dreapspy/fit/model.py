from abc import ABC, abstractmethod
from dataclasses import Field, dataclass, fields, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import OptimizeResult, least_squares

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from dreapspy.data import ArrayF64, XYData


@dataclass(slots=True, frozen=True)
class Parameter:
    value: float = np.nan
    stderr: float = np.nan
    guess: float = 0.0
    lower: float = -np.inf
    upper: float = np.inf


@dataclass(slots=True, frozen=True)
class DynamicParameter(Parameter):
    value: ArrayF64
    stderr: ArrayF64
    guess: ArrayF64
    lower: ArrayF64
    upper: ArrayF64

    def __init__(
        self,
        npts: int,
        guess: Iterable[float] = (),
        lower: Iterable[float] = (),
        upper: Iterable[float] = (),
    ) -> None:
        object.__setattr__(self, "value", np.full((npts,), np.nan, dtype=np.float64))
        object.__setattr__(self, "stderr", np.full((npts,), np.nan, dtype=np.float64))
        guess = np.zeros(npts, dtype=np.float64) if guess == () else guess
        object.__setattr__(self, "guess", guess)
        lower = np.full((npts,), -np.inf, dtype=np.float64) if lower == () else lower
        object.__setattr__(self, "lower", lower)
        upper = np.full((npts,), np.inf, dtype=np.float64) if upper == () else upper
        object.__setattr__(self, "upper", upper)


@dataclass(slots=True, frozen=True)
class Result:
    fit: OptimizeResult
    redchi: float
    data: XYData
    parameters: dict[str, Parameter]


@dataclass(slots=True, frozen=True)
class Model(ABC):
    """Base class for models that the fit can use.

    A subclass is a dataclass. Each field is a fit parameter, in field order.
    """

    @abstractmethod
    def __call__(self, x: ArrayF64, *args: np.float64) -> ArrayF64: ...

    def __iter__(self) -> Iterator[Field]:
        return (_field for _field in fields(self))

    @property
    def parameters(self) -> dict[str, Parameter]:
        return {p.name: getattr(self, p.name) for p in self}

    @property
    def guess(self) -> tuple[float, ...]:
        return tuple(p.guess for p in self.parameters.values())

    @property
    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        lower = tuple(p.lower for p in self.parameters.values())
        upper = tuple(p.upper for p in self.parameters.values())
        return lower, upper

    def objective(self, parameters: tuple[float, ...], data: XYData) -> ArrayF64:
        if data.sigma is None:
            residuals = self(data.x, *parameters) - data.y
        else:
            residuals = (self(data.x, *parameters) - data.y) / data.sigma
        return residuals.ravel()

    def _calculate_fit(self, data: XYData) -> OptimizeResult:
        return least_squares(
            self.objective, self.guess, args=(data,), bounds=self.bounds
        )

    def fit(self, data: XYData) -> Result:
        fit = self._calculate_fit(data)
        std_err = _stderr(fit, data.sigma is not None)
        results = zip(fit.x, std_err, self.parameters.items(), strict=True)
        fitted_parameters = {
            name: replace(parameter, value=value, stderr=stderr)
            for value, stderr, (name, parameter) in results
        }
        return Result(
            fit=fit, redchi=_redchi(fit), data=data, parameters=fitted_parameters
        )


@dataclass(slots=True, frozen=True)
class DynamicModel(Model, ABC):
    dynamic_parameter: DynamicParameter

    @abstractmethod
    def __call__(self, x: ArrayF64, *args: np.float64) -> ArrayF64: ...

    def __post_init__(self) -> None:
        if len(fields(self)) > 1:
            raise ValueError("DynamicModel classes have only one DynamicParameter.")

    @property
    def guess(self) -> tuple[float, ...]:
        return tuple(self.dynamic_parameter.guess)

    @property
    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return tuple(self.dynamic_parameter.lower), tuple(self.dynamic_parameter.upper)

    def fit(self, data: XYData) -> Result:
        fit = self._calculate_fit(data)
        std_err = _stderr(fit, data.sigma is not None)
        fitted_parameters = {
            "d_param": replace(self.dynamic_parameter, value=fit.x, stderr=std_err)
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
