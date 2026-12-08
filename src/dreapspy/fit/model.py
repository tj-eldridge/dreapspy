from abc import ABC, abstractmethod
from collections.abc import Generator, Iterator
from dataclasses import Field, dataclass, fields

import numpy as np
from scipy.optimize import OptimizeResult, least_squares

from dreapspy.data import ArrayF64
from dreapspy.data.xy import XYData
from dreapspy.fit.parameter import DynamicParameter, FittedParameter, Parameter


@dataclass(slots=True, frozen=True)
class Result:
    fit: OptimizeResult
    redchi: float
    data: XYData
    parameters: dict[str, FittedParameter]


@dataclass(slots=True, frozen=True)
class Model(ABC):
    """Base class for models that the fit can use.

    A subclass is a dataclass. Each field is a fit parameter, in field order.
    """

    @abstractmethod
    def __call__(self, x: ArrayF64, *args: np.float64) -> ArrayF64: ...

    def __post_init__(self) -> None:
        if list(self._get_dynamic_fields()):
            raise ValueError("Base Model classes cannot have a DynamicParameter.")

    def __iter__(self) -> Iterator[Field]:
        return (_field for _field in fields(self))

    @property
    def parameters(self) -> dict[str, Parameter]:
        return {p.name: getattr(self, p.name) for p in self}

    @property
    def fitted_parameters(self) -> dict[str, Parameter]:
        return {name: p for name, p in self.parameters.items() if not p.is_fixed}

    @property
    def fixed_parameters(self) -> dict[str, Parameter]:
        return {name: p for name, p in self.parameters.items() if p.is_fixed}

    @property
    def guess(self) -> tuple[float, ...]:
        return tuple(p.guess for p in self.fitted_parameters.values())

    @property
    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        lower = tuple(p.lower_bound for p in self.fitted_parameters.values())
        upper = tuple(p.upper_bound for p in self.fitted_parameters.values())
        return lower, upper

    def _interweave_fixed(self, parameters: tuple[float, ...]) -> tuple[float, ...]:
        p_iter = iter(parameters)
        return tuple(
            p.fixed_value if p.is_fixed else next(p_iter)
            for p in self.parameters.values()
        )

    def objective(self, parameters: tuple[float, ...], data: XYData) -> ArrayF64:
        residuals = self(data.x, *self._interweave_fixed(parameters)) - data.y
        weighted_residuals = residuals if data.sigma is None else residuals / data.sigma
        return weighted_residuals.ravel()

    def _calculate_fit(self, data: XYData) -> OptimizeResult:
        return least_squares(
            self.objective, self.guess, args=(data,), bounds=self.bounds
        )

    def fit(self, data: XYData) -> Result:
        fit = self._calculate_fit(data)
        std_err = self._stderr(fit, data.sigma is not None)
        result = zip(fit.x, std_err, strict=True)
        fitted_parameters: dict[str, FittedParameter] = {}
        for name, parameter in self.parameters.items():
            if parameter.is_fixed:
                fitted = FittedParameter(
                    value=parameter.fixed_value, stderr=np.nan, constraints=parameter
                )
            else:
                fitted = FittedParameter(*next(result), constraints=parameter)
            fitted_parameters[name] = fitted
        return Result(
            fit=fit, redchi=self._redchi(fit), data=data, parameters=fitted_parameters
        )

    @staticmethod
    def _redchi(fit: OptimizeResult) -> float:
        return np.sum(np.power(fit.fun, 2) / (fit.fun.size - fit.x.size))

    def _stderr(self, fit: OptimizeResult, weighted: bool = False) -> ArrayF64:
        J = fit.jac
        if not weighted:
            return np.sqrt(np.diag(np.linalg.inv(J.T @ J)) * self._redchi(fit))
        return np.sqrt(np.diag(np.linalg.inv(J.T @ J)))

    @classmethod
    def _get_dynamic_fields(cls) -> Generator[Field]:
        for _field in fields(cls):
            if _field.type in (DynamicParameter, "DynamicParameter"):
                yield _field
