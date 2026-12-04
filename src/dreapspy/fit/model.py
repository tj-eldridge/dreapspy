from abc import ABC, abstractmethod
from dataclasses import Field, dataclass, fields, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import OptimizeResult, least_squares

from dreapspy.fit.parameter import DynamicParameter, FitResult, Parameter

if TYPE_CHECKING:
    from collections.abc import Iterator

    from dreapspy.data import ArrayF64, XYData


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

    def __post_init__(self) -> None:
        if any(f.type == DynamicParameter for f in fields(self)):
            raise ValueError("Base Model classes cannot have a DynamicParameter.")

    def __iter__(self) -> Iterator[Field]:
        return (_field for _field in fields(self))

    @property
    def parameters(self) -> dict[str, Parameter]:
        return {p.name: getattr(self, p.name) for p in self}

    @property
    def fitted_paramters(self) -> dict[str, Parameter]:
        return {name: p for name, p in self.parameters.items() if not p.is_fixed}

    @property
    def fixed_parameters(self) -> dict[str, Parameter]:
        return {name: p for name, p in self.parameters.items() if p.is_fixed}

    @property
    def guess(self) -> tuple[float, ...]:
        return tuple(p.guess for p in self.fitted_paramters.values())

    @property
    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        lower = tuple(p.bound.lower for p in self.fitted_paramters.values())
        upper = tuple(p.bound.upper for p in self.fitted_paramters.values())
        return lower, upper

    def _interweave_fixed(self, parameters: tuple[float, ...]) -> tuple[float, ...]:
        p_iter = iter(parameters)
        return tuple(
            p.fixed_value if p.is_fixed else next(p_iter)
            for p in self.parameters.values()
        )

    def objective(self, parameters: tuple[float, ...], data: XYData) -> ArrayF64:
        if data.sigma is None:
            residuals = self(data.x, *self._interweave_fixed(parameters)) - data.y
        else:
            residuals = (self(data.x, *self._interweave_fixed(parameters)) - data.y) / data.sigma
        return residuals.ravel()

    def _calculate_fit(self, data: XYData) -> OptimizeResult:
        return least_squares(
            self.objective, self.guess, args=(data,), bounds=self.bounds
        )

    def fit(self, data: XYData) -> Result:
        fit = self._calculate_fit(data)
        std_err = _stderr(fit, data.sigma is not None)
        results = zip(fit.x, std_err, self.fitted_paramters.items(), strict=True)
        fitted_parameters = {
            name: replace(parameter, fit=FitResult(value, stderr))
            for value, stderr, (name, parameter) in results
        }
        all_parameters = {**fitted_parameters, **self.fixed_parameters}
        return Result(
            fit=fit, redchi=_redchi(fit), data=data, parameters=all_parameters
        )


def _redchi(fit: OptimizeResult) -> float:
    return np.sum(np.power(fit.fun, 2) / (fit.fun.size - fit.x.size))


def _stderr(fit: OptimizeResult, weighted: bool = False) -> ArrayF64:
    J = fit.jac
    if not weighted:
        return np.sqrt(np.diag(np.linalg.inv(J.T @ J)) * _redchi(fit))
    return np.sqrt(np.diag(np.linalg.inv(J.T @ J)))


@dataclass(slots=True, frozen=True)
class DynamicModel(Model, ABC):
    dynamic_parameter: DynamicParameter

    @abstractmethod
    def __call__(self, x: ArrayF64, *args: np.float64) -> ArrayF64: ...

    def __post_init__(self) -> None:
        n_dynamic = sum(1 for f in fields(self) if f.type == DynamicParameter)
        if n_dynamic > 1:
            raise ValueError("DynamicModel classes have only one DynamicParameter.")
        if any(f.type == Parameter for f in fields(self)):
            raise ValueError("DynamicModel classes cannot have a base Parameter.")

    @property
    def parameters(self) -> dict[str, DynamicParameter]:
        return {
            f.name: self.dynamic_parameter
            for f in fields(self)
            if f.type == DynamicParameter
        }

    @property
    def guess(self) -> tuple[float, ...]:
        return tuple(self.dynamic_parameter.guess)

    @property
    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        return self.dynamic_parameter.bound.as_tuple()

    def fit(self, data: XYData) -> Result:
        fit = self._calculate_fit(data)
        std_err = _stderr(fit, data.sigma is not None)
        fitted_parameters = {
            "dynamic_parameter": replace(
                self.dynamic_parameter, value=fit.x, stderr=std_err
            )
        }
        return Result(
            fit=fit, redchi=_redchi(fit), data=data, parameters=fitted_parameters
        )
