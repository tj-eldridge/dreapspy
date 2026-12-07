from abc import ABC, abstractmethod
from dataclasses import Field, dataclass, fields
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import OptimizeResult, least_squares

from dreapspy.fit.parameter import (
    DynamicParameter,
    FittedDynamicParameter,
    FittedParameter,
    Parameter,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator

    from dreapspy.data import ArrayF64
    from dreapspy.data.xy import XYData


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
        if list(_get_dynamic_fields(self)):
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
        std_err = _stderr(fit, data.sigma is not None)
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
            fit=fit, redchi=_redchi(fit), data=data, parameters=fitted_parameters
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
        n_dynamic = sum(1 for f in _get_dynamic_fields(self))
        if n_dynamic > 1:
            raise ValueError("DynamicModel classes have only one DynamicParameter.")
        if any(f.type in (Parameter, "Parameter") for f in fields(self)):
            raise ValueError("DynamicModel classes cannot have a base Parameter.")

    @property
    def parameters(self) -> dict[str, DynamicParameter]:
        return {f.name: self.dynamic_parameter for f in _get_dynamic_fields(self)}

    @property
    def guess(self) -> tuple[float, ...]:
        return tuple(self.dynamic_parameter.guess)

    @property
    def bounds(self) -> tuple[ArrayF64, ArrayF64]:
        return self.dynamic_parameter.bounds

    def _interweave_fixed(self, parameters: tuple[float, ...]) -> tuple[float, ...]:
        return parameters

    def fit(self, data: XYData) -> Result:
        fit = self._calculate_fit(data)
        std_err = _stderr(fit, data.sigma is not None)
        fitted_parameters = {
            "dynamic_parameter": FittedDynamicParameter(
                value=fit.x, stderr=std_err, constraints=self.dynamic_parameter
            )
        }
        return Result(
            fit=fit, redchi=_redchi(fit), data=data, parameters=fitted_parameters
        )


def _get_dynamic_fields(cls: type[Parameter]) -> Generator[Field]:
    for _field in fields(cls):
        if _field.type in (DynamicParameter, "DynamicParameter"):
            yield _field
