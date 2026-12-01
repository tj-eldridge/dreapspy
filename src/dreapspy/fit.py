from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Self

import numpy as np
import numpy.typing as npt
from scipy.optimize import OptimizeResult, least_squares

if TYPE_CHECKING:
    from collections.abc import Iterator

ArrayF64 = npt.NDArray[np.float64]


@dataclass(slots=True, frozen=True)
class Parameter:
    name: str
    initial_guess: np.float64 = 0.0
    lower_bound: np.float64 = -np.inf
    upper_bound: np.float64 = np.inf
    value: np.float64 = np.nan

    @property
    def v(self) -> np.float64:
        return self.value

    def set_value(self, value: np.float64) -> Self:
        return replace(self, value=value)


def test_ppp() -> None:
    gg = Parameter("gg")
    gg = gg.set_value(10)
    print(gg)


@dataclass(slots=True, frozen=True, kw_only=True)
class Result:
    fit: OptimizeResult
    model: Model


@dataclass(kw_only=True)
class Model(ABC):
    """Base class for models that the fit can use.

    A subclass is a dataclass. Each field is a fit parameter, in field order.
    """

    def __iter__(self) -> Iterator[Parameter]:
        return (p for p in self.__dict__.values() if isinstance(p, Parameter))

    def __call__(self, x: ArrayF64, **kwargs: np.float64) -> ArrayF64:
        return LinearModel().set_by_kwarg(**kwargs).func(x)

    @property
    def parameters(self) -> tuple[Parameter, ...]:
        return tuple(self)

    @property
    def initial_guess(self) -> tuple[np.float64, ...]:
        return tuple(p.initial_guess for p in self.parameters)

    @property
    def bounds(self) -> tuple[tuple[np.float64, ...], tuple[np.float64, ...]]:
        lower = tuple(p.lower_bound for p in self.parameters)
        upper = tuple(p.upper_bound for p in self.parameters)
        return lower, upper

    @property
    def values(self) -> tuple[np.float64, ...]:
        return tuple(p.value for p in self.parameters)

    def set_values(self, *values: np.float64) -> Self:
        for parameter, value in zip(self.parameters, values, strict=True):
            self.update_parameter(parameter, value)
        return self

    def set_by_kwarg(self, **kwargs: np.float64) -> Self:
        print(kwargs)
        print(self.parameters)
        for parameter in self.parameters:
            if parameter.name not in kwargs:
                continue
            self.update_parameter(parameter, kwargs.pop(parameter.name))

        return self

    def update_parameter(self, parameter: Parameter, value: np.float64) -> None:
        setattr(self, parameter.name, parameter.set_value(value))

    @abstractmethod
    def func(self, x: ArrayF64) -> ArrayF64:
        """Evaluate the model at ``x`` with the current parameters.

        Args:
            x: The 1D x values.
        """

    def residuals(
        self, parameters: tuple[float, ...], x: ArrayF64, y: ArrayF64
    ) -> ArrayF64:
        """Compute the difference between the model and ``y``.

        Args:
            parameters: The parameter values, in the order of the fields.
            x: The 1D x values.
            y: The 1D y values, paired with ``x``.
        """
        self.set_values(*parameters)
        return self.func(x) - y


@dataclass
class LinearModel(Model):
    slope: Parameter = Parameter("slope")
    intercept: Parameter = Parameter("intercept")

    def func(self, x: ArrayF64) -> ArrayF64:
        return self.slope.v * x + self.intercept.v


def fit(model: Model, x: ArrayF64, y: ArrayF64) -> Result:
    _fit = least_squares(
        model.residuals, model.initial_guess, args=(x, y), bounds=model.bounds
    )
    return Result(fit=_fit, model=model)


def test_asdf() -> None:
    model = LinearModel()
    x = np.linspace(-5, 5, 100)
    y = model(x, slope=10, intercept=5.5)

    result = fit(model, x, y)
    for parameter in result.model:
        print(f"\n{parameter.name}: {parameter.value}")
