from abc import ABC, abstractmethod
from dataclasses import dataclass, fields, replace
from typing import TYPE_CHECKING, Self

import numpy as np
import numpy.typing as npt
from scipy.optimize import OptimizeResult, least_squares

if TYPE_CHECKING:
    from collections.abc import Iterator

ArrayF64 = npt.NDArray[np.float64]


@dataclass(slots=True, frozen=True)
class Parameter:
    initial_guess: np.float64 = 0.0
    lower_bound: np.float64 = -np.inf
    upper_bound: np.float64 = np.inf
    value: np.float64 = np.nan

    def set_value(self, value: np.float64) -> Self:
        return replace(self, value=value)


@dataclass(slots=True, frozen=True, kw_only=True)
class Result:
    fit: OptimizeResult
    model: dict


@dataclass(frozen=True)
class Model(ABC):
    """Base class for models that the fit can use.

    A subclass is a dataclass. Each field is a fit parameter, in field order.
    """

    def __iter__(self) -> Iterator[Parameter]:
        return (p for p in self.__dict__.values() if isinstance(p, Parameter))

    @abstractmethod
    def __call__(self, x: ArrayF64, *args: np.float64) -> ArrayF64: ...

    def __str__(self) -> str:
        return "\n".join(
            f"{f.name}: {getattr(self, f.name).value}"
            for f in fields(self)
            if isinstance(getattr(self, f.name), Parameter)
        )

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

    def residuals(self, x: ArrayF64, y: ArrayF64) -> ArrayF64:
        return self.objective(*self.values, x, y)

    def objective(
        self, parameters: tuple[np.float64, ...], x: ArrayF64, y: ArrayF64
    ) -> ArrayF64:
        """Compute the difference between the model and ``y``.

        Args:
            parameters: The parameter values, in the order of the fields.
            x: The 1D x values.
            y: The 1D y values, paired with ``x``.
        """
        return self(x, *parameters) - y

    @classmethod
    def new(cls, *args: Parameter) -> Self:
        return cls(*args)

    def fit(self, x: ArrayF64, y: ArrayF64) -> Result:
        _fit = least_squares(
            self.objective, self.initial_guess, args=(x, y), bounds=self.bounds
        )
        fp = {
            pname: p.set_value(_fit.x[i])
            for i, (pname, p) in enumerate(self.__dict__.items())
            if isinstance(p, Parameter)
        }
        return Result(fit=_fit, model=fp)


@dataclass(frozen=True)
class LinearModel(Model):
    slope: Parameter = Parameter()
    intercept: Parameter = Parameter()

    def __call__(
        self, x: ArrayF64, slope: np.float64, intercept: np.float64
    ) -> ArrayF64:
        return slope * x + intercept


def test_asdf() -> None:
    print()
    for _ in range(100):
        model = LinearModel()
        x = np.linspace(-5, 5, 100)
        y = model(x, slope=10, intercept=5.5)

        result = model.fit(x, y)
        print(result.model)
