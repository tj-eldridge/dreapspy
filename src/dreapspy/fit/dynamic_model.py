from abc import ABC, abstractmethod
from dataclasses import dataclass, fields

import numpy as np
from scipy.optimize import OptimizeResult

from dreapspy.data import ArrayF64
from dreapspy.data.xy import XYData
from dreapspy.fit.model import Model
from dreapspy.fit.parameter import DynamicParameter, FittedDynamicParameter, Parameter


@dataclass(slots=True, frozen=True)
class DynamicResult:
    fit: OptimizeResult
    redchi: float
    data: XYData
    parameters: dict[str, FittedDynamicParameter]


@dataclass(slots=True, frozen=True)
class DynamicModel(Model, ABC):
    dynamic_parameter: DynamicParameter

    @abstractmethod
    def __call__(self, x: ArrayF64, *args: np.float64) -> ArrayF64: ...

    def __post_init__(self) -> None:
        n_dynamic = sum(1 for _ in self._get_dynamic_fields())
        if n_dynamic > 1:
            raise ValueError("DynamicModel classes have only one DynamicParameter.")
        if any(f.type in (Parameter, "Parameter") for f in fields(self)):
            raise ValueError("DynamicModel classes cannot have a base Parameter.")

    @property
    def parameters(self) -> dict[str, DynamicParameter]:
        return {f.name: self.dynamic_parameter for f in self._get_dynamic_fields()}

    @property
    def guess(self) -> tuple[float, ...]:
        return tuple(self.dynamic_parameter.guess)

    @property
    def bounds(self) -> tuple[ArrayF64, ArrayF64]:
        return self.dynamic_parameter.bounds

    def _interweave_fixed(self, parameters: tuple[float, ...]) -> tuple[float, ...]:
        return parameters

    def fit(self, data: XYData) -> DynamicResult:
        fit = self._calculate_fit(data)
        std_err = self._stderr(fit, data.sigma is not None)
        fitted_parameters = {
            "dynamic_parameter": FittedDynamicParameter(
                value=fit.x, stderr=std_err, constraints=self.dynamic_parameter
            )
        }
        return DynamicResult(
            fit=fit, redchi=self._redchi(fit), data=data, parameters=fitted_parameters
        )
