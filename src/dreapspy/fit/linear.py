from dataclasses import dataclass

import numpy as np


from dreapspy.fit.model import Model, Parameter, ArrayF64


@dataclass(slots=True, frozen=True)
class LinearModel(Model):
    slope: Parameter = Parameter()
    intercept: Parameter = Parameter()

    def __call__(
        self, x: ArrayF64, slope: np.float64, intercept: np.float64
    ) -> ArrayF64:
        return slope * x + intercept
