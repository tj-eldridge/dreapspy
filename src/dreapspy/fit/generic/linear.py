from dataclasses import dataclass
from typing import TYPE_CHECKING

from dreapspy.fit.model import Model
from dreapspy.fit.parameter import Parameter

if TYPE_CHECKING:
    from dreapspy.data import ArrayF64


@dataclass(slots=True, frozen=True)
class LinearModel(Model):
    slope: Parameter = Parameter()
    intercept: Parameter = Parameter()

    def __call__(self, x: ArrayF64, slope: float, intercept: float) -> ArrayF64:
        return slope * x + intercept
