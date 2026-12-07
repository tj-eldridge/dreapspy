from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest

from dreapspy.data.xy import XYData
from dreapspy.fit.model import DynamicModel, Model
from dreapspy.fit.parameter import Parameter

if TYPE_CHECKING:
    from dreapspy.data import ArrayF64


@dataclass(slots=True, frozen=True)
class _QuadraticModel(Model):
    """Return ``a + b * x + c * x**2``."""

    a: Parameter = Parameter()
    b: Parameter = Parameter()
    c: Parameter = Parameter()

    def __call__(self, x: ArrayF64, a: float, b: float, c: float) -> ArrayF64:
        return a + b * x + c * x**2


@dataclass(slots=True, frozen=True)
class _ComponentModel(DynamicModel):
    """Return a weighted sum of the components ``x`` and ``x**2``."""

    def __call__(self, x: ArrayF64, *weights: float) -> ArrayF64:
        return np.asarray(weights) @ np.vstack([x, x**2])


@pytest.fixture
def quadratic_model() -> type[_QuadraticModel]:
    """Return a model class with three scalar parameters."""
    return _QuadraticModel


@pytest.fixture
def component_model() -> type[_ComponentModel]:
    """Return a dynamic model class with two components."""
    return _ComponentModel


@pytest.fixture
def norris_data() -> XYData:
    """Return the NIST StRD Norris dataset.

    Source: https://www.itl.nist.gov/div898/strd/lls/data/Norris.shtml.
    """
    x = (
        0.2, 337.4, 118.2, 884.6, 10.1, 226.5, 666.3, 996.3, 448.6, 777.0, 558.2, 0.4,
        0.6, 775.5, 666.9, 338.0, 447.5, 11.6, 556.0, 228.1, 995.8, 887.6, 120.2, 0.3,
        0.3, 556.8, 339.1, 887.2, 999.0, 779.0, 11.1, 118.3, 229.2, 669.1, 448.9, 0.5,
    )  # fmt: skip
    y = (
        0.1, 338.8, 118.1, 888.0, 9.2, 228.1, 668.5, 998.5, 449.1, 778.9, 559.2, 0.3,
        0.1, 778.1, 668.8, 339.3, 448.9, 10.8, 557.7, 228.3, 998.0, 888.8, 119.6, 0.3,
        0.6, 557.6, 339.3, 888.0, 998.5, 778.9, 10.2, 117.6, 228.9, 668.4, 449.2, 0.2,
    )  # fmt: skip
    return XYData(x=x, y=y)


@pytest.fixture
def small_data() -> XYData:
    """Return a 5-point dataset with closed-form least-squares answers."""
    return XYData(x=(0.0, 1.0, 2.0, 3.0, 4.0), y=(1.0, 3.0, 2.0, 5.0, 4.0))


@pytest.fixture
def weighted_small_data(small_data: XYData) -> XYData:
    """Return the 5-point dataset with non-uniform sigma."""
    return XYData(x=small_data.x, y=small_data.y, sigma=(1.0, 1.0, 2.0, 2.0, 1.0))
