import numpy as np

from dreapspy.fit.linear import LinearModel
from dreapspy.fit.model import Parameter
from dreapspy.utils import XY


def test_asdf() -> None:
    model = LinearModel()
    x = np.linspace(-5, 5, 100)
    y = model(x, slope=10, intercept=5.5)
    data = XY(x=x, y=y)

    result = model.fit(data)
    slope: Parameter = result.parameters.get("slope")
    intercept: Parameter = result.parameters.get("intercept")
    assert np.allclose((10, 5.5), (slope.value, intercept.value))
