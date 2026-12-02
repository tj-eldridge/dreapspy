from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

ArrayF64 = npt.NDArray[np.float64]


@dataclass(slots=True, frozen=True)
class XY:
    x: ArrayF64
    y: ArrayF64
    sigma: ArrayF64 | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "x", np.asarray(self.x, dtype=np.float64))
        object.__setattr__(self, "y", np.asarray(self.y, dtype=np.float64))
        if self.x.shape != self.y.shape:
            raise ValueError(f"x {self.x.shape} and y {self.y.shape} differ in shape")
        if self.sigma is None:
            return
        object.__setattr__(self, "sigma", np.asarray(self.sigma, dtype=np.float64))
        if self.x.shape != self.sigma.shape:
            raise ValueError(f"sigma {self.sigma.shape} differs from data in shape")
