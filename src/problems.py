"""Problemas de Poisson con condiciones de contorno de Dirichlet."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import ClassVar

from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class Poisson1D:
    """Resuelve -u'' = source en (a, b) con valores dados en los extremos."""

    a: float
    b: float
    source: Callable[[NDArray], ArrayLike]
    u_a: float = 0.0
    u_b: float = 0.0

    @property
    def domain(self):
        return self.a, self.b

    def __post_init__(self):
        if not (isfinite(self.a) and isfinite(self.b) and self.a < self.b):
            raise ValueError("Los extremos del intervalo deben ser finitos y cumplir a < b")
        if not (isfinite(self.u_a) and isfinite(self.u_b)):
            raise ValueError("Los valores de contorno deben ser finitos")
        if not callable(self.source):
            raise TypeError("El término fuente debe ser una función")


@dataclass(frozen=True)
class Poisson2D:
    """Resuelve -Δu = source en el cuadrado unidad con contorno nulo."""

    source: Callable[[NDArray, NDArray], ArrayLike]
    domain: ClassVar[tuple[float, float]] = (0.0, 1.0)
    boundary_value: ClassVar[float] = 0.0

    def __post_init__(self):
        if not callable(self.source):
            raise TypeError("El término fuente debe ser una función")
