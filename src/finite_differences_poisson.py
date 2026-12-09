"""Diferencias finitas centradas para la ecuación de Poisson en 1D y 2D."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.sparse import diags, eye, kron
from scipy.sparse.linalg import spsolve

from .measures import solution_measures
from .problems import Poisson1D, Poisson2D


def _tridiagonal(n): # matriz tridiagonal de tamaño n x n con 2 en la diagonal principal y -1 en las diagonales adyacentes (T)
    return diags([-1.0, 2.0, -1.0], offsets=(-1, 0, 1), shape=(n, n), format="csr")


@dataclass(frozen=True)
class FiniteDifferencesPoisson(ABC):
    """Interfaz común para los métodos de diferencias finitas de Poisson de los notebooks."""

    problem: Poisson1D | Poisson2D
    n_intervals: int

    def __post_init__(self):
        if index(self.n_intervals) < 2:
            raise ValueError("El número de subintervalos debe ser al menos 2")

    def _grid(self):
        a, b = self.problem.domain
        h = (b - a) / self.n_intervals
        x = np.linspace(a, b, self.n_intervals + 1)
        return x, h, self.n_intervals - 1

    @abstractmethod
    def solve(self):
        """Devuelve los ejes de la malla y la solución, incluidos los nodos de contorno."""

    @abstractmethod
    def measures(self, u, u_exact=None):
        """Calcula el residuo discreto, el error de contorno y, opcionalmente, el error exacto."""


@dataclass(frozen=True)
class FiniteDifferences1D(FiniteDifferencesPoisson):
    """Diferencias finitas de segundo orden en un intervalo."""

    problem: Poisson1D

    def _rhs(self, x, h, u_a, u_b): #construye b del sistema Au=b
        x_interior = x[1:-1]
        rhs = np.broadcast_to(self.problem.source(x_interior), x_interior.shape)
        rhs = rhs.astype(float, copy=True)
        rhs[0] += u_a / h**2
        rhs[-1] += u_b / h**2
        return rhs

    def solve(self):
        a, b = self.problem.domain
        u_a, u_b = self.problem.u_a, self.problem.u_b
        f = self.problem.source
        N = self.n_intervals

        h = (b - a) / N
        x = np.linspace(a, b, N + 1)
        x_interior = x[1:-1]
        n = N - 1

        A = _tridiagonal(n) / h**2
        rhs = np.broadcast_to(f(x_interior), (n,)).astype(float, copy=True)
        rhs[0] += u_a / h**2
        rhs[-1] += u_b / h**2

        u_interior = spsolve(A, rhs)
        u = np.concatenate(([u_a], u_interior, [u_b]))
        return x, u

    def measures(self, u, u_exact=None):
        x, h, n = self._grid()
        u = np.asarray(u, dtype=float)
        if u.shape != x.shape:
            raise ValueError("Se necesita un valor de u por nodo")

        matrix = _tridiagonal(n) / h**2
        rhs = self._rhs(x, h, u[0], u[-1])
        residual = matrix @ u[1:-1] - rhs
        boundary_error = u[[0, -1]] - [self.problem.u_a, self.problem.u_b]
        return solution_measures(
            x, u, residual=residual, boundary_error=boundary_error, u_exact=u_exact
        )


@dataclass(frozen=True)
class FiniteDifferences2D(FiniteDifferencesPoisson):
    """Diferencias finitas de cinco puntos en el cuadrado unidad con contorno de Dirichlet nulo."""

    problem: Poisson2D

    @staticmethod
    def _matrix(n, h):
        tridiagonal = _tridiagonal(n)
        identity = eye(n, format="csr")
        matrix = (kron(identity, tridiagonal) + kron(tridiagonal, identity)) / h**2
        return matrix.tocsr()

    def _source(self, x, y):
        x_interior, y_interior = x[1:-1], y[1:-1]
        X, Y = np.meshgrid(x_interior, y_interior, indexing="ij", sparse=True)
        source = self.problem.source(X, Y) # guarda los valores de f en los puntos de la malla interior (n x n) 
        return np.broadcast_to(source, (x_interior.size, y_interior.size))

    def solve(self):
        """Devuelve x, y y la solución indexada como u[i, j] = u(x[i], y[j])."""
        n = self.n_intervals - 1
        h = 1 / (n + 1)

        x = np.linspace(0, 1, n + 2)
        y = np.linspace(0, 1, n + 2)
        X, Y = np.meshgrid(x[1:-1], y[1:-1], indexing="ij")

        A = self._matrix(n, h)
        f = self.problem.source
        b = np.broadcast_to(f(X, Y), (n, n)).flatten(order="F")

        u_vec = spsolve(A, b)

        U = np.zeros((n + 2, n + 2))
        U[1:-1, 1:-1] = u_vec.reshape((n, n), order="F")
        return x, y, U

    def measures(self, u, u_exact=None):
        x, h, n = self._grid()
        y = x.copy()
        u = np.asarray(u, dtype=float)
        if u.shape != (x.size, y.size):
            raise ValueError("Se necesita un valor de u por nodo, con un eje por coordenada")

        matrix = self._matrix(n, h)
        rhs = self._source(x, y).astype(float, copy=True)
        rhs[0, :] += u[0, 1:-1] / h**2
        rhs[-1, :] += u[-1, 1:-1] / h**2
        rhs[:, 0] += u[1:-1, 0] / h**2
        rhs[:, -1] += u[1:-1, -1] / h**2
        interior = u[1:-1, 1:-1].ravel(order="F")
        residual = matrix @ interior - rhs.ravel(order="F")
        boundary = np.concatenate((u[0], u[-1], u[1:-1, 0], u[1:-1, -1]))
        return solution_measures(
            (x, y),
            u,
            residual=residual,
            boundary_error=boundary - self.problem.boundary_value,
            u_exact=u_exact,
        )
