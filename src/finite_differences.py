import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def finite_differences(f, a, b, u_a, u_b, N):

    if N < 2:
        raise ValueError("N debe ser al menos 2")

    if a >= b:
        raise ValueError("Debe cumplirse a < b")

    h = (b - a) / N
    x = np.linspace(a, b, N + 1)
    n = N - 1

    A = diags(
        [-1.0, 2.0, -1.0],
        offsets=[-1, 0, 1],
        shape=(n, n),
        format="csr"
    ) / h**2

    rhs = np.broadcast_to(f(x[1:-1]), (n,)).astype(float).copy()

    rhs[0] += u_a / h**2
    rhs[-1] += u_b / h**2

    u_interior = spsolve(A, rhs)

    u = np.concatenate(([u_a], u_interior, [u_b]))

    return x, u