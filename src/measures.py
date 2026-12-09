"""Medidas numéricas para los métodos de Poisson."""

import numpy as np


def _uniform_step(axis):
    axis = np.asarray(axis)
    if axis.ndim != 1 or axis.size < 2:
        raise ValueError("A grid axis must be a vector with at least two nodes")
    dtype = axis.dtype if np.issubdtype(axis.dtype, np.floating) else float
    axis = axis.astype(float, copy=False)
    uniform = np.linspace(axis[0], axis[-1], axis.size)
    tolerance = 2 * np.finfo(dtype).eps * max(abs(axis[0]), abs(axis[-1]))
    if np.any(np.diff(axis) <= 0) or not np.allclose(axis, uniform, rtol=0, atol=tolerance):
        raise ValueError("Grid axes must be increasing and uniformly spaced")
    return (axis[-1] - axis[0]) / (axis.size - 1)


def _error(predicted, exact):
    exact = np.broadcast_to(np.asarray(exact, dtype=float), predicted.shape)
    return predicted - exact


def grid_errors(points, predicted, u_exact):
    """Devuelve los errores nodales L2 y máximo en una malla uniforme 1D o 2D."""
    predicted = np.asarray(predicted, dtype=float)
    if predicted.ndim == 1:
        x = np.asarray(points)
        weight = _uniform_step(x)
        if predicted.shape != x.shape:
            raise ValueError("Predictions must match the grid shape")
        error = _error(predicted, u_exact(x))
    elif predicted.ndim == 2:
        x, y = (np.asarray(axis) for axis in points)
        weight = _uniform_step(x) * _uniform_step(y)
        if predicted.shape != (x.size, y.size):
            raise ValueError("Predictions must match the grid shape")
        error = _error(predicted, u_exact(x[:, None], y[None, :]))
    else:
        raise ValueError("Predictions must be a 1D or 2D grid")
    return float(np.sqrt(weight * np.sum(error**2))), float(np.max(np.abs(error)))


def residual_measures(residual, boundary_error):
    """Devuelve la raíz del error cuadrático medio del residuo y del error de contorno."""
    residual = np.asarray(residual, dtype=float)
    boundary_error = np.asarray(boundary_error, dtype=float)
    if not residual.size or not boundary_error.size:
        raise ValueError("Measures require interior and boundary values")
    return {
        "residual_rmse": float(np.sqrt(np.mean(residual**2))),
        "boundary_rmse": float(np.sqrt(np.mean(boundary_error**2))),
    }


def solution_measures(points, predicted, *, residual, boundary_error, u_exact=None):
    """Mide el residuo de la ecuación, el error de contorno y, opcionalmente, el error nodal."""
    measures = residual_measures(residual, boundary_error)
    if u_exact is not None:
        measures["l2"], measures["linf"] = grid_errors(points, predicted, u_exact)
    return measures


def validation_measures(
    points,
    predicted,
    *,
    residual,
    boundary_error,
    interval_length,
    u_exact=None,
    boundary_points=None,
    boundary_predicted=None,
):
    """Mide el error en una muestra interior y, para el máximo, en el contorno."""
    measures = residual_measures(residual, boundary_error)
    if u_exact is not None:
        points = np.asarray(points, dtype=float)
        if points.ndim == 1:
            points = points[:, None]
        predicted = np.asarray(predicted, dtype=float).reshape(-1)
        if points.shape[0] != predicted.size:
            raise ValueError("Debe haber una predicción por punto de validación")
        error = _error(predicted, u_exact(*points.T))
        weight = interval_length**points.shape[1] / predicted.size
        measures["l2"] = float(np.sqrt(weight * np.sum(error**2)))
        if boundary_points is not None and boundary_predicted is not None:
            boundary_predicted = np.asarray(boundary_predicted, dtype=float).reshape(-1)
            boundary_coords = np.asarray(boundary_points).reshape(-1, points.shape[1])
            endpoint_error = _error(boundary_predicted, u_exact(*boundary_coords.T))
            error = np.concatenate((error, endpoint_error))
        measures["linf"] = float(np.max(np.abs(error)))
    return measures
