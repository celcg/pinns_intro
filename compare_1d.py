"""Compara diferencias finitas y PINN para el problema de Poisson 1D."""

from itertools import product
from math import isfinite, prod

import numpy as np

from src.finite_differences_poisson import FiniteDifferences1D
from src.pinn_poisson import PINNTrainer, training_pinn_batches
from src.problems import Poisson1D


OPCIONES_PINN = {
    "batch_size": [30, 64],
    "learning_rate": [0.001, 0.0005],
    "n_iteraciones": [5000],
    "n_neuronas": [32, 64],
    "n_capas": [3],
    "lambda_b": [1.0, 5.0],
}


def u_exact(x):
    return np.sin(np.pi * x)


def source(x):
    return np.pi**2 * u_exact(x)


def main(opciones=None):
    if opciones is None:
        opciones = OPCIONES_PINN
    total = prod(len(valores) for valores in opciones.values())
    if total == 0:
        raise ValueError("Cada parámetro de la PINN necesita al menos un valor.")

    problem = Poisson1D(a=0.0, b=1.0, source=source)
    solver = FiniteDifferences1D(problem, n_intervals=101)
    x, u_fd = solver.solve()
    fd_errors = solver.measures(u_fd, u_exact=u_exact)

    resultados = []
    mejor_red = None
    mejor_l2 = float("inf")
    for i, valores in enumerate(product(*opciones.values()), start=1):
        parametros = dict(zip(opciones, valores))
        red, metricas = training_pinn_batches(
            problem=problem, u_exact=u_exact, mostrar_curvas=False, **parametros
        )
        l2 = metricas["Error L2"]
        linf = metricas["Error L infinito"]
        resultados.append((parametros, l2, linf))
        print(f"[{i}/{total}] L2 de validación = {l2:.4e}", flush=True)

        if isfinite(l2) and l2 < mejor_l2:
            mejor_l2 = l2
            mejor_red = red

    if mejor_red is None:
        raise RuntimeError("Ninguna configuración obtuvo un L2 de validación finito.")

    resultados.sort(key=lambda fila: fila[1] if isfinite(fila[1]) else float("inf"))
    print("\nResultados de validación de la PINN")
    print(
        f"{'Lote':>5} {'Tasa':>8} {'Pasos':>6} {'Capas':>6} {'Neuronas':>8} "
        f"{'Lambda':>7} {'L2':>12} {'L infinito':>12}"
    )
    for p, l2, linf in resultados:
        print(
            f"{p['batch_size']:>5} {p['learning_rate']:>8g} {p['n_iteraciones']:>6} "
            f"{p['n_capas']:>6} {p['n_neuronas']:>8} {p['lambda_b']:>7g} "
            f"{l2:>12.4e} {linf:>12.4e}"
        )

    mejor_configuracion = resultados[0][0]
    trainer = PINNTrainer(problem, mejor_red, boundary_weight=mejor_configuracion["lambda_b"])
    pinn_errors = trainer.measures(x, u_exact=u_exact)

    print(f"\nConfiguración elegida por L2 de validación: {mejor_configuracion}")
    print(f"Poisson 1D: errores en los mismos {x.size} nodos de [0, 1]")
    print(f"{'Método':<22} {'L2':>12} {'L infinito':>12}")
    for method, errors in (("Diferencias finitas", fd_errors), ("PINN", pinn_errors)):
        print(f"{method:<22} {errors['l2']:>12.4e} {errors['linf']:>12.4e}")


if __name__ == "__main__":
    main()
