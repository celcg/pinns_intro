"""Red y entrenamiento PINN para el problema de Poisson en 1D y 2D."""

from itertools import product
from numbers import Integral

import numpy as np
import torch
from torch import nn
from torch.optim.lr_scheduler import ReduceLROnPlateau

from .measures import solution_measures, validation_measures
from .problems import Poisson1D, Poisson2D


_DEFAULT_LEARNING_RATE = 0.001


def _validate_learning_rate(value):
    if not np.isfinite(value) or value <= 0:
        raise ValueError("learning_rate debe ser finita y positiva")


def _differentiate(values, x, *, create_graph, retain_graph=None):
    if values.requires_grad:
        derivative, = torch.autograd.grad(
            outputs=values,
            inputs=x,
            grad_outputs=torch.ones_like(values),
            create_graph=create_graph,
            retain_graph=retain_graph,
            allow_unused=True,
        )
        if derivative is not None:
            return derivative
    return torch.zeros_like(x)


@torch.enable_grad()
def compute_derivatives(model, x, *, create_graph=True):
    """Devuelve la solución, su gradiente y su laplaciano."""
    x = x.detach().requires_grad_(True)
    if x.ndim != 2 or x.shape[1] not in (1, 2):
        raise ValueError("Se requiere una columna de puntos 1D o dos columnas para 2D")
    u = model(x)
    du = _differentiate(u, x, create_graph=True)
    if x.shape[1] == 1:
        laplacian = _differentiate(du, x, create_graph=create_graph)
    else:
        u_x, u_y = du[:, :1], du[:, 1:]
        u_xx = _differentiate(u_x, x, create_graph=create_graph, retain_graph=True)[:, :1]
        u_yy = _differentiate(u_y, x, create_graph=create_graph)[:, 1:]
        laplacian = u_xx + u_yy
    return u, du, laplacian


def _residual_values(model, x, f, *, create_graph):
    u, _, laplacian = compute_derivatives(model, x, create_graph=create_graph)
    return u, -laplacian - f(x)


def compute_residual(model, x, f):
    """Calcula el residuo -Δu - f. La fuente f recibe un tensor de puntos."""
    _, residual = _residual_values(model, x, f, create_graph=True)
    return residual


def _loss_terms(residual, boundary_error, lambda_b):
    loss_r = torch.mean(residual**2)
    loss_b = torch.mean(boundary_error**2)
    return loss_r + lambda_b * loss_b, loss_r, loss_b


def compute_loss(model, x_r, x_b, u_boundary, lambda_b=1.0, *, f):
    """Devuelve la pérdida total y las contribuciones de la EDP y el contorno."""
    residual = compute_residual(model, x_r, f)
    return _loss_terms(residual, model(x_b) - u_boundary, lambda_b)


class PINN(nn.Module):
    """Red con capas ocultas Tanh y salida lineal."""

    def __init__(
        self, hidden_layers=(32, 32, 32), *, seed=42, input_dim=1,
        sampling="random", learning_rate=_DEFAULT_LEARNING_RATE, crear_scheduler=None,
    ):
        super().__init__()
        self.sampling = sampling
        self.learning_rate = learning_rate
        self.crear_scheduler = crear_scheduler
        hidden_layers = tuple(hidden_layers)
        if not hidden_layers or any(
            not isinstance(width, Integral) or width <= 0 or width % 2
            for width in hidden_layers
        ):
            raise ValueError("Se requiere al menos una capa oculta con un ancho positivo y par")
        if input_dim not in (1, 2):
            raise ValueError("input_dim debe ser 1 o 2")

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            layers = []
            in_features = input_dim
            for width in hidden_layers:
                layers.append(nn.Linear(in_features, int(width)))
                layers.append(nn.Tanh())
                in_features = int(width)
            layers.append(nn.Linear(in_features, 1))
            self.network = nn.Sequential(*layers)

    @property
    def sampling(self):
        return self._sampling

    @sampling.setter
    def sampling(self, value):
        if value not in ("random", "halton", "scrambled_halton"):
            raise ValueError("sampling debe ser random, halton o scrambled_halton")
        self._sampling = value

    @property
    def learning_rate(self):
        return self._learning_rate

    @learning_rate.setter
    def learning_rate(self, value):
        _validate_learning_rate(value)
        self._learning_rate = float(value)

    @property
    def crear_scheduler(self):
        return self._crear_scheduler

    @crear_scheduler.setter
    def crear_scheduler(self, factory):
        if factory is not None and not callable(factory):
            raise TypeError("crear_scheduler debe ser una función que reciba el optimizador")
        self._crear_scheduler = factory

    def forward(self, x):
        return self.network(x)


class PINNTrainer:
    """Entrena una PINN con el residuo de Poisson y el contorno de Dirichlet."""

    def __init__(self, problem: Poisson1D | Poisson2D, model: nn.Module,
                 boundary_weight=1.0, *, n_boundary_per_side=32):
        if not np.isfinite(boundary_weight) or boundary_weight < 0:
            raise ValueError("boundary_weight debe ser finito y no negativo")
        self.problem = problem
        self.model = model
        self.boundary_weight = boundary_weight
        self.dimension = 2 if isinstance(problem, Poisson2D) else 1
        if self.dimension == 1:
            self.boundary_points = np.array(problem.domain)[:, None]
            self.boundary_targets = np.array([problem.u_a, problem.u_b])
        else:
            if (
                isinstance(n_boundary_per_side, bool)
                or not isinstance(n_boundary_per_side, Integral)
                or n_boundary_per_side < 1
            ):
                raise ValueError("n_boundary_per_side debe ser un entero positivo")
            a, b = problem.domain
            s = np.linspace(a, b, n_boundary_per_side + 2)[1:-1]
            lower, upper = np.full_like(s, a), np.full_like(s, b)
            self.boundary_points = np.concatenate((
                np.column_stack((s, lower)), np.column_stack((s, upper)),
                np.column_stack((lower, s)), np.column_stack((upper, s)),
                [[a, a], [a, b], [b, a], [b, b]],
            ))
            self.boundary_targets = np.full(len(self.boundary_points), problem.boundary_value)

    def _tensor(self, values):
        parameter = next(self.model.parameters(), None)
        dtype = torch.get_default_dtype() if parameter is None else parameter.dtype
        device = None if parameter is None else parameter.device
        return torch.as_tensor(values, dtype=dtype, device=device)

    def _points(self, values):
        points = self._tensor(values)
        if self.dimension == 1 and points.ndim <= 1:
            return points.reshape(-1, 1)
        if points.ndim != 2 or points.shape[1] != self.dimension:
            raise ValueError(f"Se esperaban puntos con {self.dimension} coordenadas")
        return points

    def _source(self, points):
        coords = points.detach().cpu().numpy()
        return self._tensor(self.problem.source(*coords.T)).reshape(-1, 1)

    def derivatives(self, x):
        """Devuelve la solución, el gradiente y el laplaciano en los puntos."""
        return compute_derivatives(self.model, self._points(x))

    def _residual_values(self, x, *, create_graph):
        return _residual_values(
            self.model, self._points(x), self._source, create_graph=create_graph
        )

    def residual(self, x):
        """Calcula el residuo -Δu - f en puntos interiores."""
        return compute_residual(self.model, self._points(x), self._source)

    def _boundary_data(self):
        x_b = self._points(self.boundary_points)
        u_boundary = self._tensor(self.boundary_targets).reshape(-1, 1)
        return x_b, u_boundary

    def _boundary(self):
        x_b, u_boundary = self._boundary_data()
        predicted = self.model(x_b)
        return x_b, predicted, predicted - u_boundary

    def loss(self, x_interior):
        """Devuelve la pérdida total, la interior y la de contorno."""
        x_b, u_boundary = self._boundary_data()
        return compute_loss(
            self.model, self._points(x_interior), x_b, u_boundary,
            self.boundary_weight, f=self._source,
        )

    def _sample(self, n_points, generator):
        a, b = self.problem.domain
        return a + (b - a) * torch.rand(
            (n_points, self.dimension), generator=generator, dtype=self._tensor(a).dtype,
            device="cpu",
        )

    def _training_sampler(self, generator, seed):
        sampling = getattr(self.model, "sampling", "random")
        if sampling == "random":
            return lambda n_points: self._sample(n_points, generator)

        from scipy.stats import qmc

        engine = qmc.Halton(d=self.dimension, scramble=(sampling == "scrambled_halton"), rng=seed)
        if sampling == "halton":
            engine.fast_forward(1)
        a, b = self.problem.domain
        dtype = self._tensor(a).dtype

        def sample(n_points):
            points = torch.as_tensor(engine.random(n_points), dtype=dtype, device="cpu")
            return a + (b - a) * points

        return sample

    @staticmethod
    def _loss_record(step, losses):
        total, residual, boundary = losses
        return {
            "step": step,
            "loss": total.item(),
            "residual_loss": residual.item(),
            "boundary_loss": boundary.item(),
        }

    @staticmethod
    def _numpy(values):
        return values.detach().cpu().numpy().reshape(-1)

    @torch.no_grad()
    def _validate(self, step, x, u_exact):
        predicted, residual = self._residual_values(x, create_graph=False)
        boundary_points, boundary_predicted, boundary_error = self._boundary()
        record = self._loss_record(step, _loss_terms(residual, boundary_error, self.boundary_weight))
        a, b = self.problem.domain
        record.update(validation_measures(
            x.detach().cpu().numpy(), self._numpy(predicted),
            residual=self._numpy(residual),
            boundary_error=self._numpy(boundary_error),
            u_exact=u_exact,
            interval_length=b - a,
            boundary_points=boundary_points.detach().cpu().numpy(),
            boundary_predicted=self._numpy(boundary_predicted),
        ))
        return record

    def fit(
        self, *, n_steps=5000, learning_rate=None, n_collocation=30, resample=True,
        n_training_points=None, n_validation=200, validate_every=25, seed=42, validation_seed=43,
        u_exact=None, crear_scheduler=None,
    ):
        """Entrena la red actual y devuelve historiales de entrenamiento y validación.

        Con n_training_points, cada lote se extrae de un conjunto fijo de
        puntos interiores, sin repetir puntos dentro del mismo lote.
        El muestreo interior y, si se omite learning_rate, la tasa de Adam
        se toman de la red al empezar. La validación conserva su muestra uniforme.
        crear_scheduler recibe el optimizador recién creado. Si se omite, se
        usa el configurado en la red. Adam mantiene una tasa fija si no hay scheduler.
        Las semillas de fit controlan el muestreo y la semilla de PINN controla
        la inicialización de la red.
        """
        for name, value in (
            ("n_steps", n_steps), ("n_collocation", n_collocation),
            ("n_validation", n_validation), ("validate_every", validate_every),
        ):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} debe ser un entero positivo")
        if learning_rate is None:
            learning_rate = getattr(self.model, "learning_rate", _DEFAULT_LEARNING_RATE)
        _validate_learning_rate(learning_rate)

        if n_training_points is not None:
            if (
                isinstance(n_training_points, bool)
                or not isinstance(n_training_points, Integral)
                or n_training_points < n_collocation
            ):
                raise ValueError("n_training_points debe ser un entero al menos igual a n_collocation")

        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        if crear_scheduler is None:
            crear_scheduler = getattr(self.model, "crear_scheduler", None)
        scheduler = crear_scheduler(optimizer) if crear_scheduler is not None else None
        usa_meseta = isinstance(scheduler, ReduceLROnPlateau)
        training_generator = torch.Generator(device="cpu").manual_seed(seed)
        sample_training = self._training_sampler(training_generator, seed)
        validation_generator = torch.Generator(device="cpu").manual_seed(validation_seed)
        x_validation = self._sample(n_validation, validation_generator)
        x_training = None
        if n_training_points is not None:
            x_training = sample_training(n_training_points)
        history = {"training": [], "validation": []}

        for step in range(1, n_steps + 1):
            self.model.train()
            if resample or step == 1:
                if x_training is None:
                    x_batch = sample_training(n_collocation)
                else:
                    indices = torch.randperm(n_training_points, generator=training_generator)
                    x_batch = x_training[indices[:n_collocation]]
            optimizer.zero_grad()
            loss, residual_loss, boundary_loss = self.loss(x_batch)
            loss.backward()
            optimizer.step()
            if scheduler is not None and not usa_meseta:
                scheduler.step()
            history["training"].append(
                self._loss_record(step, (loss, residual_loss, boundary_loss))
            )

            if step % validate_every == 0 or step == n_steps:
                self.model.eval()
                validation = self._validate(step, x_validation, u_exact)
                history["validation"].append(validation)
                if usa_meseta:
                    scheduler.step(validation["loss"])

        return history

    @torch.no_grad()
    def predict(self, x):
        """Devuelve la predicción como vector de NumPy."""
        return self._numpy(self.model(self._points(x)))

    @torch.no_grad()
    def measures(self, x, u_exact=None):
        """Evalúa la red en una malla uniforme que incluye ambos extremos."""
        if self.dimension == 2:
            return self._measures_2d(x, u_exact)
        points = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
        if points.ndim == 2 and points.shape[1] == 1:
            points = points[:, 0]
        if points.ndim != 1 or points.size < 3:
            raise ValueError("La malla debe ser un vector con al menos tres nodos")
        if not np.allclose(points[[0, -1]], [self.problem.a, self.problem.b]):
            raise ValueError("La malla debe incluir los dos extremos y al menos un punto interior")
        _, residual = self._residual_values(points[1:-1], create_graph=False)
        _, _, boundary_error = self._boundary()
        return solution_measures(
            points, self.predict(points) if u_exact is not None else None,
            residual=self._numpy(residual),
            boundary_error=self._numpy(boundary_error), u_exact=u_exact,
        )

    def _measures_2d(self, axes, u_exact):
        x, y = (np.asarray(axis) for axis in axes)
        a, b = self.problem.domain
        if any(
            axis.ndim != 1 or axis.size < 3 or not np.allclose(axis[[0, -1]], [a, b])
            for axis in (x, y)
        ):
            raise ValueError("Cada eje debe contener los dos extremos y al menos un punto interior")

        X, Y = np.meshgrid(x, y, indexing="ij")
        points = np.column_stack((X.ravel(), Y.ravel()))
        predicted = self.predict(points).reshape(X.shape)
        interior = np.column_stack((X[1:-1, 1:-1].ravel(), Y[1:-1, 1:-1].ravel()))
        _, residual = self._residual_values(interior, create_graph=False)
        boundary = np.concatenate((
            predicted[0], predicted[-1], predicted[1:-1, 0], predicted[1:-1, -1]
        ))
        return solution_measures(
            (x, y), predicted, residual=self._numpy(residual),
            boundary_error=boundary - self.problem.boundary_value, u_exact=u_exact,
        )


def training_pinn_batches(
    batch_size=30,
    learning_rate=_DEFAULT_LEARNING_RATE,
    n_iteraciones=5000,
    *,
    problem: Poisson1D | Poisson2D,
    n_neuronas=32,
    n_capas=3,
    lambda_b=1.0,
    sampling="random",
    n_validation=200,
    n_boundary_per_side=32,
    u_exact=None,
    mostrar_curvas=True,
    crear_scheduler=None,
):
    """Entrena por minilotes y devuelve la red y los errores de validación.

    La solución exacta es opcional y recibe x en 1D o x, y en 2D.
    """
    if isinstance(n_capas, bool) or not isinstance(n_capas, Integral) or n_capas < 1:
        raise ValueError("Debe haber al menos una capa oculta")
    input_dim = 2 if isinstance(problem, Poisson2D) else 1
    red = PINN(
        (n_neuronas,) * n_capas, input_dim=input_dim,
        sampling=sampling, learning_rate=learning_rate, crear_scheduler=crear_scheduler,
    )
    trainer = PINNTrainer(
        problem, red, boundary_weight=lambda_b, n_boundary_per_side=n_boundary_per_side
    )
    history = trainer.fit(
        n_collocation=batch_size, n_steps=n_iteraciones,
        n_validation=n_validation, u_exact=u_exact,
    )
    validation = history["validation"]
    final = validation[-1]
    metrics = {
        "Pérdida de validación": final["loss"],
        "pasos_val": [row["step"] for row in validation],
        "history": history,
    }
    if u_exact is not None:
        metrics.update({
            "Error L2": final["l2"],
            "Error L infinito": final["linf"],
            "error_l2_val": [row["l2"] for row in validation],
            "error_linf_val": [row["linf"] for row in validation],
        })
    if mostrar_curvas:
        _mostrar_curvas(history, u_exact is not None)
    return red, metrics


def _mostrar_curvas(history, con_exacta):
    import matplotlib.pyplot as plt

    fig, ejes = plt.subplots(1, 2 if con_exacta else 1, figsize=(12, 4), squeeze=False)
    ax_loss = ejes[0, 0]
    training, validation = history["training"], history["validation"]
    steps = [row["step"] for row in training]
    steps_val = [row["step"] for row in validation]
    for key, label in (
        ("loss", "Total"), ("residual_loss", "EDP"), ("boundary_loss", "Contorno"),
    ):
        ax_loss.semilogy(
            steps, [row[key] for row in training],
            label=f"{label} (entrenamiento)", alpha=0.25, linewidth=0.7,
        )
    ax_loss.semilogy(steps_val, [row["loss"] for row in validation], label="Total (validación)")
    ax_loss.set_ylabel("Pérdida")
    if con_exacta:
        ax_error = ejes[0, 1]
        ax_error.semilogy(steps_val, [row["l2"] for row in validation], label="Error L2")
        ax_error.semilogy(steps_val, [row["linf"] for row in validation], label="Error L infinito")
        ax_error.set_ylabel("Error de aproximación en validación")
    for ax in ejes.flat:
        ax.set_xlabel("Iteración")
        ax.grid(True, which="major", alpha=0.25)
        ax.legend()
    fig.tight_layout()
    plt.show()


def search_pinn(
    problem: Poisson1D | Poisson2D,
    *,
    learning_rates=(_DEFAULT_LEARNING_RATE,),
    batch_sizes=(30,),
    training_points=(None,),
    iterations=(5000,),
    sampling="random",
    n_validation=200,
    u_exact=None,
    crear_scheduler=None,
):
    """Devuelve el entrenador ganador y las configuraciones ordenadas por pérdida de validación."""
    configurations = list(product(learning_rates, batch_sizes, training_points, iterations))
    if not configurations:
        raise ValueError("Cada lista de hiperparámetros debe tener al menos un valor")
    for _, batch_size, n_training_points, _ in configurations:
        if n_training_points is not None and n_training_points < batch_size:
            raise ValueError("Cada conjunto de entrenamiento debe contener al menos un minilote")

    results = []
    best_trainer = None
    best_loss = float("inf")
    for learning_rate, batch_size, n_training_points, n_steps in configurations:
        input_dim = 2 if isinstance(problem, Poisson2D) else 1
        model = PINN(
            input_dim=input_dim, sampling=sampling, learning_rate=learning_rate,
            crear_scheduler=crear_scheduler,
        )
        trainer = PINNTrainer(problem, model)
        history = trainer.fit(
            n_collocation=batch_size,
            n_training_points=n_training_points,
            n_steps=n_steps,
            n_validation=n_validation,
            u_exact=u_exact,
        )
        final = history["validation"][-1]
        results.append({
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "n_training_points": n_training_points,
            "n_steps": n_steps,
            **final,
        })
        if np.isfinite(final["loss"]) and final["loss"] < best_loss:
            best_loss = final["loss"]
            best_trainer = trainer

    if best_trainer is None:
        raise ValueError("Ninguna configuración obtuvo una pérdida de validación finita")
    results.sort(key=lambda result: result["loss"] if np.isfinite(result["loss"]) else float("inf"))
    return best_trainer, results
