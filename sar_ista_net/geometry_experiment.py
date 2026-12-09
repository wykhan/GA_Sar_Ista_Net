"""Small experiment helpers; the inherited network remains unchanged."""

from contextlib import contextmanager
import math

import torch

from .physics import complex_soft_threshold


class ScaledOperator:
    """A consistent real-positive scaling of BOTH A and its true adjoint."""

    def __init__(self, operator, gain, denominator):
        self.operator, self.gain = operator, float(gain)
        self.lipschitz_bound = operator.lipschitz_bound.new_tensor(float(denominator))

    def __call__(self, image):
        return self.gain * self.operator(image)

    def adjoint(self, measurement):
        return self.gain * self.operator.adjoint(measurement)


@torch.no_grad()
def normalized_operator_prediction(model, measurement, operator, source_denominator, L_ratio):
    """Return prediction in the ORIGINAL pair's image units.

    measurement already equals physical encoded y/s, s=peak(A^H y).
    alpha=sqrt(L_source/L_target); A'=alpha A, physical y'=alpha y.
    Recomputing the inherited sample scale gives s'=alpha²s. Therefore
    y'_net=y_net/alpha and x_original_units=alpha² model(y'_net,A').
    This is an alternative E2 intervention, NOT stacked on step compensation.
    """
    alpha = math.sqrt(float(L_ratio))
    scaled = ScaledOperator(operator, alpha, source_denominator)
    return float(L_ratio) * model(measurement / alpha, scaled)


@contextmanager
def step_denominator(operator, denominator):
    """Change only deterministic step calibration, never a learned parameter."""
    previous = operator.lipschitz_bound.clone()
    operator.lipschitz_bound.fill_(float(denominator))
    try:
        yield operator
    finally:
        operator.lipschitz_bound.copy_(previous)


@torch.no_grad()
def fista(measurement, operator, lipschitz_estimate, lambda_relative=0.001, iterations=400):
    """Complex L1 reconstruction with quadratic backtracking and restart.

    min_x .5||Ax-y||² + lambda||x||_1; lambda is relative to ||A^H y||inf.
    The power estimate is a starting guess, not assumed to be an upper bound.
    Hyperparameters are selected on validation scenes only.
    """
    image = torch.zeros_like(measurement)
    extrapolated = image.clone()
    lam = lambda_relative * operator.adjoint(measurement).abs().amax((-2, -1), keepdim=True)
    L, momentum, backtracks = float(lipschitz_estimate) * 1.02, 1.0, 0
    trace = []
    for index in range(iterations):
        az = operator(extrapolated)
        gradient = operator.adjoint(az - measurement)
        for attempt in range(40):
            candidate = complex_soft_threshold(extrapolated - gradient / L, lam / L)
            ac = operator(candidate)
            delta = candidate - extrapolated
            lhs = (ac - az).abs().square().sum((-2, -1))
            rhs = L * delta.abs().square().sum((-2, -1))
            if bool(torch.all(lhs <= rhs * (1 + 1e-5) + 1e-14)):
                break
            L *= 2
            backtracks += 1
        else:
            raise RuntimeError("FISTA backtracking did not converge")
        change = float((candidate - image).norm() / candidate.norm().clamp_min(1e-20))
        restart = float(((extrapolated - candidate).conj() * (candidate - image)).sum().real) > 0
        next_momentum = (1 + math.sqrt(1 + 4 * momentum**2)) / 2
        if restart:
            momentum, extrapolated = 1.0, candidate
        else:
            extrapolated = candidate + (momentum - 1) / next_momentum * (candidate - image)
            momentum = next_momentum
        image = candidate
        if index == 0 or (index + 1) % 50 == 0 or index + 1 == iterations:
            objective = .5 * (ac - measurement).abs().square().sum((-2, -1))
            objective += lam.flatten() * image.abs().sum((-2, -1))
            trace.append({"iteration": index + 1, "objective_mean": float(objective.mean()),
                          "relative_iterate_change": change, "L": L})
    return image, {"iterations": iterations, "lambda_relative": lambda_relative,
                   "final_L": L, "backtracks": backtracks, "trace": trace}
