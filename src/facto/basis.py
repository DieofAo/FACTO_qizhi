from __future__ import annotations

import numpy as np


class EndpointBasis:
    """Basis functions with zero value at trajectory endpoints."""

    def __init__(self, num_steps: int, num_basis: int) -> None:
        if num_steps < 3:
            raise ValueError("num_steps must be at least 3")
        if num_basis < 1:
            raise ValueError("num_basis must be at least 1")
        self.num_steps = num_steps
        self.num_basis = num_basis
        self.t = np.linspace(0.0, 1.0, num_steps)
        self.matrix = self._build_matrix()

    def _build_matrix(self) -> np.ndarray:
        tau = 2.0 * self.t - 1.0
        vandermonde = np.polynomial.legendre.legvander(tau, self.num_basis)
        basis = []
        envelope = self.t * (1.0 - self.t)
        for idx in range(1, self.num_basis + 1):
            column = vandermonde[:, idx] * envelope
            norm = np.linalg.norm(column)
            basis.append(column / norm if norm > 1e-12 else column)
        return np.column_stack(basis)

    def interpolate(self, start: np.ndarray, goal: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
        start = np.asarray(start, dtype=float)
        goal = np.asarray(goal, dtype=float)
        coeffs = np.asarray(coeffs, dtype=float)
        line = np.outer(1.0 - self.t, start) + np.outer(self.t, goal)
        return line + self.matrix @ coeffs.T
