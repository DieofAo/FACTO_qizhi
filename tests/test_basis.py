from __future__ import annotations

import numpy as np

from facto.basis import EndpointBasis


def test_basis_vanishes_at_endpoints() -> None:
    basis = EndpointBasis(num_steps=21, num_basis=5)
    assert np.allclose(basis.matrix[0], 0.0)
    assert np.allclose(basis.matrix[-1], 0.0)


def test_interpolate_preserves_endpoints() -> None:
    basis = EndpointBasis(num_steps=21, num_basis=4)
    start = np.zeros(6)
    goal = np.ones(6)
    coeffs = np.random.default_rng(0).normal(size=(6, 4))
    trajectory = basis.interpolate(start, goal, coeffs)
    assert np.allclose(trajectory[0], start)
    assert np.allclose(trajectory[-1], goal)
