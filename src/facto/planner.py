from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .basis import EndpointBasis
from .robot_model import RobotModel


@dataclass(frozen=True)
class ObstacleSphere:
    center: np.ndarray
    radius: float
    margin: float = 0.03


@dataclass(frozen=True)
class FactoConfig:
    num_steps: int = 40
    num_basis: int = 8
    max_iters: int = 120
    learning_rate: float = 0.08
    fd_eps: float = 2e-3
    smoothness_weight: float = 2.0
    velocity_weight: float = 0.3
    goal_weight: float = 300.0
    limit_weight: float = 60.0
    obstacle_weight: float = 80.0
    adaptive_gain: float = 1.03


@dataclass
class PlanResult:
    trajectory: np.ndarray
    coeffs: np.ndarray
    costs: list[float]
    final_position: np.ndarray
    success: bool
    iterations: int


class FactoPlanner:
    def __init__(self, robot: RobotModel, config: FactoConfig | None = None) -> None:
        self.robot = robot
        self.config = config or FactoConfig()
        self.basis = EndpointBasis(self.config.num_steps, self.config.num_basis)

    def plan(
        self,
        start: np.ndarray,
        goal_position: np.ndarray,
        obstacle: ObstacleSphere | None = None,
    ) -> PlanResult:
        start = np.asarray(start, dtype=float)
        goal_position = np.asarray(goal_position, dtype=float)
        goal_q = self.robot.inverse_kinematics(goal_position, seed=start)
        coeffs = np.zeros((self.robot.num_joints, self.config.num_basis), dtype=float)
        best_coeffs = coeffs.copy()
        costs: list[float] = []
        best_cost = float("inf")
        limit_weight = self.config.limit_weight
        obstacle_weight = self.config.obstacle_weight

        for iteration in range(self.config.max_iters):
            trajectory = self.basis.interpolate(start, goal_q, coeffs)
            cost, metrics = self._cost(
                trajectory=trajectory,
                goal_position=goal_position,
                obstacle=obstacle,
                limit_weight=limit_weight,
                obstacle_weight=obstacle_weight,
            )
            costs.append(cost)
            if cost < best_cost:
                best_cost = cost
                best_coeffs = coeffs.copy()

            gradient = self._finite_difference_gradient(
                coeffs=coeffs,
                start=start,
                goal_q=goal_q,
                goal_position=goal_position,
                obstacle=obstacle,
                limit_weight=limit_weight,
                obstacle_weight=obstacle_weight,
            )
            coeffs -= self.config.learning_rate * gradient
            coeffs = np.clip(coeffs, -1.5, 1.5)
            limit_weight *= self.config.adaptive_gain if metrics["limit_penalty"] > 1e-8 else 1.0
            obstacle_weight *= self.config.adaptive_gain if metrics["obstacle_penalty"] > 1e-8 else 1.0

        trajectory = self.basis.interpolate(start, goal_q, best_coeffs)
        final_position = self.robot.forward_kinematics(trajectory[-1])
        success = np.linalg.norm(final_position - goal_position) < 0.03
        return PlanResult(
            trajectory=trajectory,
            coeffs=best_coeffs,
            costs=costs,
            final_position=final_position,
            success=success,
            iterations=len(costs),
        )

    def _finite_difference_gradient(
        self,
        coeffs: np.ndarray,
        start: np.ndarray,
        goal_q: np.ndarray,
        goal_position: np.ndarray,
        obstacle: ObstacleSphere | None,
        limit_weight: float,
        obstacle_weight: float,
    ) -> np.ndarray:
        gradient = np.zeros_like(coeffs)
        for joint in range(coeffs.shape[0]):
            for basis_idx in range(coeffs.shape[1]):
                offset = np.zeros_like(coeffs)
                offset[joint, basis_idx] = self.config.fd_eps
                plus = self.basis.interpolate(start, goal_q, coeffs + offset)
                minus = self.basis.interpolate(start, goal_q, coeffs - offset)
                c_plus, _ = self._cost(plus, goal_position, obstacle, limit_weight, obstacle_weight)
                c_minus, _ = self._cost(minus, goal_position, obstacle, limit_weight, obstacle_weight)
                gradient[joint, basis_idx] = (c_plus - c_minus) / (2.0 * self.config.fd_eps)
        return gradient

    def _cost(
        self,
        trajectory: np.ndarray,
        goal_position: np.ndarray,
        obstacle: ObstacleSphere | None,
        limit_weight: float,
        obstacle_weight: float,
    ) -> tuple[float, dict[str, float]]:
        accelerations = np.diff(trajectory, n=2, axis=0)
        velocities = np.diff(trajectory, axis=0)
        ee_positions = self.robot.trajectory_end_effector_positions(trajectory[::2])
        final_position = ee_positions[-1]
        goal_error = float(np.sum((final_position - goal_position) ** 2))
        smoothness = float(np.mean(accelerations**2))
        velocity = float(np.mean(velocities**2))
        limit_violation = self.robot.joint_limit_violation(trajectory)
        limit_penalty = float(np.mean(limit_violation**2))
        obstacle_penalty = 0.0
        if obstacle is not None:
            samples = ee_positions
            distances = np.linalg.norm(samples - obstacle.center[None, :], axis=1)
            signed = obstacle.radius + obstacle.margin - distances
            obstacle_penalty = float(np.mean(np.clip(signed, 0.0, None) ** 2))
        total = (
            self.config.smoothness_weight * smoothness
            + self.config.velocity_weight * velocity
            + self.config.goal_weight * goal_error
            + limit_weight * limit_penalty
            + obstacle_weight * obstacle_penalty
        )
        return total, {
            "goal_error": goal_error,
            "smoothness": smoothness,
            "velocity": velocity,
            "limit_penalty": limit_penalty,
            "obstacle_penalty": obstacle_penalty,
        }
