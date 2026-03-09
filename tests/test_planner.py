from __future__ import annotations

from pathlib import Path

import numpy as np

from facto.planner import FactoConfig, FactoPlanner
from facto.robot_model import RobotModel


def test_planner_reaches_target_without_obstacle() -> None:
    robot = RobotModel(Path("description/urdf/xtrainer_arm.urdf"))
    try:
        config = FactoConfig(num_steps=24, num_basis=4, max_iters=15, learning_rate=0.06)
        planner = FactoPlanner(robot, config=config)
        start = np.zeros(robot.num_joints)
        target = np.array([0.16, -0.18, 0.34], dtype=float)
        result = planner.plan(start=start, goal_position=target, obstacle=None)
        assert result.trajectory.shape == (config.num_steps, robot.num_joints)
        assert np.linalg.norm(result.final_position - target) < 0.08
    finally:
        robot.disconnect()
