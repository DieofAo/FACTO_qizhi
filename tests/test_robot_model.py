from __future__ import annotations

from pathlib import Path

import numpy as np

from facto.robot_model import RobotModel


def test_urdf_loads_and_has_six_revolute_joints() -> None:
    robot = RobotModel(Path("description/urdf/xtrainer_arm.urdf"))
    try:
        assert robot.num_joints == 6
        ee = robot.forward_kinematics(np.zeros(robot.num_joints))
        assert ee.shape == (3,)
        assert np.isfinite(ee).all()
    finally:
        robot.disconnect()
