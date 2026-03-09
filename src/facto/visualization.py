from __future__ import annotations

import time

import numpy as np
import pybullet as p

from .planner import ObstacleSphere, PlanResult
from .robot_model import RobotModel


def playback_trajectory(
    robot: RobotModel,
    result: PlanResult,
    obstacle: ObstacleSphere | None = None,
    step_time: float = 0.05,
) -> None:
    ee_positions = robot.trajectory_end_effector_positions(result.trajectory)
    if obstacle is not None:
        visual = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=float(obstacle.radius),
            rgbaColor=[1.0, 0.2, 0.2, 0.45],
            physicsClientId=robot.client,
        )
        p.createMultiBody(
            baseMass=0.0,
            baseVisualShapeIndex=visual,
            basePosition=np.asarray(obstacle.center, dtype=float).tolist(),
            physicsClientId=robot.client,
        )
    for start, end in zip(ee_positions[:-1], ee_positions[1:], strict=True):
        p.addUserDebugLine(
            lineFromXYZ=start.tolist(),
            lineToXYZ=end.tolist(),
            lineColorRGB=[0.1, 0.8, 0.2],
            lineWidth=2.0,
            lifeTime=0.0,
            physicsClientId=robot.client,
        )
    for q in result.trajectory:
        robot.set_configuration(q)
        p.stepSimulation(physicsClientId=robot.client)
        time.sleep(step_time)
