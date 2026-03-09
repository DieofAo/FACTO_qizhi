from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from facto.planner import FactoPlanner, ObstacleSphere
from facto.robot_model import RobotModel
from facto.visualization import playback_trajectory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run single-arm FACTO demo planning.")
    parser.add_argument("--gui", action="store_true", help="Enable PyBullet GUI playback.")
    parser.add_argument(
        "--precision",
        type=int,
        default=5,
        help="Decimal precision used when printing arrays.",
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        default=Path("description/urdf/xtrainer_arm.urdf"),
        help="Path to the arm URDF.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    np.set_printoptions(precision=args.precision, suppress=True, linewidth=200)
    planning_robot = RobotModel(args.urdf, use_gui=False)
    playback_robot: RobotModel | None = None
    try:
        start = np.zeros(planning_robot.num_joints, dtype=float)
        target = np.array([0.18, -0.22, 0.38], dtype=float)
        obstacle = ObstacleSphere(center=np.array([1.14, -0.08, 0.34]), radius=0.08, margin=0.03)
        planner = FactoPlanner(planning_robot)
        result = planner.plan(start=start, goal_position=target, obstacle=obstacle)
        print(f"success={result.success}")
        print(f"iterations={result.iterations}")
        print(f"final_position={result.final_position}")
        print(f"final_error={np.linalg.norm(result.final_position - target):.5f}")
        print("trajectory=")
        print(result.trajectory)
        if args.gui:
            playback_robot = RobotModel(args.urdf, use_gui=True)
            playback_trajectory(playback_robot, result, obstacle=obstacle)
    finally:
        print("disconnecting robot")
        planning_robot.disconnect()
        if playback_robot is not None:
            playback_robot.disconnect()


if __name__ == "__main__":
    main()
