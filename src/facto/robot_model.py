from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pybullet as p


@dataclass(frozen=True)
class JointInfo:
    index: int
    name: str
    lower: float
    upper: float


class RobotModel:
    def __init__(self, urdf_path: str | Path, use_gui: bool = False) -> None:
        self.urdf_path = Path(urdf_path).resolve()
        connection_mode = p.GUI if use_gui else p.DIRECT
        self.client = p.connect(connection_mode)
        # This project uses PyBullet as a kinematics backend, so disable
        # gravity-driven motion that causes GUI jitter during playback.
        p.setGravity(0.0, 0.0, 0.0, physicsClientId=self.client)
        p.setRealTimeSimulation(0, physicsClientId=self.client)
        self.robot_id = p.loadURDF(
            str(self.urdf_path),
            useFixedBase=True,
            flags=p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT,
            physicsClientId=self.client,
        )
        self.joints = self._load_joints()
        self._disable_joint_motors()
        self.num_joints = len(self.joints)
        self.lower_limits = np.array([joint.lower for joint in self.joints], dtype=float)
        self.upper_limits = np.array([joint.upper for joint in self.joints], dtype=float)
        self.end_effector_index = self.joints[-1].index

    def _load_joints(self) -> list[JointInfo]:
        joints: list[JointInfo] = []
        for joint_index in range(p.getNumJoints(self.robot_id, physicsClientId=self.client)):
            info = p.getJointInfo(self.robot_id, joint_index, physicsClientId=self.client)
            joint_type = info[2]
            if joint_type != p.JOINT_REVOLUTE:
                continue
            joints.append(
                JointInfo(
                    index=joint_index,
                    name=info[1].decode("utf-8"),
                    lower=float(info[8]),
                    upper=float(info[9]),
                )
            )
        return joints

    def _disable_joint_motors(self) -> None:
        for joint in self.joints:
            p.setJointMotorControl2(
                self.robot_id,
                joint.index,
                controlMode=p.VELOCITY_CONTROL,
                targetVelocity=0.0,
                force=0.0,
                physicsClientId=self.client,
            )

    def set_configuration(self, q: np.ndarray) -> None:
        q = np.asarray(q, dtype=float)
        for angle, joint in zip(q, self.joints, strict=True):
            p.resetJointState(self.robot_id, joint.index, float(angle), physicsClientId=self.client)

    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        self.set_configuration(q)
        link_state = p.getLinkState(
            self.robot_id,
            self.end_effector_index,
            computeForwardKinematics=True,
            physicsClientId=self.client,
        )
        return np.asarray(link_state[4], dtype=float)

    def trajectory_end_effector_positions(self, trajectory: np.ndarray) -> np.ndarray:
        return np.vstack([self.forward_kinematics(q) for q in trajectory])

    def joint_limit_violation(self, trajectory: np.ndarray) -> np.ndarray:
        below = np.clip(self.lower_limits - trajectory, 0.0, None)
        above = np.clip(trajectory - self.upper_limits, 0.0, None)
        return below + above

    def inverse_kinematics(self, target_position: np.ndarray, seed: np.ndarray | None = None) -> np.ndarray:
        target_position = np.asarray(target_position, dtype=float)
        current = np.asarray(seed if seed is not None else np.zeros(self.num_joints), dtype=float)
        for _ in range(6):
            self.set_configuration(current)
            solution = p.calculateInverseKinematics(
                self.robot_id,
                self.end_effector_index,
                targetPosition=target_position,
                lowerLimits=self.lower_limits.tolist(),
                upperLimits=self.upper_limits.tolist(),
                jointRanges=(self.upper_limits - self.lower_limits).tolist(),
                restPoses=current.tolist(),
                maxNumIterations=200,
                residualThreshold=1e-5,
                physicsClientId=self.client,
            )
            current = np.clip(np.asarray(solution[: self.num_joints], dtype=float), self.lower_limits, self.upper_limits)
            if np.linalg.norm(self.forward_kinematics(current) - target_position) < 1e-3:
                break
        return current

    def disconnect(self) -> None:
        if p.isConnected(self.client):
            p.disconnect(self.client)

    def __del__(self) -> None:
        try:
            self.disconnect()
        except Exception:
            pass
