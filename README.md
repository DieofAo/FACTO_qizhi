# FACTO single-arm reproduction

This repository provides a practical Python reproduction of the core idea in
`FACTO: Function-space Adaptive Constrained Trajectory Optimization for Robotic Manipulators`.

Scope of this implementation:

- 6-DoF single-arm planning using the provided XTrainer URDF.
- Function-space trajectory parameterization with endpoint-preserving basis terms.
- Adaptive constrained optimization over trajectory coefficients.
- PyBullet-based kinematics and optional visualization.
- Pytest coverage for basis generation, URDF loading, and a basic planning case.

## Quick start

```bash
conda env create -f environment.yml
conda activate facto-arm
export PYTHONPATH=$PWD/src
pytest
python scripts/demo_plan.py --gui
```

## Notes

- The original URDF referenced ROS package paths. They are replaced with local
  mesh-relative paths in `description/urdf/xtrainer_arm.urdf`.
- The implementation targets Linux-compatible Python packages only.
