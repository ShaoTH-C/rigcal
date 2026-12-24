# architecture

## the equation

Both rig layouts reduce to `A[i] X = Z B[i]`:

| mount | A | B | X | Z |
|---|---|---|---|---|
| `eye_in_hand` | `base_T_gripper` | `inverse(cam_T_target)` | `gripper_T_cam` | `base_T_target` |
| `eye_to_hand` | `base_T_gripper` | `cam_T_target` | `gripper_T_target` | `base_T_cam` |

Eliminating `Z` between two shots gives the classical `A_ij X = X B_ij`.

Users pass forward kinematics, whatever their detector reported, and the mount. `PoseSet` does the
inversion. OpenCV's `calibrateHandEye` and `calibrateRobotWorldHandEye` want the robot pose in
opposite directions, `io.py` has an adapter for each.

## conventions

- A transform is a plain `(4, 4)` float array, batched as `(..., 4, 4)`.
- `T_a_b` maps points in `b` to `a`. `T_a_c == T_a_b @ T_b_c`.
- Twists are `[rho(3), phi(3)]`, translation first, matching Solà, Eade and Barfoot.
- Uncertainty is a right (body) perturbation, `T = T_mean @ exp(xi)`. For a camera mount that puts
  the sigmas along the camera's own axes. `se3.adjoint` converts to the left convention that most
  papers print.
- Angles are radians and lengths are metres, unless a name ends in `_deg` or `_mm`. `metrics.eR2`,
  `metrics.cycle_error` and `Calibration.sigma` return degrees and millimetres.

## modules

```
se3.py           exp, log, adjoint and Jacobians, batched
data.py          PoseSet and MotionSet, the mount algebra and the pairing of shots
result.py        Calibration, what every solver returns
sim.py           synthetic sessions with exact ground truth, including the degenerate ones
camera.py        pinhole model with distortion, and the checkerboard
pnp.py           planar pose solve with both branches of the ambiguity
solvers/
  motion.py      closed forms for AX = XB
  pose.py        closed forms for AX = ZB
  mle.py         Gauss-Newton with analytic Jacobians, the default
  robust.py      MSAC over shots, IRLS, flip relabelling
uncertainty.py   sensor noise to covariance of the estimate, and the NEES check
diagnostics.py   observability before the solve, screw congruence
metrics.py       the published metrics and held-out prediction error
planning.py      which motion to make next
io.py            file formats and the OpenCV adapters
cli.py           the rigcal command
```

`sim.py` has two noise paths. One perturbs poses directly, the other renders the checkerboard
through `camera.py`, adds noise to the corners and runs the solve in `pnp.py`.

## sources

The README has the papers behind the solvers. For the uncertainty:

- Barfoot & Furgale 2014, *Associating uncertainty with three-dimensional poses*, IEEE T-RO 30(3)
- Solà, Deray & Atchuthan 2018, *A micro Lie theory for state estimation in robotics*,
  arXiv:1812.01537
- Nguyen & Pham 2018, *On the covariance of X in AX = XB*, IEEE T-RO 34(6)
- Bar-Shalom, Li & Kirubarajan 2001, *Estimation with applications to tracking and navigation*
- Chen 1991, *A screw motion approach to uniqueness analysis of head-eye geometry*, CVPR, for what
  a shared rotation axis leaves open

## tests

`pip install -e ".[dev]"` and `pytest`.
