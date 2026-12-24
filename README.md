<h1 align="center">rigcal</h1>

<p align="center">Hand-eye and robot-world calibration in Python, with an error bar on the answer</p>

<p align="center">
  <a href="#getting-started">Getting started</a> · <a href="#usage">Usage</a> · <a href="#results">Results</a> · <a href="docs/measurements.md">Measurements</a> · <a href="ARCHITECTURE.md">Conventions</a>
</p>

<p align="center">
  <a href="https://github.com/ShaoTH-C/rigcal/actions/workflows/ci.yml"><img src="https://github.com/ShaoTH-C/rigcal/actions/workflows/ci.yml/badge.svg" alt="ci"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT license"></a>
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/ring_dark.webp">
  <img src="docs/img/ring_light.webp" width="900" alt="cameras in a ring around a checkerboard, and the region the camera mount can be in, before and after two planned views">
</picture>

The cameras in the ring (blue) all turn about one vertical axis, so the calibration cannot say where
the camera sits along it. The two views `rigcal plan` picks next (red) bring the 1-sigma to 0.29 mm.

rigcal finds where a camera is mounted on a robot arm, or where a fixed camera stands next to one.
It is a library and a command line tool on top of numpy and scipy:

- `rigcal check` tells you whether your shots determine the answer, and which direction they leave open
- `rigcal solve` returns the transform with its 1-sigma, by maximum likelihood or from nine closed forms
- `rigcal plan` picks the views to shoot next
- `--method msac` finds bad shots and leaves them out, such as a checkerboard detected in its mirrored pose
- poses come from json, csv or npz files or numpy arrays, `rigcal.io` has adapters for OpenCV's solvers

## Residual and error

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/conditioning_dark.png">
  <img src="docs/img/conditioning_light.png" width="620" alt="condition number, translation error and residual while the rotation axes close up">
</picture>

A calibration is usually judged by its residual. Here 12 shots with the same camera noise turn about
axes that lie in a narrower and narrower cone. Over the sweep the residual changes by 1.03x and the
translation error by 7.8x. The condition number that `rigcal check` prints changes by 30.7x.

When all axes are parallel, as on a turntable or a SCARA arm, the methods of Tsai, Park and Horaud
lose the rotation as well: even on noise-free shots the median error of each is over 60 deg.

## Mounts

| `eye_in_hand` | `eye_to_hand` |
|---|---|
| <picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/eye_in_hand_dark.svg"><img src="docs/img/eye_in_hand_light.svg" width="420" alt="camera on the gripper, board on the table"></picture> | <picture><source media="(prefers-color-scheme: dark)" srcset="docs/img/eye_to_hand_dark.svg"><img src="docs/img/eye_to_hand_light.svg" width="420" alt="camera on a stand, board in the gripper"></picture> |
| The camera is on the gripper and the board stays where it is. X is `gripper_T_cam`, Z is `base_T_target`. | The camera stands beside the robot and the gripper holds the board. X is `gripper_T_target`, Z is `base_T_cam`. |

rigcal solves for the red arrows. The other two are the input for every shot, `base_T_gripper` from the
robot controller and `cam_T_target` from your board detector, in metres and in the same order.

## Getting started

```bash
git clone https://github.com/ShaoTH-C/rigcal
cd rigcal
pip install -e .    # python 3.10 or newer
```

`rigcal demo` writes a simulated session, here one where every shot turns about the same axis:

```
$ rigcal demo --out session --scenario turntable --shots 14
$ rigcal check session/poses.json
...
    - the translation of gripper_T_cam along [ 0.000,  0.000,  1.000], in cam frame
...
verdict             NOT safe to solve (condition 1238, parallel_axes) - read the explanation above
$ rigcal plan session/poses.json -k 2
...
  now         rank 6 of 6   condition 1238
  predicted   rank 6 of 6   condition 3.666   after all 2
```

## Usage

```python
import numpy as np
import rigcal

# simulated shots. yours are two (N, 4, 4) arrays
shots = rigcal.sim.session(np.random.default_rng(12), n=20).poses
base_T_gripper, cam_T_target = shots.base_T_gripper, shots.cam_T_target

poses = rigcal.PoseSet(base_T_gripper, cam_T_target, mount="eye_in_hand")
cal = rigcal.solve(poses, sigma=rigcal.SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5))
print(cal.summary())
```

```
mle  eye_in_hand  20 shots
  gripper_T_cam  t = [ 0.03337  0.07464 -0.05593] m   rot = 158.517 deg
  base_T_target  t = [ 0.40366 -0.00884  0.20025] m
  1-sigma   0.180 0.181 0.225 mm   0.0110 0.0109 0.0213 deg   (cam axes)
  converged in 8 iterations
```

`cal.X` is the 4x4 transform and `cal.cov` its 6x6 covariance, translation first, in m² and rad².
`rigcal.diagnostics.report(poses)` prints what `rigcal check` does and `rigcal.planning` picks views.
From a file, `rigcal solve poses.json -o cal.json` does the same. It exits with 1 when the answer comes
with a warning, and so does `rigcal check` when the shots do not determine it.

- Turn the gripper about at least two different axes, as far as the board stays in view.
- State the noise your detector has (`--cam-rot-deg`, `--cam-trans-mm`). The error bar scales with it.
- Calibrate the lens first. A focal length that differs by 2% moved the mount by 40 mm on the arm below.

## Results

### Error bar

In 400 simulated sessions of 15 shots, the 1-sigma that `solve` states matches the spread of its answers.
It moves the noise you give from the camera frame into the frame of the equation, and for AX = XB it counts
the noise that the 105 motions between 15 shots share. The other rows leave out one or both. NEES averages
6 when a covariance is right.

| | stated | actual | NEES |
|---|---|---|---|
| `rigcal.solve` | 0.252 mm | 0.247 mm | 5.85 |
| AX = ZB, noise left in the camera frame | 0.194 mm | 0.298 mm | 13.09 |
| AX = XB, motions taken as independent | 0.093 mm | 0.247 mm | 44.17 |
| AX = XB, both of these | 0.050 mm | 0.297 mm | 210.28 |

### Mirrored boards

A checkerboard has two poses that reproject almost the same. With 30% of the shots in the wrong one,
least squares ends up 73.1 mm off and `rigcal.solve(poses, "msac")` 0.36 mm.

### Denso arm

`bench/usda.py` downloads a [public recording](https://doi.org/10.15482/USDA.ADC/1340592) of a
VS-6577GM-B with a camera on the flange, 88 shots of a checkerboard at 1.6 to 2.1 m. Two calibrations
from 20 different shots each land 15.1 mm apart with rigcal and the noise stated, 20.4 to 27.7 mm
apart with the closed forms. Five shots picked by the planner end up 14.5 mm (median) from the
calibration of the other half of the recording, five random ones 26.4 mm.

All tables are in [docs/measurements.md](docs/measurements.md), with the script that prints each one.

## Solvers

| `method` | equation | |
|---|---|---|
| `mle` | AX = ZB | the default, Gauss-Newton weighted by the noise you state, or by the residuals as in [Strobl & Hirzinger 2006](https://doi.org/10.1109/IROS.2006.282250). Refines the closed forms too, `refine_result=False` turns that off |
| `msac` | AX = ZB | consensus over whole shots, then `mle` on the ones that agree |
| `tsai`, `tsai_filtered` | AX = XB | [Tsai & Lenz 1989](https://doi.org/10.1109/70.34770), the second only keeps motions of 17 to 116 deg |
| `park`, `horaud` | AX = XB | [Park & Martin 1994](https://doi.org/10.1109/70.326576), [Horaud & Dornaika 1995](https://doi.org/10.1177/027836499501400301) |
| `daniilidis`, `andreff` | AX = XB | [Daniilidis 1999](https://doi.org/10.1177/02783649922066213), [Andreff, Horaud & Espiau 1999](https://doi.org/10.1109/IM.1999.805374) |
| `dornaika`, `li`, `shah` | AX = ZB | [Dornaika & Horaud 1998](https://doi.org/10.1109/70.704233), Li, Wang & Wu 2010 (IJPS 5(10)), [Shah 2013](https://doi.org/10.1115/1.4024473) |
