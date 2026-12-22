from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _util import heading, table

import rigcal
from rigcal import diagnostics, sim
from rigcal.solvers.robust import mirror_pose

SENSOR = rigcal.SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)
N_SHOTS = 20


def main() -> None:
    session = sim.session(np.random.default_rng(0), n=N_SHOTS)
    robot, camera = session.poses.base_T_gripper, session.poses.cam_T_target
    flipped = camera.copy()
    flipped[4] = mirror_pose(camera[4])
    swapped = camera.copy()
    swapped[[3, 8]] = camera[[8, 3]]

    def poses(a, b, mount="eye_in_hand"):
        return rigcal.PoseSet(a, b, mount=mount)

    print(heading(f"{N_SHOTS} shots at 0.05 deg / 0.5 mm, before solving"))
    rows = []
    for label, p in (
        ("clean", poses(robot, camera)),
        ("one flipped shot", poses(robot, flipped)),
        ("two shots swapped", poses(robot, swapped)),
        ("one frame dropped", poses(robot[1:], camera[:-1])),
    ):
        motions = p.motions("all")
        rms = np.sqrt(np.mean(diagnostics.screw_congruence(motions)[:, 0] ** 2))
        found = [d.name for d in diagnostics.degeneracies(motions) if d.severity == "severe"]
        rows.append(
            [
                label,
                f"{np.degrees(rms):.3f}",
                f"{diagnostics.congruence_ratio(motions):.1f}x",
                ", ".join(found) or "-",
            ]
        )
    print(table(["", "angle rms", "of expected", "check says"], [["", "deg", "", ""], *rows]))

    print(heading("the same shots, after solving"))
    tight = rigcal.SensorNoise(cam_rot_deg=0.005, cam_trans_mm=0.05)
    rows = []
    for label, p, sigma in (
        ("right noise, clean shots", poses(robot, camera), SENSOR),
        ("noise stated 10x too small", poses(robot, camera), tight),
        ("one flipped shot", poses(robot, flipped), SENSOR),
        ("wrong mount flag", poses(robot, camera, "eye_to_hand"), SENSOR),
    ):
        cal = rigcal.solve(p, sigma=sigma)
        rows.append(
            [label, f"{cal.info['chi2'] / cal.info['chi2_dof']:.1f}", str(cal.trustworthy)]
        )
    print(table(["", "chi2/dof", "trustworthy"], rows))


if __name__ == "__main__":
    main()
