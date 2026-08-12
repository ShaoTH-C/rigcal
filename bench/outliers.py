from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _util import heading, table

from rigcal import se3, sim
from rigcal import uncertainty as U
from rigcal.solvers import mle
from rigcal.solvers.pose import shah
from rigcal.solvers.robust import msac

SENSOR = U.SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)
N_SHOTS = 24
TRIALS = 20
RATES = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5)


def _least_squares(poses):
    X, Z = shah(poses)
    return mle.refine(poses, X, Z, sigma=SENSOR).X


def run(kind: str) -> list[list[object]]:
    rows = []
    for rate in RATES:
        ls, rob, found, missed = [], [], [], []
        for trial in range(TRIALS):
            rng = np.random.default_rng(90_000 + trial)
            s = sim.session(
                rng,
                n=N_SHOTS,
                noise=sim.NoiseModel(
                    cam_rot_deg=0.05, cam_trans_mm=0.5, outlier_rate=rate, outlier_kind=kind
                ),
            )
            ls.append(se3.pose_error(_least_squares(s.poses), s.rig.X)[1] * 1e3)
            out = msac(s.poses, sigma=SENSOR, seed=trial)
            rob.append(se3.pose_error(out.calibration.X, s.rig.X)[1] * 1e3)
            if s.n_outliers:
                found.append(np.mean(~out.inliers[s.outliers]))
            missed.append(np.mean(~out.inliers[~s.outliers]))
        rows.append(
            [
                f"{rate:.0%}",
                f"{np.median(ls):.3f}",
                f"{np.median(rob):.3f}",
                f"{np.median(ls) / max(np.median(rob), 1e-12):.1f}x",
                "-" if not found else f"{np.mean(found):.0%}",
                f"{np.mean(missed):.0%}",
            ]
        )
    return rows


def main() -> None:
    headers = ["outliers", "least sq", "msac", "better by", "caught", "false alarm"]
    units = ["", "mm", "mm", "", "", ""]
    for kind, blurb in (
        ("gross", "a shot that is plainly somewhere else"),
        ("flip", "the other branch of the planar pose ambiguity"),
    ):
        print(heading(f"{kind}: {blurb}   ({N_SHOTS} shots, {TRIALS} trials)"))
        print(table(headers, [units, *run(kind)]))

    rng = np.random.default_rng(7)
    s = sim.session(
        rng, n=N_SHOTS, noise=sim.NoiseModel(0.0, 0.0, outlier_rate=0.15, outlier_kind="flip")
    )
    rot, trans = se3.pose_error(
        s.poses.cam_T_target[s.outliers], s.clean.cam_T_target[s.outliers]
    )
    print(
        f"\na flipped shot moves the camera pose by {np.degrees(rot).mean():.1f} deg and "
        f"{trans.mean() * 1e3:.4f} mm. The translation is what a reprojection check would notice, "
        "and it did not move."
    )

if __name__ == "__main__":
    main()
