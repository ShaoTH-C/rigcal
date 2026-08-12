from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _util import heading, table

from rigcal import sim
from rigcal import uncertainty as U
from rigcal.solvers import mle

N_SHOTS = 15
RIG = sim.make_rig(np.random.default_rng(3))
VIEWS = sim.orbit_views(np.random.default_rng(4), N_SHOTS)
NOISE = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5, robot_rot_deg=0.02, robot_trans_mm=0.1)
SENSOR = U.SensorNoise(
    cam_rot_deg=0.05, cam_trans_mm=0.5, robot_rot_deg=0.02, robot_trans_mm=0.1
)
FLAT = (0.5e-3, np.radians(0.05))


def _poses(rng):
    return sim.session(rng, views=VIEWS, rig=RIG, noise=NOISE).poses


def pose_flat(rng):
    cal = mle.refine(_poses(rng), RIG.X, RIG.Z, auto_weight=False, sigma=FLAT)
    return cal.X, cal.cov


def pose_sensor(rng):
    cal = mle.refine(_poses(rng), RIG.X, RIG.Z, sigma=SENSOR)
    return cal.X, cal.cov


def motion_flat(rng):
    cal = mle.refine(_poses(rng).motions("all"), RIG.X, auto_weight=False, sigma=FLAT)
    return cal.X, cal.cov


def motion_naive(rng):
    cal = mle.refine(_poses(rng).motions("all"), RIG.X, sigma=SENSOR)
    return cal.X, cal.info["naive_cov"]


def motion_sandwich(rng):
    cal = mle.refine(_poses(rng).motions("all"), RIG.X, sigma=SENSOR)
    return cal.X, cal.cov


CASES = [
    ("AX=ZB   sigma as given", pose_flat),
    ("AX=ZB   sigma transported", pose_sensor),
    ("AX=XB   sigma as given", motion_flat),
    ("AX=XB   transported, (J'WJ)^-1", motion_naive),
    ("AX=XB   transported, sandwich", motion_sandwich),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=400)
    runs = ap.parse_args().runs

    lo, hi = U.nees_bounds(runs)
    print(
        heading(
            f"{N_SHOTS} shots, {runs} runs, camera 0.05 deg / 0.5 mm, robot 0.02 deg / 0.1 mm"
        )
    )
    print(f"a consistent covariance has mean NEES in [{lo:.3f}, {hi:.3f}]\n")

    rows = []
    for label, fn in CASES:
        rep = U.validate(fn, RIG.X, n_runs=runs, seed=7)
        t_a = np.sqrt(np.mean(rep.sigma_analytic[:3] ** 2)) * 1e3
        t_e = np.sqrt(np.mean(rep.sigma_empirical[:3] ** 2)) * 1e3
        rows.append(
            [
                label,
                f"{rep.mean_nees:.2f}",
                f"{t_a:.3f}",
                f"{t_e:.3f}",
                f"{t_e / t_a:.2f}x",
                rep.verdict(),
            ]
        )
    print(
        table(
            ["case", "NEES", "claimed", "actual", "understated", "verdict"],
            [["", "target 6", "1-sig mm", "1-sig mm", "by", ""], *rows],
        )
    )

    n_motions = len(_poses(np.random.default_rng(0)).motions("all"))
    print(
        f"\nall-pairs uses {n_motions} motions built from {N_SHOTS} shots. The independent "
        f"information is worth {N_SHOTS - 1} of them, so treating the residuals as independent "
        f"overstates the evidence by about sqrt({n_motions}/{N_SHOTS - 1}) = "
        f"{np.sqrt(n_motions / (N_SHOTS - 1)):.2f}x."
    )


if __name__ == "__main__":
    main()
