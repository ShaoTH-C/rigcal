from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _util import heading, table

from rigcal import diagnostics, metrics, se3, sim
from rigcal import uncertainty as U
from rigcal.solvers import mle

TRIALS = 150
N_SHOTS = 12
SENSOR = U.SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)
NOISE = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5)
CONES = (60.0, 20.0, 5.0, 2.0, 1.0, 0.5, 0.2)
CACHE = Path(__file__).resolve().parent / "out" / "conditioning.npz"
WORKERS = 4


def cone_views(rng: np.random.Generator, n: int, half_angle_deg: float) -> np.ndarray:
    axis = rng.normal(size=(n, 3))
    axis[:, 2] = np.abs(axis[:, 2]) / max(np.tan(np.radians(half_angle_deg)), 1e-9)
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    angle = rng.uniform(-np.pi, np.pi, size=(n, 1))
    facing = se3.exp_so3(np.array([np.pi, 0.0, 0.0]))
    tilt = se3.exp_so3(rng.uniform(-0.35, 0.35, size=3))
    R = se3.exp_so3(axis * angle) @ facing @ tilt
    t = np.stack(
        [
            rng.uniform(-0.1, 0.1, size=n),
            rng.uniform(-0.1, 0.1, size=n),
            rng.uniform(0.4, 1.0, size=n),
        ],
        axis=-1,
    )
    return se3.from_Rt(R, t)


def one_cone(cone: float) -> np.ndarray:
    trials = []
    for trial in range(TRIALS):
        rng = np.random.default_rng(10_000 + trial)
        rig = sim.make_rig(rng)
        views = cone_views(rng, N_SHOTS, cone)
        s = sim.session(rng, views=views, rig=rig, noise=NOISE)
        motions = s.poses.motions("all")
        cal = mle.refine(s.poses, rig.X, rig.Z, sigma=SENSOR)
        er, et = se3.pose_error(cal.X, rig.X)
        trials.append(
            (
                diagnostics.axis_spread(motions),
                diagnostics.observability(motions).condition,
                metrics.eR2(s.poses, cal),
                np.degrees(er),
                et * 1e3,
            )
        )
    return np.median(trials, axis=0)


def measure() -> dict[str, np.ndarray]:
    with ProcessPoolExecutor(WORKERS) as pool:
        medians = list(pool.map(one_cone, CONES))
    names = ("spread", "condition", "residual", "rot", "trans")
    out = dict(zip(names, np.transpose(medians), strict=True))
    CACHE.parent.mkdir(exist_ok=True)
    np.savez(CACHE, **out)
    return out


def main() -> None:
    print(heading(f"{N_SHOTS} shots, {TRIALS} trials, camera noise fixed at 0.05 deg / 0.5 mm"))
    m = measure()
    columns = [
        [f"{v:.{d}f}" for v in m[name]]
        for name, d in (("spread", 3), ("condition", 1), ("residual", 4), ("rot", 4), ("trans", 3))
    ]
    rows = list(zip([f"{cone:g}" for cone in CONES], *columns, strict=True))

    print(
        table(
            ["axis cone", "spread", "condition", "residual eR2", "true rot err", "true t err"],
            [["deg", "0..1", "", "deg", "deg", "mm"], *rows],
        )
    )

    r, t, c = m["residual"], m["trans"], m["condition"]
    print(
        f"\nover this sweep the residual moves {r.max() / r.min():.2f}x while the true "
        f"translation error moves {t.max() / t.min():.2f}x. The condition number reported by "
        f"rigcal.diagnostics.observability moves {c.max() / c.min():.1f}x and tracks the error "
        f"the residual cannot see."
    )


if __name__ == "__main__":
    main()
