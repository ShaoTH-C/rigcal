from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _util import heading, table

from rigcal import diagnostics, se3, sim
from rigcal import uncertainty as U
from rigcal.planning import greedy_plan, next_best_motion, suggest_views
from rigcal.solvers import mle
from rigcal.solvers.pose import shah

SIGMA = (0.5e-3, np.radians(0.05))
SENSOR = U.SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)
NOISE = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5)
TRIALS = 40
SHOTS = 8
POOL = 100


def _error(rig, views, rng) -> tuple[float, float]:
    s = sim.session(rng, views=views, rig=rig, noise=NOISE)
    X, Z = shah(s.poses)
    cal = mle.refine(s.poses, X, Z, sigma=SENSOR)
    rot, trans = se3.pose_error(cal.X, rig.X)
    return float(np.degrees(rot)), float(trans * 1e3)


def payoff() -> None:
    print(
        heading(
            f"planned against random, {SHOTS} shots from a {POOL}-view pool, {TRIALS} trials"
        )
    )
    planned, random_, wins = [], [], 0
    for trial in range(TRIALS):
        rng = np.random.default_rng(1000 + trial)
        rig = sim.make_rig(rng)
        pool = suggest_views(rng, POOL)
        chosen = greedy_plan(pool, SHOTS, "d", SIGMA, mount=rig.mount)
        taken = rng.choice(POOL, size=SHOTS, replace=False)

        p = _error(rig, pool[chosen], np.random.default_rng(50_000 + trial))
        r = _error(rig, pool[taken], np.random.default_rng(50_000 + trial))
        planned.append(p)
        random_.append(r)
        wins += p[1] < r[1]

    p = np.asarray(planned)
    r = np.asarray(random_)
    print(
        table(
            ["", "rotation", "translation"],
            [
                ["", "deg", "mm"],
                ["planned  median", f"{np.median(p[:, 0]):.5f}", f"{np.median(p[:, 1]):.4f}"],
                ["random   median", f"{np.median(r[:, 0]):.5f}", f"{np.median(r[:, 1]):.4f}"],
                [
                    "ratio",
                    f"{np.median(p[:, 0]) / np.median(r[:, 0]):.3f}",
                    f"{np.median(p[:, 1]) / np.median(r[:, 1]):.3f}",
                ],
            ],
        )
    )
    print(f"\nplanning won {wins} of the {TRIALS} individual trials on translation.")


def degeneracy_rescue() -> None:
    print(heading("one planned shot added to a turntable session"))
    rows = []
    for seed in (0, 3, 7):
        rng = np.random.default_rng(seed)
        rig = sim.make_rig(rng)
        views = sim.turntable_views(rng, 10)
        poses = sim.poses_from_views(rig, views)
        pool = suggest_views(rng, 200)

        before = diagnostics.observability(poses.motions("all"))
        pick = next_best_motion(poses, pool, "d", SIGMA)
        after = diagnostics.observability(
            sim.poses_from_views(rig, np.concatenate([views, pool[pick : pick + 1]])).motions("all")
        )

        shared = poses.motions("all").screw_axes[0]
        axes = np.stack(
            [
                sim.poses_from_views(
                    rig, np.stack([views[0], v])
                ).motions("all").screw_axes[0]
                for v in pool
            ]
        )
        angles = np.degrees(np.arccos(np.clip(np.abs(axes @ shared), 0.0, 1.0)))
        rows.append(
            [
                str(seed),
                str(before.rank),
                str(after.rank),
                f"{after.condition:.3g}",
                f"{angles[pick]:.1f}",
                f"{int((angles < angles[pick]).sum()) + 1}/{len(pool)}",
            ]
        )
    print(
        table(
            ["seed", "rank now", "rank after", "condition after", "axis angle", "rank in pool"],
            [["", "of 6", "of 6", "", "deg", "by that angle"], *rows],
        )
    )
    print(
        "\nThe planner is scoring log det of the Fisher information and knows nothing about the "
        "shared axis. It picks a motion far from it because that is where the information is."
    )


def main() -> None:
    payoff()
    degeneracy_rescue()


if __name__ == "__main__":
    main()
