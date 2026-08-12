from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _util import heading, table

from rigcal import diagnostics, se3, sim
from rigcal.solvers import MOTION_SOLVERS, residual_axxb

SEEDS = range(12)
N_SHOTS = 8


def run(scenario: str) -> list[list[object]]:
    per_method: dict[str, list[tuple[float, float, float]]] = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        s = sim.session(rng, n=N_SHOTS, views=scenario, noise=sim.NoiseModel(0.0, 0.0))
        motions = s.poses.motions("all")
        axis = motions.screw_axes[np.argmax(motions.angles)]
        for name, solve in MOTION_SOLVERS.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                X = solve(motions)
            rot, _ = se3.pose_error(X, s.rig.X)
            dt = se3.to_Rt(X)[1] - se3.to_Rt(s.rig.X)[1]
            along = float(abs(dt @ axis))
            perp = float(np.linalg.norm(dt - (dt @ axis) * axis))
            residual = float(np.max(np.abs(residual_axxb(X, motions))))
            per_method.setdefault(name, []).append((np.degrees(rot), along, perp, residual))

    rows = []
    for name, vals in per_method.items():
        a = np.asarray(vals)
        rows.append(
            [
                name,
                f"{np.median(a[:, 0]):.4f}",
                f"{a[:, 0].max():.2f}",
                f"{np.median(a[:, 1]) * 1e3:.1f}",
                f"{np.median(a[:, 2]) * 1e3:.2e}",
                f"{np.median(a[:, 3]):.2e}",
            ]
        )
    return rows


def main() -> None:
    headers = ["method", "rot median", "rot worst", "|dt| along", "|dt| perp", "residual"]
    units = ["", "deg", "deg", "mm", "mm", "max |r|"]

    for scenario, blurb in (
        ("orbit", "rotation axes spread over the sphere"),
        ("turntable", "every relative rotation about one shared axis"),
    ):
        print(heading(f"{scenario}: {blurb}"))
        print(table(headers, [units, *run(scenario)]))

    rng = np.random.default_rng(0)
    s = sim.session(rng, n=N_SHOTS, views="turntable", noise=sim.NoiseModel(0.0, 0.0))
    ob = diagnostics.observability(s.poses.motions("all"))
    print(f"\nrigcal.diagnostics.observability, turntable: rank {ob.rank}, {ob.verdict}")
    print(ob.explain())


if __name__ == "__main__":
    main()
