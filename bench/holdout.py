from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _util import heading, table

from rigcal import metrics, sim
from rigcal import uncertainty as U
from rigcal.solvers import mle
from rigcal.solvers.pose import shah

SENSOR = U.SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)
NOISE = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5)
SESSIONS = 40
FOLDS = 5
DEG = np.pi / 180.0


def fit(poses):
    X, Z = shah(poses)
    return mle.refine(poses, X, Z, sigma=SENSOR)


def main() -> None:
    print(heading(f"{SESSIONS} sessions, {FOLDS}-fold over shots, camera 0.05 deg / 0.5 mm"))
    rows = []
    for n_shots in (10, 20, 40):
        gaps_r, gaps_t, ins_r, ins_t, out_r, out_t = [], [], [], [], [], []
        for trial in range(SESSIONS):
            rng = np.random.default_rng(50_000 + trial)
            s = sim.session(rng, n=n_shots, noise=NOISE)
            ho = metrics.holdout(s.poses, fit, n_splits=FOLDS, rng=np.random.default_rng(trial))
            ins_r.append(ho.train_rot_rms / DEG)
            ins_t.append(ho.train_trans_rms * 1e3)
            out_r.append(ho.rot_rms / DEG)
            out_t.append(ho.trans_rms * 1e3)
            gaps_r.append(ho.rot_gap)
            gaps_t.append(ho.trans_gap)
        rows.append(
            [
                str(n_shots),
                f"{np.mean(ins_r):.5f}",
                f"{np.mean(out_r):.5f}",
                f"{np.mean(gaps_r):.4f}",
                f"{np.mean(ins_t):.4f}",
                f"{np.mean(out_t):.4f}",
                f"{np.mean(gaps_t):.4f}",
                f"{int(np.sum(np.asarray(gaps_t) > 1.0))}/{SESSIONS}",
            ]
        )

    print(
        table(
            ["shots", "rot in", "rot out", "gap", "t in", "t out", "gap", "gap>1"],
            [["", "deg", "deg", "x", "mm", "mm", "x", ""], *rows],
        )
    )
    print(
        "\nThe gap is the price of reporting the number you fitted. It shrinks as shots are "
        "added, which is the signature of overfitting rather than of a broken estimator."
    )


if __name__ == "__main__":
    main()
