from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import usda
from _util import heading, table

import rigcal
from rigcal import metrics, se3
from rigcal import uncertainty as U
from rigcal.planning import greedy_plan
from rigcal.solvers import MOTION_SOLVERS, mle
from rigcal.solvers import pose as ax_zb
from rigcal.solvers.robust import msac

DEFAULT = U.SensorNoise()
SHOTS = 20
SPLITS = 20
SIMULATED = 20

# corrected table 10 of Tabb & Ahmad Yousef, deg and mm^2
PUBLISHED = {
    "shah": (0.33164, 235.577),
    "li": (0.34782, 446.079),
    "dornaika": (19.51617, 330046.75),
}


def fit(poses, sigma):
    X, Z = ax_zb.shah(poses)
    return mle.refine(poses, X, Z, sigma=sigma)


def noise_from_residuals(poses) -> tuple[U.SensorNoise, float]:
    info = fit(poses, DEFAULT).info
    k = float(np.sqrt(info["chi2"] / info["chi2_dof"]))
    return U.SensorNoise(DEFAULT.cam_rot_deg * k, DEFAULT.cam_trans_mm * k), k


def noise_per_axis(poses, sigma: U.SensorNoise) -> U.SensorNoise:
    to_board = se3.adjoint(se3.inverse(poses.cam_T_target))
    for _ in range(5):
        error = np.einsum("nij,nj->ni", to_board, fit(poses, sigma).residuals)
        variance = np.sum(error**2, axis=0) / (len(poses) - 2)
        sigma = U.SensorNoise(cam_cov=np.diag(variance))
    return sigma


def disjoint(n: int, size: int, splits: int, seed: int = 0):
    for k in range(splits):
        order = np.random.default_rng(seed + k).permutation(n)
        groups = [np.sort(order[i : i + size]) for i in range(0, n - size + 1, size)]
        yield from zip(groups[0::2], groups[1::2], strict=False)


def in_paper_form(poses) -> rigcal.PoseSet:
    # the paper solves the inverse chain
    return rigcal.PoseSet(
        poses.cam_T_target, se3.inverse(poses.base_T_gripper), mount="eye_to_hand"
    )


def paper_residuals(poses, X, Z) -> tuple[float, float]:
    R1, t1 = se3.to_Rt(poses.A @ X)
    R2, t2 = se3.to_Rt(Z @ poses.B)
    angle = se3.rotation_angle(np.swapaxes(R2, -1, -2) @ R1)
    return float(np.degrees(angle).mean()), float(np.sum((t1 - t2) ** 2, axis=1).mean() * 1e6)


def eigen_quaternion(R: np.ndarray) -> np.ndarray:
    # same sign as Eigen and Ceres, so w can come out negative
    q = se3.rot_to_quat(R, scalar_first=True)
    largest = 1 + np.argmax(np.diagonal(R, axis1=-2, axis2=-1), axis=-1)
    pick = np.where(np.trace(R, axis1=-2, axis2=-1) > 0.0, 0, largest)
    return q * np.sign(q[np.arange(len(q)), pick])[:, None]


def dornaika_as_published(poses) -> tuple[np.ndarray, np.ndarray]:
    q_A, q_B = (eigen_quaternion(se3.to_Rt(T)[0]) for T in (poses.A, poses.B))
    M = np.swapaxes(ax_zb._qleft(q_A), -1, -2) @ ax_zb._qright(q_B)
    q_X, q_Z = ax_zb._leading_pair(M, np.ones(len(M)))
    R_Z = se3.quat_to_rot(q_Z, scalar_first=True)
    t_X, t_Z = ax_zb.solve_translations(poses, R_Z)
    return se3.from_Rt(se3.quat_to_rot(q_X, scalar_first=True), t_X), se3.from_Rt(R_Z, t_Z)


def published(poses) -> None:
    print(heading("closed forms against the paper's own numbers"))
    inverse = in_paper_form(poses)
    rows = []
    for name, (rot, trans) in PUBLISHED.items():
        r, t = paper_residuals(inverse, *getattr(ax_zb, name)(inverse))
        rows.append([name, f"{rot:.3f}", f"{r:.3f}", f"{trans:.0f}", f"{t:.0f}"])
    r, t = paper_residuals(inverse, *dornaika_as_published(inverse))
    rows.append(["dornaika, signs as they come", "", f"{r:.3f}", "", f"{t:.0f}"])
    print(
        table(
            ["", "rotation", "rotation", "translation", "translation"],
            [["", "paper deg", "here deg", "paper mm^2", "here mm^2"], *rows],
        )
    )


def estimators(sigma: U.SensorNoise):
    flat = (sigma.cam_trans_mm * 1e-3, np.radians(sigma.cam_rot_deg))

    def pose_flat(poses):
        cal = mle.refine(poses, *ax_zb.shah(poses), auto_weight=False, sigma=flat)
        return cal.X, cal.cov

    def pose_sensor(poses):
        cal = fit(poses, sigma)
        return cal.X, cal.cov

    def motion_flat(poses):
        X, _ = ax_zb.shah(poses)
        cal = mle.refine(poses.motions("all"), X, auto_weight=False, sigma=flat)
        return cal.X, cal.cov

    def motion(poses, naive):
        X, _ = ax_zb.shah(poses)
        cal = mle.refine(poses.motions("all"), X, sigma=sigma)
        return cal.X, cal.info["naive_cov"] if naive else cal.cov

    return [
        ("AX=ZB   sigma as given", pose_flat),
        ("AX=ZB   sigma transported", pose_sensor),
        ("AX=XB   sigma as given", motion_flat),
        ("AX=XB   transported, (J'WJ)^-1", lambda p: motion(p, True)),
        ("AX=XB   transported, sandwich", lambda p: motion(p, False)),
    ]


def unstated(poses):
    cal = rigcal.solve(poses)
    return cal.X, cal.cov


def disagreement(poses, estimate, pairs) -> tuple[float, float, float]:
    nees, claimed, actual = [], [], []
    for a, b in pairs:
        (Xa, Sa), (Xb, Sb) = estimate(poses.subset(a)), estimate(poses.subset(b))
        d = se3.log_se3(se3.inverse(Xa) @ Xb)
        nees.append(d @ np.linalg.solve(Sa + Sb, d))
        claimed.append(np.trace((Sa + Sb)[:3, :3]) / 6.0)
        actual.append(d[:3] @ d[:3] / 6.0)
    return float(np.mean(nees)), *(float(np.sqrt(np.mean(v)) * 1e3) for v in (claimed, actual))


def simulated_range(poses, sigma, pairs) -> np.ndarray:
    cal = fit(poses, sigma)
    clean = cal.predict(poses.base_T_gripper)
    sd = np.r_[np.full(3, sigma.cam_trans_mm * 1e-3), np.full(3, np.radians(sigma.cam_rot_deg))]
    values = []
    for seed in range(SIMULATED):
        noise = se3.exp_se3(np.random.default_rng(seed).normal(size=(len(poses), 6)) * sd)
        copy = rigcal.PoseSet(poses.base_T_gripper, clean @ noise, mount=poses.mount)

        def estimate(p):
            c = fit(p, sigma)
            return c.X, c.cov

        values.append(disagreement(copy, estimate, pairs)[0])
    return np.array([min(values), max(values)])


def error_bars(poses, sigma) -> None:
    pairs = list(disjoint(len(poses), SHOTS, SPLITS))
    print(heading(f"two calibrations from {SHOTS} different shots each, {len(pairs)} pairs"))
    lo, hi = simulated_range(poses, sigma, pairs)
    print(f"{SIMULATED} simulated sessions with exactly this noise give {lo:.1f} to {hi:.1f}\n")
    per_axis = noise_per_axis(poses, sigma)

    def six_sigmas(p):
        cal = fit(p, per_axis)
        return cal.X, cal.cov

    cases = [
        *estimators(sigma),
        ("AX=ZB   one sigma per axis", six_sigmas),
        ("AX=ZB   no sigma given", unstated),
    ]
    rows = []
    for label, estimate in cases:
        nees, claimed, actual = disagreement(poses, estimate, pairs)
        rows.append(
            [label, f"{nees:.1f}", f"{claimed:.2f}", f"{actual:.2f}", f"{actual / claimed:.2f}x"]
        )
    print(
        table(
            ["case", "NEES", "claimed", "actual", "understated"],
            [["", "target 6", "1-sig mm", "1-sig mm", "by"], *rows],
        )
    )
    s = np.sqrt(np.diag(per_axis.camera()))
    print(
        "\none sigma per axis, x y z of the board: "
        + " ".join(f"{v * 1e3:.1f}" for v in s[:3])
        + " mm, "
        + " ".join(f"{v:.2f}" for v in np.degrees(s[3:]))
        + " deg"
    )


def repeatability(poses, sigma) -> None:
    print(heading("how far apart those two calibrations land, rms"))
    fits = {name: (lambda p, f=f: f(p.motions("all"))) for name, f in MOTION_SOLVERS.items()}
    # drops motions under 17 deg, which here is most of them
    del fits["tsai_filtered"]
    fits |= {name: (lambda p, f=f: f(p)[0]) for name, f in ax_zb.SOLVERS.items()}
    fits["rigcal.solve, noise stated"] = lambda p: fit(p, sigma).X
    fits["rigcal.solve, no noise given"] = lambda p: rigcal.solve(p).X
    columns = []
    for size, splits in ((SHOTS, SPLITS), (2 * SHOTS, 2 * SPLITS)):
        pairs = list(disjoint(len(poses), size, splits))
        apart = [
            [se3.pose_error(f(poses.subset(a)), f(poses.subset(b))) for a, b in pairs]
            for f in fits.values()
        ]
        columns.append(np.sqrt(np.mean(np.square(apart), axis=1)) * [180.0 / np.pi, 1e3])
    rows = [
        [name, *(f"{v:.{d}f}" for c in columns for v, d in zip(c[i], (3, 1), strict=True))]
        for i, name in enumerate(fits)
    ]
    print(
        table(
            ["", f"{SHOTS} shots", "", f"{2 * SHOTS} shots", ""],
            [["", "deg", "mm", "deg", "mm"], *rows],
        )
    )


def planning(poses, sigma) -> None:
    print(heading("shots picked by greedy_plan against random ones, from half the session"))
    flat = (sigma.cam_trans_mm * 1e-3, np.radians(sigma.cam_rot_deg))
    rows = []
    for k in (5, 8, 12):
        apart = np.empty((2 * SPLITS, 2))
        for trial in range(len(apart)):
            rng = np.random.default_rng(trial)
            pool, rest = np.array_split(rng.permutation(len(poses)), 2)
            reference = fit(poses.subset(rest), sigma).X
            planned = pool[greedy_plan(poses.cam_T_target[pool], k, "d", flat, mount=poses.mount)]
            for j, pick in enumerate((planned, rng.choice(pool, k, replace=False))):
                X = fit(poses.subset(pick), sigma).X
                apart[trial, j] = se3.pose_error(X, reference)[1] * 1e3
        rows.append(
            [
                str(k),
                *(f"{m:.1f}" for m in np.median(apart, axis=0)),
                f"{int((apart[:, 0] < apart[:, 1]).sum())}/{len(apart)}",
            ]
        )
    print(
        table(
            ["shots", "planned", "random", "planned won"],
            [["", "median mm", "median mm", ""], *rows],
        )
    )
    print("\ndistance to the calibration from the other half, which neither has seen")


def corner_finders(sigma) -> None:
    print(heading("the same 88 images through other corner finders"))
    rows = []
    for name in usda.DETECTORS:
        s = usda.load(name)
        cal = fit(s.poses, sigma)
        worst = int(np.argmax(s.reprojection_px))
        rows.append(
            [
                name,
                f"{np.median(s.reprojection_px):.3f}",
                f"{s.reprojection_px[worst]:.2f} {s.poses.label(worst)}",
                f"{s.camera.fx:.0f} +- {s.focal_sd:.0f}",
                *(f"{v:.1f}" for v in cal.X[:3, 3] * 1e3),
            ]
        )
        if name == "subpix 5":
            kept = msac(s.poses, sigma=sigma, seed=0).inliers
            dropped = ", ".join(s.poses.label(i) for i in np.flatnonzero(~kept))
    print(
        table(
            ["corners", "median", "worst", "focal", "x", "y", "z"],
            [["", "px", "px", "px", "mm", "mm", "mm"], *rows],
        )
    )
    print(f"\nmsac on the subpix 5 poses drops {dropped}")


def main() -> None:
    warnings.simplefilter("ignore")
    session = usda.load()
    poses = session.poses
    print(heading(f"{len(poses)} shots from a Denso VS-6577GM-B, USDA dataset 1"))
    sigma, k = noise_from_residuals(poses)
    for name, s in (("default", DEFAULT), (f"default x {k:.2f}", sigma)):
        cal = fit(poses, s)
        print(
            f"{name:<15} {s.cam_rot_deg:.3f} deg {s.cam_trans_mm:.2f} mm   "
            f"chi2/dof {cal.info['chi2'] / cal.info['chi2_dof']:5.2f}   "
            f"trustworthy {cal.trustworthy}"
        )
    print(f"\n{fit(poses, sigma).summary()}\n")
    held = metrics.holdout(poses, lambda p: fit(p, sigma), rng=np.random.default_rng(0))
    print(held.summary())

    published(poses)
    error_bars(poses, sigma)
    repeatability(poses, sigma)
    planning(poses, sigma)
    corner_finders(sigma)


if __name__ == "__main__":
    main()
