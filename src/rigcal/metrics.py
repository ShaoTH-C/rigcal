from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import kendalltau

from . import se3
from .data import PoseSet
from .result import Calibration
from .sim import Rig

__all__ = [
    "FROBENIUS_MAX",
    "eR1",
    "eR2",
    "et",
    "eC",
    "shah_accuracy",
    "cycle_error",
    "frobenius_to_angle",
    "angle_to_frobenius",
    "strobl_residuals",
    "strobl_cost",
    "residual_angles",
    "translation_residuals",
    "prediction_error",
    "Fold",
    "Holdout",
    "holdout",
    "GroundTruthError",
    "ground_truth_error",
    "RankAgreement",
    "rank_agreement",
]

DEG = np.pi / 180.0

# ||R1 - R2||_F = 2 sqrt(2) sin(theta / 2)
FROBENIUS_MAX = 2.0 * np.sqrt(2.0)


def _sides(poses: PoseSet, cal: Calibration) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(poses, PoseSet):
        raise TypeError(f"expected a PoseSet, got {type(poses).__name__}")
    if not isinstance(cal, Calibration):
        raise TypeError(f"expected a Calibration, got {type(cal).__name__}")
    if cal.mount != poses.mount:
        raise ValueError(
            f"mount mismatch: calibration is {cal.mount!r}, poses are {poses.mount!r}. "
            "Score a calibration against a pose set of the same mount; X and Z name "
            "different physical transforms in the two layouts."
        )
    if cal.Z is None:
        raise ValueError(
            "this metric needs both unknowns and the calibration has no Z. Get one with "
            "rigcal.solvers.recover_Z(poses, cal.X) and attach it with "
            "dataclasses.replace(cal, Z=...), or solve with a robot-world method."
        )
    return poses.A @ cal.X, cal.Z @ poses.B


def residual_angles(poses: PoseSet, cal: Calibration) -> np.ndarray:
    AX, ZB = _sides(poses, cal)
    R_hat, R_ref = se3.to_Rt(AX)[0], se3.to_Rt(ZB)[0]
    return se3.rotation_angle(np.swapaxes(R_ref, -1, -2) @ R_hat)


def translation_residuals(poses: PoseSet, cal: Calibration) -> np.ndarray:
    AX, ZB = _sides(poses, cal)
    return se3.to_Rt(AX)[1] - se3.to_Rt(ZB)[1]


def _frobenius_sq(poses: PoseSet, cal: Calibration) -> np.ndarray:
    AX, ZB = _sides(poses, cal)
    d = se3.to_Rt(AX)[0] - se3.to_Rt(ZB)[0]
    return np.sum(d * d, axis=(-2, -1))


# Tabb & Ahmad Yousef 2017, Eq. 24 to 28. eR2 is in degrees, et in metres


def eR1(poses: PoseSet, cal: Calibration) -> float:
    return float(np.mean(_frobenius_sq(poses, cal)))


def eR2(poses: PoseSet, cal: Calibration) -> float:
    return float(np.mean(residual_angles(poses, cal)) / DEG)


def et(poses: PoseSet, cal: Calibration) -> float:
    return float(np.mean(np.linalg.norm(translation_residuals(poses, cal), axis=-1)))


def eC(poses: PoseSet, cal: Calibration, reduce: str = "sum") -> float:
    # Eq. 28 has a 1/n, the paper's own tables only fit a sum
    per_shot = _frobenius_sq(poses, cal) + np.sum(
        translation_residuals(poses, cal) ** 2, axis=-1
    )
    if reduce == "sum":
        return float(np.sum(per_shot))
    if reduce == "mean":
        return float(np.mean(per_shot))
    raise ValueError(f"reduce must be 'sum' or 'mean', got {reduce!r}")


def shah_accuracy(poses: PoseSet, cal: Calibration) -> np.ndarray:
    """1 is perfect, 0 is half a turn. Shah 2013 Sec. 4"""
    return 1.0 - _frobenius_sq(poses, cal) / 8.0


def cycle_error(poses: PoseSet, cal: Calibration) -> tuple[np.ndarray, np.ndarray]:
    """deg and mm, Horn et al. 2023"""
    AX, ZB = _sides(poses, cal)
    rot, trans = se3.pose_error(AX @ se3.inverse(ZB), np.eye(4))
    return rot / DEG, trans * 1e3


def angle_to_frobenius(theta: np.ndarray | float) -> np.ndarray:
    return FROBENIUS_MAX * np.sin(0.5 * np.asarray(theta, dtype=float))


def frobenius_to_angle(f: np.ndarray | float) -> np.ndarray:
    f = np.asarray(f, dtype=float)
    if not np.all(np.isfinite(f)):
        raise ValueError(
            f"Frobenius distance must be finite, got {np.count_nonzero(~np.isfinite(f))} of "
            f"{f.size} non-finite. A NaN here usually means the rotations it came from were "
            "not orthonormal; check them with se3.assert_se3() before taking the norm."
        )
    if np.any(f < -1e-9) or np.any(f > FROBENIUS_MAX + 1e-9):
        raise ValueError(
            f"Frobenius distance must lie in [0, {FROBENIUS_MAX}] (two rotations can be no "
            f"further apart); got range [{np.min(f)}, {np.max(f)}]. If this came from eR1, "
            "take the square root first."
        )
    return 2.0 * np.arcsin(np.clip(f / FROBENIUS_MAX, 0.0, 1.0))


def strobl_residuals(poses: PoseSet, cal: Calibration) -> tuple[np.ndarray, np.ndarray]:
    """rad and m. Averaged over both directions, one alone depends on the frame"""
    AX, ZB = _sides(poses, cal)
    R_hat, t_hat = se3.to_Rt(AX)
    R_ref, t_ref = se3.to_Rt(ZB)
    rot = se3.rotation_angle(np.swapaxes(R_ref, -1, -2) @ R_hat)
    forward = np.linalg.norm(t_hat - t_ref, axis=-1)
    backward = np.linalg.norm(
        (np.swapaxes(R_hat, -1, -2) @ t_hat[..., None])[..., 0]
        - (np.swapaxes(R_ref, -1, -2) @ t_ref[..., None])[..., 0],
        axis=-1,
    )
    return rot, 0.5 * (forward + backward)


def strobl_cost(
    poses: PoseSet,
    cal: Calibration,
    sigma_rot_rad: float = 1.0,
    sigma_trans_m: float = 1.0,
) -> float:
    """Strobl & Hirzinger 2006 Eq. 6. The default sigmas are placeholders"""
    if not (sigma_rot_rad > 0 and sigma_trans_m > 0):
        raise ValueError(
            f"sigmas must be positive, got sigma_rot_rad={sigma_rot_rad}, "
            f"sigma_trans_m={sigma_trans_m}. They set the ratio between a radian and a metre; "
            "there is no default that is right for every rig, so pick your sensor's values."
        )
    rot, trans = strobl_residuals(poses, cal)
    return float(np.sum((rot / sigma_rot_rad) ** 2 + (trans / sigma_trans_m) ** 2))


def _prediction_error(
    cal: Calibration, base_T_gripper: np.ndarray, cam_T_target: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return se3.pose_error(cal.predict(base_T_gripper), cam_T_target)


def prediction_error(cal: Calibration, poses: PoseSet) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(poses, PoseSet):
        raise TypeError(f"expected a PoseSet, got {type(poses).__name__}")
    if cal.mount != poses.mount:
        raise ValueError(
            f"mount mismatch: calibration is {cal.mount!r}, poses are {poses.mount!r}. "
            "predict() means a different chain in the two layouts."
        )
    return _prediction_error(cal, poses.base_T_gripper, poses.cam_T_target)


@dataclass(frozen=True)
class Fold:
    train: np.ndarray
    test: np.ndarray
    cal: Calibration = field(repr=False)
    rot_rad: np.ndarray = field(repr=False)
    trans_m: np.ndarray = field(repr=False)
    train_rot_rad: np.ndarray = field(repr=False)
    train_trans_m: np.ndarray = field(repr=False)

    def __repr__(self) -> str:
        return (
            f"Fold({len(self.train)} train / {len(self.test)} test, "
            f"held-out {np.degrees(_rms(self.rot_rad)):.4f} deg "
            f"{_rms(self.trans_m) * 1e3:.3f} mm)"
        )


@dataclass(frozen=True)
class Holdout:
    folds: tuple[Fold, ...]
    rot_rad: np.ndarray = field(repr=False)
    trans_m: np.ndarray = field(repr=False)
    train_rot_rad: np.ndarray = field(repr=False)
    train_trans_m: np.ndarray = field(repr=False)

    @property
    def rot_rms(self) -> float:
        return _rms(self.rot_rad)

    @property
    def trans_rms(self) -> float:
        return _rms(self.trans_m)

    @property
    def train_rot_rms(self) -> float:
        return _rms(self.train_rot_rad)

    @property
    def train_trans_rms(self) -> float:
        return _rms(self.train_trans_m)

    @property
    def rot_gap(self) -> float:
        return self.rot_rms / self.train_rot_rms if self.train_rot_rms > 0 else np.nan

    @property
    def trans_gap(self) -> float:
        return self.trans_rms / self.train_trans_rms if self.train_trans_rms > 0 else np.nan

    def summary(self) -> str:
        return (
            f"{len(self.folds)}-fold over {len(self.rot_rad)} shots\n"
            f"  in sample   {np.degrees(self.train_rot_rms):.5f} deg "
            f"{self.train_trans_rms * 1e3:.4f} mm\n"
            f"  held out    {np.degrees(self.rot_rms):.5f} deg "
            f"{self.trans_rms * 1e3:.4f} mm\n"
            f"  gap         {self.rot_gap:.3f}x rotation   {self.trans_gap:.3f}x translation"
        )


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2)))


def holdout(
    poses: PoseSet,
    fit_fn: Callable[[PoseSet], Calibration],
    n_splits: int = 5,
    rng: np.random.Generator | None = None,
) -> Holdout:
    """Without rng the folds are contiguous, neighbouring shots look alike"""
    if not isinstance(poses, PoseSet):
        raise TypeError(f"expected a PoseSet, got {type(poses).__name__}")
    n = len(poses)
    n_splits = int(n_splits)
    if n_splits < 2:
        raise ValueError(f"n_splits must be at least 2, got {n_splits}")
    if n_splits > n:
        raise ValueError(
            f"n_splits={n_splits} exceeds the {n} shots available. Use n_splits <= {n}."
        )

    order = np.arange(n) if rng is None else np.asarray(rng.permutation(n), dtype=int)
    chunks = [np.sort(c) for c in np.array_split(order, n_splits)]
    smallest_train = n - max(len(c) for c in chunks)
    if smallest_train < 2:
        raise ValueError(
            f"n_splits={n_splits} on {n} shots leaves a training split of {smallest_train} "
            "shots and a PoseSet needs at least 2. Use fewer splits or capture more shots."
        )

    rot = np.empty(n, dtype=float)
    trans = np.empty(n, dtype=float)
    folds: list[Fold] = []
    train_rot: list[np.ndarray] = []
    train_trans: list[np.ndarray] = []

    for test in chunks:
        mask = np.ones(n, dtype=bool)
        mask[test] = False
        train = np.flatnonzero(mask)
        cal = fit_fn(poses.subset(train))
        if not isinstance(cal, Calibration):
            raise TypeError(
                f"fit_fn returned {type(cal).__name__}, expected a Calibration. Wrap your "
                "solver so it returns the dataclass rigcal.solve() returns."
            )
        if cal.Z is None:
            raise ValueError(
                "fit_fn returned a calibration without Z, so it cannot predict. Use a "
                "robot-world method, or attach rigcal.solvers.recover_Z(poses, X) inside fit_fn."
            )
        if cal.mount != poses.mount:
            raise ValueError(
                f"fit_fn returned a calibration for mount {cal.mount!r} but the poses are "
                f"{poses.mount!r}. predict() means a different chain in the two layouts, so "
                "scoring it would produce a confident wrong number. Return the mount of the "
                "pose set fit_fn was handed."
            )
        te = _prediction_error(cal, poses.base_T_gripper[test], poses.cam_T_target[test])
        tr = _prediction_error(cal, poses.base_T_gripper[train], poses.cam_T_target[train])
        rot[test], trans[test] = te
        train_rot.append(tr[0])
        train_trans.append(tr[1])
        folds.append(
            Fold(
                train=train,
                test=test,
                cal=cal,
                rot_rad=te[0],
                trans_m=te[1],
                train_rot_rad=tr[0],
                train_trans_m=tr[1],
            )
        )

    return Holdout(
        folds=tuple(folds),
        rot_rad=rot,
        trans_m=trans,
        train_rot_rad=np.concatenate(train_rot),
        train_trans_m=np.concatenate(train_trans),
    )


@dataclass(frozen=True)
class GroundTruthError:
    X_rot_rad: float
    X_trans_m: float
    Z_rot_rad: float | None
    Z_trans_m: float | None

    @property
    def X_rot_frobenius(self) -> float:
        return float(angle_to_frobenius(self.X_rot_rad))

    def summary(self) -> str:
        lines = [
            f"  X  {np.degrees(self.X_rot_rad):.5f} deg  {self.X_trans_m * 1e3:.4f} mm",
        ]
        if self.Z_rot_rad is not None and self.Z_trans_m is not None:
            lines.append(
                f"  Z  {np.degrees(self.Z_rot_rad):.5f} deg  {self.Z_trans_m * 1e3:.4f} mm"
            )
        return "\n".join(lines)


def ground_truth_error(cal: Calibration, rig: Rig) -> GroundTruthError:
    if not isinstance(rig, Rig):
        raise TypeError(f"expected a sim.Rig, got {type(rig).__name__}")
    if cal.mount != rig.mount:
        raise ValueError(
            f"mount mismatch: calibration is {cal.mount!r}, rig is {rig.mount!r}. X and Z name "
            "different transforms in the two layouts, so this comparison would be meaningless."
        )
    x_rot, x_trans = se3.pose_error(cal.X, rig.X)
    if cal.Z is None:
        return GroundTruthError(float(x_rot), float(x_trans), None, None)
    z_rot, z_trans = se3.pose_error(cal.Z, rig.Z)
    return GroundTruthError(float(x_rot), float(x_trans), float(z_rot), float(z_trans))


@dataclass(frozen=True)
class RankAgreement:
    tau: float
    p_value: float
    n_inverted: int
    n_tied: int
    n_pairs: int

    @property
    def inverted_fraction(self) -> float:
        return self.n_inverted / self.n_pairs if self.n_pairs else 0.0

    def summary(self) -> str:
        return (
            f"tau = {self.tau:+.4f} (p = {self.p_value:.4g}), "
            f"{self.n_inverted}/{self.n_pairs} pairs inverted, {self.n_tied} tied"
        )


def rank_agreement(scores_a, scores_b) -> RankAgreement:
    a = np.asarray(scores_a, dtype=float).ravel()
    b = np.asarray(scores_b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError(
            f"score arrays must be the same length and in the same method order, got "
            f"{a.shape} and {b.shape}"
        )
    if a.size < 2:
        raise ValueError(f"need at least 2 methods to compare rankings, got {a.size}")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError(
            "scores must all be finite; a method that failed should be dropped from both "
            "arrays rather than scored as inf or nan."
        )

    da = a[:, None] - a[None, :]
    db = b[:, None] - b[None, :]
    upper = np.triu(np.ones_like(da, dtype=bool), k=1)
    prod = (da * db)[upper]
    n_inverted = int(np.count_nonzero(prod < 0))
    n_tied = int(np.count_nonzero(prod == 0))
    n_pairs = int(upper.sum())

    constant = np.all(a == a[0]) or np.all(b == b[0])
    if constant:
        return RankAgreement(np.nan, np.nan, n_inverted, n_tied, n_pairs)
    res = kendalltau(a, b)
    return RankAgreement(float(res.statistic), float(res.pvalue), n_inverted, n_tied, n_pairs)
