from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import chi2

from .. import se3
from ..data import MotionSet, PoseSet
from ..diagnostics import (
    MIN_ANGLE_RAD,
    MIN_AXIS_SPREAD,
    NEAR_PI_RAD,
    axis_spread,
    screw_congruence,
)
from ..result import Calibration
from ..uncertainty import SensorNoise, shot_covariance
from .mle import Loss, recover_Z, refine, residual_axzb
from .motion import DegenerateMotionWarning, park

__all__ = [
    "RobustResult",
    "msac",
    "irls",
    "mad_scale",
    "relabel_flips",
    "mirror_pose",
    "MIN_SAMPLE",
    "MAX_PARALLEL_DOT",
    "MAX_ENUMERATE",
    "GATE_QUANTILE",
    "DEFAULT_THRESHOLD",
    "MAD_CONSISTENCY",
]

MIN_SAMPLE = 3

MAX_PARALLEL_DOT = 0.975
"""12.9 deg, the same as ethz-asl's prefilter"""

MAX_ENUMERATE = 500
"""Enough for every triple of 15 shots"""

GATE_QUANTILE = 0.99
DEFAULT_THRESHOLD = float(chi2.ppf(GATE_QUANTILE, 6))
"""0.95 would drop one good shot in 20"""

MAD_CONSISTENCY = 1.4826022185056
"""1 / Phi^-1(0.75)"""

_W_FLOOR = 0.1
_POLISH_ROUNDS = 3
_DRAW_BUDGET = 20
_IRLS_GATE = float(np.sqrt(chi2.ppf(0.95, 6)))
_TINY = 1e-12
_SCALE_FLOOR = 1e-12


@dataclass(frozen=True)
class RobustResult:
    calibration: Calibration
    inliers: np.ndarray

    scores: np.ndarray
    """Squared Mahalanobis distance, 6 is nominal"""

    threshold: float

    n_trials: int

    support: float
    """MSAC cost, lower is better"""

    exhaustive: bool

    def __str__(self) -> str:
        n = len(self.inliers)
        k = int(np.count_nonzero(self.inliers))
        path = "exhaustive" if self.exhaustive else "random"
        return (
            f"{self.calibration.method}  {k}/{n} inlier shots  "
            f"{self.n_trials} {path} hypotheses\n"
            f"  score     median {np.median(self.scores):.2f}   "
            f"max inlier {np.max(self.scores[self.inliers], initial=0.0):.2f}   "
            f"gate {self.threshold:.2f}\n"
            f"  support   {self.support:.2f} of a possible {n * self.threshold:.2f}\n"
            + self.calibration.summary()
        )


def mad_scale(residuals: np.ndarray) -> tuple[float, float]:
    r = np.asarray(residuals, dtype=float)
    if r.ndim != 2 or r.shape[1] != 6:
        raise ValueError(
            f"mad_scale expects (N, 6) twists ordered [rho, phi], got {r.shape}. Pass the "
            "residuals from mle.residual_axzb or mle.residual_axxb."
        )
    if len(r) == 0:
        raise ValueError("mad_scale needs at least one residual, got an empty array")
    return _mad(r[:, :3]), _mad(r[:, 3:])


def _mad(block: np.ndarray) -> float:
    x = np.ravel(block)
    return float(MAD_CONSISTENCY * np.median(np.abs(x - np.median(x))))


def msac(
    poses: PoseSet,
    sigma=None,
    *,
    n_trials: int | None = None,
    confidence: float = 0.99,
    outlier_rate: float = 0.4,
    threshold: float | None = None,
    seed: int = 0,
    refine_result: bool = True,
) -> RobustResult:
    """The inlier gate is in units of sigma. outlier_rate only sets the number of trials"""
    if not isinstance(poses, PoseSet):
        raise TypeError(
            f"msac() takes a PoseSet, got {type(poses).__name__}. Outliers are rejected per "
            "shot, so it needs the shots themselves and not the motions derived from them."
        )
    n = len(poses)
    if n <= MIN_SAMPLE:
        raise ValueError(
            f"msac() needs more than {MIN_SAMPLE} shots to have anything to reject, got {n}. "
            f"With {MIN_SAMPLE} every sample is the whole set; call rigcal.solve() instead."
        )
    if not 0.0 <= outlier_rate <= 0.9:
        raise ValueError(f"outlier_rate must be in [0, 0.9], got {outlier_rate}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_trials is not None and n_trials < 1:
        raise ValueError(f"n_trials must be at least 1, got {n_trials}")
    gate = DEFAULT_THRESHOLD if threshold is None else float(threshold)
    if not gate > 0.0:
        raise ValueError(f"threshold must be positive, got {threshold}")

    information, sigma = _whitening(poses, sigma)
    combos = list(itertools.combinations(range(n), MIN_SAMPLE))
    exhaustive = n_trials is None and len(combos) <= MAX_ENUMERATE
    limit = (
        len(combos)
        if exhaustive
        else (n_trials if n_trials is not None else _iterations(1.0 - outlier_rate, confidence))
    )

    rng = np.random.default_rng(seed)
    trials = draws = support_found = 0
    max_draws = len(combos) if exhaustive else _DRAW_BUDGET * limit + 50
    best_cost, best = np.inf, None
    while draws < max_draws and (trials < limit or support_found < MIN_SAMPLE):
        idx = (
            np.asarray(combos[draws], dtype=int)
            if exhaustive
            else rng.choice(n, MIN_SAMPLE, replace=False)
        )
        draws += 1
        hypothesis = _hypothesis(poses, idx)
        if hypothesis is None:
            continue
        trials += 1
        X, Z = hypothesis
        scores = _score(poses, X, Z, information(X))
        cost = float(np.sum(np.minimum(scores, gate)))
        if cost < best_cost:
            best_cost, best = cost, (X, Z, scores)
            found = int(np.count_nonzero(scores <= gate))
            support_found = max(support_found, found)
            if not exhaustive and n_trials is None:
                limit = min(limit, _iterations(found / n, confidence))

    if best is None:
        raise ValueError(
            f"msac: none of the {draws} minimal samples had two rotation axes further apart "
            f"than {np.degrees(np.arccos(MAX_PARALLEL_DOT)):.1f} deg, so every one of them "
            "leaves part of X undetermined. This is a property of the rig, not of the "
            "outliers: run rigcal.diagnostics.report() and add shots that rotate about a "
            "second axis."
        )

    X, Z, scores = best
    mask = scores <= gate
    fitted, cal, notes = mask, None, []
    for _ in range(_POLISH_ROUNDS):
        if np.count_nonzero(mask) < MIN_SAMPLE:
            break
        fitted = mask
        cal, notes = _fit(poses.subset(fitted), sigma, refine_result)
        scores = _score(poses, cal.X, cal.Z, information(cal.X))
        settled = scores <= gate
        if np.array_equal(settled, fitted) or np.count_nonzero(settled) < MIN_SAMPLE:
            break
        mask = settled

    if cal is None:
        cal = Calibration(X=X, Z=Z, mount=poses.mount, method="msac", n_shots=len(poses))
        notes = []
    support = float(np.sum(np.minimum(scores, gate)))
    cal = replace(
        cal,
        method="msac" if refine_result else "msac (unrefined)",
        n_shots=len(poses),
        inliers=fitted,
        residuals=residual_axzb(cal.X, cal.Z, poses),
        info={
            **cal.info,
            "search": "exhaustive" if exhaustive else "random",
            "n_trials": trials,
            "support": support,
            "threshold": gate,
        },
    )
    for note in notes + _audit(poses, fitted):
        cal = cal.warn(note)
    return RobustResult(
        calibration=cal,
        inliers=fitted,
        scores=scores,
        threshold=gate,
        n_trials=trials,
        support=support,
        exhaustive=exhaustive,
    )


def _iterations(inlier_ratio: float, confidence: float) -> int:
    w = float(np.clip(inlier_ratio, _W_FLOOR, 1.0 - 1e-9))
    return max(1, int(np.ceil(np.log1p(-confidence) / np.log1p(-(w**MIN_SAMPLE)))))


def _whitening(poses: PoseSet, sigma):
    if sigma is None:
        sigma = SensorNoise()
    if isinstance(sigma, SensorNoise):
        if sigma.is_zero():
            raise ValueError(
                "sigma is all zeros, so every residual whitens to infinity and no threshold "
                "means anything. Give a SensorNoise with the noise your camera and robot "
                "actually have, or pass (trans_m, rot_rad)."
            )
        Sa, Sb = shot_covariance(poses, sigma)

        def information(X: np.ndarray) -> np.ndarray:
            Ad = se3.adjoint(se3.inverse(X))
            return np.linalg.inv(Ad @ Sa @ Ad.T + Sb)

        return information, sigma

    s = np.asarray(sigma, dtype=float)
    if s.shape != (2,) or not np.all(s > 0.0):
        raise ValueError(
            f"sigma must be a SensorNoise or a positive (trans_m, rot_rad) pair, got {sigma!r}. "
            "It is what makes the score dimensionless, so there is no sensible default beyond "
            "SensorNoise()'s 0.05 deg / 0.5 mm camera."
        )
    var = np.concatenate([np.full(3, s[0] ** 2), np.full(3, s[1] ** 2)])
    fixed = np.broadcast_to(np.diag(1.0 / var), (len(poses), 6, 6)).copy()
    return (lambda X: fixed), (float(s[0]), float(s[1]))


def _hypothesis(poses: PoseSet, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    sample = poses.subset(idx)
    motions = sample.motions("all")
    if _degenerate(motions):
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("error", DegenerateMotionWarning)
        try:
            X = park(motions)
        except (DegenerateMotionWarning, ValueError, np.linalg.LinAlgError):
            return None
    return X, recover_Z(sample, X)


def _degenerate(motions: MotionSet) -> bool:
    angles = motions.angles
    usable = (angles > MIN_ANGLE_RAD) & (angles < np.pi - NEAR_PI_RAD)
    if np.count_nonzero(usable) < 2:
        return True
    axes = motions.screw_axes[usable]
    dots = np.abs(axes @ axes.T)
    i, j = np.triu_indices(len(axes), k=1)
    return bool(np.min(dots[i, j]) > MAX_PARALLEL_DOT)


def _score(poses: PoseSet, X: np.ndarray, Z: np.ndarray, information: np.ndarray) -> np.ndarray:
    r = residual_axzb(X, Z, poses)
    return np.einsum("ni,nij,nj->n", r, information, r)


def _degeneracy_notes(caught) -> list[str]:
    return [str(w.message) for w in caught if issubclass(w.category, DegenerateMotionWarning)]


def _fit(poses: PoseSet, sigma, refine_result: bool) -> tuple[Calibration, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DegenerateMotionWarning)
        motions = poses.motions("all")
        X = park(motions)
        Z = recover_Z(poses, X)
    notes = _degeneracy_notes(caught)
    if not refine_result:
        return (
            Calibration(
                X=X,
                Z=Z,
                mount=poses.mount,
                method="msac",
                n_shots=len(poses),
                n_motions=len(motions),
            ),
            notes,
        )
    if isinstance(sigma, SensorNoise):
        return refine(poses, X, Z, sigma=sigma), notes
    return refine(poses, X, Z, sigma=sigma, auto_weight=False), notes


def _audit(poses: PoseSet, inliers: np.ndarray) -> list[str]:
    n, k = len(inliers), int(np.count_nonzero(inliers))
    out = []
    if k < MIN_SAMPLE:
        out.append(
            f"only {k} of {n} shots survived, fewer than the {MIN_SAMPLE} a minimal sample "
            "needs, so the returned X is the raw hypothesis and nothing was fitted to it. "
            "Either sigma is far tighter than the real noise or most of the session is bad."
        )
        return out
    if 2 * k < n:
        out.append(
            f"the consensus is {k} of {n} shots, a minority. A robust estimator will happily "
            "fit the larger of two inconsistent blocks and call the rest outliers, so check "
            "that the mount was not bumped mid-session before believing this."
        )
    spread = axis_spread(poses.subset(inliers).motions("all"))
    if spread < MIN_AXIS_SPREAD:
        out.append(
            f"the surviving shots have an axis spread of {spread:.3f}, below "
            f"{MIN_AXIS_SPREAD:.2f}: rejection left a set whose rotation axes are near "
            "parallel, which leaves part of X unobservable. Run "
            "rigcal.diagnostics.observability() on the inliers."
        )
    rejected = np.flatnonzero(~inliers)
    if len(rejected) >= 3 and rejected[-1] - rejected[0] + 1 == len(rejected):
        out.append(
            f"the rejected shots are contiguous ({poses.label(int(rejected[0]))} to "
            f"{poses.label(int(rejected[-1]))}), which is the signature of a mount that moved "
            "rather than of scattered bad detections. Calibrate the two blocks separately and "
            "compare them before discarding either."
        )
    return out


def irls(
    poses: PoseSet,
    X0: np.ndarray | None = None,
    Z0: np.ndarray | None = None,
    *,
    loss: Loss = "huber",
    sigma=None,
    max_iter: int = 5,
    tol: float = 1e-11,
) -> Calibration:
    """For heavy tails. Run msac() first if there are outright bad shots"""
    if not isinstance(poses, PoseSet):
        raise TypeError(
            f"irls() takes a PoseSet, got {type(poses).__name__}. The per-shot residual is what "
            "gets reweighted, so it needs the shots."
        )
    if loss not in ("l2", "huber", "cauchy"):
        raise ValueError(f"unknown loss {loss!r}, expected 'l2', 'huber' or 'cauchy'")

    start = []
    if X0 is not None and Z0 is not None:
        X, Z = X0, Z0
    else:
        X, Z, start = _closed_form(poses)
    X = se3.assert_se3(np.asarray(X, float), name="X0")
    Z = se3.assert_se3(np.asarray(Z, float), name="Z0")
    floor = _floor(sigma)

    cal, scale, floored, done = None, (0.0, 0.0), False, 0
    while done < max_iter:
        done += 1
        raw = mad_scale(residual_axzb(X, Z, poses))
        scale = (max(raw[0], floor[0], _SCALE_FLOOR), max(raw[1], floor[1], _SCALE_FLOOR))
        floored = floored or scale != raw
        cal = refine(
            poses, X, Z, sigma=scale, auto_weight=False, loss=loss, loss_scale=_IRLS_GATE
        )
        rot, trans = se3.pose_error(cal.X, X)
        X, Z = cal.X, cal.Z
        if max(float(rot), float(trans)) < tol:
            break

    var = np.concatenate([np.full(3, scale[0] ** 2), np.full(3, scale[1] ** 2)])
    d2 = np.sum(residual_axzb(X, Z, poses) ** 2 / var, axis=1)
    notes = list(cal.warnings) + start
    if floored:
        notes.append(
            "the robust scale hit its floor, so the weights are the sensor's and not the "
            "data's. Expected on a clean session; on a dirty one it means sigma is too loose."
        )
    return replace(
        cal,
        method=f"irls+{loss}",
        inliers=d2 <= DEFAULT_THRESHOLD,
        warnings=tuple(dict.fromkeys(notes)),
        info={
            **cal.info,
            "scale_trans_m": scale[0],
            "scale_rot_rad": scale[1],
            "outer_iterations": done,
            "scale_floored": floored,
        },
    )


def _closed_form(poses: PoseSet) -> tuple[np.ndarray, np.ndarray, list[str]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DegenerateMotionWarning)
        X = park(poses.motions("all"))
    return X, recover_Z(poses, X), _degeneracy_notes(caught)


def _floor(sigma) -> tuple[float, float]:
    if sigma is None:
        return 0.0, 0.0
    if isinstance(sigma, SensorNoise):
        # not transported, too low is the safe side for a floor
        C = sigma.camera() + sigma.robot()
        d = np.clip(np.diag(C), 0.0, None)
        return float(np.sqrt(np.mean(d[:3]))), float(np.sqrt(np.mean(d[3:])))
    s = np.asarray(sigma, dtype=float)
    if s.shape != (2,) or not np.all(s >= 0.0):
        raise ValueError(
            f"sigma must be a SensorNoise or a non-negative (trans_m, rot_rad) pair, got "
            f"{sigma!r}. In irls() it is a floor on the estimated scale, not the scale itself."
        )
    return float(s[0]), float(s[1])


def mirror_pose(cam_T_target: np.ndarray) -> np.ndarray:
    """The other planar solution under weak perspective, Collins & Bartoli"""
    R, t = se3.to_Rt(np.asarray(cam_T_target, dtype=float))
    depth = np.linalg.norm(t, axis=-1, keepdims=True)
    v = np.divide(t, depth, out=np.zeros_like(t), where=depth > _TINY)
    n = R[..., :, 2]
    axis = np.cross(n, -v)
    s = np.linalg.norm(axis, axis=-1, keepdims=True)
    axis = np.divide(axis, s, out=np.zeros_like(axis), where=s > _TINY)
    psi = np.arccos(np.clip(np.sum(n * -v, axis=-1), -1.0, 1.0))
    return se3.from_Rt(se3.exp_so3(axis * (2.0 * psi)[..., None]) @ R, t)


def relabel_flips(
    poses: PoseSet,
    pnp_results=None,
    *,
    max_sweeps: int = 8,
    min_gain: float = 1e-3,
) -> tuple[PoseSet, np.ndarray]:
    """Greedy, shots that are only wrong together can be missed"""
    if not isinstance(poses, PoseSet):
        raise TypeError(f"relabel_flips() takes a PoseSet, got {type(poses).__name__}")
    n = len(poses)
    alternate, flippable = _alternates(poses, pnp_results)

    B = np.stack([poses.B, replace(poses, cam_T_target=alternate).B])
    pairs = np.asarray(list(itertools.combinations(range(n), 2)), dtype=int)
    i, j = pairs[:, 0], pairs[:, 1]
    A = se3.inverse(poses.A[j]) @ poses.A[i]

    violation = np.zeros((2, 2, len(pairs)))
    congruence = {}
    for a in (0, 1):
        for b in (0, 1):
            congruence[a, b] = screw_congruence(
                MotionSet(A=A, B=se3.inverse(B[b][j]) @ B[a][i], pairs=pairs)
            )
    s_ang = max(_mad(congruence[0, 0][:, :1]), _SCALE_FLOOR)
    s_pitch = max(_mad(congruence[0, 0][:, 1:]), _SCALE_FLOOR)
    for key, c in congruence.items():
        violation[key] = c[:, 0] / s_ang + c[:, 1] / s_pitch

    touching = [(np.flatnonzero(i == k), np.flatnonzero(j == k)) for k in range(n)]
    labels = np.zeros(n, dtype=int)
    for _ in range(max_sweeps):
        moved = False
        for k in range(n):
            if not flippable[k]:
                continue
            first, second = touching[k]
            flipped = 1 - labels[k]
            delta = float(
                np.sum(violation[flipped, labels[j[first]], first])
                - np.sum(violation[labels[k], labels[j[first]], first])
                + np.sum(violation[labels[i[second]], flipped, second])
                - np.sum(violation[labels[i[second]], labels[k], second])
            )
            if delta < -min_gain:
                labels[k] = flipped
                moved = True
        if not moved:
            break

    mask = labels.astype(bool)
    chosen = np.where(mask[:, None, None], alternate, poses.cam_T_target)
    return replace(poses, cam_T_target=chosen), mask


def _alternates(poses: PoseSet, pnp_results) -> tuple[np.ndarray, np.ndarray]:
    alternate = mirror_pose(poses.cam_T_target)
    flippable = np.ones(len(poses), dtype=bool)
    if pnp_results is None:
        return alternate, flippable
    results = list(pnp_results)
    if len(results) != len(poses):
        raise ValueError(
            f"pnp_results: expected one per shot ({len(poses)}), got {len(results)}. Pass None "
            "for the shots you do not have a solve for."
        )
    for k, res in enumerate(results):
        if res is None:
            continue
        if res.alternate is None:
            flippable[k] = False
            continue
        alternate[k] = res.alternate.cam_T_target
    return alternate, flippable
