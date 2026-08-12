from __future__ import annotations

import numpy as np

from . import se3
from .data import MOUNTS, MotionSet, Mount, PoseSet

__all__ = [
    "information",
    "d_optimality",
    "a_optimality",
    "e_optimality",
    "prior_matrix",
    "score_candidate",
    "next_best_motion",
    "greedy_plan",
    "suggest_views",
    "CRITERIA",
    "PRIOR",
]

CRITERIA: tuple[str, ...] = ("d", "a", "e")

PRIOR = 1e-9

# a lost direction comes out at +-1e-15 instead of 0
_RANK_TOL = 1e-12

_MIN_PRIOR = 10.0 * _RANK_TOL

_EIG_NOISE = 64.0 * np.finfo(float).eps

DEG = np.pi / 180.0
_EYE6 = np.eye(6)


def _as_stack(T, name: str) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    if T.ndim == 2:
        T = T[None]
    if T.ndim != 3 or T.shape[1:] != (4, 4):
        raise ValueError(f"{name}: expected (N, 4, 4) transforms, got {np.shape(T)}")
    return se3.assert_se3(T, name=name)


def _motion_B(motions) -> np.ndarray:
    if isinstance(motions, MotionSet):
        return motions.B
    if isinstance(motions, PoseSet):
        raise TypeError(
            "information() takes relative motions, not a PoseSet. "
            "Call poses.motions('all') first, or use next_best_motion(poses, candidates)."
        )
    return _as_stack(motions, "motions")


def _whitener(sigma) -> np.ndarray:
    if sigma is None:
        return _EYE6.copy()
    s = np.asarray(sigma, dtype=float)
    if s.shape == (2,):
        if np.any(s <= 0):
            raise ValueError(f"sigma must be positive, got {tuple(s)}")
        return np.diag(np.concatenate([np.full(3, s[0]), np.full(3, s[1])]))
    if s.shape == (6, 6):
        try:
            return np.linalg.cholesky(s)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "sigma (6, 6) must be a positive definite covariance; this one is not. "
                "Pass (trans_m, rot_rad) if you only know the two scales."
            ) from exc
    raise ValueError(
        f"sigma must be (2,) as (trans_m, rot_rad) or a (6, 6) covariance, got {s.shape}. "
        "Per-motion covariances are not accepted here: a candidate you have not shot yet has "
        "no measured residual to build one from."
    )


def _mount_to_B(views, mount: Mount) -> np.ndarray:
    if mount not in MOUNTS:
        raise ValueError(f"mount must be one of {MOUNTS}, got {mount!r}")
    V = _as_stack(views, "candidates")
    return se3.inverse(V) if mount == "eye_in_hand" else V


def _whitened_blocks(B: np.ndarray, L: np.ndarray) -> np.ndarray:
    N = se3.adjoint(se3.inverse(B)) - _EYE6
    return np.linalg.solve(L, N) @ L


def _pair_update(before: np.ndarray, after: np.ndarray, L: np.ndarray) -> np.ndarray:
    Bm = se3.inverse(after)[:, None] @ before[None, :]
    G = _whitened_blocks(Bm, L)
    return np.einsum("cnki,cnkj->cij", G, G)


def information(motions, sigma=None, *, whiten: bool = True) -> np.ndarray:
    """For ranking designs. As a covariance the inverse is 3 to 4 times too tight"""
    B = _motion_B(motions)
    L = _whitener(sigma)
    if whiten:
        G = _whitened_blocks(B, L)
        return np.einsum("nki,nkj->ij", G, G)
    N = se3.adjoint(se3.inverse(B)) - _EYE6
    omega = np.linalg.inv(L @ L.T)
    return np.einsum("nki,kl,nlj->ij", N, omega, N)


def _spectrum(info) -> tuple[np.ndarray, bool]:
    info = np.asarray(info, dtype=float)
    if info.shape != (6, 6):
        raise ValueError(f"expected a (6, 6) information matrix, got {info.shape}")
    w = np.linalg.eigvalsh(0.5 * (info + info.T))
    return w, bool(w[-1] <= 0.0 or w[0] <= _RANK_TOL * w[-1])


def d_optimality(info) -> float:
    w, singular = _spectrum(info)
    return -np.inf if singular else float(np.sum(np.log(w)))


def a_optimality(info) -> float:
    w, singular = _spectrum(info)
    return np.inf if singular else float(np.sum(1.0 / w))


def e_optimality(info) -> float:
    w, singular = _spectrum(info)
    return 0.0 if singular else float(w[0])


_VALUE = {"d": d_optimality, "a": lambda m: -a_optimality(m), "e": e_optimality}


def _check_criterion(criterion: str) -> str:
    if criterion not in CRITERIA:
        raise ValueError(f"unknown criterion {criterion!r}, expected one of {CRITERIA}")
    return criterion


def _inverse_pd(M: np.ndarray) -> np.ndarray | None:
    return None if _spectrum(M)[1] else np.linalg.inv(M)


def prior_matrix(prior: float, design: np.ndarray) -> np.ndarray:
    # a fixed prior drops below _RANK_TOL as the design grows
    return (prior * max(1.0, float(np.trace(design)) / 6.0)) * _EYE6


def _plan_criterion(criterion: str, design: np.ndarray) -> str:
    # tr(M^-1) is all prior until the design has full rank
    return "d" if criterion == "a" and _spectrum(design)[1] else criterion


def _gains(info: np.ndarray, U: np.ndarray, criterion: str) -> np.ndarray:
    # closed form, subtracting two log dets loses small gains. With "e" every candidate ties while
    # lambda_min is still the prior, log det decides those rounds
    M = 0.5 * (np.asarray(info, dtype=float) + np.asarray(info, dtype=float).T)
    if M.shape != (6, 6):
        raise ValueError(f"expected a (6, 6) information matrix, got {M.shape}")

    if criterion == "e":
        w = np.linalg.eigvalsh(M + U)
        gain = w[..., 0] - float(np.min(np.linalg.eigvalsh(M)))
        if gain.size > 1 and np.ptp(gain) <= _EIG_NOISE * float(np.max(np.abs(w))):
            return _gains(M, U, "d")
        return gain

    Minv = _inverse_pd(M)
    if Minv is None:
        value = _VALUE[criterion]
        base = value(M)
        new = np.array([value(M + u) for u in U])
        if not np.isfinite(base):
            return np.where(np.isfinite(new), np.inf, 0.0)
        return new - base

    MU = Minv @ U
    K = _EYE6 + MU
    if criterion == "d":
        return np.linalg.slogdet(K)[1]
    return np.trace(np.linalg.solve(K, MU @ Minv), axis1=-2, axis2=-1)


def score_candidate(info, candidate_motion, criterion: str = "d", *, sigma=None) -> float:
    """info has to come from information() with the same sigma"""
    _check_criterion(criterion)
    L = _whitener(sigma)
    G = _whitened_blocks(_motion_B(candidate_motion), L)
    U = np.einsum("nki,nkj->ij", G, G)[None]
    return float(_gains(info, U, criterion)[0])


def next_best_motion(poses, candidates, criterion: str = "d", sigma=None) -> int:
    if not isinstance(poses, PoseSet):
        raise TypeError(f"next_best_motion() takes a PoseSet, got {type(poses).__name__}")
    _check_criterion(criterion)
    L = _whitener(sigma)
    design = information(poses.motions("all"), sigma)
    U = _pair_update(poses.B, _mount_to_B(candidates, poses.mount), L)
    info = design + prior_matrix(PRIOR, design)
    return int(np.argmax(_gains(info, U, _plan_criterion(criterion, design))))


def greedy_plan(
    candidates,
    k: int,
    criterion: str = "d",
    sigma=None,
    *,
    mount: Mount = "eye_in_hand",
    prior: float = PRIOR,
) -> np.ndarray:
    """A shot adds nothing to {} but something to {a}, so not submodular and no (1 - 1/e) bound"""
    _check_criterion(criterion)
    if prior < _MIN_PRIOR:
        raise ValueError(
            f"prior must be positive and at least {_MIN_PRIOR:g}, got {prior}: at zero the "
            "starting information matrix has log det -inf and every candidate scores the same "
            f"forever, and below {_MIN_PRIOR:g} the regulariser falls under the rank tolerance "
            f"{_RANK_TOL:g}, so a rank-deficient round reads as singular and every candidate that "
            f"restores rank ties at +inf. Leave it at the default {PRIOR:g}."
        )
    B = _mount_to_B(candidates, mount)
    n = len(B)
    if not 1 <= k <= n:
        raise ValueError(f"k must be between 1 and the pool size {n}, got {k}")

    L = _whitener(sigma)
    design = np.zeros((6, 6))
    pending = np.zeros((n, 6, 6))
    alive = np.ones(n, dtype=bool)
    chosen = np.empty(k, dtype=int)

    for step in range(k):
        idx = np.flatnonzero(alive)
        info = design + prior_matrix(prior, design)
        gains = _gains(info, pending[idx], _plan_criterion(criterion, design))
        pick = int(idx[np.argmax(gains)])
        chosen[step] = pick
        alive[pick] = False
        design = design + pending[pick]
        pending += _pair_update(B[pick][None], B, L)
    return chosen


def _look_at(v: np.ndarray) -> np.ndarray:
    z = np.zeros_like(v)
    z[..., 2] = 1.0
    axis = np.cross(z, v)
    s = np.linalg.norm(axis, axis=-1, keepdims=True)
    c = np.sum(z * v, axis=-1, keepdims=True)
    spare = np.zeros_like(v)
    spare[..., 0] = 1.0
    axis = np.where(s < 1e-12, spare, axis)
    n = np.linalg.norm(axis, axis=-1, keepdims=True)
    axis = np.divide(axis, n, out=np.zeros_like(axis), where=n > 1e-15)
    return se3.exp_so3(axis * np.arctan2(s, c))


def suggest_views(
    rng: np.random.Generator,
    n: int,
    *,
    distance_m: tuple[float, float] = (0.35, 0.9),
    offaxis_deg: float = 15.0,
    tilt_deg: float = 40.0,
    roll_deg: float = 180.0,
) -> np.ndarray:
    """cam_T_target candidates. Nothing here knows what your robot can reach"""
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    lo, hi = float(distance_m[0]), float(distance_m[1])
    if not 0.0 < lo <= hi:
        raise ValueError(f"distance_m must be a positive (lo, hi) range, got {distance_m}")

    # uniform over the cap, uniform in angle piles up on the axis
    offaxis = np.arccos(rng.uniform(np.cos(offaxis_deg * DEG), 1.0, size=n))
    azimuth = rng.uniform(-np.pi, np.pi, size=n)
    ray = np.stack(
        [
            np.sin(offaxis) * np.cos(azimuth),
            np.sin(offaxis) * np.sin(azimuth),
            np.cos(offaxis),
        ],
        axis=-1,
    )
    t = ray * rng.uniform(lo, hi, size=n)[:, None]

    tilt_dir = rng.uniform(-np.pi, np.pi, size=n)
    tilt_mag = np.sqrt(rng.uniform(0.0, 1.0, size=n)) * tilt_deg * DEG
    tilt = np.stack([np.cos(tilt_dir), np.sin(tilt_dir), np.zeros(n)], axis=-1) * tilt_mag[:, None]
    roll = np.stack([np.zeros(n), np.zeros(n), rng.uniform(-1.0, 1.0, size=n) * roll_deg * DEG], -1)

    R = _look_at(-ray) @ se3.exp_so3(tilt) @ se3.exp_so3(roll)
    return se3.from_Rt(R, t)
