from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np

from .. import se3
from ..data import MotionSet

__all__ = [
    "SOLVERS",
    "DegenerateMotionWarning",
    "andreff",
    "daniilidis",
    "horaud",
    "park",
    "tsai",
    "tsai_filtered",
]

_RANK_TOL = 1e-8

_TINY = 1e-12

_TSAI_MIN_P = 0.3
_TSAI_MAX_P = 1.7


class DegenerateMotionWarning(RuntimeWarning):
    pass


def _check_motions(motions: MotionSet, method: str) -> MotionSet:
    if not isinstance(motions, MotionSet):
        raise TypeError(
            f"{method}() takes a MotionSet (A X = X B), got {type(motions).__name__}. "
            "Build one with PoseSet.motions()."
        )
    if len(motions) < 2:
        raise ValueError(
            f"{method}: got {len(motions)} motion(s), need at least 2 with non-parallel "
            "rotation axes, which means at least 3 shots. One motion leaves a whole screw "
            "subgroup of exact solutions, so no amount of least squares picks the right one."
        )
    return motions


def _warn_degenerate(method: str, what: str, detail: str) -> None:
    warnings.warn(
        f"{method}: {what} ({detail}). At least one degree of freedom of X is not "
        "constrained by these motions, and what comes back for it is an arbitrary "
        "minimum-norm choice reported with the same confidence as the rest. Add a motion "
        "whose rotation axis is not parallel to the others.",
        DegenerateMotionWarning,
        stacklevel=3,
    )


def _rank_cut(smax: float, smin: float, floor: float, method: str, what: str) -> float:
    top = max(smax, floor)
    cut = _RANK_TOL * top
    if smin <= cut:
        _warn_degenerate(method, f"the {what} is rank deficient", f"rank ratio {smin / top:.1e}")
    return cut


def _solve_lstsq(
    M: np.ndarray, rhs: np.ndarray, method: str, what: str, floor: float
) -> np.ndarray:
    s = np.linalg.svd(M, compute_uv=False)
    cut = _rank_cut(s[0], s[-1], floor, method, what)
    if s[0] <= cut:
        return np.zeros(M.shape[1])
    return np.linalg.lstsq(M, rhs, rcond=cut / s[0])[0]


def _solve_translation(motions: MotionSet, R_X: np.ndarray, method: str) -> np.ndarray:
    R_A, t_A = se3.to_Rt(motions.A)
    t_B = se3.to_Rt(motions.B)[1]
    C = (R_A - np.eye(3)).reshape(-1, 3)
    d = (t_B @ R_X.T - t_A).reshape(-1)
    return _solve_lstsq(
        C,
        d,
        method,
        "translation system (R_A - I) t_X = R_X t_B - t_A",
        np.sqrt(len(motions)),
    )


def _unit_axes(R: np.ndarray) -> np.ndarray:
    phi = se3.log_so3(R)
    n = np.linalg.norm(phi, axis=-1, keepdims=True)
    return np.divide(phi, n, out=np.zeros_like(phi), where=n > _TINY)


def _pure(v: np.ndarray) -> np.ndarray:
    return np.concatenate([np.zeros(v.shape[:-1] + (1,)), v], axis=-1)


def _left_matrix(r: np.ndarray) -> np.ndarray:
    # Q and W of Horaud's appendix A, scalar first
    r0, x, y, z = r[..., 0], r[..., 1], r[..., 2], r[..., 3]
    return np.stack(
        [
            np.stack([r0, -x, -y, -z], axis=-1),
            np.stack([x, r0, -z, y], axis=-1),
            np.stack([y, z, r0, -x], axis=-1),
            np.stack([z, -y, x, r0], axis=-1),
        ],
        axis=-2,
    )


def _right_matrix(r: np.ndarray) -> np.ndarray:
    r0, x, y, z = r[..., 0], r[..., 1], r[..., 2], r[..., 3]
    return np.stack(
        [
            np.stack([r0, -x, -y, -z], axis=-1),
            np.stack([x, r0, z, -y], axis=-1),
            np.stack([y, -z, r0, x], axis=-1),
            np.stack([z, y, -x, r0], axis=-1),
        ],
        axis=-2,
    )


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (_left_matrix(a) @ b[..., None])[..., 0]


def _qconj(q: np.ndarray) -> np.ndarray:
    return np.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def _tsai_vectors(R: np.ndarray) -> np.ndarray:
    return 2.0 * se3.rot_to_quat(R, scalar_first=True)[..., 1:]


def tsai(motions: MotionSet, filter_motions: bool = False) -> np.ndarray:
    name = "tsai_filtered" if filter_motions else "tsai"
    motions = _check_motions(motions, name)
    P_A = _tsai_vectors(se3.to_Rt(motions.A)[0])
    P_B = _tsai_vectors(se3.to_Rt(motions.B)[0])

    if filter_motions:
        norms = np.stack([np.linalg.norm(P_A, axis=-1), np.linalg.norm(P_B, axis=-1)])
        keep = np.all((norms >= _TSAI_MIN_P) & (norms <= _TSAI_MAX_P), axis=0)
        if int(np.count_nonzero(keep)) < 2:
            raise ValueError(
                f"tsai_filtered: {int(np.count_nonzero(keep))} of {len(motions)} motions "
                "survive the 0.3 <= |P| <= 1.7 filter, which needs at least 2. Capture "
                "poses whose relative rotation is between 17 and 117 degrees, or call "
                "tsai() without the filter and accept the noisier estimate."
            )
        motions = motions.subset(keep)
        P_A, P_B = P_A[keep], P_B[keep]

    S = se3.hat(P_A + P_B).reshape(-1, 3)
    rhs = (P_B - P_A).reshape(-1)
    P_prime = _solve_lstsq(
        S,
        rhs,
        name,
        "rotation system Skew(P_A + P_B) P' = P_B - P_A",
        np.sqrt(len(motions)),
    )

    P = 2.0 * P_prime / np.sqrt(1.0 + P_prime @ P_prime)
    q = np.concatenate([[np.sqrt(1.0 - 0.25 * (P @ P))], 0.5 * P])
    R_X = se3.quat_to_rot(q, scalar_first=True)
    return se3.from_Rt(R_X, _solve_translation(motions, R_X, name))


def tsai_filtered(motions: MotionSet) -> np.ndarray:
    return tsai(motions, filter_motions=True)


def park(motions: MotionSet) -> np.ndarray:
    motions = _check_motions(motions, "park")
    alpha = se3.log_so3(se3.to_Rt(motions.A)[0])
    beta = se3.log_so3(se3.to_Rt(motions.B)[0])
    M = beta.T @ alpha

    w, Q = np.linalg.eigh(M.T @ M)
    s = np.sqrt(np.clip(w, 0.0, None))
    # rank 2 is enough for a unique R_X, hence the middle one
    cut = _rank_cut(
        s[-1], s[1], float(len(motions)), "park", "axis correlation M = sum beta_i alpha_i^T"
    )
    if s[-1] <= cut:
        R_X = np.eye(3)
    elif s[0] <= cut:
        R_X = se3.project_so3(M.T)
    else:
        R_X = se3.project_so3((Q * (1.0 / s)) @ Q.T @ M.T)
    return se3.from_Rt(R_X, _solve_translation(motions, R_X, "park"))


def horaud(motions: MotionSet) -> np.ndarray:
    motions = _check_motions(motions, "horaud")
    D = _left_matrix(_pure(_unit_axes(se3.to_Rt(motions.A)[0]))) - _right_matrix(
        _pure(_unit_axes(se3.to_Rt(motions.B)[0]))
    )
    acc = np.einsum("mij,mik->jk", D, D)

    w, V = np.linalg.eigh(acc)
    s = np.sqrt(np.clip(w, 0.0, None))
    _rank_cut(
        s[-1],
        s[1],
        np.sqrt(len(motions)),
        "horaud",
        "quaternion form sum (Q - W)^T (Q - W), whose null space must be 1-dimensional",
    )
    R_X = se3.quat_to_rot(V[:, 0], scalar_first=True)
    return se3.from_Rt(R_X, _solve_translation(motions, R_X, "horaud"))


def andreff(motions: MotionSet) -> np.ndarray:
    motions = _check_motions(motions, "andreff")
    R_A, t_A = se3.to_Rt(motions.A)
    R_B, t_B = se3.to_Rt(motions.B)
    m = len(motions)

    scale = float(np.sqrt(np.mean(np.sum(t_A**2, axis=-1) + np.sum(t_B**2, axis=-1))))
    scale = scale if scale > _TINY else 1.0

    kron = np.einsum("mij,mkl->mikjl", R_A, R_B).reshape(m, 9, 9)
    axes = np.zeros((m, 3, 9))
    for i in range(3):
        axes[:, i, 3 * i : 3 * i + 3] = t_B / scale

    top = np.concatenate([np.eye(9) - kron, np.zeros((m, 9, 3))], axis=2)
    bottom = np.concatenate([axes, np.eye(3) - R_A], axis=2)
    M = np.concatenate([top, bottom], axis=1).reshape(12 * m, 12)
    rhs = np.concatenate([np.zeros((m, 9)), t_A / scale], axis=1).reshape(-1)

    x = _solve_lstsq(
        M,
        rhs,
        "andreff",
        "Kronecker system [I9 - R_A (x) R_B ; I3 (x) t_B^T]",
        np.sqrt(m),
    )
    V = x[:9].reshape(3, 3)
    det = float(np.linalg.det(V))
    if abs(det) > _TINY:
        V = V * (np.sign(det) / abs(det) ** (1.0 / 3.0))
    else:
        _warn_degenerate(
            "andreff", "the recovered rotation block is singular", f"det = {det:.1e}"
        )
    return se3.from_Rt(se3.project_so3(V), x[9:] * scale)


def _dual_quaternion(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    R, t = se3.to_Rt(T)
    q = se3.rot_to_quat(R, scalar_first=True)
    return q, 0.5 * _qmul(_pure(t), q)


def _lambda_candidates(a: float, b: float, c: float) -> list[tuple[float, float]]:
    # eq 35 as (l1, l2), the paper's ratio is infinite for a = 0
    if max(abs(a), abs(b), abs(c)) <= _TINY:
        return [(1.0, 0.0), (0.0, 1.0)]
    sq = np.sqrt(max(b * b - 4.0 * a * c, 0.0))
    h = -0.5 * (b + (sq if b >= 0.0 else -sq))
    return [(h, a), (c, h)]


def daniilidis(motions: MotionSet) -> np.ndarray:
    motions = _check_motions(motions, "daniilidis")
    qa, qa_dual = _dual_quaternion(motions.A)
    qb, qb_dual = _dual_quaternion(motions.B)
    a, b = qa[:, 1:], qb[:, 1:]
    a_d, b_d = qa_dual[:, 1:], qb_dual[:, 1:]
    m = len(motions)

    S = np.zeros((m, 6, 8))
    S[:, :3, 0] = a - b
    S[:, :3, 1:4] = se3.hat(a + b)
    S[:, 3:, 0] = a_d - b_d
    S[:, 3:, 1:4] = se3.hat(a_d + b_d)
    S[:, 3:, 4] = a - b
    S[:, 3:, 5:8] = se3.hat(a + b)

    _, sv, Vt = np.linalg.svd(S.reshape(6 * m, 8), full_matrices=False)
    _rank_cut(sv[0], sv[5], np.sqrt(m), "daniilidis", "screw system T, whose rank must be 6")
    u1, v1 = Vt[6, :4], Vt[6, 4:]
    u2, v2 = Vt[7, :4], Vt[7, 4:]

    best, best_norm = None, -1.0
    for l1, l2 in _lambda_candidates(u1 @ v1, u1 @ v2 + u2 @ v1, u2 @ v2):
        n = np.hypot(l1, l2)
        if n <= _TINY:
            continue
        q = (l1 * u1 + l2 * u2) / n
        norm = float(np.linalg.norm(q))
        if norm > best_norm:
            best, best_norm = (l1 / n, l2 / n), norm

    if best is None or best_norm <= _TINY:
        raise ValueError(
            "daniilidis: the screw system has no solution with a non-zero rotation part, "
            "which happens when the motions are pure translations or every screw axis is "
            "antiparallel to its partner. Add a motion that actually rotates, or use "
            "andreff(), which stays defined on pure translations."
        )

    l1, l2 = best
    q = (l1 * u1 + l2 * u2) / best_norm
    q_dual = (l1 * v1 + l2 * v2) / best_norm
    return se3.from_Rt(
        se3.quat_to_rot(q, scalar_first=True), 2.0 * _qmul(q_dual, _qconj(q))[1:]
    )


SOLVERS: dict[str, Callable[[MotionSet], np.ndarray]] = {
    "tsai": tsai,
    "tsai_filtered": tsai_filtered,
    "park": park,
    "horaud": horaud,
    "andreff": andreff,
    "daniilidis": daniilidis,
}
