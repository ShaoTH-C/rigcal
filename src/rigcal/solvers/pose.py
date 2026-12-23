from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .. import se3
from ..data import PoseSet
from ..diagnostics import axis_spread

__all__ = ["MIN_SHOTS", "SOLVERS", "dornaika", "li", "shah", "solve_translations"]

MIN_SHOTS = 3

_RCOND = 1e-8

_JOINT_RCOND = 1e-12
"""Solvable sessions go down to 5e-8"""

_MIN_SPREAD = 1e-12
"""A turntable with 0.02 deg of robot noise gives 7e-7 and has to pass"""

_SHAPE_RCOND = 1e-6
"""On sigma_3 / sigma_1, det(V) changes with the length unit"""

_SIGN_ROUNDS = 10


def solve_translations(
    poses: PoseSet, R_Z: np.ndarray, *, rcond: float = _RCOND
) -> tuple[np.ndarray, np.ndarray]:
    R_A, t_A = se3.to_Rt(poses.A)
    _, t_B = se3.to_Rt(poses.B)
    R_Z = np.asarray(R_Z, dtype=float)
    n = len(R_A)

    eye = np.broadcast_to(np.eye(3), (n, 3, 3))
    M = np.concatenate([R_A, -eye], axis=2).reshape(3 * n, 6)
    rhs = ((R_Z @ t_B[..., None])[..., 0] - t_A).reshape(3 * n)

    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    if s[-1] <= rcond * s[0]:
        raise ValueError(
            f"the translation system is rank {int(np.sum(s > rcond * s[0]))} of 6: the "
            f"{n} shots do not pin down t_X in every direction. Either every relative "
            "rotation shares one axis (a wrist that only rolls, a turntable), which leaves "
            "t_X free along it, or the shots do not rotate at all, which leaves it free "
            "entirely. Add shots that rotate, about at least two different axes."
        )
    x = Vt.T @ ((U.T @ rhs) / s)
    return x[:3], x[3:]


def shah(poses: PoseSet) -> tuple[np.ndarray, np.ndarray]:
    # column-major vec. X and Z are the leading singular pair of K, theorem 2.5
    R_A, R_B = _rotations(poses, "shah")
    _require_distinct_axes(poses, "shah")

    K = np.einsum("nij,nkl->ikjl", R_B, R_A).reshape(9, 9)
    U, _, Vt = np.linalg.svd(K)

    R_X = _to_rotation(Vt[0].reshape(3, 3, order="F"), "shah", "R_X")
    R_Z = _to_rotation(U[:, 0].reshape(3, 3, order="F"), "shah", "R_Z")
    return _assemble(poses, R_X, R_Z)


def li(poses: PoseSet, *, resolve_translation: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """resolve_translation=False is the paper's version, and OpenCV's"""
    R_A, R_B = _rotations(poses, "li")
    t_A = se3.to_Rt(poses.A)[1]
    t_B = se3.to_Rt(poses.B)[1]
    n = len(R_A)

    I3 = np.eye(3)
    M = np.zeros((12 * n, 24))
    b = np.zeros(12 * n)
    for i in range(n):
        rot, trans = slice(12 * i, 12 * i + 9), slice(12 * i + 9, 12 * i + 12)
        M[rot, 0:9] = np.kron(R_A[i], I3)
        M[rot, 9:18] = np.kron(-I3, R_B[i].T)
        M[trans, 9:18] = np.kron(I3, t_B[i][None, :])
        M[trans, 18:21] = -R_A[i]
        M[trans, 21:24] = I3
        b[trans] = t_A[i]

    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    if s[-1] <= _JOINT_RCOND * s[0]:
        raise ValueError(
            f"li: the joint system is rank {int(np.sum(s > _JOINT_RCOND * s[0]))} of 24, so "
            f"these {n} shots leave part of X and Z free. The usual causes are a single "
            "shared rotation axis across the session and a repeated shot. Add shots that "
            "rotate about a second axis, and check that no two shots are the same pose."
        )
    x = Vt.T @ ((U.T @ b) / s)

    R_X = _to_rotation(x[:9].reshape(3, 3), "li", "R_X")
    R_Z = _to_rotation(x[9:18].reshape(3, 3), "li", "R_Z")
    if not resolve_translation:
        return se3.from_Rt(R_X, x[18:21]), se3.from_Rt(R_Z, x[21:24])
    return _assemble(poses, R_X, R_Z)


def dornaika(poses: PoseSet) -> tuple[np.ndarray, np.ndarray]:
    # q and -q have different costs. The right sign makes s_i M_i - M_0 singular
    R_A, R_B = _rotations(poses, "dornaika")
    _require_distinct_axes(poses, "dornaika")

    q_A = se3.rot_to_quat(R_A, scalar_first=True)
    q_B = se3.rot_to_quat(R_B, scalar_first=True)

    M = np.swapaxes(_qleft(q_A), -1, -2) @ _qright(q_B)
    s = np.where(
        np.linalg.svd(-M - M[0], compute_uv=False)[..., -1]
        < np.linalg.svd(M - M[0], compute_uv=False)[..., -1],
        -1.0,
        1.0,
    )

    for _ in range(_SIGN_ROUNDS):
        q_X, q_Z = _leading_pair(M, s)
        flip = np.where(np.einsum("i,nij,j->n", q_X, M, q_Z) < 0.0, -1.0, 1.0)
        if np.array_equal(flip, s):
            break
        s = flip
    else:
        # never settled, the last signs still need their own fit
        q_X, q_Z = _leading_pair(M, s)

    R_X = se3.quat_to_rot(q_X, scalar_first=True)
    R_Z = se3.quat_to_rot(q_Z, scalar_first=True)
    return _assemble(poses, R_X, R_Z)


def _rotations(poses: PoseSet, method: str) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(poses, PoseSet):
        raise TypeError(
            f"{method}() solves AX=ZB and needs a PoseSet of absolute poses, got "
            f"{type(poses).__name__}. A MotionSet is the AX=XB form; use a motion solver."
        )
    n = len(poses)
    if n < MIN_SHOTS:
        raise ValueError(
            f"{method}() needs at least {MIN_SHOTS} shots to determine X and Z, got {n}. "
            "Two shots leave a three-parameter family of rotations. Capture another shot, "
            "rotating about an axis the others do not use."
        )
    return se3.to_Rt(poses.A)[0], se3.to_Rt(poses.B)[0]


def _require_distinct_axes(poses: PoseSet, method: str) -> None:
    spread = axis_spread(poses.motions("chain"))
    if spread <= _MIN_SPREAD:
        raise ValueError(
            f"{method}: the relative rotation axes of these {len(poses)} shots have spread "
            f"{spread:.2e}, so the rotation is not unique. Every motion turns about the same "
            "axis, or none of them turns at all, and this method needs two motions whose axes "
            "differ. Add a shot that rotates about an axis the others do not use."
        )


def _to_rotation(V: np.ndarray, method: str, name: str) -> np.ndarray:
    # the sign of a singular vector is arbitrary, the wrong one is a reflection
    s = np.linalg.svd(V, compute_uv=False)
    if s[0] <= 0.0 or s[-1] <= _SHAPE_RCOND * s[0]:
        ratio = 0.0 if s[0] <= 0.0 else s[-1] / s[0]
        raise ValueError(
            f"{method}: the recovered {name} is flat - its smallest singular value is "
            f"{ratio:.3e} of its largest, so it is not a rotation times a scale, and "
            "projecting it onto SO(3) would invent the direction it has lost. These shots do "
            f"not determine {name}. Add a shot that rotates about an axis the others do not "
            "use."
        )
    V = V / s[0]
    return se3.project_so3(np.sign(np.linalg.det(V)) * V)


def _assemble(
    poses: PoseSet, R_X: np.ndarray, R_Z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    t_X, t_Z = solve_translations(poses, R_Z)
    return se3.from_Rt(R_X, t_X), se3.from_Rt(R_Z, t_Z)


def _leading_pair(M: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    U, _, Vt = np.linalg.svd(np.einsum("n,nij->ij", s, M))
    return U[:, 0], Vt[0]


def _qleft(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack(
        [
            np.stack([w, -x, -y, -z], axis=-1),
            np.stack([x, w, -z, y], axis=-1),
            np.stack([y, z, w, -x], axis=-1),
            np.stack([z, -y, x, w], axis=-1),
        ],
        axis=-2,
    )


def _qright(p: np.ndarray) -> np.ndarray:
    w, x, y, z = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    return np.stack(
        [
            np.stack([w, -x, -y, -z], axis=-1),
            np.stack([x, w, z, -y], axis=-1),
            np.stack([y, -z, w, x], axis=-1),
            np.stack([z, y, -x, w], axis=-1),
        ],
        axis=-2,
    )


SOLVERS: dict[str, Callable[[PoseSet], tuple[np.ndarray, np.ndarray]]] = {
    "shah": shah,
    "li": li,
    "dornaika": dornaika,
}
