from __future__ import annotations

from collections.abc import Callable

import numpy as np

from .. import se3
from ..data import PoseSet
from . import register_pose_solver

__all__ = ["MIN_SHOTS", "SOLVERS", "dornaika", "li", "shah", "solve_translations"]

MIN_SHOTS = 3

_RCOND = 1e-8

_JOINT_RCOND = 1e-12

_GAP = 1e-9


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
            f"{n} shots do not pin down t_X in every direction. Every relative rotation "
            "shares an axis (a wrist that only rolls, or a turntable), which leaves t_X free "
            "along it. Add shots that rotate about a second axis."
        )
    x = Vt.T @ ((U.T @ rhs) / s)
    return x[:3], x[3:]


def shah(poses: PoseSet) -> tuple[np.ndarray, np.ndarray]:
    # column-major vec. X and Z are the leading singular pair of K, theorem 2.5
    R_A, R_B = _rotations(poses, "shah")

    K = np.einsum("nij,nkl->ikjl", R_B, R_A).reshape(9, 9)
    U, s, Vt = np.linalg.svd(K)
    if s[1] >= (1.0 - _GAP) * s[0]:
        raise ValueError(
            f"shah: the two leading singular values of K agree to {s[1] / s[0]:.12f}, so the "
            "rotation is not unique. The relative rotations of these shots share one axis; "
            "Shah's theorem 2.3 needs two shots whose relative rotation axes differ. Add a "
            "shot that rotates about a different axis."
        )

    R_X = _to_rotation(Vt[0].reshape(3, 3, order="F"), "shah", "R_X")
    R_Z = _to_rotation(U[:, 0].reshape(3, 3, order="F"), "shah", "R_Z")
    return _assemble(poses, R_X, R_Z)


def li(poses: PoseSet, *, resolve_translation: bool = True) -> tuple[np.ndarray, np.ndarray]:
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
            "these shots leave part of X and Z free. The usual cause is a single shared "
            "rotation axis across the session. Add shots that rotate about a second axis."
        )
    x = Vt.T @ ((U.T @ b) / s)

    R_X = _to_rotation(x[:9].reshape(3, 3), "li", "R_X")
    R_Z = _to_rotation(x[9:18].reshape(3, 3), "li", "R_Z")
    if not resolve_translation:
        return se3.from_Rt(R_X, x[18:21]), se3.from_Rt(R_Z, x[21:24])
    return _assemble(poses, R_X, R_Z)


def dornaika(poses: PoseSet) -> tuple[np.ndarray, np.ndarray]:
    R_A, R_B = _rotations(poses, "dornaika")
    q_A = se3.rot_to_quat(R_A, scalar_first=True)
    q_B = se3.rot_to_quat(R_B, scalar_first=True)

    M = np.swapaxes(_qleft(q_A), -1, -2) @ _qright(q_B)
    s = np.where(
        np.linalg.svd(-M - M[0], compute_uv=False)[..., -1]
        < np.linalg.svd(M - M[0], compute_uv=False)[..., -1],
        -1.0,
        1.0,
    )

    for _ in range(10):
        U, sv, Vt = np.linalg.svd(np.einsum("n,nij->ij", s, M))
        q_X, q_Z = U[:, 0], Vt[0]
        flip = np.where(np.einsum("i,nij,j->n", q_X, M, q_Z) < 0.0, -1.0, 1.0)
        if np.array_equal(flip, s):
            break
        s = flip
    if sv[1] >= (1.0 - _GAP) * sv[0]:
        raise ValueError(
            f"dornaika: the two leading singular values agree to {sv[1] / sv[0]:.12f}, so the "
            "rotation is not unique. These shots share a single relative rotation axis; the "
            "method needs two motions whose axes differ. Add a shot that rotates about a "
            "different axis."
        )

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


def _to_rotation(V: np.ndarray, method: str, name: str) -> np.ndarray:
    d = np.linalg.det(V)
    if abs(d) < 1e-12:
        raise ValueError(
            f"{method}: the recovered {name} has determinant {d:.3e} and cannot be scaled to a "
            "rotation. The rotation part of this session is degenerate - check that the shots "
            "actually rotate, and about more than one axis."
        )
    return se3.project_so3(np.sign(d) * abs(d) ** (-1.0 / 3.0) * V)


def _assemble(
    poses: PoseSet, R_X: np.ndarray, R_Z: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    t_X, t_Z = solve_translations(poses, R_Z)
    return se3.from_Rt(R_X, t_X), se3.from_Rt(R_Z, t_Z)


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

for _name, _fn in SOLVERS.items():
    register_pose_solver(_name, _fn)
