# T_a_b maps points in b to a. Twists are [rho, phi], translation first, GTSAM's Pose3 is the
# other way round. Uncertainty is a right perturbation, T @ exp(xi)

from __future__ import annotations

import numpy as np

__all__ = [
    "hat",
    "vee",
    "hat6",
    "vee6",
    "exp_so3",
    "log_so3",
    "exp_se3",
    "log_se3",
    "left_jacobian_so3",
    "inv_left_jacobian_so3",
    "left_jacobian",
    "inv_left_jacobian",
    "right_jacobian",
    "inv_right_jacobian",
    "right_jacobian_so3",
    "inv_right_jacobian_so3",
    "adjoint",
    "inverse",
    "compose",
    "from_Rt",
    "to_Rt",
    "identity",
    "rotation_angle",
    "mean",
    "project_so3",
    "is_se3",
    "assert_se3",
    "quat_to_rot",
    "rot_to_quat",
    "pose_error",
    "random_rotation",
    "random_transform",
    "transform_points",
]

# the errors of the series and the closed form cross here, smaller is worse
_TAYLOR = 0.1

# c2 and c3 in _Q cancel harder, their curves cross at 0.21 and 0.27
_TAYLOR_Q = 0.25

_TINY = 1e-12


def hat(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    if v.shape[-1] != 3:
        raise ValueError(f"expected (..., 3), got {v.shape}")
    z = np.zeros(v.shape[:-1], dtype=float)
    return np.stack(
        [
            np.stack([z, -v[..., 2], v[..., 1]], axis=-1),
            np.stack([v[..., 2], z, -v[..., 0]], axis=-1),
            np.stack([-v[..., 1], v[..., 0], z], axis=-1),
        ],
        axis=-2,
    )


def vee(S: np.ndarray) -> np.ndarray:
    S = np.asarray(S, dtype=float)
    if S.shape[-2:] != (3, 3):
        raise ValueError(f"expected (..., 3, 3), got {S.shape}")
    return 0.5 * np.stack(
        [
            S[..., 2, 1] - S[..., 1, 2],
            S[..., 0, 2] - S[..., 2, 0],
            S[..., 1, 0] - S[..., 0, 1],
        ],
        axis=-1,
    )


def hat6(xi: np.ndarray) -> np.ndarray:
    xi = np.asarray(xi, dtype=float)
    if xi.shape[-1] != 6:
        raise ValueError(f"expected (..., 6), got {xi.shape}")
    out = np.zeros(xi.shape[:-1] + (4, 4), dtype=float)
    out[..., :3, :3] = hat(xi[..., 3:])
    out[..., :3, 3] = xi[..., :3]
    return out


def vee6(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.shape[-2:] != (4, 4):
        raise ValueError(f"expected (..., 4, 4), got {X.shape}")
    return np.concatenate([X[..., :3, 3], vee(X[..., :3, :3])], axis=-1)


def _series(t2: np.ndarray, c0: float, c1: float, c2: float, c3: float) -> np.ndarray:
    return c0 + t2 * (c1 + t2 * (c2 + t2 * c3))


def _sinc(theta: np.ndarray) -> np.ndarray:
    return np.sinc(theta / np.pi)


def _versine(theta: np.ndarray) -> np.ndarray:
    # (1 - cos t) / t^2 without the cancellation
    return 0.5 * np.sinc(theta / (2.0 * np.pi)) ** 2


def _alpha(theta: np.ndarray) -> np.ndarray:
    t2 = theta * theta
    small = theta < _TAYLOR
    safe = np.where(small, 1.0, theta)
    return np.where(
        small,
        _series(t2, 1 / 6, -1 / 120, 1 / 5040, -1 / 362880),
        (safe - np.sin(safe)) / (safe * safe * safe),
    )


def exp_so3(phi: np.ndarray) -> np.ndarray:
    phi = np.asarray(phi, dtype=float)
    theta = np.linalg.norm(phi, axis=-1)
    K = hat(phi)
    eye = np.broadcast_to(np.eye(3), K.shape)
    return eye + _sinc(theta)[..., None, None] * K + _versine(theta)[..., None, None] * (K @ K)


def log_so3(R: np.ndarray) -> np.ndarray:
    # via quaternion, arccos of the trace loses half the digits near pi
    q = rot_to_quat(R, scalar_first=True)
    w = q[..., 0]
    v = q[..., 1:]
    flip = w < 0.0
    w = np.where(flip, -w, w)
    v = np.where(flip[..., None], -v, v)
    nv = np.linalg.norm(v, axis=-1)
    small = nv < _TINY
    nv_safe = np.where(small, 1.0, nv)
    w_safe = np.where(np.abs(w) < 1e-15, 1e-15, w)
    scale = np.where(
        small,
        2.0 / w_safe * (1.0 - (nv / w_safe) ** 2 / 3.0),
        2.0 * np.arctan2(nv, w) / nv_safe,
    )
    return scale[..., None] * v


def left_jacobian_so3(phi: np.ndarray) -> np.ndarray:
    phi = np.asarray(phi, dtype=float)
    theta = np.linalg.norm(phi, axis=-1)
    K = hat(phi)
    eye = np.broadcast_to(np.eye(3), K.shape)
    return (
        eye + _versine(theta)[..., None, None] * K + _alpha(theta)[..., None, None] * (K @ K)
    )


def inv_left_jacobian_so3(phi: np.ndarray) -> np.ndarray:
    phi = np.asarray(phi, dtype=float)
    theta = np.linalg.norm(phi, axis=-1)
    t2 = theta * theta
    small = theta < _TAYLOR
    safe = np.where(small, 1.0, theta)
    # cot(theta/2) / (2 theta), since (1 + cos) / (2 theta sin) is 0/0 at pi
    half = np.sin(0.5 * safe)
    half = np.where(np.abs(half) < 1e-15, 1e-15, half)
    d = np.where(
        small,
        _series(t2, 1 / 12, 1 / 720, 1 / 30240, 1 / 1209600),
        1.0 / np.where(small, 1.0, t2) - np.cos(0.5 * safe) / (2.0 * safe * half),
    )
    K = hat(phi)
    eye = np.broadcast_to(np.eye(3), K.shape)
    return eye - 0.5 * K + d[..., None, None] * (K @ K)


def exp_se3(xi: np.ndarray) -> np.ndarray:
    xi = np.asarray(xi, dtype=float)
    if xi.shape[-1] != 6:
        raise ValueError(f"expected (..., 6), got {xi.shape}")
    rho, phi = xi[..., :3], xi[..., 3:]
    R = exp_so3(phi)
    t = (left_jacobian_so3(phi) @ rho[..., None])[..., 0]
    return from_Rt(R, t)


def log_se3(T: np.ndarray) -> np.ndarray:
    R, t = to_Rt(T)
    phi = log_so3(R)
    rho = (inv_left_jacobian_so3(phi) @ t[..., None])[..., 0]
    return np.concatenate([rho, phi], axis=-1)


def _Q(xi: np.ndarray) -> np.ndarray:
    # Barfoot eq 7.86
    rho, phi = xi[..., :3], xi[..., 3:]
    theta = np.linalg.norm(phi, axis=-1)
    t2 = theta * theta
    small = theta < _TAYLOR_Q
    safe = np.where(small, 1.0, theta)
    sin, cos = np.sin(safe), np.cos(safe)
    t4 = safe**4
    t5 = safe**5

    c1 = _alpha(theta)
    c2 = np.where(
        small,
        _series(t2, 1 / 24, -1 / 720, 1 / 40320, -1 / 3628800),
        (t2 + 2.0 * cos - 2.0) / (2.0 * t4),
    )
    c3 = np.where(
        small,
        _series(t2, 1 / 120, -1 / 2520, 1 / 120960, -1 / 9979200),
        (2.0 * safe - 3.0 * sin + safe * cos) / (2.0 * t5),
    )

    P, F = hat(rho), hat(phi)
    FP, PF = F @ P, P @ F
    FPF = FP @ F
    return (
        0.5 * P
        + c1[..., None, None] * (FP + PF + FPF)
        + c2[..., None, None] * (F @ FP + PF @ F - 3.0 * FPF)
        + c3[..., None, None] * (FPF @ F + F @ FPF)
    )


def left_jacobian(xi: np.ndarray) -> np.ndarray:
    xi = np.asarray(xi, dtype=float)
    if xi.shape[-1] != 6:
        raise ValueError(f"expected (..., 6), got {xi.shape}")
    J = left_jacobian_so3(xi[..., 3:])
    out = np.zeros(xi.shape[:-1] + (6, 6), dtype=float)
    out[..., :3, :3] = J
    out[..., 3:, 3:] = J
    out[..., :3, 3:] = _Q(xi)
    return out


def inv_left_jacobian(xi: np.ndarray) -> np.ndarray:
    xi = np.asarray(xi, dtype=float)
    Ji = inv_left_jacobian_so3(xi[..., 3:])
    out = np.zeros(xi.shape[:-1] + (6, 6), dtype=float)
    out[..., :3, :3] = Ji
    out[..., 3:, 3:] = Ji
    out[..., :3, 3:] = -Ji @ _Q(xi) @ Ji
    return out


def right_jacobian(xi: np.ndarray) -> np.ndarray:
    """exp(xi + d) ~ exp(xi) exp(J d)"""
    return left_jacobian(-np.asarray(xi, dtype=float))


def inv_right_jacobian(xi: np.ndarray) -> np.ndarray:
    return inv_left_jacobian(-np.asarray(xi, dtype=float))


def right_jacobian_so3(phi: np.ndarray) -> np.ndarray:
    return left_jacobian_so3(-np.asarray(phi, dtype=float))


def inv_right_jacobian_so3(phi: np.ndarray) -> np.ndarray:
    return inv_left_jacobian_so3(-np.asarray(phi, dtype=float))


def adjoint(T: np.ndarray) -> np.ndarray:
    R, t = to_Rt(T)
    out = np.zeros(R.shape[:-2] + (6, 6), dtype=float)
    out[..., :3, :3] = R
    out[..., 3:, 3:] = R
    out[..., :3, 3:] = hat(t) @ R
    return out


def from_Rt(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    R = np.asarray(R, dtype=float)
    t = np.asarray(t, dtype=float)
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"expected R (..., 3, 3), got {R.shape}")
    if t.shape[-1] != 3:
        raise ValueError(f"expected t (..., 3), got {t.shape}")
    batch = np.broadcast_shapes(R.shape[:-2], t.shape[:-1])
    out = np.zeros(batch + (4, 4), dtype=float)
    out[..., :3, :3] = R
    out[..., :3, 3] = t
    out[..., 3, 3] = 1.0
    return out


def to_Rt(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T = np.asarray(T, dtype=float)
    if T.shape[-2:] != (4, 4):
        raise ValueError(f"expected (..., 4, 4), got {T.shape}")
    return T[..., :3, :3], T[..., :3, 3]


def identity(batch: tuple[int, ...] | int | None = None) -> np.ndarray:
    if batch is None:
        return np.eye(4)
    shape = (batch,) if isinstance(batch, int) else tuple(batch)
    return np.broadcast_to(np.eye(4), shape + (4, 4)).copy()


def inverse(T: np.ndarray) -> np.ndarray:
    R, t = to_Rt(T)
    Rt = np.swapaxes(R, -1, -2)
    return from_Rt(Rt, -(Rt @ t[..., None])[..., 0])


def compose(*Ts: np.ndarray) -> np.ndarray:
    if not Ts:
        raise ValueError("compose() needs at least one transform")
    out = np.asarray(Ts[0], dtype=float)
    for T in Ts[1:]:
        out = out @ np.asarray(T, dtype=float)
    return out


def transform_points(T: np.ndarray, p: np.ndarray) -> np.ndarray:
    R, t = to_Rt(T)
    return (np.asarray(p, dtype=float) @ np.swapaxes(R, -1, -2)) + t[..., None, :]


def rotation_angle(R: np.ndarray) -> np.ndarray:
    return np.linalg.norm(log_so3(R), axis=-1)


def project_so3(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=float)
    U, _, Vt = np.linalg.svd(M)
    d = np.linalg.det(U @ Vt)
    D = np.zeros(M.shape[:-2] + (3, 3))
    D[..., 0, 0] = D[..., 1, 1] = 1.0
    D[..., 2, 2] = np.sign(d)
    return U @ D @ Vt


def is_se3(T: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    T = np.asarray(T, dtype=float)
    if T.shape[-2:] != (4, 4):
        return np.array(False)
    R = T[..., :3, :3]
    eye = np.broadcast_to(np.eye(3), R.shape)
    orth = np.max(np.abs(np.swapaxes(R, -1, -2) @ R - eye), axis=(-2, -1)) < tol
    det = np.abs(np.linalg.det(R) - 1.0) < tol
    bottom = np.max(np.abs(T[..., 3, :] - np.array([0.0, 0.0, 0.0, 1.0])), axis=-1) < tol
    return orth & det & bottom & np.all(np.isfinite(T), axis=(-2, -1))


def assert_se3(T: np.ndarray, tol: float = 1e-6, name: str = "T") -> np.ndarray:
    T = np.asarray(T, dtype=float)
    if T.shape[-2:] != (4, 4):
        raise ValueError(f"{name}: expected (..., 4, 4), got {T.shape}")
    ok = is_se3(T, tol)
    if not np.all(ok):
        bad = np.argwhere(~np.atleast_1d(ok))
        where = tuple(int(i) for i in bad[0])
        first = T if T.ndim == 2 else T[where]
        at = "" if T.ndim == 2 else f" (first at index {where})"
        raise ValueError(
            f"{name}: {len(bad)} of {np.size(ok)} entries are not valid rigid transforms"
            f"{at}. {_why_not_se3(first, tol)}"
        )
    return T


def _why_not_se3(T: np.ndarray, tol: float) -> str:
    if not np.all(np.isfinite(T)):
        return (
            "It contains non-finite values, so there is nothing to repair: drop the shot, or "
            "find out why the detector returned NaN for it."
        )
    R = T[:3, :3]
    if not np.allclose(T[3, :], [0.0, 0.0, 0.0, 1.0], atol=tol):
        return (
            f"Its bottom row is {np.round(T[3, :], 6).tolist()} rather than [0, 0, 0, 1], which "
            "usually means the matrix is transposed or is a projection rather than a pose."
        )
    det = float(np.linalg.det(R))
    if det < 0:
        return (
            f"Its rotation has determinant {det:+.6f}. A negative determinant is a reflection, "
            "not a rounding error: the frame is left handed, or two of its axes are swapped. "
            "project_so3() will NOT fix this, it will silently pick the nearest rotation."
        )
    off = float(np.max(np.abs(R.T @ R - np.eye(3))))
    return (
        f"Its rotation is off orthonormal by {off:.2e} (determinant {det:+.6f}). If that is "
        "rounding from a file with few decimals, rigcal.se3.project_so3() repairs it; if it is "
        "1e-2 or larger, something upstream is wrong."
    )


def quat_to_rot(q: np.ndarray, scalar_first: bool = False) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    if q.shape[-1] != 4:
        raise ValueError(f"expected (..., 4), got {q.shape}")
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    if scalar_first:
        w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    else:
        x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.stack(
        [
            np.stack([1 - 2 * (yy + zz), 2 * (xy - wz), 2 * (xz + wy)], axis=-1),
            np.stack([2 * (xy + wz), 1 - 2 * (xx + zz), 2 * (yz - wx)], axis=-1),
            np.stack([2 * (xz - wy), 2 * (yz + wx), 1 - 2 * (xx + yy)], axis=-1),
        ],
        axis=-2,
    )


def rot_to_quat(R: np.ndarray, scalar_first: bool = False) -> np.ndarray:
    # Shepperd's method, largest pivot of four
    R = np.asarray(R, dtype=float)
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"expected (..., 3, 3), got {R.shape}")
    m = [[R[..., i, j] for j in range(3)] for i in range(3)]
    tr = m[0][0] + m[1][1] + m[2][2]

    cand = np.stack(
        [
            np.stack(
                [1.0 + tr, m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]], axis=-1
            ),
            np.stack(
                [
                    m[2][1] - m[1][2],
                    1.0 + m[0][0] - m[1][1] - m[2][2],
                    m[0][1] + m[1][0],
                    m[0][2] + m[2][0],
                ],
                axis=-1,
            ),
            np.stack(
                [
                    m[0][2] - m[2][0],
                    m[0][1] + m[1][0],
                    1.0 - m[0][0] + m[1][1] - m[2][2],
                    m[1][2] + m[2][1],
                ],
                axis=-1,
            ),
            np.stack(
                [
                    m[1][0] - m[0][1],
                    m[0][2] + m[2][0],
                    m[1][2] + m[2][1],
                    1.0 - m[0][0] - m[1][1] + m[2][2],
                ],
                axis=-1,
            ),
        ],
        axis=-2,
    )
    pivots = np.stack(
        [
            1.0 + tr,
            1.0 + m[0][0] - m[1][1] - m[2][2],
            1.0 - m[0][0] + m[1][1] - m[2][2],
            1.0 - m[0][0] - m[1][1] + m[2][2],
        ],
        axis=-1,
    )
    k = np.argmax(pivots, axis=-1)
    q = np.take_along_axis(cand, k[..., None, None], axis=-2)[..., 0, :]
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where((q[..., :1] < 0.0), -q, q)
    return q if scalar_first else np.concatenate([q[..., 1:], q[..., :1]], axis=-1)


def mean(T: np.ndarray, max_iter: int = 50, tol: float = 1e-14) -> np.ndarray:
    """Karcher mean, sum_i log(M^-1 T_i) = 0"""
    T = assert_se3(np.asarray(T, dtype=float), name="T")
    if T.ndim == 2:
        return T.copy()
    M = T[0].copy()
    for _ in range(max_iter):
        step = np.mean(log_se3(inverse(M) @ T), axis=0)
        M = M @ exp_se3(step)
        if np.max(np.abs(step)) < tol:
            break
    return M


def pose_error(T_est: np.ndarray, T_ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    T_est = np.asarray(T_est, dtype=float)
    T_ref = np.asarray(T_ref, dtype=float)
    R_e, t_e = to_Rt(T_est)
    R_r, t_r = to_Rt(T_ref)
    rot = rotation_angle(np.swapaxes(R_r, -1, -2) @ R_e)
    trans = np.linalg.norm(t_e - t_r, axis=-1)
    return rot, trans


def random_rotation(rng: np.random.Generator, size: int | None = None) -> np.ndarray:
    # Shoemake's subgroup algorithm
    n = 1 if size is None else size
    u = rng.random((n, 3))
    s1, s2 = np.sqrt(1.0 - u[:, 0]), np.sqrt(u[:, 0])
    t1, t2 = 2.0 * np.pi * u[:, 1], 2.0 * np.pi * u[:, 2]
    q = np.stack([s1 * np.sin(t1), s1 * np.cos(t1), s2 * np.sin(t2), s2 * np.cos(t2)], axis=-1)
    R = quat_to_rot(q, scalar_first=False)
    return R[0] if size is None else R


def random_transform(
    rng: np.random.Generator, size: int | None = None, t_scale: float = 1.0
) -> np.ndarray:
    n = 1 if size is None else size
    R = random_rotation(rng, n)
    t = rng.normal(scale=t_scale, size=(n, 3))
    T = from_Rt(R, t)
    return T[0] if size is None else T
