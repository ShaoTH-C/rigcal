from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from . import se3
from .camera import Camera

__all__ = ["PnPResult", "PnPSolution", "solve_planar_pnp"]

_PLANARITY_TOL = 1e-4

_SAME_ROT = 1e-6
_SAME_TRANS_REL = 1e-6

_FLIP_Z = np.diag([1.0, 1.0, -1.0])


@dataclass(frozen=True)
class PnPSolution:
    cam_T_target: np.ndarray
    reprojection_rms: float
    """Pixels per corner, the way cv2.calibrateCamera counts"""

    n_points: int


@dataclass(frozen=True)
class PnPResult:
    best: PnPSolution
    alternate: PnPSolution | None
    ambiguity_ratio: float

    covariance: np.ndarray
    """[rho, phi] in the target frame, goes into SensorNoise(cam_cov=...) as it is"""

    @property
    def is_ambiguous(self) -> bool:
        # 1.27 never flipped in simulation, 1.03 flipped 17 to 32% of the time
        return self.ambiguity_ratio < 1.2


def solve_planar_pnp(
    obj_pts: np.ndarray,
    img_pts: np.ndarray,
    camera: Camera,
    sigma_px: float = 0.3,
) -> PnPResult:
    """Both poses that fit a planar target. sigma_px only scales the covariance"""
    obj = np.asarray(obj_pts, dtype=float)
    img = np.asarray(img_pts, dtype=float)
    if obj.ndim != 2 or obj.shape[1] != 3:
        raise ValueError(f"obj_pts: expected (N, 3), got {obj.shape}")
    if img.ndim != 2 or img.shape[1] != 2:
        raise ValueError(f"img_pts: expected (N, 2), got {img.shape}")
    if len(obj) != len(img):
        raise ValueError(f"{len(obj)} object points but {len(img)} image points")
    if len(obj) < 4:
        raise ValueError(f"a planar pose needs at least 4 correspondences, got {len(obj)}")
    if not (np.all(np.isfinite(obj)) and np.all(np.isfinite(img))):
        raise ValueError("obj_pts and img_pts must be finite; drop undetected corners first")
    if not sigma_px > 0:
        raise ValueError(f"sigma_px must be positive, got {sigma_px}")

    target_T_plane, plane_xy = _plane_frame(obj)
    H = _homography(plane_xy, camera.normalize(img))
    first = _pose_from_homography(H)
    plane_T_target = se3.inverse(target_T_plane)
    branches = sorted(
        (
            _solution(_refine(cam_T_plane @ plane_T_target, obj, img, camera), obj, img, camera)
            for cam_T_plane in (first, _mirror(first))
        ),
        key=lambda s: s.reprojection_rms,
    )

    best, other = branches
    rot, trans = se3.pose_error(other.cam_T_target, best.cam_T_target)
    depth = float(np.linalg.norm(se3.to_Rt(best.cam_T_target)[1]))
    alternate = None if (rot < _SAME_ROT and trans <= _SAME_TRANS_REL * depth) else other
    ratio = float("inf")
    if alternate is not None and best.reprojection_rms > 0.0:
        ratio = alternate.reprojection_rms / best.reprojection_rms
    return PnPResult(
        best=best,
        alternate=alternate,
        ambiguity_ratio=ratio,
        covariance=_covariance(best.cam_T_target, obj, camera, sigma_px),
    )


def _plane_frame(obj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centre = obj.mean(axis=0)
    d = obj - centre
    _, s, Vt = np.linalg.svd(d, full_matrices=True)
    if s[0] <= 0.0:
        raise ValueError("all object points are identical")
    if s[1] <= _PLANARITY_TOL * s[0]:
        raise ValueError(
            "object points are collinear; a planar pose solve needs points spanning two "
            f"directions (singular values {s})"
        )
    if s[2] > _PLANARITY_TOL * s[0]:
        raise ValueError(
            f"object points are not coplanar: out-of-plane spread is {s[2] / s[0]:.3g} of the "
            f"in-plane extent, tolerance {_PLANARITY_TOL:g}. solve_planar_pnp handles planar "
            "targets only."
        )
    M = Vt.T
    if np.linalg.det(M) < 0.0:
        M[:, 2] = -M[:, 2]
    return se3.from_Rt(M, centre), d @ M[:, :2]


def _hartley(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centre = p.mean(axis=0)
    d = p - centre
    radius = float(np.linalg.norm(d, axis=1).mean())
    if radius <= 0.0:
        raise ValueError("degenerate correspondence set: all points coincide")
    s = np.sqrt(2.0) / radius
    T = np.array([[s, 0.0, -s * centre[0]], [0.0, s, -s * centre[1]], [0.0, 0.0, 1.0]])
    return T, d * s


def _homography(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    Ts, sn = _hartley(src)
    Td, dn = _hartley(dst)
    n = len(src)
    X, Y = sn[:, 0], sn[:, 1]
    x, y = dn[:, 0], dn[:, 1]
    one = np.ones(n)
    A = np.zeros((2 * n, 9))
    A[0::2, 0:3] = np.stack([-X, -Y, -one], axis=1)
    A[0::2, 6:9] = np.stack([x * X, x * Y, x], axis=1)
    A[1::2, 3:6] = np.stack([-X, -Y, -one], axis=1)
    A[1::2, 6:9] = np.stack([y * X, y * Y, y], axis=1)
    h = np.linalg.svd(A)[2][-1]
    return np.linalg.inv(Td) @ h.reshape(3, 3) @ Ts


def _pose_from_homography(H: np.ndarray) -> np.ndarray:
    h1, h2, h3 = H[:, 0], H[:, 1], H[:, 2]
    s = 2.0 / (np.linalg.norm(h1) + np.linalg.norm(h2))
    if h3[2] < 0.0:
        s = -s
    r1, r2 = s * h1, s * h2
    R = se3.project_so3(np.stack([r1, r2, np.cross(r1, r2)], axis=1))
    return se3.from_Rt(R, s * h3)


def _mirror(cam_T_plane: np.ndarray) -> np.ndarray:
    # reflection along the line of sight, _FLIP_Z brings det(R) back to 1
    R, t = se3.to_Rt(cam_T_plane)
    n = float(np.linalg.norm(t))
    if n <= 0.0:
        return np.array(cam_T_plane, dtype=float, copy=True)
    v = t / n
    D = np.eye(3) - 2.0 * np.outer(v, v)
    return se3.from_Rt(D @ R @ _FLIP_Z, t)


def _residuals(T: np.ndarray, obj: np.ndarray, img: np.ndarray, camera: Camera) -> np.ndarray:
    return (camera.project(se3.transform_points(T, obj)) - img).ravel()


def _jacobian(T: np.ndarray, obj: np.ndarray, camera: Camera) -> np.ndarray:
    # right perturbation, so hat() takes the points in the target frame
    JpR = camera.project_jacobian(se3.transform_points(T, obj)) @ se3.to_Rt(T)[0]
    J = np.empty((len(obj), 2, 6))
    J[:, :, :3] = JpR
    J[:, :, 3:] = -JpR @ se3.hat(obj)
    return J.reshape(-1, 6)


def _refine(T0: np.ndarray, obj: np.ndarray, img: np.ndarray, camera: Camera) -> np.ndarray:
    def fun(xi: np.ndarray) -> np.ndarray:
        return _residuals(T0 @ se3.exp_se3(xi), obj, img, camera)

    def jac(xi: np.ndarray) -> np.ndarray:
        return _jacobian(T0 @ se3.exp_se3(xi), obj, camera) @ se3.right_jacobian(xi)

    sol = least_squares(
        fun, np.zeros(6), jac=jac, method="lm", xtol=1e-12, ftol=1e-12, gtol=1e-12
    )
    return T0 @ se3.exp_se3(sol.x)


def _solution(T: np.ndarray, obj: np.ndarray, img: np.ndarray, camera: Camera) -> PnPSolution:
    r = _residuals(T, obj, img, camera).reshape(-1, 2)
    return PnPSolution(
        cam_T_target=T,
        reprojection_rms=float(np.sqrt(np.mean(np.sum(r * r, axis=1)))),
        n_points=len(obj),
    )


def _covariance(T: np.ndarray, obj: np.ndarray, camera: Camera, sigma_px: float) -> np.ndarray:
    J = _jacobian(T, obj, camera)
    if not np.all(np.isfinite(J)):
        raise ValueError("the solved pose puts target points behind the camera")
    return sigma_px * sigma_px * np.linalg.inv(J.T @ J)
