from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from . import se3
from .data import Mount, PoseSet

__all__ = [
    "Rig",
    "NoiseModel",
    "Session",
    "make_rig",
    "orbit_views",
    "turntable_views",
    "translation_only_views",
    "trajectory_views",
    "tremble_views",
    "session",
    "poses_from_views",
]

DEG = np.pi / 180.0


@dataclass(frozen=True)
class Rig:
    X: np.ndarray
    Z: np.ndarray
    mount: Mount = "eye_in_hand"

    def __post_init__(self) -> None:
        object.__setattr__(self, "X", se3.assert_se3(np.asarray(self.X, float), name="X"))
        object.__setattr__(self, "Z", se3.assert_se3(np.asarray(self.Z, float), name="Z"))

    def names(self) -> tuple[str, str]:
        if self.mount == "eye_in_hand":
            return "gripper_T_cam", "base_T_target"
        return "gripper_T_target", "base_T_cam"


@dataclass(frozen=True)
class NoiseModel:
    """cam_* is along the board's axes, robot_* along the gripper's"""

    cam_rot_deg: float = 0.05
    cam_trans_mm: float = 0.5
    robot_rot_deg: float = 0.0
    robot_trans_mm: float = 0.0
    outlier_rate: float = 0.0
    outlier_kind: Literal["flip", "gross"] = "flip"
    gross_rot_deg: float = 20.0
    gross_trans_mm: float = 50.0
    latency_shots: float = 0.0
    """Only for ordered views such as trajectory_views"""

    def cam_sigma(self) -> np.ndarray:
        return np.array([self.cam_trans_mm * 1e-3] * 3 + [self.cam_rot_deg * DEG] * 3)

    def robot_sigma(self) -> np.ndarray:
        return np.array([self.robot_trans_mm * 1e-3] * 3 + [self.robot_rot_deg * DEG] * 3)


@dataclass(frozen=True)
class Session:
    poses: PoseSet
    clean: PoseSet
    rig: Rig
    outliers: np.ndarray
    views: np.ndarray = field(repr=False)

    def __len__(self) -> int:
        return len(self.poses)

    @property
    def n_outliers(self) -> int:
        return int(np.count_nonzero(self.outliers))

    def __repr__(self) -> str:
        return (
            f"Session({len(self)} shots, mount={self.rig.mount}, "
            f"{self.n_outliers} outliers)"
        )


def make_rig(
    rng: np.random.Generator,
    mount: Mount = "eye_in_hand",
    mount_offset_m: float = 0.08,
    target_distance_m: float = 0.7,
) -> Rig:
    X = se3.from_Rt(
        se3.random_rotation(rng), rng.normal(size=3) * mount_offset_m / np.sqrt(3.0)
    )
    Z = se3.from_Rt(
        se3.random_rotation(rng), rng.normal(size=3) * target_distance_m / np.sqrt(3.0)
    )
    return Rig(X=X, Z=Z, mount=mount)


def _align_z_to(v: np.ndarray) -> np.ndarray:
    z = np.zeros_like(v)
    z[..., 2] = 1.0
    axis = np.cross(z, v)
    s = np.linalg.norm(axis, axis=-1, keepdims=True)
    c = np.sum(z * v, axis=-1, keepdims=True)
    fallback = np.zeros_like(v)
    fallback[..., 0] = 1.0
    axis = np.where(s < 1e-12, fallback, axis)
    s = np.where(s < 1e-12, 0.0, s)
    angle = np.arctan2(s, c)
    n = np.linalg.norm(axis, axis=-1, keepdims=True)
    axis = np.divide(axis, n, out=np.zeros_like(axis), where=n > 1e-15)
    return se3.exp_so3(axis * angle)


def _view(distance, offaxis, azimuth, tilt_x, tilt_y, spin) -> np.ndarray:
    ray = np.stack(
        [
            np.sin(offaxis) * np.cos(azimuth),
            np.sin(offaxis) * np.sin(azimuth),
            np.cos(offaxis),
        ],
        axis=-1,
    )
    t = ray * distance[..., None]
    facing = _align_z_to(-ray)
    zero = np.zeros_like(tilt_x)
    R = (
        facing
        @ se3.exp_so3(np.stack([tilt_x, zero, zero], axis=-1))
        @ se3.exp_so3(np.stack([zero, tilt_y, zero], axis=-1))
        @ se3.exp_so3(np.stack([zero, zero, spin], axis=-1))
    )
    return se3.from_Rt(R, t)


def orbit_views(
    rng: np.random.Generator,
    n: int,
    distance_m: tuple[float, float] = (0.4, 1.0),
    offaxis_deg: float = 12.0,
    tilt_deg: float = 35.0,
    spin_deg: float = 180.0,
) -> np.ndarray:
    return _view(
        distance=rng.uniform(*distance_m, size=n),
        offaxis=rng.uniform(0.0, offaxis_deg * DEG, size=n),
        azimuth=rng.uniform(-np.pi, np.pi, size=n),
        tilt_x=rng.uniform(-tilt_deg * DEG, tilt_deg * DEG, size=n),
        tilt_y=rng.uniform(-tilt_deg * DEG, tilt_deg * DEG, size=n),
        spin=rng.uniform(-spin_deg * DEG, spin_deg * DEG, size=n),
    )


def turntable_views(
    rng: np.random.Generator,
    n: int,
    distance_m: tuple[float, float] = (0.4, 1.0),
    axis: np.ndarray = (0.0, 0.0, 1.0),
    swing_deg: float = 180.0,
    tilt_deg: float = 20.0,
    lateral_m: float = 0.1,
) -> np.ndarray:
    # one board tilt for all shots, varying it would spread the axes again
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    facing = _align_z_to(np.array([0.0, 0.0, -1.0]))
    tilt = se3.exp_so3(rng.uniform(-tilt_deg * DEG, tilt_deg * DEG, size=3))
    angles = rng.uniform(-swing_deg * DEG, swing_deg * DEG, size=n)
    R = se3.exp_so3(axis * angles[:, None]) @ facing @ tilt
    t = np.stack(
        [
            rng.uniform(-lateral_m, lateral_m, size=n),
            rng.uniform(-lateral_m, lateral_m, size=n),
            rng.uniform(*distance_m, size=n),
        ],
        axis=-1,
    )
    return se3.from_Rt(R, t)


def translation_only_views(
    rng: np.random.Generator,
    n: int,
    distance_m: tuple[float, float] = (0.4, 1.0),
    lateral_m: float = 0.2,
    tilt_deg: float = 20.0,
) -> np.ndarray:
    facing = _align_z_to(np.array([0.0, 0.0, -1.0]))
    R = np.broadcast_to(
        facing @ se3.exp_so3(rng.uniform(-tilt_deg * DEG, tilt_deg * DEG, size=3)), (n, 3, 3)
    )
    t = np.stack(
        [
            rng.uniform(-lateral_m, lateral_m, size=n),
            rng.uniform(-lateral_m, lateral_m, size=n),
            rng.uniform(*distance_m, size=n),
        ],
        axis=-1,
    )
    return se3.from_Rt(R, t)


def trajectory_views(
    rng: np.random.Generator,
    n: int,
    distance_m: tuple[float, float] = (0.4, 0.9),
    offaxis_deg: float = 12.0,
    tilt_deg: float = 30.0,
    spin_deg: float = 120.0,
    n_harmonics: int = 3,
) -> np.ndarray:
    phase = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)

    def wander(scale: float) -> np.ndarray:
        out = np.zeros(n)
        for k in range(1, n_harmonics + 1):
            amp = rng.normal() / k
            out += amp * np.sin(k * phase + rng.uniform(0.0, 2.0 * np.pi))
        peak = np.max(np.abs(out))
        return out * (scale / peak) if peak > 0 else out

    lo, hi = distance_m
    return _view(
        distance=0.5 * (lo + hi) + wander(0.5 * (hi - lo)),
        offaxis=np.abs(wander(offaxis_deg * DEG)),
        azimuth=phase,
        tilt_x=wander(tilt_deg * DEG),
        tilt_y=wander(tilt_deg * DEG),
        spin=wander(spin_deg * DEG),
    )


def tremble_views(
    rng: np.random.Generator,
    n: int,
    distance_m: tuple[float, float] = (0.6, 0.8),
    max_deg: float = 4.0,
) -> np.ndarray:
    base = se3.random_rotation(rng)
    phi = rng.normal(size=(n, 3))
    phi = phi / np.linalg.norm(phi, axis=-1, keepdims=True)
    phi = phi * rng.uniform(0.0, max_deg * DEG, size=(n, 1))
    d = rng.uniform(*distance_m, size=n)
    t = np.stack([np.zeros(n), np.zeros(n), d], axis=-1)
    return se3.from_Rt(base @ se3.exp_so3(phi), t)


def poses_from_views(rig: Rig, views: np.ndarray) -> PoseSet:
    views = se3.assert_se3(np.asarray(views, float), name="views")
    B = se3.inverse(views) if rig.mount == "eye_in_hand" else views
    A = rig.Z @ B @ se3.inverse(rig.X)
    return PoseSet(A, views, mount=rig.mount)


def _flip_ambiguity(cam_T_target: np.ndarray) -> np.ndarray:
    R, t = se3.to_Rt(cam_T_target)
    v = t / np.linalg.norm(t, axis=-1, keepdims=True)
    n = R[..., :, 2]
    axis = np.cross(n, -v)
    s = np.linalg.norm(axis, axis=-1, keepdims=True)
    axis = np.divide(axis, s, out=np.zeros_like(axis), where=s > 1e-12)
    psi = np.arccos(np.clip(np.sum(n * -v, axis=-1), -1.0, 1.0))
    return se3.from_Rt(se3.exp_so3(axis * (2.0 * psi)[..., None]) @ R, t)


def _perturb(rng: np.random.Generator, T: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    if not np.any(sigma):
        return T.copy()
    xi = rng.normal(size=(len(T), 6)) * sigma
    return T @ se3.exp_se3(xi)


def session(
    rng: np.random.Generator,
    mount: Mount = "eye_in_hand",
    n: int = 20,
    views: np.ndarray | str = "orbit",
    noise: NoiseModel | None = None,
    rig: Rig | None = None,
    camera=None,
    board=None,
    sigma_px: float = 0.3,
    noise_path: Literal["gaussian", "pixel"] = "gaussian",
) -> Session:
    """noise_path="pixel" uses sigma_px and ignores noise.cam_*"""
    noise = noise or NoiseModel()
    rig = rig or make_rig(rng, mount=mount)
    if rig.mount != mount:
        rig = Rig(X=rig.X, Z=rig.Z, mount=mount)

    if isinstance(views, str):
        gen = {
            "orbit": orbit_views,
            "turntable": turntable_views,
            "translation_only": translation_only_views,
            "trajectory": trajectory_views,
            "tremble": tremble_views,
        }
        if views not in gen:
            raise ValueError(f"unknown view generator {views!r}, expected one of {sorted(gen)}")
        views = gen[views](rng, n)
    views = se3.assert_se3(np.asarray(views, float), name="views")
    n = len(views)

    clean = poses_from_views(rig, views)
    outliers = np.zeros(n, dtype=bool)

    if noise_path == "pixel":
        seen, outliers = _observe_through_camera(rng, views, camera, board, sigma_px)
    else:
        seen = _perturb(rng, views, noise.cam_sigma())
        if noise.outlier_rate > 0:
            outliers = rng.random(n) < noise.outlier_rate
            if np.any(outliers):
                if noise.outlier_kind == "flip":
                    seen[outliers] = _flip_ambiguity(seen[outliers])
                else:
                    gross = np.array(
                        [noise.gross_trans_mm * 1e-3] * 3 + [noise.gross_rot_deg * DEG] * 3
                    )
                    k = int(np.count_nonzero(outliers))
                    seen[outliers] = se3.exp_se3(rng.normal(size=(k, 6)) * gross) @ seen[outliers]

    A = _perturb(rng, clean.base_T_gripper, noise.robot_sigma())
    if noise.latency_shots != 0 and n > 1:
        A = _apply_latency(A, noise.latency_shots)

    poses = PoseSet(A, seen, mount=mount, labels=[f"shot{i:03d}" for i in range(n)])
    return Session(poses=poses, clean=clean, rig=rig, outliers=outliers, views=views)


def _apply_latency(A: np.ndarray, latency: float) -> np.ndarray:
    n = len(A)
    idx = np.clip(np.arange(n, dtype=float) - latency, 0.0, n - 1)
    lo = np.floor(idx).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    frac = (idx - lo)[:, None]
    delta = se3.log_se3(A[hi] @ se3.inverse(A[lo]))
    return se3.exp_se3(delta * frac) @ A[lo]


def _observe_through_camera(rng, views, camera, board, sigma_px):
    from . import pnp as _pnp
    from .camera import Camera, checkerboard

    camera = camera if camera is not None else Camera.pinhole()
    board = checkerboard() if board is None else np.asarray(board, float)

    seen = np.empty_like(views)
    outliers = np.zeros(len(views), dtype=bool)
    for i, view in enumerate(views):
        uv = camera.project(se3.transform_points(view, board))
        if not np.all(np.isfinite(uv)) or not np.all(camera.in_view(uv)):
            raise ValueError(
                f"view {i}: the board leaves the image. Tighten the view generator's "
                "distance/offaxis range or widen the camera."
            )
        noisy = uv + rng.normal(scale=sigma_px, size=uv.shape)
        res = _pnp.solve_planar_pnp(board, noisy, camera, sigma_px=sigma_px)
        seen[i] = res.best.cam_T_target
        rot, _ = se3.pose_error(res.best.cam_T_target, view)
        outliers[i] = rot > 5.0 * DEG
    return seen, outliers
