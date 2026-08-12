from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["Camera", "checkerboard"]

# OpenCV stops at 5, this is good for four more digits
_UNDISTORT_ITERS = 30


@dataclass(frozen=True)
class Camera:
    """OpenCV model, +x right, +y down, +z forward"""

    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    dist: np.ndarray = field(default_factory=lambda: np.zeros(5))

    def __post_init__(self) -> None:
        if not (self.fx > 0 and self.fy > 0):
            raise ValueError(f"focal lengths must be positive, got fx={self.fx}, fy={self.fy}")
        if not (self.width > 0 and self.height > 0):
            raise ValueError(f"image size must be positive, got {self.width}x{self.height}")
        d = np.asarray(self.dist, dtype=float).ravel()
        if d.shape != (5,):
            raise ValueError(
                f"dist: expected 5 OpenCV coefficients [k1, k2, p1, p2, k3], got shape {d.shape}"
            )
        for name in ("fx", "fy", "cx", "cy"):
            object.__setattr__(self, name, float(getattr(self, name)))
        for name in ("width", "height"):
            object.__setattr__(self, name, int(getattr(self, name)))
        object.__setattr__(self, "dist", d)

    @classmethod
    def pinhole(cls, fov_deg: float = 60.0, width: int = 1280, height: int = 720) -> Camera:
        if not 0.0 < fov_deg < 180.0:
            raise ValueError(f"fov_deg must be in (0, 180), got {fov_deg}")
        f = 0.5 * width / np.tan(0.5 * np.radians(fov_deg))
        return cls(fx=f, fy=f, cx=0.5 * width, cy=0.5 * height, width=width, height=height)

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]], dtype=float
        )

    @property
    def has_distortion(self) -> bool:
        return bool(np.any(self.dist))

    def project(self, p_cam: np.ndarray) -> np.ndarray:
        p = np.asarray(p_cam, dtype=float)
        if p.shape[-1] != 3:
            raise ValueError(f"expected (..., 3), got {p.shape}")
        front = p[..., 2] > 0.0
        z = np.where(front, p[..., 2], 1.0)
        xd, yd = self._distort(p[..., 0] / z, p[..., 1] / z)
        uv = np.stack([self.fx * xd + self.cx, self.fy * yd + self.cy], axis=-1)
        return np.where(front[..., None], uv, np.nan)

    def project_jacobian(self, p_cam: np.ndarray) -> np.ndarray:
        p = np.asarray(p_cam, dtype=float)
        if p.shape[-1] != 3:
            raise ValueError(f"expected (..., 3), got {p.shape}")
        front = p[..., 2] > 0.0
        z = np.where(front, p[..., 2], 1.0)
        x, y = p[..., 0] / z, p[..., 1] / z
        a, b, c = self._distort_jacobian(x, y)
        iz = 1.0 / z
        J = np.stack(
            [
                np.stack([self.fx * iz * a, self.fx * iz * b, -self.fx * iz * (a * x + b * y)], -1),
                np.stack([self.fy * iz * b, self.fy * iz * c, -self.fy * iz * (b * x + c * y)], -1),
            ],
            axis=-2,
        )
        return np.where(front[..., None, None], J, np.nan)

    def in_view(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, dtype=float)
        if uv.shape[-1] != 2:
            raise ValueError(f"expected (..., 2), got {uv.shape}")
        u, v = uv[..., 0], uv[..., 1]
        ok = np.isfinite(u) & np.isfinite(v)
        u = np.where(ok, u, 0.0)
        v = np.where(ok, v, 0.0)
        return ok & (u >= 0.0) & (u <= self.width) & (v >= 0.0) & (v <= self.height)

    def normalize(self, uv: np.ndarray) -> np.ndarray:
        uv = np.asarray(uv, dtype=float)
        if uv.shape[-1] != 2:
            raise ValueError(f"expected (..., 2), got {uv.shape}")
        xd = (uv[..., 0] - self.cx) / self.fx
        yd = (uv[..., 1] - self.cy) / self.fy
        if not self.has_distortion:
            return np.stack([xd, yd], axis=-1)
        k1, k2, p1, p2, k3 = self.dist
        x, y = xd.copy(), yd.copy()
        for _ in range(_UNDISTORT_ITERS):
            r2 = x * x + y * y
            radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
            xy = x * y
            x = (xd - (2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x))) / radial
            y = (yd - (p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy)) / radial
        return np.stack([x, y], axis=-1)

    def _distort(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k1, k2, p1, p2, k3 = self.dist
        r2 = x * x + y * y
        radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        xy = x * y
        return (
            x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x),
            y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy,
        )

    def _distort_jacobian(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # d xd/dx, d xd/dy = d yd/dx, d yd/dy
        k1, k2, p1, p2, k3 = self.dist
        r2 = x * x + y * y
        radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        dradial = k1 + r2 * (2.0 * k2 + 3.0 * k3 * r2)
        return (
            radial + 2.0 * x * x * dradial + 2.0 * p1 * y + 6.0 * p2 * x,
            2.0 * x * y * dradial + 2.0 * p1 * x + 2.0 * p2 * y,
            radial + 2.0 * y * y * dradial + 6.0 * p1 * y + 2.0 * p2 * x,
        )

    def __repr__(self) -> str:
        lens = "distorted" if self.has_distortion else "pinhole"
        return (
            f"Camera({self.width}x{self.height}, f=({self.fx:.1f}, {self.fy:.1f}), "
            f"c=({self.cx:.1f}, {self.cy:.1f}), {lens})"
        )


def checkerboard(rows: int = 6, cols: int = 9, spacing: float = 0.03) -> np.ndarray:
    """Inner corners in cv2.findChessboardCorners order, centred on the origin"""
    if rows < 2 or cols < 2:
        raise ValueError(f"a board needs at least 2x2 corners, got {rows}x{cols}")
    if spacing <= 0:
        raise ValueError(f"spacing must be positive, got {spacing}")
    c = (np.arange(cols) - 0.5 * (cols - 1)) * spacing
    r = (np.arange(rows) - 0.5 * (rows - 1)) * spacing
    x, y = np.meshgrid(c, r)
    return np.stack([x.ravel(), y.ravel(), np.zeros(rows * cols)], axis=-1)
