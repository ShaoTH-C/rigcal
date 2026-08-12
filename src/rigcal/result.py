from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import se3
from .data import Mount

__all__ = ["Calibration"]

DEG = np.pi / 180.0


@dataclass(frozen=True)
class Calibration:
    """cov is [rho, phi] in the child frame of X, m^2 and rad^2"""

    X: np.ndarray
    mount: Mount
    method: str
    Z: np.ndarray | None = None
    n_shots: int = 0
    n_motions: int = 0
    cov: np.ndarray | None = None
    cov_Z: np.ndarray | None = None
    cov_XZ: np.ndarray | None = None
    inliers: np.ndarray | None = None
    residuals: np.ndarray | None = field(default=None, repr=False)
    converged: bool | None = None
    iterations: int | None = None
    warnings: tuple[str, ...] = ()
    info: dict = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "X", se3.assert_se3(np.asarray(self.X, float), name="X"))
        if self.X.shape != (4, 4):
            raise ValueError(f"X must be a single (4, 4) transform, got {self.X.shape}")
        if self.Z is not None:
            Z = se3.assert_se3(np.asarray(self.Z, float), name="Z")
            if Z.shape != (4, 4):
                raise ValueError(f"Z must be a single (4, 4) transform, got {Z.shape}")
            object.__setattr__(self, "Z", Z)
        for name in ("cov", "cov_Z", "cov_XZ"):
            C = getattr(self, name)
            if C is None:
                continue
            C = np.asarray(C, dtype=float)
            if C.shape != (6, 6):
                raise ValueError(f"{name} must be (6, 6), got {C.shape}")
            object.__setattr__(self, name, C)

    @property
    def trustworthy(self) -> bool:
        return not self.warnings and self.converged is not False

    def warn(self, message: str) -> Calibration:
        from dataclasses import replace

        if message in self.warnings:
            return self
        return replace(self, warnings=(*self.warnings, message))

    def names(self) -> tuple[str, str]:
        if self.mount == "eye_in_hand":
            return "gripper_T_cam", "base_T_target"
        return "gripper_T_target", "base_T_cam"

    def sigma(self) -> tuple[np.ndarray, np.ndarray] | None:
        """mm and degrees"""
        if self.cov is None:
            return None
        s = np.sqrt(np.clip(np.diag(self.cov), 0.0, None))
        return s[:3] * 1e3, s[3:] / DEG

    def cov_in_frame(self, left: bool = False) -> np.ndarray | None:
        if self.cov is None:
            return None
        if not left:
            return self.cov
        Ad = se3.adjoint(self.X)
        return Ad @ self.cov @ Ad.T

    def camera_pose(self, base_T_gripper: np.ndarray) -> np.ndarray:
        A = se3.assert_se3(np.asarray(base_T_gripper, float), name="base_T_gripper")
        if self.mount == "eye_in_hand":
            return A @ self.X
        return np.broadcast_to(self._need_Z("camera_pose"), A.shape).copy()

    def target_pose(self, base_T_gripper: np.ndarray) -> np.ndarray:
        A = se3.assert_se3(np.asarray(base_T_gripper, float), name="base_T_gripper")
        if self.mount == "eye_to_hand":
            return A @ self.X
        return np.broadcast_to(self._need_Z("target_pose"), A.shape).copy()

    def predict(self, base_T_gripper: np.ndarray) -> np.ndarray:
        A = se3.assert_se3(np.asarray(base_T_gripper, float), name="base_T_gripper")
        Z = self._need_Z("predict")
        if self.mount == "eye_in_hand":
            return se3.inverse(self.X) @ se3.inverse(A) @ Z
        return se3.inverse(Z) @ A @ self.X

    def _need_Z(self, what: str) -> np.ndarray:
        if self.Z is None:
            raise ValueError(
                f"{what}() needs Z, which this result does not have. "
                f"Method {self.method!r} solves AX=XB only; call rigcal.recover_Z() or use a "
                "robot-world method."
            )
        return self.Z

    def summary(self) -> str:
        x_name, z_name = self.names()
        R, t = se3.to_Rt(self.X)
        lines = [
            f"{self.method}  {self.mount}  {self.n_shots} shots"
            + (f", {self.n_motions} motions" if self.n_motions else ""),
            f"  {x_name}  t = [{t[0]: .5f} {t[1]: .5f} {t[2]: .5f}] m"
            f"   rot = {np.degrees(se3.rotation_angle(R)):.3f} deg",
        ]
        if self.Z is not None:
            _, tz = se3.to_Rt(self.Z)
            lines.append(f"  {z_name}  t = [{tz[0]: .5f} {tz[1]: .5f} {tz[2]: .5f}] m")
        s = self.sigma()
        if s is not None:
            tr, rot = s
            lines.append(
                f"  1-sigma   {tr[0]:.3f} {tr[1]:.3f} {tr[2]:.3f} mm"
                f"   {rot[0]:.4f} {rot[1]:.4f} {rot[2]:.4f} deg"
                f"   ({x_name.split('_T_')[-1]} axes)"
            )
        if self.inliers is not None:
            n = int(np.count_nonzero(self.inliers))
            lines.append(f"  inliers   {n}/{len(self.inliers)}")
        if self.converged is not None:
            lines.append(
                f"  {'converged' if self.converged else 'DID NOT CONVERGE'}"
                + (f" in {self.iterations} iterations" if self.iterations else "")
            )
        lines.extend(f"  WARNING   {w}" for w in self.warnings)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        out = {
            "method": self.method,
            "mount": self.mount,
            "n_shots": self.n_shots,
            "n_motions": self.n_motions,
            "X": self.X.tolist(),
            "X_name": self.names()[0],
        }
        if self.Z is not None:
            out["Z"] = self.Z.tolist()
            out["Z_name"] = self.names()[1]
        for name in ("cov", "cov_Z", "cov_XZ"):
            C = getattr(self, name)
            if C is not None:
                out[name] = C.tolist()
        if self.inliers is not None:
            out["inliers"] = self.inliers.tolist()
        if self.converged is not None:
            out["converged"] = bool(self.converged)
            out["iterations"] = self.iterations
        if self.warnings:
            out["warnings"] = list(self.warnings)
        return out
