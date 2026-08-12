from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2

from . import se3
from .data import MotionSet, PoseSet

__all__ = [
    "SensorNoise",
    "shot_covariance",
    "residual_covariance",
    "motion_residual_blocks",
    "motion_residual_covariance",
    "measurement_jacobian",
    "sandwich_covariance",
    "nees",
    "nees_bounds",
    "NeesReport",
    "validate",
]

DEG = np.pi / 180.0


@dataclass(frozen=True)
class SensorNoise:
    """1-sigma of cam_T_target in the board frame and of base_T_gripper at the flange

    cam_cov and robot_cov are (6, 6) right perturbations, [rho, phi] in m^2 and rad^2
    """

    cam_rot_deg: float = 0.05
    cam_trans_mm: float = 0.5
    robot_rot_deg: float = 0.0
    robot_trans_mm: float = 0.0
    cam_cov: np.ndarray | None = None
    robot_cov: np.ndarray | None = None

    def camera(self) -> np.ndarray:
        return self._cov(self.cam_cov, self.cam_trans_mm, self.cam_rot_deg, "cam")

    def robot(self) -> np.ndarray:
        return self._cov(self.robot_cov, self.robot_trans_mm, self.robot_rot_deg, "robot")

    @staticmethod
    def _cov(explicit, trans_mm: float, rot_deg: float, which: str) -> np.ndarray:
        if explicit is not None:
            return _check_cov(np.asarray(explicit, dtype=float), f"{which}_cov")
        if not (trans_mm >= 0.0 and rot_deg >= 0.0):
            raise ValueError(
                f"{which}_trans_mm and {which}_rot_deg are standard deviations and cannot be "
                f"negative; got {trans_mm} mm and {rot_deg} deg. A negative sigma squares to a "
                "positive variance, so nothing downstream would notice."
            )
        return np.diag(
            np.concatenate(
                [np.full(3, (trans_mm * 1e-3) ** 2), np.full(3, (rot_deg * DEG) ** 2)]
            )
        )

    def is_zero(self) -> bool:
        return not (np.any(self.camera()) or np.any(self.robot()))


def _check_cov(C: np.ndarray, name: str) -> np.ndarray:
    if C.shape != (6, 6):
        raise ValueError(f"{name}: covariance must be (6, 6), got {C.shape}")
    if not np.all(np.isfinite(C)):
        raise ValueError(
            f"{name}: {np.count_nonzero(~np.isfinite(C))} of 36 entries are not finite"
        )
    asym = float(np.max(np.abs(C - C.T)))
    if asym > 1e-9 * max(float(np.max(np.abs(C))), 1e-300):
        raise ValueError(
            f"{name}: not symmetric, max |C - C^T| = {asym:.3e}. A covariance is symmetric by "
            "definition; this is usually a Jacobian or a cross-covariance block that got here "
            "by mistake."
        )
    w = np.linalg.eigvalsh(0.5 * (C + C.T))
    if w[0] < -1e-9 * max(float(w[-1]), 1e-300):
        blocks = {"rho (translation)": C[:3, :3], "phi (rotation)": C[3:, 3:]}
        bad = [k for k, b in blocks.items() if np.linalg.eigvalsh(b)[0] < 0.0]
        where = " and ".join(bad) if bad else "the coupling between the two blocks"
        raise ValueError(
            f"{name}: not positive semi-definite, smallest eigenvalue {w[0]:.3e} against "
            f"largest {w[-1]:.3e}; the bad part is {where}. Expected [rho(3), phi(3)] ordering "
            "in m^2 then rad^2 - a covariance built in the wrong order or in mixed units can "
            "come out indefinite."
        )
    return C


def shot_covariance(poses: PoseSet, noise: SensorNoise) -> tuple[np.ndarray, np.ndarray]:
    # (C exp(xi))^-1 = C^-1 exp(-Ad(C) xi)
    n = len(poses)
    Sa = np.broadcast_to(noise.robot(), (n, 6, 6)).copy()
    Sc = noise.camera()
    if poses.mount == "eye_to_hand":
        return Sa, np.broadcast_to(Sc, (n, 6, 6)).copy()
    Ad = se3.adjoint(poses.cam_T_target)
    return Sa, Ad @ Sc @ np.swapaxes(Ad, -1, -2)


def residual_covariance(poses: PoseSet, X: np.ndarray, noise: SensorNoise) -> np.ndarray:
    Sa, Sb = shot_covariance(poses, noise)
    Ad = se3.adjoint(se3.inverse(np.asarray(X, dtype=float)))
    return Ad @ Sa @ Ad.T + Sb


def measurement_jacobian(
    poses: PoseSet, motions: MotionSet, X: np.ndarray
) -> np.ndarray:
    """Columns are A then B for each shot. B's adjoint is already in shot_covariance()"""
    X = np.asarray(X, dtype=float)
    n, m = len(poses), len(motions)
    AdX = se3.adjoint(se3.inverse(X))

    G = np.zeros((m, 6, n, 12))
    for p, (i, j) in enumerate(motions.pairs):
        Ad_a = se3.adjoint(se3.inverse(motions.A[p]))
        Ad_b = se3.adjoint(se3.inverse(motions.B[p]))
        G[p, :, i, :6] = -AdX
        G[p, :, j, :6] = AdX @ Ad_a
        G[p, :, i, 6:] = np.eye(6)
        G[p, :, j, 6:] = -Ad_b
    return G.reshape(6 * m, 12 * n)


def motion_residual_blocks(
    poses: PoseSet, motions: MotionSet, X: np.ndarray, noise: SensorNoise
) -> np.ndarray:
    Sa, Sb = shot_covariance(poses, noise)
    AdX = se3.adjoint(se3.inverse(np.asarray(X, dtype=float)))
    i, j = motions.pairs[:, 0], motions.pairs[:, 1]
    Ad_a = AdX @ se3.adjoint(se3.inverse(motions.A))
    Ad_b = se3.adjoint(se3.inverse(motions.B))
    return (
        AdX @ Sa[i] @ AdX.T
        + Ad_a @ Sa[j] @ np.swapaxes(Ad_a, -1, -2)
        + Sb[i]
        + Ad_b @ Sb[j] @ np.swapaxes(Ad_b, -1, -2)
    )


def motion_residual_covariance(
    poses: PoseSet, motions: MotionSet, X: np.ndarray, noise: SensorNoise
) -> np.ndarray:
    """Singular with more than 2 motions per shot"""
    Sa, Sb = shot_covariance(poses, noise)
    n = len(poses)
    Sz = np.zeros((12 * n, 12 * n))
    for k in range(n):
        Sz[12 * k : 12 * k + 6, 12 * k : 12 * k + 6] = Sa[k]
        Sz[12 * k + 6 : 12 * k + 12, 12 * k + 6 : 12 * k + 12] = Sb[k]
    G = measurement_jacobian(poses, motions, X)
    return G @ Sz @ G.T


def sandwich_covariance(
    J: np.ndarray, omega: np.ndarray, residual_cov: np.ndarray
) -> np.ndarray:
    J = _flatten_jac(J)
    W = _flatten_block(omega, len(J))
    S = _flatten_block(residual_cov, len(J))
    H = J.T @ W @ J
    Hi = np.linalg.inv(H)
    meat = J.T @ W @ S @ W @ J
    return Hi @ meat @ Hi


def _flatten_jac(J: np.ndarray) -> np.ndarray:
    J = np.asarray(J, dtype=float)
    return J.reshape(-1, J.shape[-1]) if J.ndim == 3 else J


def _flatten_block(M: np.ndarray, rows: int) -> np.ndarray:
    M = np.asarray(M, dtype=float)
    if M.ndim == 2:
        return M
    if M.ndim != 3 or M.shape[1:] != (6, 6):
        raise ValueError(f"expected (M, 6, 6) blocks or a full square matrix, got {M.shape}")
    out = np.zeros((rows, rows))
    for k, block in enumerate(M):
        out[6 * k : 6 * k + 6, 6 * k : 6 * k + 6] = block
    return out


def nees(errors: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """errors are log(X_true^-1 X_hat)"""
    e = np.atleast_2d(np.asarray(errors, dtype=float))
    C = np.asarray(cov, dtype=float)
    if C.ndim == 2:
        return np.einsum("ki,ij,kj->k", e, np.linalg.inv(C), e)
    return np.einsum("ki,kij,kj->k", e, np.linalg.inv(C), e)


def nees_bounds(n_runs: int, dof: int = 6, alpha: float = 0.05) -> tuple[float, float]:
    if n_runs < 1:
        raise ValueError("n_runs must be at least 1")
    lo, hi = chi2.ppf([alpha / 2.0, 1.0 - alpha / 2.0], dof * n_runs)
    return float(lo / n_runs), float(hi / n_runs)


@dataclass(frozen=True)
class NeesReport:
    mean_nees: float
    bounds: tuple[float, float]
    n_runs: int
    dof: int
    sigma_analytic: np.ndarray
    sigma_empirical: np.ndarray
    shape_error: float

    alpha: float = 0.05

    @property
    def consistent(self) -> bool:
        return self.bounds[0] <= self.mean_nees <= self.bounds[1]

    def verdict(self) -> str:
        if self.consistent:
            return "consistent"
        return "overconfident" if self.mean_nees > self.bounds[1] else "conservative"

    def __str__(self) -> str:
        lo, hi = self.bounds
        t_a, r_a = self.sigma_analytic[:3] * 1e3, self.sigma_analytic[3:] / DEG
        t_e, r_e = self.sigma_empirical[:3] * 1e3, self.sigma_empirical[3:] / DEG
        return (
            f"NEES {self.mean_nees:.3f} over {self.n_runs} runs, "
            f"{100 * (1 - self.alpha):g}% interval [{lo:.3f}, {hi:.3f}] -> {self.verdict()}\n"
            f"  analytic  1-sigma  {t_a[0]:.3f} {t_a[1]:.3f} {t_a[2]:.3f} mm"
            f"   {r_a[0]:.4f} {r_a[1]:.4f} {r_a[2]:.4f} deg\n"
            f"  empirical 1-sigma  {t_e[0]:.3f} {t_e[1]:.3f} {t_e[2]:.3f} mm"
            f"   {r_e[0]:.4f} {r_e[1]:.4f} {r_e[2]:.4f} deg\n"
            f"  shape error {self.shape_error:.3f}"
        )


def validate(
    trial: Callable[[np.random.Generator], tuple[np.ndarray, np.ndarray]],
    truth: np.ndarray,
    n_runs: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
) -> NeesReport:
    """trial(rng) runs one noisy calibration, returns (X_hat, cov)"""
    truth = se3.assert_se3(np.asarray(truth, dtype=float), name="truth")
    rng = np.random.default_rng(seed)
    errors, quad = [], []
    for _ in range(n_runs):
        X_hat, cov = trial(rng)
        xi = se3.log_se3(se3.inverse(truth) @ np.asarray(X_hat, dtype=float))
        errors.append(xi)
        quad.append(float(xi @ np.linalg.solve(np.asarray(cov, dtype=float), xi)))
        last = cov
    errors = np.asarray(errors)
    emp = np.cov(errors.T)
    last = np.asarray(last, dtype=float)
    return NeesReport(
        mean_nees=float(np.mean(quad)),
        bounds=nees_bounds(n_runs, 6, alpha),
        n_runs=n_runs,
        dof=6,
        sigma_analytic=np.sqrt(np.clip(np.diag(last), 0.0, None)),
        sigma_empirical=np.sqrt(np.clip(np.diag(emp), 0.0, None)),
        shape_error=float(np.linalg.norm(last - emp) / np.linalg.norm(emp)),
        alpha=alpha,
    )
