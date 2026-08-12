from __future__ import annotations

from typing import Literal

import numpy as np
from scipy.stats import chi2

from .. import se3
from ..data import MotionSet, PoseSet
from ..result import Calibration
from ..uncertainty import (
    SensorNoise,
    motion_residual_blocks,
    residual_covariance,
    sandwich_covariance,
)

__all__ = [
    "residual_axxb",
    "jacobian_axxb",
    "residual_axzb",
    "jacobian_axzb",
    "refine",
    "recover_Z",
]

Loss = Literal["l2", "huber", "cauchy"]


def residual_axxb(X: np.ndarray, motions: MotionSet) -> np.ndarray:
    Xi = se3.inverse(X)
    return se3.log_se3(Xi @ se3.inverse(motions.A) @ X @ motions.B)


def jacobian_axxb(X: np.ndarray, motions: MotionSet) -> np.ndarray:
    r = residual_axxb(X, motions)
    E_inv = se3.exp_se3(-r)
    return se3.inv_right_jacobian(r) @ (se3.adjoint(se3.inverse(motions.B)) - se3.adjoint(E_inv))


def residual_axzb(X: np.ndarray, Z: np.ndarray, poses: PoseSet) -> np.ndarray:
    return se3.log_se3(se3.inverse(Z @ poses.B) @ (poses.A @ X))


def jacobian_axzb(
    X: np.ndarray, Z: np.ndarray, poses: PoseSet
) -> tuple[np.ndarray, np.ndarray]:
    r = residual_axzb(X, Z, poses)
    Jr_inv = se3.inv_right_jacobian(r)
    AX = poses.A @ X
    return Jr_inv, -Jr_inv @ se3.adjoint(se3.inverse(AX) @ Z)


def _omega(sigma, m: int) -> np.ndarray:
    if sigma is None:
        return np.broadcast_to(np.eye(6), (m, 6, 6)).copy()
    if isinstance(sigma, SensorNoise):
        raise TypeError("SensorNoise is handled by _sensor_omega, not here")
    sigma = np.asarray(sigma, dtype=float)
    if sigma.shape == (2,):
        var = np.concatenate([np.full(3, sigma[0] ** 2), np.full(3, sigma[1] ** 2)])
        return np.broadcast_to(np.diag(1.0 / var), (m, 6, 6)).copy()
    if sigma.shape == (6, 6):
        return np.broadcast_to(np.linalg.inv(sigma), (m, 6, 6)).copy()
    if sigma.shape == (m, 6, 6):
        return np.linalg.inv(sigma)
    raise ValueError(
        f"sigma must be (2,) as (trans_m, rot_rad), (6, 6), or ({m}, 6, 6); got {sigma.shape}"
    )


def _strobl_weights(r: np.ndarray) -> np.ndarray:
    var_t = max(np.mean(np.sum(r[:, :3] ** 2, axis=1)) / 3.0, 1e-24)
    var_r = max(np.mean(np.sum(r[:, 3:] ** 2, axis=1)) / 3.0, 1e-24)
    var = np.concatenate([np.full(3, var_t), np.full(3, var_r)])
    return np.broadcast_to(np.diag(1.0 / var), (len(r), 6, 6)).copy()


def _robust_scale(r: np.ndarray, omega: np.ndarray, loss: Loss, scale: float) -> np.ndarray:
    if loss == "l2":
        return np.ones(len(r))
    d = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", r, omega, r), 0.0))
    if loss == "huber":
        return np.where(d <= scale, 1.0, scale / np.maximum(d, 1e-300))
    if loss == "cauchy":
        return 1.0 / (1.0 + (d / scale) ** 2)
    raise ValueError(f"unknown loss {loss!r}, expected 'l2', 'huber' or 'cauchy'")


def refine(
    data: PoseSet | MotionSet,
    X0: np.ndarray,
    Z0: np.ndarray | None = None,
    *,
    sigma=None,
    auto_weight: bool = True,
    loss: Loss = "l2",
    loss_scale: float = 2.5,
    max_iter: int = 100,
    tol: float = 1e-13,
    damping: float = 1e-9,
) -> Calibration:
    """X and Z from a PoseSet, only X from a MotionSet"""
    joint = isinstance(data, PoseSet)
    if joint and Z0 is None:
        raise ValueError("refining AX=ZB needs an initial Z0; use recover_Z() to get one")
    if not joint and not isinstance(data, MotionSet):
        raise TypeError(f"expected a PoseSet or a MotionSet, got {type(data).__name__}")

    X = se3.assert_se3(np.asarray(X0, float), name="X0").copy()
    Z = None if Z0 is None else se3.assert_se3(np.asarray(Z0, float), name="Z0").copy()
    dof = 12 if joint else 6
    n = len(data)
    sensor = sigma if isinstance(sigma, SensorNoise) else None
    if sensor is not None:
        auto_weight = False
        if not joint and data.source is None:
            raise ValueError(
                "a SensorNoise weight needs the shots the motions came from; build the "
                "MotionSet with PoseSet.motions() rather than by hand"
            )
    omega0 = None if sensor is not None else _omega(sigma, n)

    def evaluate(X, Z):
        if joint:
            r = residual_axzb(X, Z, data)
            jx, jz = jacobian_axzb(X, Z, data)
            return r, np.concatenate([jx, jz], axis=2)
        r = residual_axxb(X, data)
        return r, jacobian_axxb(X, data)

    def weights(X, r):
        if sensor is not None:
            return np.linalg.inv(_sensor_covariance(data, X, sensor, joint))
        return _strobl_weights(r) if auto_weight else omega0

    def objective(r: np.ndarray, omega: np.ndarray) -> float:
        return _profile_cost(r) if auto_weight else _cost(r, omega, loss, loss_scale)

    r, J = evaluate(X, Z)
    omega = weights(X, r)
    obj = objective(r, omega)
    lam = damping
    iterations = 0
    converged = False

    while iterations < max_iter:
        iterations += 1
        w = _robust_scale(r, omega, loss, loss_scale)
        W = omega * w[:, None, None]
        H = np.einsum("nki,nkl,nlj->ij", J, W, J)
        g = np.einsum("nki,nkl,nl->i", J, W, r)
        H += lam * np.diag(np.maximum(np.diag(H), 1e-12))
        try:
            step = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break

        Xn = X @ se3.exp_se3(step[:6])
        Zn = None if not joint else Z @ se3.exp_se3(step[6:])
        rn, Jn = evaluate(Xn, Zn)

        # old weights on both sides, or this compares two different costs
        if _cost(rn, omega, loss, loss_scale) <= _cost(r, omega, loss, loss_scale):
            X, Z, r, J = Xn, Zn, rn, Jn
            omega = weights(X, r)
            lam = max(lam * 0.3, damping)
            obj_n = objective(r, omega)
            if np.max(np.abs(step)) < tol or abs(obj - obj_n) <= tol * max(abs(obj), 1e-30):
                obj = obj_n
                converged = True
                break
            obj = obj_n
        else:
            lam *= 10.0
            if lam > 1e12:
                break

    w = _robust_scale(r, omega, loss, loss_scale)
    W = omega * w[:, None, None]
    H = np.einsum("nki,nkl,nlj->ij", J, W, J)
    cov = _safe_inverse(H)

    marginal = np.linalg.inv(omega)
    chi2_stat = float(np.einsum("ni,nij,nj->", r, omega, r))
    residual_dof = max(6 * n - dof, 1)
    info = {
        "objective": float(obj),
        "final_lambda": float(lam),
        # diagonal of Sigma, 1 / diag(Omega) reads too tight
        "sigma_trans_m": float(np.sqrt(np.mean(marginal[:, 0, 0]))),
        "sigma_rot_rad": float(np.sqrt(np.mean(marginal[:, 3, 3]))),
        "chi2": chi2_stat,
        "chi2_dof": residual_dof,
        "robust_weights": w,
        "weighting": "sensor" if sensor is not None else ("strobl" if auto_weight else "fixed"),
    }
    if sensor is not None and not joint and cov is not None:
        from ..uncertainty import motion_residual_covariance

        S = motion_residual_covariance(data.source, data, X, sensor)
        cov = sandwich_covariance(J, W, S)
        info["naive_cov"] = _safe_inverse(np.einsum("nki,nkl,nlj->ij", J, W, J))
    warn = []
    if not converged:
        warn.append(f"gauss-newton stopped after {iterations} iterations without converging")
    if cov is None:
        warn.append(
            "the information matrix is rank deficient, so there is no covariance: some degree "
            "of freedom is not determined by this data. Run rigcal.diagnostics.observability() "
            "to see which one."
        )
    if auto_weight:
        warn.append(
            "weights were estimated from the residuals themselves (Strobl's fixed point); they "
            "will absorb a systematic bias as if it were noise. Pass a SensorNoise to avoid it."
        )
    elif sensor is None:
        warn.append(
            "weights were passed through without being transported into the residual frame, so "
            "the covariance is optimistic. Pass a SensorNoise instead."
        )
    if not auto_weight and chi2_stat > chi2.ppf(0.999, residual_dof):
        warn.append(
            f"the residuals are {np.sqrt(chi2_stat / residual_dof):.1f}x larger than the sigma "
            f"you passed can explain (chi2/dof = {chi2_stat / residual_dof:.1f}, one-in-a-"
            "thousand cut). The fit converged, so this is not a solver failure: either the noise "
            "model understates your sensors, or a shot is wrong. Check the mount flag first, then "
            "the shot ordering, then run rigcal.solvers.robust.msac() to find the shot."
        )

    return Calibration(
        X=X,
        Z=Z,
        warnings=tuple(warn),
        mount=data.source.mount if isinstance(data, MotionSet) else data.mount,
        method="mle" if loss == "l2" else f"mle+{loss}",
        n_shots=len(data.source) if isinstance(data, MotionSet) else n,
        n_motions=0 if joint else n,
        cov=None if cov is None else cov[:6, :6],
        cov_Z=None if (cov is None or dof == 6) else cov[6:, 6:],
        cov_XZ=None if (cov is None or dof == 6) else cov[:6, 6:],
        residuals=r,
        converged=converged,
        iterations=iterations,
        info=info,
    )


def _sensor_covariance(data, X, sensor: SensorNoise, joint: bool) -> np.ndarray:
    if joint:
        return residual_covariance(data, X, sensor)
    return motion_residual_blocks(data.source, data, X, sensor)


def _profile_cost(r: np.ndarray) -> float:
    # the quadratic cost is always 6n under Strobl's weights
    n = len(r)
    var_t = max(np.mean(np.sum(r[:, :3] ** 2, axis=1)) / 3.0, 1e-300)
    var_r = max(np.mean(np.sum(r[:, 3:] ** 2, axis=1)) / 3.0, 1e-300)
    return 3.0 * n * (np.log(var_t) + np.log(var_r))


def _cost(r: np.ndarray, omega: np.ndarray, loss: Loss, scale: float) -> float:
    d2 = np.einsum("ni,nij,nj->n", r, omega, r)
    if loss == "l2":
        return float(np.sum(d2))
    d = np.sqrt(np.maximum(d2, 0.0))
    if loss == "huber":
        return float(np.sum(np.where(d <= scale, d2, scale * (2.0 * d - scale))))
    return float(np.sum(scale**2 * np.log1p(d2 / scale**2)))


def _safe_inverse(H: np.ndarray) -> np.ndarray | None:
    s = np.linalg.svd(H, compute_uv=False)
    if s[0] <= 0 or s[-1] / s[0] < 1e-14:
        return None
    return np.linalg.inv(H)


def recover_Z(poses: PoseSet, X: np.ndarray) -> np.ndarray:
    X = se3.assert_se3(np.asarray(X, float), name="X")
    return se3.mean(poses.A @ X @ se3.inverse(poses.B))
