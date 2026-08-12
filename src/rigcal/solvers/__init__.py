from __future__ import annotations

from collections.abc import Callable

import numpy as np

from ..data import MotionSet, PoseSet
from ..result import Calibration
from .mle import (
    jacobian_axxb,
    jacobian_axzb,
    recover_Z,
    refine,
    residual_axxb,
    residual_axzb,
)

__all__ = [
    "refine",
    "recover_Z",
    "residual_axxb",
    "jacobian_axxb",
    "residual_axzb",
    "jacobian_axzb",
    "msac",
    "irls",
    "robust",
    "MOTION_SOLVERS",
    "POSE_SOLVERS",
    "register_motion_solver",
    "register_pose_solver",
    "list_methods",
    "solve",
]

MOTION_SOLVERS: dict[str, Callable[[MotionSet], np.ndarray]] = {}
POSE_SOLVERS: dict[str, Callable[[PoseSet], tuple[np.ndarray, np.ndarray]]] = {}


def register_motion_solver(name: str, fn: Callable[[MotionSet], np.ndarray]) -> None:
    MOTION_SOLVERS[name] = fn


def register_pose_solver(
    name: str, fn: Callable[[PoseSet], tuple[np.ndarray, np.ndarray]]
) -> None:
    POSE_SOLVERS[name] = fn


# down here because a solver module may call register_* on import
from . import robust  # noqa: E402
from .motion import SOLVERS as _MOTION  # noqa: E402
from .pose import SOLVERS as _POSE  # noqa: E402
from .robust import irls, msac  # noqa: E402

MOTION_SOLVERS.update(_MOTION)
POSE_SOLVERS.update(_POSE)


def list_methods() -> list[str]:
    return ["mle", "msac", *sorted(MOTION_SOLVERS), *sorted(POSE_SOLVERS)]


def _default_init(data: PoseSet | MotionSet):
    if isinstance(data, PoseSet):
        if "shah" in POSE_SOLVERS:
            return POSE_SOLVERS["shah"](data)
        motions = data.motions("all")
        X = MOTION_SOLVERS["park"](motions)
        return X, recover_Z(data, X)
    return MOTION_SOLVERS["park"](data)


def solve(
    poses: PoseSet,
    method: str = "mle",
    *,
    pairing: str = "all",
    refine_result: bool = True,
    **kw,
) -> Calibration:
    """method is "mle", "msac" if a shot might be bad, or a closed form from list_methods()

    kw goes on to refine() or msac(), most of all sigma=SensorNoise(...)
    """
    if not isinstance(poses, PoseSet):
        raise TypeError(f"solve() takes a PoseSet, got {type(poses).__name__}")

    if method == "mle":
        X, Z = _default_init(poses)
        return refine(poses, X, Z, **kw)

    if method == "msac":
        return _relabel(msac(poses, **kw).calibration, "msac")

    if method in POSE_SOLVERS:
        X, Z = POSE_SOLVERS[method](poses)
        if not refine_result:
            return Calibration(
                X=X, Z=Z, mount=poses.mount, method=method, n_shots=len(poses)
            )
        out = refine(poses, X, Z, **kw)
        return _relabel(out, f"{method}+mle")

    if method in MOTION_SOLVERS:
        motions = poses.motions(pairing)
        X = MOTION_SOLVERS[method](motions)
        Z = recover_Z(poses, X)
        if not refine_result:
            return Calibration(
                X=X,
                Z=Z,
                mount=poses.mount,
                method=method,
                n_shots=len(poses),
                n_motions=len(motions),
            )
        out = refine(poses, X, Z, **kw)
        return _relabel(out, f"{method}+mle")

    raise ValueError(f"unknown method {method!r}; available: {list_methods()}")


def _relabel(cal: Calibration, method: str) -> Calibration:
    from dataclasses import replace

    return replace(cal, method=method)
