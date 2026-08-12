from __future__ import annotations

import itertools
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from . import se3

__all__ = ["Mount", "PoseSet", "MotionSet", "MOUNTS"]

Mount = Literal["eye_in_hand", "eye_to_hand"]
MOUNTS: tuple[Mount, ...] = ("eye_in_hand", "eye_to_hand")

Pairing = Literal["consecutive", "all", "chain"]


def _as_stack(x: np.ndarray, name: str) -> np.ndarray:
    x = np.array(x, dtype=float, copy=True)
    if x.ndim == 2:
        x = x[None]
    if x.ndim != 3 or x.shape[1:] != (4, 4):
        raise ValueError(f"{name}: expected (N, 4, 4), got {x.shape}")
    return se3.assert_se3(x, name=name)


@dataclass(frozen=True)
class PoseSet:
    """A[i] X = Z B[i], where B is cam_T_target, inverted for eye_in_hand

    cam_T_target is what OpenCV calls target2cam. Lengths in metres
    """

    base_T_gripper: np.ndarray
    cam_T_target: np.ndarray
    mount: Mount | None = None
    timestamps: np.ndarray | None = None
    labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        a = _as_stack(self.base_T_gripper, "base_T_gripper")
        b = _as_stack(self.cam_T_target, "cam_T_target")
        if len(a) != len(b):
            raise ValueError(
                f"pose count mismatch: {len(a)} robot poses, {len(b)} camera poses. "
                "They must be the same length and in the same order."
            )
        if len(a) < 2:
            raise ValueError("a pose set needs at least 2 shots to constrain anything")
        if self.mount is None:
            raise ValueError(
                "PoseSet needs mount=. eye_in_hand is a camera bolted to the gripper with the "
                "target fixed in the workcell; eye_to_hand is a camera fixed in the workcell "
                "with the target carried by the gripper. They solve for different physical "
                "transforms, so there is no safe default - the wrong one returns a confident "
                "answer to the other question and nothing downstream can tell."
            )
        if self.mount not in MOUNTS:
            raise ValueError(f"mount must be one of {MOUNTS}, got {self.mount!r}")
        object.__setattr__(self, "base_T_gripper", a)
        object.__setattr__(self, "cam_T_target", b)
        if self.timestamps is not None:
            ts = np.asarray(self.timestamps, dtype=float).ravel()
            if len(ts) != len(a):
                raise ValueError(f"timestamps: expected {len(a)} values, got {len(ts)}")
            object.__setattr__(self, "timestamps", ts)
        if self.labels is not None:
            lab = tuple(str(s) for s in self.labels)
            if len(lab) != len(a):
                raise ValueError(f"labels: expected {len(a)} entries, got {len(lab)}")
            object.__setattr__(self, "labels", lab)

    def __len__(self) -> int:
        return len(self.base_T_gripper)

    @property
    def A(self) -> np.ndarray:
        return self.base_T_gripper

    @property
    def B(self) -> np.ndarray:
        if self.mount == "eye_in_hand":
            return se3.inverse(self.cam_T_target)
        return self.cam_T_target

    def describe_unknowns(self) -> tuple[str, str]:
        if self.mount == "eye_in_hand":
            return "gripper_T_cam", "base_T_target"
        return "gripper_T_target", "base_T_cam"

    def motions(self, pairing: Pairing = "all", max_pairs: int | None = None) -> MotionSet:
        n = len(self)
        if pairing == "consecutive":
            idx = [(i, i + 1) for i in range(n - 1)]
        elif pairing == "chain":
            idx = [(0, j) for j in range(1, n)]
        elif pairing == "all":
            idx = list(itertools.combinations(range(n), 2))
        else:
            raise ValueError(f"unknown pairing {pairing!r}")
        if max_pairs is not None and len(idx) > max_pairs:
            keep = np.linspace(0, len(idx) - 1, max_pairs).round().astype(int)
            idx = [idx[k] for k in np.unique(keep)]
        pairs = np.asarray(idx, dtype=int).reshape(-1, 2)
        A, B = self.A, self.B
        i, j = pairs[:, 0], pairs[:, 1]
        return MotionSet(
            A=se3.inverse(A[j]) @ A[i],
            B=se3.inverse(B[j]) @ B[i],
            pairs=pairs,
            source=self,
        )

    def subset(self, index) -> PoseSet:
        idx = np.arange(len(self))[index]
        return replace(
            self,
            base_T_gripper=self.base_T_gripper[idx],
            cam_T_target=self.cam_T_target[idx],
            timestamps=None if self.timestamps is None else self.timestamps[idx],
            labels=None if self.labels is None else tuple(self.labels[k] for k in idx),
        )

    def label(self, i: int) -> str:
        return self.labels[i] if self.labels is not None else f"#{i}"

    def __repr__(self) -> str:
        x, z = self.describe_unknowns()
        return f"PoseSet({len(self)} shots, mount={self.mount}, solving for {x} and {z})"


@dataclass(frozen=True)
class MotionSet:
    """A X = X B, pairs[k] holds the two shots of motion k"""

    A: np.ndarray
    B: np.ndarray
    pairs: np.ndarray
    source: PoseSet | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "A", _as_stack(self.A, "A"))
        object.__setattr__(self, "B", _as_stack(self.B, "B"))
        object.__setattr__(self, "pairs", np.asarray(self.pairs, dtype=int).reshape(-1, 2))
        if not (len(self.A) == len(self.B) == len(self.pairs)):
            raise ValueError(
                f"ragged motion set: {len(self.A)} A, {len(self.B)} B, {len(self.pairs)} pairs"
            )

    def __len__(self) -> int:
        return len(self.A)

    @property
    def screw_axes(self) -> np.ndarray:
        phi = se3.log_so3(se3.to_Rt(self.A)[0])
        n = np.linalg.norm(phi, axis=-1, keepdims=True)
        return np.divide(phi, n, out=np.zeros_like(phi), where=n > 1e-12)

    @property
    def angles(self) -> np.ndarray:
        return se3.rotation_angle(se3.to_Rt(self.A)[0])

    def subset(self, index) -> MotionSet:
        idx = np.arange(len(self))[index]
        return MotionSet(A=self.A[idx], B=self.B[idx], pairs=self.pairs[idx], source=self.source)

    def shot_count(self) -> int:
        return len(np.unique(self.pairs)) if len(self.pairs) else 0

    def __repr__(self) -> str:
        return f"MotionSet({len(self)} motions from {self.shot_count()} shots)"
