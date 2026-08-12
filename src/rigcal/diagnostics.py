from __future__ import annotations

import textwrap
from dataclasses import dataclass, field

import numpy as np

from . import se3
from .data import MotionSet, PoseSet
from .uncertainty import SensorNoise, shot_covariance

__all__ = [
    "Observability",
    "Degeneracy",
    "observability",
    "screw_congruence",
    "congruence_expectation",
    "congruence_ratio",
    "axis_spread",
    "rotation_angles",
    "screw_pitch",
    "pitch_defined",
    "degeneracies",
    "report",
    "MIN_ANGLE_RAD",
    "WEAK_ANGLE_RAD",
    "NEAR_PI_RAD",
    "MIN_AXIS_SPREAD",
    "COND_WARN",
    "RANK_TOL",
    "CONGRUENCE_RATIO",
]

DEG = np.pi / 180.0

_TINY = 1e-12
_PURE = 1e-3
_ALIGNED = 0.05
_FAR_AXIS = 20.0
_COND_COLLAPSE = 300.0
_WRAP = 96

MIN_ANGLE_RAD = 5.0 * DEG
"""At 4.8 deg the translation error is 14x its floor"""

WEAK_ANGLE_RAD = 30.0 * DEG
"""2x the floor just below this, HALCON also asks for 30"""

NEAR_PI_RAD = 0.5 * DEG
"""Noise flips the axis sign this close to pi, raise it for a worse camera"""

MIN_AXIS_SPREAD = 0.10
"""A cone of about 10 deg half angle"""

COND_WARN = 20.0

RANK_TOL = 1e-9
"""Degenerate sets give 4e-16, the worst observable one 8e-4"""

CONGRUENCE_RATIO = 4.0
"""The worst of 6400 clean sessions gave 2.75, the weakest broken one 13.3"""


def _axes_angles(T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    phi = se3.log_so3(se3.to_Rt(T)[0])
    theta = np.linalg.norm(phi, axis=-1)
    n = np.divide(phi, theta[..., None], out=np.zeros_like(phi), where=theta[..., None] > _TINY)
    return n, theta


def rotation_angles(motions: MotionSet) -> np.ndarray:
    return _axes_angles(motions.A)[1]


def screw_pitch(T: np.ndarray) -> np.ndarray:
    """Translation along the screw axis, metres"""
    n, _ = _axes_angles(T)
    return np.sum(n * se3.to_Rt(T)[1], axis=-1)


def pitch_defined(motions: MotionSet) -> np.ndarray:
    _, th_a = _axes_angles(motions.A)
    _, th_b = _axes_angles(motions.B)
    return np.minimum(th_a, th_b) > MIN_ANGLE_RAD


def screw_congruence(motions: MotionSet) -> np.ndarray:
    """Screw angle and pitch mismatch, rad and m. Zero for any X without noise"""
    _, th_a = _axes_angles(motions.A)
    _, th_b = _axes_angles(motions.B)
    d_a, d_b = screw_pitch(motions.A), screw_pitch(motions.B)
    ambiguous = (th_a > np.pi - NEAR_PI_RAD) | (th_b > np.pi - NEAR_PI_RAD)
    pitch = np.where(ambiguous, np.minimum(np.abs(d_a - d_b), np.abs(d_a + d_b)), np.abs(d_a - d_b))
    return np.stack([np.abs(th_a - th_b), pitch], axis=-1)


def congruence_expectation(motions: MotionSet, noise: SensorNoise | None = None) -> np.ndarray:
    poses = motions.source
    if poses is None:
        raise ValueError(
            "congruence_expectation() needs the shots the motions came from, and this "
            "MotionSet has source=None. Build it with poses.motions(), or compare the raw "
            "screw_congruence() residual yourself."
        )
    Sa, Sb = shot_covariance(poses, SensorNoise() if noise is None else noise)
    i, j = motions.pairs[:, 0], motions.pairs[:, 1]
    n_a, _ = _axes_angles(motions.A)
    n_b, _ = _axes_angles(motions.B)
    var = _angle_variance(Sa[i], Sa[j], motions.A, n_a) + _angle_variance(
        Sb[i], Sb[j], motions.B, n_b
    )
    return np.sqrt(var)


def _angle_variance(
    Si: np.ndarray, Sj: np.ndarray, motion: np.ndarray, axis: np.ndarray
) -> np.ndarray:
    # n^T Jr^-1(phi) = n^T, only noise along the axis counts
    Ad = se3.adjoint(se3.inverse(motion))
    C = Si + Ad @ Sj @ np.swapaxes(Ad, -1, -2)
    return np.einsum("mi,mij,mj->m", axis, C[:, 3:, 3:], axis)


def congruence_ratio(motions: MotionSet, noise: SensorNoise | None = None) -> float:
    measured = _rms(screw_congruence(motions)[:, 0])
    expected = _rms(congruence_expectation(motions, noise))
    if expected <= 0.0:
        return np.inf if measured > 0.0 else 0.0
    return float(measured / expected)


def axis_spread(motions: MotionSet) -> float:
    """0 parallel, 1 isotropic. Small motions count less, their axis is mostly noise"""
    n, theta = _axes_angles(motions.A)
    w = np.sin(0.5 * theta)
    scatter = (n * w[:, None]).T @ n
    trace = float(np.trace(scatter))
    if trace <= _TINY:
        return 0.0
    top = float(np.linalg.eigvalsh(scatter)[-1])
    return float(np.clip(1.5 * (1.0 - top / trace), 0.0, 1.0))


@dataclass(frozen=True, eq=False)
class Observability:
    """unobservable rows are [rho, phi] twists in the child frame of X"""

    singular_values: np.ndarray
    rank: int
    condition: float
    unobservable: np.ndarray
    verdict: str
    length_scale: float
    weakest: np.ndarray = field(repr=False)
    x_name: str = "X"
    frame: str = "the child"
    shared_axis: np.ndarray | None = field(default=None, repr=False)
    spread: float = 0.0
    median_angle: float = 0.0

    @property
    def nullity(self) -> int:
        return 6 - self.rank

    def explain(self) -> str:
        scale = f"(condition {self.condition:.3g} at a length scale of {self.length_scale:.3f} m)"
        if self.rank == 6:
            head = f"all six degrees of freedom of {self.x_name} are observable {scale}"
            if self.verdict == "well posed":
                return head + "."
            lines = [f"{head}, but the weakest of them is barely constrained:"]
            lines.append(
                "  - " + _describe(self.weakest, self.x_name, self.frame, self.length_scale)
            )
            lines.append(self._cost())
        else:
            lines = [
                f"{self.nullity} of the 6 degrees of freedom of {self.x_name} "
                f"{'is' if self.nullity == 1 else 'are'} unobservable. Every X in that family "
                f"fits the motions exactly as well as any other, so a solver will return one of "
                f"them without complaint:"
            ]
            lines += [f"  - {text}" for text in self._directions()]
        lines.append(self._remedy())
        return "\n".join(lines)

    def _cost(self) -> str:
        if self.condition > _COND_COLLAPSE:
            return (
                "The smallest singular value is at the noise floor of any real camera, so treat "
                "this as rank deficient rather than merely bad: a set at condition 1222 measured "
                "2.1 m of translation error where the linear trend predicted 110 mm."
            )
        return (
            f"Measured trend on sets like this, at 0.05 deg / 0.5 mm camera noise: about "
            f"{0.09 * self.condition:.1f} mm of translation error against a 0.4 mm floor. "
            f"Small-angle sets came out 2.6x worse than the trend."
        )

    def _directions(self) -> list[str]:
        basis = self.unobservable
        rot = basis[:, 3:]
        _, s, vt = np.linalg.svd(rot.T)
        r = int(np.count_nonzero(s > _PURE))
        pure = vt[r:] @ basis
        mixed = vt[:r] @ basis

        out = []
        if len(pure) == 3:
            out.append(
                f"the whole translation of {self.x_name} - all three axes, "
                f"nothing constrains where it sits"
            )
        elif len(pure) == 2:
            u, v = _unit(pure[0][:3]), _unit(pure[1][:3])
            out.append(
                f"the translation of {self.x_name} anywhere in the plane spanned by "
                f"{_vec(u)} and {_vec(v)}, expressed in {self.frame} frame"
            )
        elif len(pure) == 1:
            u = _unit(pure[0][:3])
            out.append(
                f"the translation of {self.x_name} along {_vec(u)}"
                f"{self._axis_note(u)}, expressed in {self.frame} frame"
            )
        for xi in mixed:
            out.append(_describe(xi, self.x_name, self.frame, self.length_scale))
        return out

    def _axis_note(self, u: np.ndarray) -> str:
        if self.shared_axis is None:
            return ""
        if np.linalg.norm(np.cross(u, self.shared_axis)) < _ALIGNED:
            return " (the shared rotation axis)"
        return ""

    def _remedy(self) -> str:
        if self.median_angle < MIN_ANGLE_RAD:
            return (
                f"The motions barely rotate (median {np.degrees(self.median_angle):.2f} deg), "
                f"which is the cause. Rotating the wrist is what constrains a mount offset; "
                f"add motions of at least {np.degrees(WEAK_ANGLE_RAD):.0f} deg."
            )
        if self.spread < MIN_AXIS_SPREAD:
            return (
                f"The rotation axes are near parallel (spread {self.spread:.3f}), which is the "
                f"cause. Add one motion that rotates about a different axis - two non-parallel "
                f"axes is the whole requirement, and axes inside a cone of 8 deg already "
                f"measured within 2.8x of the noise floor. Adding pure translations does not "
                f"help: a translation along the shared axis commutes with them too."
            )
        return (
            "Add motions with larger rotations about axes further apart, and re-run this "
            "check before solving."
        )

    def __str__(self) -> str:
        sv = "  ".join(f"{v:.4g}" for v in self.singular_values)
        cond = "inf" if not np.isfinite(self.condition) else f"{self.condition:.4g}"
        return (
            f"observability (length scale {self.length_scale:.3f} m)\n"
            f"  singular values   {sv}\n"
            f"  rank {self.rank} of 6       condition {cond}\n"
            f"  verdict           {self.verdict}\n"
            + _wrap(self.explain(), "  ")
        )


def observability(
    motions: MotionSet,
    length_scale: float | None = None,
    rank_tol: float = RANK_TOL,
    cond_warn: float = COND_WARN,
) -> Observability:
    """Null space of Ad(B^-1) - I, the Jacobian at the optimum. length_scale is in m per rad"""
    if isinstance(motions, PoseSet):
        raise TypeError(
            "observability() takes a MotionSet, not a PoseSet. Call poses.motions() first, "
            "or use report(poses) for the whole write-up."
        )
    if len(motions) == 0:
        raise ValueError("observability() needs at least one motion; this MotionSet is empty")

    L = _length_scale(motions) if length_scale is None else float(length_scale)
    if not L > 0.0:
        raise ValueError(f"length_scale must be positive, got {length_scale!r}")

    N = se3.adjoint(se3.inverse(motions.B)) - np.eye(6)
    scale = np.concatenate([np.full(3, 1.0 / L), np.ones(3)])
    M = (N * scale[:, None] / scale).reshape(-1, 6)
    # thin, the full U takes 2.7 GiB at 80 shots
    _, sv, vt = np.linalg.svd(M, full_matrices=False)

    rank = int(np.count_nonzero(sv > rank_tol * sv[0])) if sv[0] > 0.0 else 0
    condition = float(sv[0] / sv[-1]) if rank == 6 else np.inf
    verdict = (
        "rank deficient"
        if rank < 6
        else ("ill conditioned" if condition > cond_warn else "well posed")
    )

    physical = vt * np.concatenate([np.full(3, L), np.ones(3)])
    axes, angles = _axes_angles(motions.B)
    rotating = angles > MIN_ANGLE_RAD

    return Observability(
        singular_values=sv,
        rank=rank,
        condition=condition,
        unobservable=physical[rank:],
        verdict=verdict,
        length_scale=L,
        weakest=physical[-1],
        x_name=_x_name(motions),
        frame=_child_frame(motions),
        shared_axis=_dominant_axis(axes[rotating], angles[rotating]),
        spread=axis_spread(motions),
        median_angle=float(np.median(rotation_angles(motions))),
    )


def _length_scale(motions: MotionSet) -> float:
    t = np.linalg.norm(se3.to_Rt(motions.B)[1], axis=-1)
    med = float(np.median(t))
    return med if med > _TINY else 1.0


def _dominant_axis(axes: np.ndarray, angles: np.ndarray) -> np.ndarray | None:
    if len(axes) == 0:
        return None
    w = np.sin(0.5 * angles)
    scatter = (axes * w[:, None]).T @ axes
    v = np.linalg.eigh(scatter)[1][:, -1]
    return _unit(v)


def _x_name(motions: MotionSet) -> str:
    return motions.source.describe_unknowns()[0] if motions.source is not None else "X"


def _child_frame(motions: MotionSet) -> str:
    name = _x_name(motions)
    return name.split("_T_")[-1] if "_T_" in name else "the child"


def _unit(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    if n <= _TINY:
        return np.zeros(3)
    v = v / n
    return -v if v[np.argmax(np.abs(v))] < 0.0 else v


def _vec(v: np.ndarray) -> str:
    return "[" + ", ".join(f"{0.0 if abs(x) < 5e-4 else x: .3f}" for x in v) + "]"


def _wrap(text: str, indent: str) -> str:
    out = []
    for line in text.splitlines():
        body = line.lstrip()
        lead = indent + " " * (len(line) - len(body))
        hang = lead + " " * (2 if body.startswith("- ") else 3 if body.startswith("-> ") else 0)
        out.append(textwrap.fill(body, _WRAP, initial_indent=lead, subsequent_indent=hang))
    return "\n".join(out)


def _describe(xi: np.ndarray, x_name: str, frame: str, length_scale: float) -> str:
    rho, phi = xi[:3], xi[3:]
    scaled = np.concatenate([rho / length_scale, phi])
    scaled = scaled / max(float(np.linalg.norm(scaled)), _TINY)
    if np.linalg.norm(scaled[3:]) < _PURE:
        return f"the translation of {x_name} along {_vec(_unit(rho))}, in {frame} frame"
    if np.linalg.norm(scaled[:3]) < _PURE:
        return f"the rotation of {x_name} about {_vec(_unit(phi))}, in {frame} frame"

    n2 = float(phi @ phi)
    point = np.cross(phi, rho) / n2
    if np.linalg.norm(point) > _FAR_AXIS * length_scale:
        ratio = float(np.linalg.norm(rho) / np.sqrt(n2))
        return (
            f"a translation of {x_name} along {_vec(_unit(rho))} together with a rotation about "
            f"{_vec(_unit(phi))}, in the ratio {ratio * DEG * 1e3:.1f} mm per degree, "
            f"in {frame} frame"
        )
    return (
        f"a screw motion of {x_name} about the line through {_vec(point)} m in direction "
        f"{_vec(_unit(phi))}, {float(phi @ rho) / n2:+.4f} m of translation per radian, "
        f"in {frame} frame"
    )


@dataclass(frozen=True)
class Degeneracy:
    name: str
    severity: str
    detail: str
    remedy: str

    def __str__(self) -> str:
        return f"[{self.severity}] {self.name}: {self.detail}\n    -> {self.remedy}"


def degeneracies(motions: MotionSet, noise: SensorNoise | None = None) -> tuple[Degeneracy, ...]:
    angles = rotation_angles(motions)
    spread = axis_spread(motions)
    small = angles < MIN_ANGLE_RAD
    near_pi = angles > np.pi - NEAR_PI_RAD
    found: list[Degeneracy] = []

    if np.all(small):
        found.append(
            Degeneracy(
                "no_rotation",
                "severe",
                f"all {len(angles)} motions rotate by less than "
                f"{np.degrees(MIN_ANGLE_RAD):.0f} deg (max "
                f"{np.degrees(angles.max()):.3f} deg)",
                "Rotation is what constrains the mount offset. A gantry that only translates "
                "determines the rotation of X and nothing of its translation, whatever the "
                "solver reports.",
            )
        )
    elif np.any(small):
        found.append(
            Degeneracy(
                "small_rotations",
                "warning",
                f"{int(small.sum())} of {len(angles)} motions rotate by less than "
                f"{np.degrees(MIN_ANGLE_RAD):.0f} deg",
                "Drop them or take more separated shots; error goes as 1/theta, so these rows "
                "add noise faster than they add information.",
            )
        )

    if spread < MIN_AXIS_SPREAD:
        found.insert(
            0,
            Degeneracy(
                "parallel_axes",
                "severe" if spread < 1e-3 else "warning",
                f"axis spread {spread:.4f} is below {MIN_AXIS_SPREAD:.2f}; the rotation axes "
                f"are near parallel",
                "Add a motion about a different axis. Two non-parallel axes is the entire "
                "requirement, and pure translations do not substitute for one.",
            ),
        )

    median = float(np.median(angles))
    if median < WEAK_ANGLE_RAD and not np.all(small):
        found.append(
            Degeneracy(
                "weak_rotation",
                "warning",
                f"median motion angle {np.degrees(median):.1f} deg is below "
                f"{np.degrees(WEAK_ANGLE_RAD):.0f} deg",
                "Usable but lossy: measured 3.5x the translation error of a 120 deg set at the "
                "same noise. Rotate further between shots.",
            )
        )

    if np.any(near_pi):
        found.append(
            Degeneracy(
                "half_turn_rotations",
                "warning",
                f"{int(near_pi.sum())} of {len(angles)} motions are within "
                f"{np.degrees(NEAR_PI_RAD):.1f} deg of a half turn, where the screw axis sign "
                f"is not decidable",
                "Harmless for a simultaneous solver and good for conditioning, but the pitch "
                "congruence test and any dual-quaternion method need the sign fixed first.",
            )
        )

    if motions.source is not None:
        ratio = congruence_ratio(motions, noise)
        if ratio > CONGRUENCE_RATIO:
            found.insert(0, _incongruent(motions, ratio, noise))

    order = {"severe": 0, "warning": 1}
    return tuple(sorted(found, key=lambda d: order[d.severity]))


def _incongruent(motions: MotionSet, ratio: float, noise: SensorNoise | None) -> Degeneracy:
    congruence = screw_congruence(motions)
    worst = int(np.argmax(congruence[:, 0]))
    poses = motions.source
    i, j = motions.pairs[worst]
    n = noise if noise is not None else SensorNoise()
    return Degeneracy(
        "screw_incongruent",
        "severe",
        f"the screw angles of the two pose streams disagree {ratio:.1f}x more than "
        f"{n.cam_rot_deg:g} deg / {n.cam_trans_mm:g} mm of camera noise accounts for "
        f"(rms {np.degrees(_rms(congruence[:, 0])):.4f} deg against an expected "
        f"{np.degrees(_rms(congruence_expectation(motions, noise))):.4f}); worst is motion "
        f"{worst}, shots {poses.label(i)} and {poses.label(j)}",
        "A valid pair rotates through the same angle on both sides whatever X is, so this is "
        "not a conditioning problem and no solver will fix it. Look for shots that are out of "
        "order, a dropped frame that shifted one stream against the other, or a flipped planar "
        "pose. If the data really is that noisy, say so with a matching SensorNoise and the "
        "check goes quiet.",
    )


def report(poses: PoseSet, pairing: str = "all", noise: SensorNoise | None = None) -> str:
    if not isinstance(poses, PoseSet):
        raise TypeError(
            f"report() takes a PoseSet, got {type(poses).__name__}. For a MotionSet call "
            "observability() and degeneracies() directly."
        )
    motions = poses.motions(pairing)
    x_name, z_name = poses.describe_unknowns()
    angles = np.degrees(rotation_angles(motions))
    congruence = screw_congruence(motions)
    obs = observability(motions)
    expected = _rms(congruence_expectation(motions, noise))

    worst = int(np.argmax(congruence[:, 0]))
    i, j = motions.pairs[worst]

    usable = pitch_defined(motions)
    if usable.any():
        pitch = congruence[usable, 1]
        seen = "" if usable.all() else f"   ({int(usable.sum())} of {len(motions)} motions)"
        pitch_line = (
            f"                    pitch  rms {_rms(pitch) * 1e3:.4f} mm"
            f"   max {pitch.max() * 1e3:.4f} mm{seen}"
        )
    else:
        pitch_line = (
            f"                    pitch  n/a   (no motion turns more than "
            f"{np.degrees(MIN_ANGLE_RAD):.0f} deg, so there is no screw axis to project onto)"
        )

    lines = [
        f"rigcal diagnostics: {len(poses)} shots, {poses.mount}, solving for {x_name} "
        f"and {z_name}",
        f"{len(motions)} motions ({pairing} pairing)",
        "",
        f"rotation angles     min {angles.min():.1f} deg   median {np.median(angles):.1f} deg"
        f"   max {angles.max():.1f} deg",
        f"axis spread         {axis_spread(motions):.3f}   (0 all parallel, 1 isotropic)",
        f"screw congruence    angle  rms {np.degrees(_rms(congruence[:, 0])):.4f} deg"
        f"   max {np.degrees(congruence[:, 0].max()):.4f} deg",
        f"                    angle  expected rms {np.degrees(expected):.4f} deg"
        f"   ({_ratio_text(_rms(congruence[:, 0]), expected)})",
        pitch_line,
        f"                    worst angle is motion {worst}, shots {poses.label(i)} and "
        f"{poses.label(j)}",
        "",
        str(obs),
        "",
    ]

    flags = degeneracies(motions, noise)
    if not flags:
        lines.append("degeneracies        none of the cheap checks fired")
    else:
        lines.append("degeneracies")
        for d in flags:
            lines.append(_wrap(str(d), "  "))
    return "\n".join(lines)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x))))


def _ratio_text(measured: float, expected: float) -> str:
    if expected <= 0.0:
        return "no noise stated, so there is nothing to compare against"
    ratio = measured / expected
    verdict = "consistent" if ratio <= CONGRUENCE_RATIO else "NOT consistent with that noise"
    return f"{ratio:.2f}x, {verdict}"
