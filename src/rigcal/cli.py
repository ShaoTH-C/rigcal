from __future__ import annotations

import argparse
import json
import sys
import textwrap
import warnings
from pathlib import Path

import numpy as np

from . import __version__, diagnostics, io, planning, se3, sim
from .data import MOUNTS, PoseSet
from .solvers import MOTION_SOLVERS, POSE_SOLVERS, list_methods, solve
from .uncertainty import SensorNoise

__all__ = ["main"]

OK, WARNED, USAGE = 0, 1, 2

DEG = np.pi / 180.0
PAIRINGS = ("all", "consecutive", "chain")
SCENARIOS = ("orbit", "trajectory", "turntable", "translation_only", "tremble")

_CRITERION = {
    "d": planning.d_optimality,
    "a": lambda M: -planning.a_optimality(M),
    "e": planning.e_optimality,
}
_CRITERION_UNITS = {
    "d": "nats added to log det",
    "a": "removed from trace(M^-1)",
    "e": "added to lambda_min",
}

EPILOG = """\
exit codes
  0   the command did what it says
  1   there is an answer, but it is not one to trust: the calibration carries warnings, or the
      geometry cannot determine it. A script that consumes this number is consuming noise.
  2   bad usage, or the input could not be read

no hardware to hand?
  rigcal demo --out session
  rigcal check session/poses.json
  rigcal solve session/poses.json
"""


def _solve(args) -> tuple[str, int]:
    poses = _load(args.poses, args.mount)

    sigma = _sensor_noise(args)

    # camera noise gives a turntable rank 6, solve() still raises on the arm's parallel axes
    obs = diagnostics.observability(poses.motions(args.pairing))
    refusal = ""
    if obs.rank < 6:
        refusal = (
            f"{6 - obs.rank} of the 6 degrees of freedom are not determined by these shots, so "
            "any answer would be part guess."
        )
    else:
        try:
            cal = solve(poses, method=args.method, pairing=args.pairing, sigma=sigma)
        except ValueError as exc:
            refusal = str(exc)
    if refusal:
        return (
            f"{obs}\n\nNot solving: {refusal} Run 'rigcal check {args.poses}' for the whole "
            f"picture and 'rigcal plan {args.poses}' for what to shoot next.",
            WARNED,
        )

    if args.out is not None:
        io.save_calibration(cal, args.out)

    if args.json:
        return json.dumps(cal.to_dict(), indent=2), OK if cal.trustworthy else WARNED
    lines = [cal.summary()]
    if args.out is not None:
        lines.append(f"  wrote     {args.out}")
    if not cal.trustworthy:
        lines.append("  Do not use this number without reading the warnings above.")
    return "\n".join(lines), OK if cal.trustworthy else WARNED


def _check(args) -> tuple[str, int]:
    poses = _load(args.poses, args.mount)
    noise = _sensor_noise(args)
    motions = poses.motions(args.pairing)
    obs = diagnostics.observability(motions)
    severe = [d for d in diagnostics.degeneracies(motions, noise) if d.severity == "severe"]

    reasons = []
    if obs.rank < 6:
        reasons.append(f"rank {obs.rank} of 6")
    elif obs.verdict != "well posed":
        reasons.append(f"condition {obs.condition:.4g}")
    reasons += [d.name for d in severe]

    verdict = (
        "safe to solve"
        if not reasons
        else f"NOT safe to solve ({', '.join(reasons)}) - read the explanation above"
    )
    text = f"{diagnostics.report(poses, args.pairing, noise)}\n\nverdict             {verdict}"
    return text, OK if not reasons else WARNED


def _plan(args) -> tuple[str, int]:
    if not 1 <= args.k <= args.pool:
        raise ValueError(f"-k must be between 1 and the pool size {args.pool}, got {args.k}")
    poses = _load(args.poses, args.mount)
    sigma = _plan_sigma(args)
    frame = poses.describe_unknowns()[0].split("_T_")[-1]

    pool = planning.suggest_views(np.random.default_rng(args.seed), args.pool)
    now = diagnostics.observability(poses.motions("all"))

    lines = [
        f"plan: {args.k} more views for a {len(poses)}-shot {poses.mount} session, "
        f"ranked by {args.criterion}-optimality",
        "each one is a cam_T_target - where the board should sit in the camera frame when you "
        "shoot it",
        "",
    ]
    current, remaining = poses, pool
    M = _information(current, sigma)
    value = _value(M, args.criterion)
    for step in range(args.k):
        pick = planning.next_best_motion(current, remaining, args.criterion, sigma)
        view = remaining[pick]
        axis, angle = _relative_motion(current, view)
        held = _prior_held(M)
        nxt = _with_view(current, view)
        M = _information(nxt, sigma)
        improved = _value(M, args.criterion)
        gain, value = improved - value, improved

        R, t = se3.to_Rt(view)
        lines += [
            f"  {step + 1}  view   t = {_vec(t, 3)} m   "
            f"rot {np.degrees(se3.rotation_angle(R)):.1f} deg about {_vec(_axis_of(R), 2)}",
            f"     move   {np.degrees(angle):.1f} deg about {_vec(axis, 2)} in {frame} frame, "
            f"from the shot before it",
            f"     gain   {gain:+.3f} {_CRITERION_UNITS[args.criterion]}"
            + ("   [restores a direction the shots cannot see]" if held else ""),
        ]
        current = nxt
        remaining = np.delete(remaining, pick, axis=0)

    predicted = diagnostics.observability(current.motions("all"))
    lines += [
        "",
        f"  now         rank {now.rank} of 6   condition {now.condition:.4g}",
        f"  predicted   rank {predicted.rank} of 6   condition {predicted.condition:.4g}   "
        f"after all {args.k}",
    ]
    return "\n".join(lines), OK


def _demo(args) -> tuple[str, int]:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "poses.json"

    noise = sim.NoiseModel()
    session = sim.session(
        np.random.default_rng(args.seed),
        mount=args.mount,
        n=args.shots,
        views=args.scenario,
        noise=noise,
    )
    io.save_poses(session.poses, path)

    x_name, z_name = session.rig.names()
    R, t = se3.to_Rt(session.rig.X)
    _, tz = se3.to_Rt(session.rig.Z)
    w = max(len(x_name), len(z_name))
    return (
        "\n".join(
            [
                f"demo: {args.shots} shots, {args.scenario} views, {args.mount}, "
                f"seed {args.seed}",
                f"wrote {path}",
                "",
                "ground truth, which a real session does not have",
                f"  {x_name:<{w}}  t = {_vec(t, 5)} m"
                f"   rot = {np.degrees(se3.rotation_angle(R)):.3f} deg",
                f"  {z_name:<{w}}  t = {_vec(tz, 5)} m",
                f"  {'noise':<{w}}  camera {noise.cam_rot_deg:.3f} deg "
                f"{noise.cam_trans_mm:.3f} mm, robot {noise.robot_rot_deg:.3f} deg "
                f"{noise.robot_trans_mm:.3f} mm",
                "",
                "try",
                f"  rigcal check {path}",
                f"  rigcal solve {path}",
                f"  rigcal plan {path} -k 3",
            ]
        ),
        OK,
    )


def _convert(args) -> tuple[str, int]:
    poses = _load(args.source, args.mount)
    io.save_poses(poses, args.dest)
    return f"wrote {args.dest}   {len(poses)} shots, {poses.mount}", OK


def _methods(args) -> tuple[str, int]:
    lines = [
        "solvers, for --method",
        "",
        "  mle         the default: a closed form for the initial guess, then Gauss-Newton on",
        "              the manifold with the sensor noise as the weight. The only one that",
        "              reports a covariance worth quoting.",
        "",
        "  msac        consensus over shots first, then mle on the survivors. Reach for it when",
        "              a shot might be wrong rather than merely noisy.",
        "",
        "  AX = XB, from relative motions  (--pairing decides which shots get differenced)",
    ]
    lines += [f"    {name}" for name in sorted(MOTION_SOLVERS)]
    lines += ["", "  AX = ZB, from the shots directly"]
    lines += [f"    {name}" for name in sorted(POSE_SOLVERS)]
    lines += [
        "",
        "  A closed form is polished by mle afterwards unless it fails first, and the result",
        "  says so: park+mle, shah+mle.",
    ]
    return "\n".join(lines), OK


def _load(path: str, mount: str | None) -> PoseSet:
    if not Path(path).exists():
        raise FileNotFoundError(f"no such file: {path}")
    return io.load_poses(path, mount=mount)


def _sensor_noise(args) -> SensorNoise:
    figures = {
        "cam_rot_deg": args.cam_rot_deg,
        "cam_trans_mm": args.cam_trans_mm,
        "robot_rot_deg": args.robot_rot_deg,
        "robot_trans_mm": args.robot_trans_mm,
    }
    negative = sorted(name for name, value in figures.items() if value < 0.0)
    if negative:
        raise ValueError(f"noise figures cannot be negative: {', '.join(negative)}")
    noise = SensorNoise(**figures)
    if noise.is_zero():
        raise ValueError(
            "every noise figure is zero, so each residual weighs infinity and the covariance "
            "means nothing. Pass the noise your detector actually has, e.g. --cam-rot-deg 0.05 "
            "--cam-trans-mm 0.5."
        )
    return noise


def _plan_sigma(args) -> tuple[float, float]:
    if args.cam_rot_deg <= 0.0 or args.cam_trans_mm <= 0.0:
        raise ValueError(
            "planning whitens by the camera noise, so --cam-rot-deg and --cam-trans-mm must "
            "both be positive; unwhitened, the a and e criteria add square metres to square "
            "radians and rank designs by the unit you chose."
        )
    return args.cam_trans_mm * 1e-3, args.cam_rot_deg * DEG


def _with_view(poses: PoseSet, view: np.ndarray) -> PoseSet:
    # the information only uses the camera side, any robot pose will do
    B = se3.inverse(view) if poses.mount == "eye_in_hand" else view
    return PoseSet(
        np.concatenate([poses.base_T_gripper, B[None]]),
        np.concatenate([poses.cam_T_target, view[None]]),
        mount=poses.mount,
    )


def _information(poses: PoseSet, sigma) -> np.ndarray:
    return planning.information(poses.motions("all"), sigma)


def _value(M: np.ndarray, criterion: str) -> float:
    return float(_CRITERION[criterion](M + planning.prior_matrix(planning.PRIOR, M)))


def _prior_held(M: np.ndarray) -> bool:
    return not np.isfinite(planning.d_optimality(M))


def _relative_motion(poses: PoseSet, view: np.ndarray) -> tuple[np.ndarray, float]:
    B = se3.inverse(view) if poses.mount == "eye_in_hand" else view
    R = se3.to_Rt(se3.inverse(B) @ poses.B[-1])[0]
    return _axis_of(R), float(se3.rotation_angle(R))


def _axis_of(R: np.ndarray) -> np.ndarray:
    phi = se3.log_so3(R)
    n = float(np.linalg.norm(phi))
    return phi / n if n > 1e-12 else np.zeros(3)


def _vec(v: np.ndarray, decimals: int) -> str:
    return "[" + " ".join(f"{float(x): .{decimals}f}" for x in v) + "]"


def _prose(text: str) -> str:
    return "\n\n".join(textwrap.fill(p, 88) for p in text.split("\n\n"))


def _build_parser() -> argparse.ArgumentParser:
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument(
        "--traceback",
        action="store_true",
        default=argparse.SUPPRESS,
        help="raise instead of printing 'rigcal: <message>', for debugging",
    )

    reads = argparse.ArgumentParser(add_help=False, parents=[shared])
    reads.add_argument("poses", metavar="POSES", help="a .json, .csv or .npz pose file")
    reads.add_argument(
        "--mount",
        choices=MOUNTS,
        help="which rig this is, for a file that does not say. eye_in_hand is a camera on the "
        "gripper, eye_to_hand a camera on the workcell. They solve for different transforms, "
        "so a file that names one and a flag that names the other is an error, not an override",
    )

    parser = argparse.ArgumentParser(
        prog="rigcal",
        parents=[shared],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=_prose(
            "Hand-eye and robot-world calibration with an error bar you can defend.\n\n"
            "The point estimate is the easy part. These commands exist to tell you whether "
            "your shots can determine the rig (check), how wrong the answer is (solve), and "
            "where to point the camera next (plan)."
        ),
        epilog=EPILOG,
    )
    parser.add_argument("--version", action="version", version=f"rigcal {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser(
        "solve",
        parents=[reads],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="calibrate, and say how wrong the answer is",
        description=_prose(
            "Calibrate, and print the 1-sigma that goes with the answer.\n\n"
            "The --cam figures are what your pose detector actually does. They are "
            "transported into the residual frame before they become a covariance, which is "
            "the difference between an error bar and a decoration; leave --robot at zero only "
            "if you believe the arm. Exits 1 when the result carries warnings, so a script "
            "cannot consume a number the library distrusts."
        ),
    )
    p.add_argument("-o", "--out", metavar="OUT.json", help="write the calibration here")
    p.add_argument(
        "--method",
        default="mle",
        choices=list_methods(),
        metavar="NAME",
        help="solver to use (default: mle). `rigcal methods` lists them",
    )
    p.add_argument(
        "--pairing",
        default="all",
        choices=PAIRINGS,
        help="which shots get differenced into motions, for the AX=XB solvers (default: all)",
    )
    _add_noise(p, robot=True)
    p.add_argument(
        "--json", action="store_true", help="print the machine-readable form instead"
    )
    p.set_defaults(run=_solve)

    p = sub.add_parser(
        "check",
        parents=[reads],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="can these shots determine the rig at all? run this first",
        description=_prose(
            "Everything the library knows about a session, without solving it.\n\n"
            "Observability and its null space, screw congruence, the spread of the rotation "
            "axes, and the cheap degeneracies. Rank deficiency is not a numerical problem and "
            "no solver reports it: a turntable that only ever rolls about one axis leaves the "
            "camera depth free forever, and every method will still return a confident "
            "number. Exits 1 when that is what you have."
        ),
    )
    p.add_argument(
        "--pairing",
        default="all",
        choices=PAIRINGS,
        help="which shots get differenced into motions (default: all)",
    )
    _add_noise(p, robot=True)
    p.set_defaults(run=_check)

    p = sub.add_parser(
        "plan",
        parents=[reads],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="where to point the camera next",
        description=_prose(
            "Given the shots you have, the views worth taking next.\n\n"
            "Each candidate is scored on every relative motion it would form against the "
            "shots already taken, so a view that duplicates what you have scores low however "
            "good it looks alone. The pool is camera-side feasible only - it knows nothing "
            "about your robot, so filter it through your own reach before trusting it."
        ),
    )
    p.add_argument(
        "-k", type=int, default=5, metavar="N", help="how many views to suggest (default: 5)"
    )
    p.add_argument(
        "--criterion",
        default="d",
        choices=planning.CRITERIA,
        help="d: ellipsoid volume. a: mean parameter variance. e: worst axis (default: d)",
    )
    p.add_argument(
        "--pool", type=int, default=200, help="candidate views to search over (default: 200)"
    )
    p.add_argument("--seed", type=int, default=0, help="seed for the candidate pool (default: 0)")
    _add_noise(p, robot=False)
    p.set_defaults(run=_plan)

    p = sub.add_parser(
        "demo",
        parents=[shared],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="write a synthetic session so you can try this with no hardware",
        description=_prose(
            "Write a synthetic session to disk, and print the rig it was built from.\n\n"
            "The ground truth is the point: on real data you can compute residuals but never "
            "error, so this is the only way to see whether a command is telling you the "
            "truth. Pick a degenerate scenario to watch check earn its keep."
        ),
    )
    p.add_argument(
        "--out",
        default="rigcal-demo",
        metavar="DIR",
        help="directory to write poses.json into (default: rigcal-demo)",
    )
    p.add_argument("--seed", type=int, default=0, help="seed for the rig and the noise")
    p.add_argument("--shots", type=int, default=20, help="how many shots to capture")
    p.add_argument(
        "--scenario",
        default="orbit",
        choices=SCENARIOS,
        help="orbit and trajectory are well posed; turntable only ever rolls about one axis "
        "and translation_only never rotates, and neither determines the rig; tremble rotates "
        "too little to be usable (default: orbit)",
    )
    p.add_argument(
        "--mount",
        default="eye_in_hand",
        choices=MOUNTS,
        help="which rig to simulate (default: eye_in_hand)",
    )
    p.set_defaults(run=_demo)

    p = sub.add_parser(
        "convert",
        parents=[shared],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="convert a pose file between json, csv and npz",
        description=_prose(
            "Convert a pose file between json, csv and npz. The format comes from the "
            "extension, and every transform is written as a full matrix, so the poses survive "
            "the trip bit for bit."
        ),
    )
    p.add_argument("source", metavar="IN")
    p.add_argument("dest", metavar="OUT")
    p.add_argument(
        "--mount", choices=MOUNTS, help="for a source file that does not record one"
    )
    p.set_defaults(run=_convert)

    p = sub.add_parser(
        "methods",
        parents=[shared],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        help="list the registered solvers",
        description="List the solvers --method accepts, and which equation each one solves.",
    )
    p.set_defaults(run=_methods)
    return parser


def _add_noise(p: argparse.ArgumentParser, robot: bool) -> None:
    p.add_argument(
        "--cam-rot-deg",
        type=float,
        default=0.05,
        metavar="D",
        help="1-sigma orientation error of cam_T_target, about the board (default: 0.05). A "
        "checkerboard at a metre is around 0.05 deg; an AprilTag is worse",
    )
    p.add_argument(
        "--cam-trans-mm",
        type=float,
        default=0.5,
        metavar="MM",
        help="1-sigma position error of cam_T_target (default: 0.5)",
    )
    if not robot:
        return
    p.add_argument(
        "--robot-rot-deg",
        type=float,
        default=0.0,
        metavar="D",
        help="1-sigma orientation error of the forward kinematics, at the flange (default: 0). "
        "An industrial arm against a laser tracker measures about 0.15",
    )
    p.add_argument(
        "--robot-trans-mm",
        type=float,
        default=0.0,
        metavar="MM",
        help="1-sigma position error of the forward kinematics (default: 0, around 0.35 real)",
    )


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            text, code = args.run(args)
        except (OSError, ValueError, TypeError) as exc:
            if getattr(args, "traceback", False):
                raise
            print(f"rigcal: {exc}", file=sys.stderr)
            return USAGE

    if text:
        print(text)
    sys.stdout.flush()  # keeps the warnings after the answer when stdout is a pipe
    for entry in caught:
        print(f"rigcal: warning: {entry.message}", file=sys.stderr)
    return WARNED if caught and code == OK else code


if __name__ == "__main__":
    raise SystemExit(main())
