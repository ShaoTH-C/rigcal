from __future__ import annotations

import warnings

import numpy as np
import pytest

from rigcal import diagnostics, metrics, se3, sim
from rigcal import uncertainty as U
from rigcal.solvers import MOTION_SOLVERS, mle
from rigcal.solvers.pose import shah

SENSOR = U.SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)
NOISE = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5)
DEG = np.pi / 180.0


_COV_RIG = sim.make_rig(np.random.default_rng(3))
_COV_VIEWS = sim.orbit_views(np.random.default_rng(4), 15)
_COV_NOISE = sim.NoiseModel(
    cam_rot_deg=0.05, cam_trans_mm=0.5, robot_rot_deg=0.02, robot_trans_mm=0.1
)
_COV_SENSOR = U.SensorNoise(
    cam_rot_deg=0.05, cam_trans_mm=0.5, robot_rot_deg=0.02, robot_trans_mm=0.1
)
_FLAT = (0.5e-3, np.radians(0.05))
_RUNS = 120


def _cov_poses(rng):
    return sim.session(rng, views=_COV_VIEWS, rig=_COV_RIG, noise=_COV_NOISE).poses


@pytest.mark.parametrize(
    ("label", "trial", "expect"),
    [
        (
            "pose form, sigma as given",
            lambda rng: (
                lambda c: (c.X, c.cov)
            )(mle.refine(_cov_poses(rng), _COV_RIG.X, _COV_RIG.Z, auto_weight=False, sigma=_FLAT)),
            "overconfident",
        ),
        (
            "pose form, sigma transported",
            lambda rng: (
                lambda c: (c.X, c.cov)
            )(mle.refine(_cov_poses(rng), _COV_RIG.X, _COV_RIG.Z, sigma=_COV_SENSOR)),
            "consistent",
        ),
        (
            "motion form, naive covariance",
            lambda rng: (
                lambda c: (c.X, c.info["naive_cov"])
            )(mle.refine(_cov_poses(rng).motions("all"), _COV_RIG.X, sigma=_COV_SENSOR)),
            "overconfident",
        ),
        (
            "motion form, sandwich",
            lambda rng: (
                lambda c: (c.X, c.cov)
            )(mle.refine(_cov_poses(rng).motions("all"), _COV_RIG.X, sigma=_COV_SENSOR)),
            "consistent",
        ),
    ],
)
def test_covariance_table(label, trial, expect):
    rep = U.validate(trial, _COV_RIG.X, n_runs=_RUNS, seed=7)
    assert rep.verdict() == expect, f"{label}: {rep}"
    if expect == "consistent":
        assert rep.shape_error < 0.3, str(rep)


def test_effective_sample_size_matches_sqrt_n_over_two():
    poses = _cov_poses(np.random.default_rng(8))
    motions = poses.motions("all")
    cal = mle.refine(motions, _COV_RIG.X, sigma=_COV_SENSOR)
    measured = np.sqrt(np.trace(cal.cov[:3, :3]) / np.trace(cal.info["naive_cov"][:3, :3]))
    predicted = np.sqrt(len(motions) / (len(poses) - 1))
    assert 2.0 < measured < 3.5
    assert abs(measured - predicted) / predicted < 0.35


TWO_STAGE = ("tsai", "park", "horaud")
SIMULTANEOUS = ("andreff", "daniilidis")


def _degeneracy_errors(scenario: str) -> dict[str, tuple[float, float]]:
    out: dict[str, list[tuple[float, float]]] = {}
    for seed in range(8):
        rng = np.random.default_rng(seed)
        s = sim.session(rng, n=8, views=scenario, noise=sim.NoiseModel(0.0, 0.0))
        motions = s.poses.motions("all")
        axis = motions.screw_axes[np.argmax(motions.angles)]
        for name, solve in MOTION_SOLVERS.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                X = solve(motions)
            rot, _ = se3.pose_error(X, s.rig.X)
            dt = se3.to_Rt(X)[1] - se3.to_Rt(s.rig.X)[1]
            perp = float(np.linalg.norm(dt - (dt @ axis) * axis))
            out.setdefault(name, []).append((np.degrees(rot), perp))
    return {k: tuple(np.median(np.asarray(v), axis=0)) for k, v in out.items()}


def test_every_solver_is_exact_on_well_spread_motions():
    for name, (rot, perp) in _degeneracy_errors("orbit").items():
        assert rot < 1e-9, f"{name} rotation {rot}"
        assert perp < 1e-9, f"{name} perpendicular translation {perp}"


def test_two_stage_solvers_lose_the_rotation_on_parallel_axes():
    errs = _degeneracy_errors("turntable")
    for name in TWO_STAGE:
        assert errs[name][0] > 20.0, f"{name} rotation error only {errs[name][0]:.3f} deg"


def test_simultaneous_solvers_keep_the_rotation_and_lose_one_translation():
    errs = _degeneracy_errors("turntable")
    for name in SIMULTANEOUS:
        rot, perp = errs[name]
        assert rot < 1e-9, f"{name} rotation error {rot}"
        assert perp < 1e-9, f"{name} perpendicular translation error {perp}"


def test_observability_names_the_lost_direction():
    rng = np.random.default_rng(0)
    s = sim.session(rng, n=8, views="turntable", noise=sim.NoiseModel(0.0, 0.0))
    motions = s.poses.motions("all")
    ob = diagnostics.observability(motions)
    assert ob.rank == 5
    axis = motions.screw_axes[np.argmax(motions.angles)]
    rho = ob.unobservable[0][:3]
    rho = rho / np.linalg.norm(rho)
    assert np.linalg.norm(np.cross(rho, se3.to_Rt(s.rig.X)[0].T @ axis)) < 1e-6
    assert np.allclose(ob.unobservable[0][3:], 0.0, atol=1e-9)
    text = ob.explain()
    assert "unobservable" in text and "gripper_T_cam" in text


def _cone_views(rng, n, half_angle_deg):
    axis = rng.normal(size=(n, 3))
    axis[:, 2] = np.abs(axis[:, 2]) / max(np.tan(np.radians(half_angle_deg)), 1e-9)
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    angle = rng.uniform(-np.pi, np.pi, size=(n, 1))
    facing = se3.exp_so3(np.array([np.pi, 0.0, 0.0]))
    tilt = se3.exp_so3(rng.uniform(-0.35, 0.35, size=3))
    R = se3.exp_so3(axis * angle) @ facing @ tilt
    t = np.stack(
        [
            rng.uniform(-0.1, 0.1, size=n),
            rng.uniform(-0.1, 0.1, size=n),
            rng.uniform(0.4, 1.0, size=n),
        ],
        axis=-1,
    )
    return se3.from_Rt(R, t)


def test_residual_is_flat_while_the_true_error_grows():
    res, truth, cond = [], [], []
    for cone in (60.0, 0.2):
        r, t, c = [], [], []
        for trial in range(60):
            rng = np.random.default_rng(10_000 + trial)
            rig = sim.make_rig(rng)
            s = sim.session(rng, views=_cone_views(rng, 12, cone), rig=rig, noise=NOISE)
            cal = mle.refine(s.poses, rig.X, rig.Z, sigma=SENSOR)
            r.append(metrics.eR2(s.poses, cal))
            t.append(se3.pose_error(cal.X, rig.X)[1] * 1e3)
            c.append(diagnostics.observability(s.poses.motions("all")).condition)
        res.append(np.median(r))
        truth.append(np.median(t))
        cond.append(np.median(c))

    assert res[1] / res[0] < 1.15, f"residual moved {res[1] / res[0]:.2f}x, it should barely move"
    assert truth[1] / truth[0] > 4.0, f"true error only moved {truth[1] / truth[0]:.2f}x"
    assert cond[1] / cond[0] > 8.0, "the condition number should track what the residual cannot"


def _fit(poses):
    X, Z = shah(poses)
    return mle.refine(poses, X, Z, sigma=SENSOR)


@pytest.mark.parametrize(
    ("fault", "expect"), [("clean", False), ("flip", True), ("swap", True), ("shift", True)]
)
def test_screw_congruence_catches_shots_that_do_not_correspond(fault, expect):
    from rigcal.data import PoseSet

    s = sim.session(np.random.default_rng(11), n=12, noise=NOISE)
    A, C = s.poses.base_T_gripper.copy(), s.poses.cam_T_target.copy()
    if fault == "flip":
        C[4] = sim._flip_ambiguity(C[4:5])[0]
    elif fault == "swap":
        C[[3, 8]] = C[[8, 3]]
    elif fault == "shift":
        A = np.concatenate([A[1:], A[:1]])

    motions = PoseSet(A, C, mount="eye_in_hand").motions("all")
    ratio = diagnostics.congruence_ratio(motions)
    fired = any(d.name == "screw_incongruent" for d in diagnostics.degeneracies(motions))
    assert fired is expect, f"{fault}: ratio {ratio:.1f}"
    assert (ratio > 50.0) if expect else (ratio < 5.0)


def test_a_planar_flip_moves_the_rotation_and_not_the_translation():
    rng = np.random.default_rng(7)
    s = sim.session(
        rng, n=24, noise=sim.NoiseModel(0.0, 0.0, outlier_rate=0.15, outlier_kind="flip")
    )
    assert s.n_outliers > 0
    rot, trans = se3.pose_error(
        s.poses.cam_T_target[s.outliers], s.clean.cam_T_target[s.outliers]
    )
    assert np.degrees(rot).min() > 10.0
    assert np.max(trans) < 1e-12


@pytest.mark.parametrize("kind", ["gross", "flip"])
def test_msac_survives_contamination_that_ruins_least_squares(kind):
    from rigcal.solvers.robust import msac

    ls, rob, caught = [], [], []
    for trial in range(8):
        rng = np.random.default_rng(90_000 + trial)
        s = sim.session(
            rng,
            n=24,
            noise=sim.NoiseModel(
                cam_rot_deg=0.05, cam_trans_mm=0.5, outlier_rate=0.3, outlier_kind=kind
            ),
        )
        X, Z = shah(s.poses)
        ls.append(se3.pose_error(mle.refine(s.poses, X, Z, sigma=SENSOR).X, s.rig.X)[1] * 1e3)
        out = msac(s.poses, sigma=SENSOR, seed=trial)
        rob.append(se3.pose_error(out.calibration.X, s.rig.X)[1] * 1e3)
        caught.append(np.mean(~out.inliers[s.outliers]))

    assert np.median(ls) > 5.0, "least squares should be visibly broken at 30% contamination"
    assert np.median(rob) < 1.0, f"msac median error {np.median(rob):.3f} mm"
    assert np.mean(caught) > 0.9, f"only caught {np.mean(caught):.0%} of the outliers"


def test_held_out_error_exceeds_in_sample_and_shrinks_with_shots():
    gaps = {}
    for n_shots in (10, 40):
        g = []
        for trial in range(12):
            rng = np.random.default_rng(50_000 + trial)
            s = sim.session(rng, n=n_shots, noise=NOISE)
            ho = metrics.holdout(s.poses, _fit, n_splits=5, rng=np.random.default_rng(trial))
            g.append(ho.trans_gap)
        gaps[n_shots] = np.mean(g)
        assert min(g) > 1.0, f"{n_shots} shots: a fold scored better held out than in sample"
    assert gaps[10] > 1.2
    assert gaps[40] < gaps[10]
