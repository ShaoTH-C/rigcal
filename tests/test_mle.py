from __future__ import annotations

import numpy as np
import pytest

from rigcal import se3, sim
from rigcal import uncertainty as U
from rigcal.data import MotionSet
from rigcal.solvers import mle

H = 1e-7


@pytest.fixture
def rng():
    return np.random.default_rng(21)


def _noisy(rng, mount="eye_in_hand", n=8, **kw):
    return sim.session(rng, mount=mount, n=n, noise=sim.NoiseModel(**kw))


def test_jacobian_axxb_matches_finite_differences(rng):
    s = _noisy(rng, cam_rot_deg=0.5, cam_trans_mm=5.0)
    m = s.poses.motions("all")
    X = s.rig.X @ se3.exp_se3(rng.normal(size=6) * 0.05)
    ana = mle.jacobian_axxb(X, m)
    base = mle.residual_axxb(X, m)
    for k in range(6):
        d = np.zeros(6)
        d[k] = H
        num = (mle.residual_axxb(X @ se3.exp_se3(d), m) - base) / H
        assert np.allclose(num, ana[:, :, k], atol=1e-5)


def test_jacobian_axzb_matches_finite_differences(rng):
    s = _noisy(rng, cam_rot_deg=0.5, cam_trans_mm=5.0)
    X = s.rig.X @ se3.exp_se3(rng.normal(size=6) * 0.05)
    Z = s.rig.Z @ se3.exp_se3(rng.normal(size=6) * 0.05)
    jx, jz = mle.jacobian_axzb(X, Z, s.poses)
    base = mle.residual_axzb(X, Z, s.poses)
    for k in range(6):
        d = np.zeros(6)
        d[k] = H
        assert np.allclose(
            (mle.residual_axzb(X @ se3.exp_se3(d), Z, s.poses) - base) / H, jx[:, :, k], atol=1e-5
        )
        assert np.allclose(
            (mle.residual_axzb(X, Z @ se3.exp_se3(d), s.poses) - base) / H, jz[:, :, k], atol=1e-5
        )


def test_axxb_jacobian_collapses_to_the_observability_matrix(rng):
    s = sim.session(rng, n=8, noise=sim.NoiseModel(0, 0))
    m = s.poses.motions("all")
    J = mle.jacobian_axxb(s.rig.X, m)
    N = se3.adjoint(se3.inverse(m.B)) - np.eye(6)
    assert np.allclose(J, N, atol=1e-12)


@pytest.mark.parametrize("mount", ["eye_in_hand", "eye_to_hand"])
def test_recovers_ground_truth_exactly_without_noise(rng, mount):
    s = sim.session(rng, mount=mount, n=10, noise=sim.NoiseModel(0, 0))
    X0 = s.rig.X @ se3.exp_se3(rng.normal(size=6) * 0.15)
    Z0 = s.rig.Z @ se3.exp_se3(rng.normal(size=6) * 0.15)

    cal = mle.refine(s.poses, X0, Z0, auto_weight=False, sigma=(1e-3, 1e-3))
    assert cal.converged
    rot, trans = se3.pose_error(cal.X, s.rig.X)
    assert rot < 1e-12 and trans < 1e-12
    rot, trans = se3.pose_error(cal.Z, s.rig.Z)
    assert rot < 1e-12 and trans < 1e-12

    cal = mle.refine(s.poses.motions("all"), X0, auto_weight=False, sigma=(1e-3, 1e-3))
    rot, trans = se3.pose_error(cal.X, s.rig.X)
    assert rot < 1e-12 and trans < 1e-12
    assert cal.Z is None


def test_residuals_are_zero_at_the_truth(rng):
    s = sim.session(rng, n=6, noise=sim.NoiseModel(0, 0))
    assert np.max(np.abs(mle.residual_axzb(s.rig.X, s.rig.Z, s.poses))) < 1e-14
    assert np.max(np.abs(mle.residual_axxb(s.rig.X, s.poses.motions("all")))) < 1e-14


def test_recover_Z_is_exact_without_noise(rng):
    for mount in ("eye_in_hand", "eye_to_hand"):
        s = sim.session(rng, mount=mount, n=7, noise=sim.NoiseModel(0, 0))
        Z = mle.recover_Z(s.poses, s.rig.X)
        rot, trans = se3.pose_error(Z, s.rig.Z)
        assert rot < 1e-13 and trans < 1e-13


def test_strobl_weighting_converges_from_any_starting_ratio(rng):
    s = _noisy(rng, n=12, cam_rot_deg=0.05, cam_trans_mm=0.5)
    X0 = s.rig.X @ se3.exp_se3(np.array([0.02, -0.03, 0.015, 0.05, -0.06, 0.04]))
    Z0 = s.rig.Z @ se3.exp_se3(np.array([0.01, 0.02, -0.01, 0.03, 0.02, -0.04]))
    answers = []
    for ratio in (1e-2, 1e-1, 1.0, 1e1, 1e2):
        cal = mle.refine(s.poses, X0, Z0, sigma=(1e-3 * ratio, 1e-3), auto_weight=True)
        assert cal.iterations > 1, "auto weighting stopped after a single step"
        answers.append(cal.X)
    spread = max(se3.pose_error(a, answers[0])[1] for a in answers)
    assert spread < 1e-9, f"auto weighting did not converge to one answer, spread {spread:.2e} m"


def test_auto_weight_is_not_worse_than_a_hand_set_sigma(rng):
    s = _noisy(rng, n=20, cam_rot_deg=0.05, cam_trans_mm=0.5)
    X0 = s.rig.X @ se3.exp_se3(np.array([0.02, -0.03, 0.015, 0.05, -0.06, 0.04]))
    Z0 = s.rig.Z @ se3.exp_se3(np.array([0.01, 0.02, -0.01, 0.03, 0.02, -0.04]))
    auto = mle.refine(s.poses, X0, Z0, auto_weight=True)
    fixed = mle.refine(
        s.poses, X0, Z0, auto_weight=False, sigma=(0.5e-3, np.radians(0.05))
    )
    assert auto.iterations > 1
    assert se3.pose_error(auto.X, s.rig.X)[0] < 1.3 * se3.pose_error(fixed.X, s.rig.X)[0]


def test_reweighted_quadratic_is_constant_so_it_cannot_be_the_objective(rng):
    s = _noisy(rng, n=9, cam_rot_deg=0.05, cam_trans_mm=0.5)
    for X, Z in ((s.rig.X, s.rig.Z), (s.rig.X @ se3.exp_se3(np.full(6, 0.05)), s.rig.Z)):
        r = mle.residual_axzb(X, Z, s.poses)
        assert np.isclose(mle._cost(r, mle._strobl_weights(r), "l2", 2.5), 6 * len(s.poses))
    near = mle.residual_axzb(s.rig.X, s.rig.Z, s.poses)
    far = mle.residual_axzb(s.rig.X @ se3.exp_se3(np.full(6, 0.05)), s.rig.Z, s.poses)
    assert mle._profile_cost(near) < mle._profile_cost(far)


def test_fixed_weighting_does_depend_on_the_ratio(rng):
    s = _noisy(rng, n=12, cam_rot_deg=0.2, cam_trans_mm=2.0)
    a = mle.refine(s.poses, s.rig.X, s.rig.Z, sigma=(1e-4, 1e-3), auto_weight=False)
    b = mle.refine(s.poses, s.rig.X, s.rig.Z, sigma=(1e-1, 1e-3), auto_weight=False)
    assert se3.pose_error(a.X, b.X)[1] > 1e-6


def test_sensor_weighting_rebuilds_itself_as_X_moves(rng):
    s = _noisy(rng, n=10, cam_rot_deg=0.05, cam_trans_mm=0.5)
    noise = U.SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)
    far = s.rig.X @ se3.exp_se3(np.array([0.05, -0.03, 0.04, 0.2, -0.15, 0.1]))
    cal = mle.refine(s.poses, far, s.rig.Z, sigma=noise)
    assert cal.converged and cal.info["weighting"] == "sensor"
    assert se3.pose_error(cal.X, s.rig.X)[1] < 5e-3


def test_sensor_weighting_needs_the_source_poses(rng):
    s = _noisy(rng, n=6)
    m = s.poses.motions("all")
    orphan = MotionSet(A=m.A, B=m.B, pairs=m.pairs)
    with pytest.raises(ValueError, match=r"PoseSet\.motions"):
        mle.refine(orphan, s.rig.X, sigma=U.SensorNoise())


@pytest.mark.parametrize("loss", ["huber", "cauchy"])
def test_robust_loss_survives_an_outlier_that_ruins_least_squares(rng, loss):
    s = sim.session(rng, n=16, noise=sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5))
    broken = s.poses.cam_T_target.copy()
    broken[5] = broken[5] @ se3.exp_se3(np.array([0.05, 0.05, 0.05, 0.3, 0.2, -0.3]))
    poses = type(s.poses)(s.poses.base_T_gripper, broken, s.poses.mount)

    l2 = mle.refine(poses, s.rig.X, s.rig.Z, auto_weight=True)
    rob = mle.refine(poses, s.rig.X, s.rig.Z, auto_weight=True, loss=loss)
    assert se3.pose_error(rob.X, s.rig.X)[1] < 0.4 * se3.pose_error(l2.X, s.rig.X)[1]
    assert rob.method == f"mle+{loss}"
    assert np.argmin(rob.info["robust_weights"]) == 5


def test_unknown_loss_is_rejected(rng):
    s = _noisy(rng, n=5)
    with pytest.raises(ValueError, match="unknown loss"):
        mle.refine(s.poses, s.rig.X, s.rig.Z, loss="lorentzian")


def test_pose_form_requires_an_initial_Z(rng):
    s = _noisy(rng, n=5)
    with pytest.raises(ValueError, match="needs an initial Z0"):
        mle.refine(s.poses, s.rig.X)


def test_wrong_input_type_is_rejected(rng):
    with pytest.raises(TypeError, match="PoseSet or a MotionSet"):
        mle.refine([1, 2, 3], np.eye(4))


def test_bad_sigma_shape_is_rejected(rng):
    s = _noisy(rng, n=5)
    with pytest.raises(ValueError, match="sigma must be"):
        mle.refine(s.poses, s.rig.X, s.rig.Z, auto_weight=False, sigma=np.zeros(4))


def test_degenerate_geometry_yields_no_covariance(rng):
    s = sim.session(rng, n=10, views="translation_only", noise=sim.NoiseModel(0.01, 0.1))
    cal = mle.refine(s.poses.motions("all"), s.rig.X, auto_weight=False, sigma=(1e-3, 1e-3))
    assert cal.cov is None
    assert not cal.trustworthy
    assert any("rank deficient" in w for w in cal.warnings)


@pytest.mark.parametrize(
    ("case", "expect_warning"),
    [("clean", False), ("tight_sigma", True), ("flipped_shot", True), ("wrong_mount", True)],
)
def test_residuals_inconsistent_with_sigma_are_flagged(case, expect_warning):
    rng = np.random.default_rng(5)
    noise = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5)
    if case == "tight_sigma":
        noise = sim.NoiseModel(cam_rot_deg=0.5, cam_trans_mm=5.0)
    elif case == "flipped_shot":
        noise = sim.NoiseModel(
            cam_rot_deg=0.05, cam_trans_mm=0.5, outlier_rate=0.08, outlier_kind="flip"
        )
    s = sim.session(rng, n=20, noise=noise)
    poses = s.poses
    if case == "wrong_mount":
        poses = type(poses)(poses.base_T_gripper, poses.cam_T_target, mount="eye_to_hand")

    X, Z = (s.rig.X, s.rig.Z) if case != "wrong_mount" else (se3.identity(), se3.identity())
    cal = mle.refine(poses, X, Z, sigma=U.SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5))
    fired = any("larger than the sigma" in w for w in cal.warnings)
    ratio = cal.info["chi2"] / cal.info["chi2_dof"]
    assert fired is expect_warning, f"{case}: chi2/dof = {ratio:.1f}, warnings {cal.warnings}"
    if expect_warning:
        assert ratio > 10.0 and not cal.trustworthy
    else:
        assert ratio < 3.0 and cal.trustworthy


def test_untransported_weights_are_flagged(rng):
    s = _noisy(rng, n=8, cam_rot_deg=0.05, cam_trans_mm=0.5)
    flat = mle.refine(s.poses, s.rig.X, s.rig.Z, auto_weight=False, sigma=(1e-3, 1e-3))
    assert any("optimistic" in w for w in flat.warnings)
    auto = mle.refine(s.poses, s.rig.X, s.rig.Z, auto_weight=True)
    assert any("systematic bias" in w for w in auto.warnings)
    good = mle.refine(s.poses, s.rig.X, s.rig.Z, sigma=U.SensorNoise())
    assert good.trustworthy and good.warnings == ()
    assert good.warn("hello").warnings == ("hello",)
    assert good.warn("hello").warn("hello").warnings == ("hello",)


def test_calibration_summary_and_roundtrip(rng):
    s = _noisy(rng, n=8, cam_rot_deg=0.05, cam_trans_mm=0.5)
    cal = mle.refine(s.poses, s.rig.X, s.rig.Z, sigma=U.SensorNoise())
    text = cal.summary()
    assert "gripper_T_cam" in text and "1-sigma" in text and "converged" in text
    d = cal.to_dict()
    assert d["X_name"] == "gripper_T_cam" and len(d["X"]) == 4
    assert np.allclose(np.asarray(d["cov"]), cal.cov)

    pred = cal.predict(s.poses.base_T_gripper)
    rot, trans = se3.pose_error(pred, s.clean.cam_T_target)
    assert np.max(np.degrees(rot)) < 0.3 and np.max(trans) < 3e-3
