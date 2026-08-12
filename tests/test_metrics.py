from __future__ import annotations

import numpy as np
import pytest

from rigcal import metrics, se3, sim, solvers
from rigcal.data import PoseSet
from rigcal.result import Calibration
from rigcal.solvers.mle import refine

SEED = 20260812
DEG = np.pi / 180.0

NOISE = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5)
SIGMA = (NOISE.cam_trans_mm * 1e-3, NOISE.cam_rot_deg * DEG)

INIT = np.array([0.02, -0.03, 0.015, 0.05, -0.04, 0.06])


@pytest.fixture
def rng():
    return np.random.default_rng(SEED)


def _truth(rig: sim.Rig, n: int = 0) -> Calibration:
    return Calibration(X=rig.X, Z=rig.Z, mount=rig.mount, method="truth", n_shots=n)


def _clean_session(rng, mount="eye_in_hand", n=10):
    rig = sim.make_rig(rng, mount=mount)
    poses = sim.poses_from_views(rig, sim.orbit_views(rng, n))
    return rig, poses, _truth(rig, n)


def _fitter(rig: sim.Rig):
    def fit(poses: PoseSet) -> Calibration:
        return refine(
            poses,
            rig.X @ se3.exp_se3(INIT),
            rig.Z @ se3.exp_se3(INIT),
            sigma=SIGMA,
            auto_weight=False,
        )

    return fit


def _closed_form_fitter(poses: PoseSet) -> Calibration:
    return solvers.solve(poses, "mle", sigma=SIGMA, auto_weight=False)


def _scale_length(T: np.ndarray, s: float) -> np.ndarray:
    out = np.array(T, dtype=float, copy=True)
    out[..., :3, 3] *= s
    return out


@pytest.mark.parametrize("mount", ["eye_in_hand", "eye_to_hand"])
def test_every_metric_is_zero_on_a_perfect_calibration(rng, mount):
    rig, poses, cal = _clean_session(rng, mount=mount, n=12)

    assert metrics.eR1(poses, cal) < 1e-28
    assert metrics.eR2(poses, cal) < 1e-12
    assert metrics.et(poses, cal) < 1e-14
    assert metrics.eC(poses, cal) < 1e-28
    assert metrics.eC(poses, cal, reduce="mean") < 1e-28
    assert np.max(np.abs(metrics.shah_accuracy(poses, cal) - 1.0)) < 1e-28
    assert metrics.strobl_cost(poses, cal, 1e-3, 1e-3) < 1e-16

    rot_deg, trans_mm = metrics.cycle_error(poses, cal)
    assert np.max(rot_deg) < 1e-12
    assert np.max(trans_mm) < 1e-9

    rot, trans = metrics.strobl_residuals(poses, cal)
    assert np.max(rot) < 1e-13 and np.max(trans) < 1e-14

    rot, trans = metrics.prediction_error(cal, poses)
    assert np.max(rot) < 1e-13 and np.max(trans) < 1e-14

    gt = metrics.ground_truth_error(cal, rig)
    assert gt.X_rot_rad == 0.0 and gt.X_trans_m == 0.0
    assert gt.Z_rot_rad == 0.0 and gt.Z_trans_m == 0.0


def test_holdout_is_flat_on_noise_free_data(rng):
    rig, poses, _ = _clean_session(rng, n=10)
    h = metrics.holdout(poses, _fitter(rig), n_splits=5)
    assert np.degrees(h.rot_rms) < 1e-6
    assert h.trans_rms < 1e-8
    assert "held out" in h.summary()


def test_frobenius_identity_matches_the_matrix_norm(rng):
    R1 = se3.random_rotation(rng, 4000)
    R2 = se3.random_rotation(rng, 4000)
    direct = np.linalg.norm(R1 - R2, axis=(-2, -1))
    theta = se3.rotation_angle(np.swapaxes(R2, -1, -2) @ R1)
    assert np.allclose(metrics.angle_to_frobenius(theta), direct, atol=1e-14)
    assert np.allclose(metrics.frobenius_to_angle(direct), theta, atol=1e-8)
    assert np.max(direct) <= metrics.FROBENIUS_MAX + 1e-15


def test_frobenius_round_trip_is_exact_over_the_full_range():
    f = np.linspace(0.0, metrics.FROBENIUS_MAX, 100_001)
    back = metrics.angle_to_frobenius(metrics.frobenius_to_angle(f))
    assert np.max(np.abs(back - f)) < 1e-14
    assert metrics.frobenius_to_angle(metrics.FROBENIUS_MAX) == pytest.approx(np.pi, abs=1e-15)
    assert metrics.angle_to_frobenius(np.pi) == pytest.approx(metrics.FROBENIUS_MAX, abs=1e-15)


def test_angle_round_trip_and_the_conditioning_limit_near_pi():
    theta = np.linspace(0.0, 3.05, 100_001)
    err = np.abs(metrics.frobenius_to_angle(metrics.angle_to_frobenius(theta)) - theta)
    assert np.max(err) < 1e-14

    near = np.pi - np.array([1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-9])
    err = np.abs(metrics.frobenius_to_angle(metrics.angle_to_frobenius(near)) - near)
    assert np.all(err <= 4e-15 / np.cos(0.5 * near))
    assert np.max(err) > 1e-13

    assert metrics.frobenius_to_angle(metrics.angle_to_frobenius(np.pi)) == pytest.approx(
        np.pi, abs=1e-15
    )


def test_frobenius_to_angle_rejects_impossible_distances():
    with pytest.raises(ValueError, match="no further apart"):
        metrics.frobenius_to_angle(3.0)
    with pytest.raises(ValueError, match="square root"):
        metrics.frobenius_to_angle(-1.0)
    assert metrics.frobenius_to_angle(metrics.FROBENIUS_MAX + 1e-12) == pytest.approx(np.pi)


def test_frobenius_to_angle_rejects_a_non_finite_input():
    for bad in (np.array([1.0, np.nan]), np.array([np.nan, np.nan]), np.inf, -np.inf):
        with pytest.raises(ValueError, match="must be finite"):
            metrics.frobenius_to_angle(bad)
    good = np.array([0.0, 1.0, metrics.FROBENIUS_MAX])
    assert np.all(np.isfinite(metrics.frobenius_to_angle(good)))


def _poses_with_rotation_residuals(rng, theta: np.ndarray) -> tuple[PoseSet, Calibration]:
    rig = sim.make_rig(rng, mount="eye_to_hand")
    clean = sim.poses_from_views(rig, sim.orbit_views(rng, len(theta)))
    R, t = se3.to_Rt(clean.cam_T_target)
    u = rng.normal(size=(len(theta), 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    perturbed = R @ se3.exp_so3(u * np.asarray(theta, dtype=float)[:, None])
    poses = PoseSet(clean.base_T_gripper, se3.from_Rt(perturbed, t), mount="eye_to_hand")
    return poses, _truth(rig, len(theta))


def _poses_with_translation_residuals(rng, magnitude: np.ndarray) -> tuple[PoseSet, Calibration]:
    rig = sim.make_rig(rng, mount="eye_to_hand")
    clean = sim.poses_from_views(rig, sim.orbit_views(rng, len(magnitude)))
    R, t = se3.to_Rt(clean.cam_T_target)
    u = rng.normal(size=(len(magnitude), 3))
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    shifted = t + u * np.asarray(magnitude, dtype=float)[:, None]
    poses = PoseSet(clean.base_T_gripper, se3.from_Rt(R, shifted), mount="eye_to_hand")
    return poses, _truth(rig, len(magnitude))


def test_residual_construction_hits_the_requested_angles(rng):
    theta = np.array([0.1, 0.4, 1.3, 2.2, 0.7, 1.9]) * DEG
    poses, cal = _poses_with_rotation_residuals(rng, theta)
    assert np.allclose(metrics.residual_angles(poses, cal), theta, atol=1e-14)
    assert metrics.et(poses, cal) < 1e-15


def test_et_is_the_mean_of_the_norms_and_not_any_other_reduction(rng):
    magnitude = np.concatenate([np.full(4, 0.002), np.full(4, 0.008)])
    poses, cal = _poses_with_translation_residuals(rng, magnitude)

    dt = metrics.translation_residuals(poses, cal)
    assert np.allclose(np.linalg.norm(dt, axis=-1), magnitude, atol=1e-15)
    assert np.max(metrics.residual_angles(poses, cal)) < 1e-15

    assert metrics.et(poses, cal) == pytest.approx(0.005, rel=1e-12)
    assert float(np.sqrt(np.mean(np.linalg.norm(dt, axis=-1) ** 2))) == pytest.approx(
        0.0058309519, rel=1e-8
    )
    assert float(np.mean(np.abs(dt))) == pytest.approx(0.0024473940, rel=1e-8)


def test_eR1_and_eR2_rank_two_residual_sets_oppositely(rng):
    tight, cal_t = _poses_with_rotation_residuals(rng, np.full(8, 1.0 * DEG))
    spread, cal_s = _poses_with_rotation_residuals(
        rng, np.concatenate([np.full(4, 0.2 * DEG), np.full(4, 1.7 * DEG)])
    )

    r1_tight, r1_spread = metrics.eR1(tight, cal_t), metrics.eR1(spread, cal_s)
    r2_tight, r2_spread = metrics.eR2(tight, cal_t), metrics.eR2(spread, cal_s)

    assert r2_tight == pytest.approx(1.0, abs=1e-12)
    assert r2_spread == pytest.approx(0.95, abs=1e-12)
    assert r1_tight == pytest.approx(6.092194e-04, rel=1e-6)
    assert r1_spread == pytest.approx(8.924644e-04, rel=1e-6)

    assert r2_spread < r2_tight
    assert r1_spread > r1_tight
    assert r1_spread / r1_tight == pytest.approx(1.46493, rel=1e-4)
    assert r2_spread / r2_tight == pytest.approx(0.95, rel=1e-12)

    agree = metrics.rank_agreement([r1_tight, r1_spread], [r2_tight, r2_spread])
    assert agree.tau == pytest.approx(-1.0)
    assert agree.n_inverted == 1


def test_eR1_is_the_second_moment_the_bridge_says_it_is(rng):
    theta = np.concatenate([np.full(4, 0.2 * DEG), np.full(4, 1.7 * DEG)])
    poses, cal = _poses_with_rotation_residuals(rng, theta)

    assert metrics.eR1(poses, cal) == pytest.approx(np.mean(8.0 * np.sin(0.5 * theta) ** 2))
    rms_deg = metrics.frobenius_to_angle(np.sqrt(metrics.eR1(poses, cal))) / DEG
    assert rms_deg == pytest.approx(1.210351, rel=1e-6)
    assert rms_deg > metrics.eR2(poses, cal)
    cv = np.std(theta) / np.mean(theta)
    assert rms_deg / metrics.eR2(poses, cal) == pytest.approx(np.sqrt(1.0 + cv**2), rel=1e-4)


def test_shah_accuracy_is_a_bounded_reparameterisation_of_eR1(rng):
    theta = np.linspace(0.0, np.pi, 9)
    poses, cal = _poses_with_rotation_residuals(rng, theta)
    acc = metrics.shah_accuracy(poses, cal)

    assert acc.shape == (len(poses),)
    assert np.allclose(acc, 1.0 - np.sin(0.5 * theta) ** 2, atol=1e-14)
    assert acc[0] == pytest.approx(1.0, abs=1e-14)
    assert acc[-1] == pytest.approx(0.0, abs=1e-14)
    assert np.all(acc >= -1e-14) and np.all(acc <= 1.0 + 1e-14)
    assert np.mean(acc) == pytest.approx(1.0 - metrics.eR1(poses, cal) / 8.0)


def _two_candidates(rng, offset_m=0.005, angle_deg=0.3):
    rig = sim.make_rig(rng, mount="eye_in_hand")
    poses = sim.poses_from_views(rig, sim.orbit_views(rng, 10))
    shift = se3.exp_se3(np.array([offset_m, 0.0, 0.0, 0.0, 0.0, 0.0]))
    turn = se3.exp_se3(np.array([0.0, 0.0, 0.0, 0.0, 0.0, angle_deg * DEG]))
    return rig, poses, rig.X @ shift, rig.X @ turn


def _rescaled(poses, rig, X_shift, X_turn, s):
    ps = PoseSet(
        _scale_length(poses.base_T_gripper, s),
        _scale_length(poses.cam_T_target, s),
        mount="eye_in_hand",
    )
    Z = _scale_length(rig.Z, s)
    shift = Calibration(X=_scale_length(X_shift, s), Z=Z, mount="eye_in_hand", method="shift")
    turn = Calibration(X=_scale_length(X_turn, s), Z=Z, mount="eye_in_hand", method="turn")
    return ps, shift, turn


def test_eC_rank_order_flips_with_the_length_unit(rng):
    rig, poses, X_shift, X_turn = _two_candidates(rng)

    ps_m, shift_m, turn_m = _rescaled(poses, rig, X_shift, X_turn, 1.0)
    ps_mm, shift_mm, turn_mm = _rescaled(poses, rig, X_shift, X_turn, 1000.0)

    ec_m = np.array([metrics.eC(ps_m, shift_m), metrics.eC(ps_m, turn_m)])
    ec_mm = np.array([metrics.eC(ps_mm, shift_mm), metrics.eC(ps_mm, turn_mm)])

    assert ec_m == pytest.approx([2.500000e-04, 5.483101e-04], rel=1e-6)
    assert ec_mm == pytest.approx([2.500000e02, 5.483101e-04], rel=1e-6)

    assert np.argmin(ec_m) == 0
    assert np.argmin(ec_mm) == 1
    assert metrics.rank_agreement(ec_m, ec_mm).tau == pytest.approx(-1.0)

    assert metrics.eR1(ps_m, turn_m) == pytest.approx(metrics.eR1(ps_mm, turn_mm), rel=1e-12)
    assert metrics.et(ps_mm, shift_mm) == pytest.approx(1000.0 * metrics.et(ps_m, shift_m))


def test_strobl_cost_keeps_the_ranking_across_the_same_unit_change(rng):
    rig, poses, X_shift, X_turn = _two_candidates(rng)
    ps_m, shift_m, turn_m = _rescaled(poses, rig, X_shift, X_turn, 1.0)
    ps_mm, shift_mm, turn_mm = _rescaled(poses, rig, X_shift, X_turn, 1000.0)

    sigma_rot = 0.1 * DEG
    in_m = np.array(
        [
            metrics.strobl_cost(ps_m, shift_m, sigma_rot, 1e-3),
            metrics.strobl_cost(ps_m, turn_m, sigma_rot, 1e-3),
        ]
    )
    in_mm = np.array(
        [
            metrics.strobl_cost(ps_mm, shift_mm, sigma_rot, 1.0),
            metrics.strobl_cost(ps_mm, turn_mm, sigma_rot, 1.0),
        ]
    )
    assert in_m == pytest.approx(in_mm, rel=1e-12)
    assert np.argmin(in_m) == np.argmin(in_mm) == 1
    assert metrics.rank_agreement(in_m, in_mm).tau == pytest.approx(1.0)

    # 10 * (5/1)^2, and 10 * (0.3/0.1)^2 plus 26.788 from the translation
    assert in_m == pytest.approx([250.0, 116.787655428], rel=1e-9)

    coarse_turn = metrics.strobl_cost(ps_m, turn_m, 2.0 * sigma_rot, 1e-3)
    assert in_m[1] - coarse_turn == pytest.approx(90.0 * (1.0 - 0.25), rel=1e-12)
    assert metrics.strobl_cost(ps_m, shift_m, 2.0 * sigma_rot, 1e-3) == pytest.approx(
        in_m[0], rel=1e-12
    )


def test_eC_is_the_rotation_residual_plus_the_translation_residual(rng):
    rig, poses, X_shift, _ = _two_candidates(rng)
    cal = Calibration(X=X_shift, Z=rig.Z, mount="eye_in_hand", method="shift")
    dt = metrics.translation_residuals(poses, cal)
    expect = metrics.eR1(poses, cal) + np.mean(np.sum(dt**2, axis=-1))
    assert metrics.eC(poses, cal, reduce="mean") == pytest.approx(expect, rel=1e-12)
    assert metrics.eC(poses, cal) == pytest.approx(len(poses) * expect, rel=1e-12)


def test_translation_residual_keeps_the_direction_its_docstring_promises(rng):
    rig, poses, X_shift, _ = _two_candidates(rng)
    cal = Calibration(X=X_shift, Z=rig.Z, mount="eye_in_hand", method="shift")
    expect = se3.to_Rt(poses.A)[0] @ se3.to_Rt(rig.X)[0] @ np.array([0.005, 0.0, 0.0])

    dt = metrics.translation_residuals(poses, cal)
    assert dt.shape == (len(poses), 3)
    assert np.allclose(dt, expect, atol=1e-15)
    assert np.all(np.sum(dt * expect, axis=-1) > 0)
    assert metrics.et(poses, cal) == pytest.approx(0.005, rel=1e-12)


def test_eC_rejects_an_unknown_reduction(rng):
    _, poses, cal = _clean_session(rng, n=4)
    with pytest.raises(ValueError, match="'sum' or 'mean'"):
        metrics.eC(poses, cal, reduce="rms")


def test_strobl_translation_residual_is_symmetrised(rng):
    rig, poses, _, X_turn = _two_candidates(rng)
    cal = Calibration(X=X_turn, Z=rig.Z, mount="eye_in_hand", method="turn")

    assert metrics.et(poses, cal) < 1e-14
    rot, trans = metrics.strobl_residuals(poses, cal)
    assert np.allclose(rot, 0.3 * DEG, atol=1e-12)
    assert np.min(trans) > 1e-4

    lever = np.linalg.norm(se3.to_Rt(rig.Z @ poses.B)[1], axis=-1)
    assert np.all(trans <= 0.5 * lever * (0.3 * DEG) + 1e-12)


def test_the_symmetrisation_is_only_visible_when_both_halves_of_X_are_wrong(rng):
    rig = sim.make_rig(rng, mount="eye_in_hand")
    poses = sim.poses_from_views(rig, sim.orbit_views(rng, 12))
    wrong = se3.exp_se3(np.array([0.005, 0.0, 0.0, 0.0, 0.0, 0.3 * DEG]))
    cal = Calibration(X=rig.X @ wrong, Z=rig.Z, mount="eye_in_hand", method="both wrong")

    AX, ZB = poses.A @ cal.X, cal.Z @ poses.B
    forward = np.linalg.norm(se3.to_Rt(AX)[1] - se3.to_Rt(ZB)[1], axis=-1)
    backward = np.linalg.norm(
        se3.to_Rt(se3.inverse(AX))[1] - se3.to_Rt(se3.inverse(ZB))[1], axis=-1
    )
    assert np.min(np.abs(forward - backward)) > 2e-4

    rot, trans = metrics.strobl_residuals(poses, cal)
    assert np.allclose(rot, 0.3 * DEG, atol=1e-15)
    assert np.allclose(trans, 0.5 * (forward + backward), atol=1e-15)
    assert np.mean(forward) * 1e3 == pytest.approx(4.999994288, rel=1e-9)
    assert np.mean(backward) * 1e3 == pytest.approx(5.149562259, rel=1e-9)
    assert np.mean(trans) * 1e3 == pytest.approx(5.074778274, rel=1e-9)

    assert metrics.et(poses, cal) * 1e3 == pytest.approx(np.mean(forward) * 1e3, rel=1e-12)
    assert metrics.strobl_cost(poses, cal, 0.1 * DEG, 1e-3) == pytest.approx(
        430.157270724, rel=1e-9
    )


def test_cycle_error_and_et_disagree_when_the_rotation_is_wrong(rng):
    rig, poses, _, X_turn = _two_candidates(rng)
    cal = Calibration(X=X_turn, Z=rig.Z, mount="eye_in_hand", method="turn")
    rot_deg, trans_mm = metrics.cycle_error(poses, cal)
    assert metrics.et(poses, cal) * 1e3 < 1e-9
    assert np.min(trans_mm) > 0.1

    assert np.allclose(rot_deg, 0.3, atol=1e-12)
    assert np.max(rot_deg) * DEG == pytest.approx(0.005235987756, rel=1e-9)

    _, poses_ok, cal_ok = _clean_session(rng, n=6)
    rot_deg, trans_mm = metrics.cycle_error(poses_ok, cal_ok)
    assert np.max(rot_deg) < 1e-12 and np.max(trans_mm) < 1e-9


def test_strobl_cost_rejects_a_missing_weight(rng):
    _, poses, cal = _clean_session(rng, n=4)
    with pytest.raises(ValueError, match="sigmas must be positive"):
        metrics.strobl_cost(poses, cal, 0.0, 1.0)
    with pytest.raises(ValueError, match="right for every rig"):
        metrics.strobl_cost(poses, cal, 1.0, -1.0)


def test_prediction_error_of_the_true_rig_is_exactly_the_injected_noise(rng):
    s = sim.session(rng, mount="eye_in_hand", n=15, views="orbit", noise=NOISE)
    rot, trans = metrics.prediction_error(_truth(s.rig), s.poses)
    ref_rot, ref_trans = se3.pose_error(s.poses.cam_T_target, s.clean.cam_T_target)
    assert np.allclose(rot, ref_rot, atol=1e-14)
    assert np.allclose(trans, ref_trans, atol=1e-14)


@pytest.mark.parametrize("mount", ["eye_in_hand", "eye_to_hand"])
def test_prediction_error_is_zero_for_both_mounts(rng, mount):
    _, poses, cal = _clean_session(rng, mount=mount, n=8)
    rot, trans = metrics.prediction_error(cal, poses)
    assert np.max(rot) < 1e-13 and np.max(trans) < 1e-14


def test_holdout_splits_are_disjoint_and_cover_every_shot(rng):
    rig, poses, _ = _clean_session(rng, n=17)
    h = metrics.holdout(poses, _fitter(rig), n_splits=4, rng=np.random.default_rng(3))
    test_sets = [set(f.test.tolist()) for f in h.folds]
    assert sum(len(t) for t in test_sets) == 17
    assert set().union(*test_sets) == set(range(17))
    for i, a in enumerate(test_sets):
        for b in test_sets[i + 1 :]:
            assert not (a & b)
    for f in h.folds:
        assert not (set(f.train.tolist()) & set(f.test.tolist()))
        assert len(f.train) + len(f.test) == 17
        assert len(f.rot_rad) == len(f.test)
        assert len(f.train_rot_rad) == len(f.train)
        assert "train" in repr(f)
    assert len(h.train_rot_rad) == 3 * 17


def test_holdout_is_deterministic_given_a_seed(rng):
    rig, poses, _ = _clean_session(rng, n=12)
    fit = _fitter(rig)
    a = metrics.holdout(poses, fit, n_splits=4, rng=np.random.default_rng(11))
    b = metrics.holdout(poses, fit, n_splits=4, rng=np.random.default_rng(11))
    for fa, fb in zip(a.folds, b.folds, strict=True):
        assert np.array_equal(fa.test, fb.test)
        assert np.array_equal(fa.train, fb.train)
    assert np.array_equal(a.rot_rad, b.rot_rad)
    assert np.array_equal(a.trans_m, b.trans_m)

    c = metrics.holdout(poses, fit, n_splits=4, rng=np.random.default_rng(12))
    assert any(
        not np.array_equal(fa.test, fc.test)
        for fa, fc in zip(a.folds, c.folds, strict=True)
    )


def test_holdout_without_an_rng_keeps_capture_order(rng):
    rig, poses, _ = _clean_session(rng, n=12)
    h = metrics.holdout(poses, _fitter(rig), n_splits=4)
    assert [f.test.tolist() for f in h.folds] == [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]


def test_holdout_rejects_splits_it_cannot_make(rng):
    rig, poses, _ = _clean_session(rng, n=6)
    fit = _fitter(rig)
    with pytest.raises(ValueError, match="at least 2"):
        metrics.holdout(poses, fit, n_splits=1)
    with pytest.raises(ValueError, match="exceeds the 6 shots"):
        metrics.holdout(poses, fit, n_splits=7)
    with pytest.raises(TypeError, match="PoseSet"):
        metrics.holdout(poses.base_T_gripper, fit, n_splits=2)

    rig2, pair, _ = _clean_session(rng, n=2)
    with pytest.raises(ValueError, match="fewer splits"):
        metrics.holdout(pair, _fitter(rig2), n_splits=2)


def test_holdout_rejects_a_fit_that_cannot_predict(rng):
    rig, poses, _ = _clean_session(rng, n=8)

    def no_z(subset: PoseSet) -> Calibration:
        return Calibration(X=rig.X, mount=subset.mount, method="X only")

    with pytest.raises(ValueError, match="recover_Z"):
        metrics.holdout(poses, no_z, n_splits=4)

    with pytest.raises(TypeError, match="expected a Calibration"):
        metrics.holdout(poses, lambda subset: subset, n_splits=4)


def test_holdout_refuses_a_fit_that_answers_for_the_other_mount(rng):
    rig, poses, _ = _clean_session(rng, mount="eye_in_hand", n=8)

    def wrong_mount(subset: PoseSet) -> Calibration:
        return Calibration(X=rig.X, Z=rig.Z, mount="eye_to_hand", method="wrong mount")

    with pytest.raises(ValueError, match="mount mismatch"):
        metrics.prediction_error(wrong_mount(poses), poses)
    with pytest.raises(ValueError, match="mount"):
        metrics.holdout(poses, wrong_mount, n_splits=4)


def test_held_out_error_exceeds_the_in_sample_residual():
    # tolerances here and in the next two are five sigma over ten root seeds
    root = np.random.default_rng(SEED)
    rot_gaps, trans_gaps = [], []
    held_rot, held_trans, train_rot, train_trans = [], [], [], []
    for _ in range(40):
        rng = np.random.default_rng(root.integers(1 << 62))
        s = sim.session(rng, mount="eye_in_hand", n=10, views="orbit", noise=NOISE)
        h = metrics.holdout(s.poses, _fitter(s.rig), n_splits=5)
        assert all(f.cal.converged for f in h.folds)
        rot_gaps.append(h.rot_gap)
        trans_gaps.append(h.trans_gap)
        held_rot.append(np.degrees(h.rot_rms))
        held_trans.append(h.trans_rms * 1e3)
        train_rot.append(np.degrees(h.train_rot_rms))
        train_trans.append(h.train_trans_rms * 1e3)

    assert min(rot_gaps) > 1.0, "40 of 40 sessions, or it is not a property of the procedure"
    assert min(trans_gaps) > 1.0

    assert np.mean(rot_gaps) == pytest.approx(1.311, abs=0.03)
    assert np.mean(trans_gaps) == pytest.approx(1.318, abs=0.10)

    assert 1.0 < min(rot_gaps) < 1.25
    assert 1.35 < max(rot_gaps) < 2.2
    assert 1.0 < min(trans_gaps) < 1.25
    assert 1.35 < max(trans_gaps) < 2.2

    assert np.mean(train_rot) == pytest.approx(0.0763, rel=0.10)
    assert np.mean(train_trans) == pytest.approx(0.7939, rel=0.10)
    assert np.mean(held_rot) == pytest.approx(0.1001, rel=0.10)
    assert np.mean(held_trans) == pytest.approx(1.0460, rel=0.10)

    assert h.rot_rms == pytest.approx(float(np.sqrt(np.mean(h.rot_rad**2))), rel=1e-14)
    assert h.trans_rms == pytest.approx(float(np.sqrt(np.mean(h.trans_m**2))), rel=1e-14)
    assert h.train_rot_rms == pytest.approx(
        float(np.sqrt(np.mean(h.train_rot_rad**2))), rel=1e-14
    )
    assert h.train_trans_rms == pytest.approx(
        float(np.sqrt(np.mean(h.train_trans_m**2))), rel=1e-14
    )
    assert h.rot_rms > np.mean(np.abs(h.rot_rad))


def test_the_headline_gap_does_not_need_a_fitter_seeded_from_the_truth():
    root = np.random.default_rng(SEED)
    closed, seeded = [], []
    for _ in range(12):
        rng = np.random.default_rng(root.integers(1 << 62))
        s = sim.session(rng, mount="eye_in_hand", n=10, views="orbit", noise=NOISE)
        hc = metrics.holdout(s.poses, _closed_form_fitter, n_splits=5)
        hs = metrics.holdout(s.poses, _fitter(s.rig), n_splits=5)
        assert all(f.cal.converged for f in hc.folds)
        closed.append((hc.rot_gap, hc.trans_gap))
        seeded.append((hs.rot_gap, hs.trans_gap))

    closed, seeded = np.array(closed), np.array(seeded)
    assert np.max(np.abs(closed - seeded)) < 1e-6
    assert np.mean(closed[:, 0]) == pytest.approx(1.303, abs=0.13)
    assert np.mean(closed[:, 1]) == pytest.approx(1.307, abs=0.08)


def test_the_gap_shrinks_as_shots_are_added():
    root = np.random.default_rng(SEED)
    gaps = {}
    for n in (10, 40):
        rot = []
        for _ in range(12):
            rng = np.random.default_rng(root.integers(1 << 62))
            s = sim.session(rng, mount="eye_in_hand", n=n, views="orbit", noise=NOISE)
            rot.append(metrics.holdout(s.poses, _fitter(s.rig), n_splits=5).rot_gap)
        gaps[n] = float(np.mean(rot))
    assert gaps[40] < gaps[10]
    assert gaps[10] == pytest.approx(1.303, abs=0.13)
    assert gaps[40] == pytest.approx(1.061, abs=0.025)


def test_ground_truth_error_recovers_a_known_offset(rng):
    rig = sim.make_rig(rng, mount="eye_in_hand")
    axis = np.array([0.0, 0.0, 1.0])
    cal = Calibration(
        X=rig.X @ se3.from_Rt(se3.exp_so3(0.2 * DEG * axis), [0.004, 0.0, 0.0]),
        Z=rig.Z @ se3.from_Rt(se3.exp_so3(0.5 * DEG * axis), [0.0, -0.011, 0.0]),
        mount="eye_in_hand",
        method="offset",
    )
    gt = metrics.ground_truth_error(cal, rig)
    assert gt.X_rot_rad == pytest.approx(0.2 * DEG, rel=1e-12)
    assert gt.X_trans_m == pytest.approx(0.004, rel=1e-12)
    assert gt.Z_rot_rad == pytest.approx(0.5 * DEG, rel=1e-12)
    assert gt.Z_trans_m == pytest.approx(0.011, rel=1e-12)
    assert gt.X_rot_frobenius == pytest.approx(
        np.linalg.norm(se3.to_Rt(cal.X)[0] - se3.to_Rt(rig.X)[0]), rel=1e-12
    )
    assert "X" in gt.summary() and "Z" in gt.summary()


def test_ground_truth_error_without_Z(rng):
    rig = sim.make_rig(rng, mount="eye_to_hand")
    cal = Calibration(X=rig.X, mount="eye_to_hand", method="X only")
    gt = metrics.ground_truth_error(cal, rig)
    assert gt.Z_rot_rad is None and gt.Z_trans_m is None
    assert "Z" not in gt.summary()


def test_ground_truth_error_rejects_a_mismatched_rig(rng):
    rig = sim.make_rig(rng, mount="eye_in_hand")
    cal = Calibration(X=rig.X, Z=rig.Z, mount="eye_to_hand", method="wrong mount")
    with pytest.raises(ValueError, match="mount mismatch"):
        metrics.ground_truth_error(cal, rig)
    with pytest.raises(TypeError, match=r"sim\.Rig"):
        metrics.ground_truth_error(cal, "not a rig")


def test_rank_agreement_on_identical_and_reversed_orderings():
    a = [1.0, 2.0, 3.0, 4.0, 5.0]
    same = metrics.rank_agreement(a, [10.0, 20.0, 30.0, 40.0, 50.0])
    assert same.tau == pytest.approx(1.0)
    assert same.n_inverted == 0 and same.n_pairs == 10
    assert "tau" in same.summary()

    flipped = metrics.rank_agreement(a, list(reversed(a)))
    assert flipped.tau == pytest.approx(-1.0)
    assert flipped.n_inverted == 10
    assert flipped.inverted_fraction == pytest.approx(1.0)


def test_rank_agreement_counts_the_pairs_two_metrics_order_differently():
    agree = metrics.rank_agreement([1.0, 2.0, 3.0, 4.0], [1.0, 3.0, 2.0, 4.0])
    assert agree.n_inverted == 1
    assert agree.n_pairs == 6
    assert agree.tau == pytest.approx(1.0 - 2.0 * 1 / 6)


def test_rank_agreement_reports_a_saturated_metric_instead_of_raising():
    # Horn et al. 2023 Table II, six of seven methods at 0.04 deg
    agree = metrics.rank_agreement([0.04, 0.04, 0.04], [0.6, 12.0, 39.1])
    assert np.isnan(agree.tau) and np.isnan(agree.p_value)
    assert agree.n_tied == 3 and agree.n_inverted == 0


def test_rank_agreement_rejects_unusable_input():
    with pytest.raises(ValueError, match="same method order"):
        metrics.rank_agreement([1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="at least 2 methods"):
        metrics.rank_agreement([1.0], [2.0])
    with pytest.raises(ValueError, match="finite"):
        metrics.rank_agreement([1.0, np.inf], [1.0, 2.0])


def test_metrics_refuse_a_calibration_with_no_Z(rng):
    _, poses, cal = _clean_session(rng, n=5)
    x_only = Calibration(X=cal.X, mount=cal.mount, method="X only")
    for fn in (metrics.eR1, metrics.eR2, metrics.et, metrics.eC, metrics.residual_angles):
        with pytest.raises(ValueError, match="recover_Z"):
            fn(poses, x_only)


def test_metrics_refuse_a_mount_mismatch(rng):
    _, poses, cal = _clean_session(rng, mount="eye_in_hand", n=5)
    other = Calibration(X=cal.X, Z=cal.Z, mount="eye_to_hand", method="wrong mount")
    with pytest.raises(ValueError, match="mount mismatch"):
        metrics.eR2(poses, other)
    with pytest.raises(ValueError, match="mount mismatch"):
        metrics.prediction_error(other, poses)


def test_metrics_refuse_the_wrong_types(rng):
    _, poses, cal = _clean_session(rng, n=5)
    with pytest.raises(TypeError, match="expected a PoseSet"):
        metrics.eR1(poses.A, cal)
    with pytest.raises(TypeError, match="expected a Calibration"):
        metrics.eR1(poses, cal.X)
    with pytest.raises(TypeError, match="expected a PoseSet"):
        metrics.prediction_error(cal, poses.A)
