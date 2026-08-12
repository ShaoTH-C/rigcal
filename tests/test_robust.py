from __future__ import annotations

import warnings

import numpy as np
import pytest

from rigcal import se3, sim
from rigcal import uncertainty as U
from rigcal.data import MotionSet, PoseSet
from rigcal.solvers import mle, robust
from rigcal.solvers.motion import DegenerateMotionWarning, park

SENSOR = U.SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)
GATE = robust.DEFAULT_THRESHOLD
SEEDS = (20260801, 20260802, 20260803, 20260804, 20260805)


def contaminated(seed, n=24, rate=0.25, kind="gross"):
    rng = np.random.default_rng(seed)
    return sim.session(
        rng, n=n, noise=sim.NoiseModel(0.05, 0.5, outlier_rate=rate, outlier_kind=kind)
    )


def least_squares(poses):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DegenerateMotionWarning)
        X = park(poses.motions("all"))
    return mle.refine(poses, X, mle.recover_Z(poses, X), sigma=SENSOR)


def trans_mm(X, rig):
    return float(se3.pose_error(X, rig.X)[1]) * 1e3


def rot_deg(X, rig):
    return float(np.degrees(se3.pose_error(X, rig.X)[0]))


def test_mad_scale_recovers_a_known_scale():
    rng = np.random.default_rng(0)
    s_t, s_r = 0.8e-3, np.radians(0.07)
    clean = rng.normal(size=(4000, 6)) * np.array([s_t] * 3 + [s_r] * 3)
    t, rot = robust.mad_scale(clean)
    assert abs(t / s_t - 1.0) < 0.05, f"translation scale off by {t / s_t - 1:.1%}"
    assert abs(rot / s_r - 1.0) < 0.05, f"rotation scale off by {rot / s_r - 1:.1%}"


def test_mad_scale_inflates_under_contamination_by_exactly_the_predicted_amount():
    # 30 percent outliers push the median to the 0.5 / 0.7 percentile of the clean half-normal
    from scipy.stats import norm

    rng = np.random.default_rng(0)
    s_t, s_r = 0.8e-3, np.radians(0.07)
    r = rng.normal(size=(4000, 6)) * np.array([s_t] * 3 + [s_r] * 3)
    bad = rng.random(4000) < 0.3
    r[bad] += rng.normal(size=(int(bad.sum()), 6)) * np.array([0.05] * 3 + [0.3] * 3)

    predicted = norm.ppf(0.5 * (1.0 + 0.5 / 0.7)) / norm.ppf(0.75)
    t, rot = robust.mad_scale(r)
    assert abs(t / s_t / predicted - 1.0) < 0.03, f"{t / s_t:.3f} against {predicted:.3f}"
    assert abs(rot / s_r / predicted - 1.0) < 0.03, f"{rot / s_r:.3f} against {predicted:.3f}"
    assert np.std(r[:, :3]) / s_t > 20.0


def test_mad_scale_keeps_the_two_units_apart():
    r = np.zeros((100, 6))
    r[:, :3] = np.linspace(-1e-3, 1e-3, 100)[:, None]
    r[:, 3:] = np.linspace(-1.0, 1.0, 100)[:, None]
    t, rot = robust.mad_scale(r)
    assert 900 < rot / t < 1100


def test_mad_scale_rejects_the_wrong_shape():
    with pytest.raises(ValueError, match=r"\(N, 6\) twists"):
        robust.mad_scale(np.zeros((10, 3)))
    with pytest.raises(ValueError, match="at least one residual"):
        robust.mad_scale(np.zeros((0, 6)))


def test_mad_consistency_constant_is_the_normal_quartile():
    from scipy.stats import norm

    assert abs(robust.MAD_CONSISTENCY - 1.0 / norm.ppf(0.75)) < 1e-12


@pytest.mark.parametrize("kind", ["gross", "flip"])
def test_msac_recovers_close_to_the_oracle_while_least_squares_does_not(kind):
    for seed in SEEDS:
        s = contaminated(seed, kind=kind)
        plain = trans_mm(least_squares(s.poses).X, s.rig)
        oracle = trans_mm(least_squares(s.poses.subset(~s.outliers)).X, s.rig)
        r = robust.msac(s.poses, SENSOR, seed=0)
        robust_err = trans_mm(r.calibration.X, s.rig)

        assert plain > 15.0, f"seed {seed}: least squares only missed by {plain:.3f} mm"
        assert robust_err < 1.0, f"seed {seed}: msac missed by {robust_err:.3f} mm"
        assert robust_err < 1.5 * oracle + 0.1, (
            f"seed {seed}: msac {robust_err:.3f} mm against an oracle {oracle:.3f} mm"
        )
        assert rot_deg(r.calibration.X, s.rig) < 0.1


@pytest.mark.parametrize("kind", ["gross", "flip"])
def test_the_inlier_mask_finds_the_planted_outliers(kind):
    # the 0.99 gate drops about 1 percent of the clean shots
    for seed in SEEDS:
        s = contaminated(seed, kind=kind)
        r = robust.msac(s.poses, SENSOR, seed=0)
        wrong = int(np.count_nonzero(r.inliers == s.outliers))
        assert wrong <= 2, (
            f"seed {seed}: {wrong} shots misclassified, planted "
            f"{np.flatnonzero(s.outliers)}, rejected {np.flatnonzero(~r.inliers)}"
        )
        assert np.array_equal(r.inliers, r.calibration.inliers)
        assert r.calibration.n_shots == len(s.poses)


def test_the_gate_rejects_about_one_percent_of_clean_shots():
    rejected = total = 0
    for seed in range(20260801, 20260821):
        s = contaminated(seed, rate=0.0)
        r = robust.msac(s.poses, SENSOR, outlier_rate=0.1, seed=0)
        rejected += int(np.count_nonzero(~r.inliers))
        total += len(s.poses)
    assert rejected / total < 0.04, f"{rejected}/{total} clean shots rejected"


def test_scores_are_dimensionless_and_the_gate_defines_the_mask():
    s = contaminated(20260802)
    r = robust.msac(s.poses, SENSOR, seed=0)
    assert np.array_equal(r.inliers, r.scores <= r.threshold)
    assert abs(r.threshold - 16.8119) < 1e-3
    assert np.median(r.scores[r.inliers]) < 3.0 * 6.0
    assert r.support == pytest.approx(float(np.sum(np.minimum(r.scores, r.threshold))))
    assert "msac" in str(r) and "inlier shots" in str(r)


def test_breakdown_sweep():
    curve = {}
    for rate in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        errors = []
        for seed in SEEDS:
            s = contaminated(seed, rate=rate)
            r = robust.msac(s.poses, SENSOR, outlier_rate=max(rate, 0.1), seed=0)
            errors.append(trans_mm(r.calibration.X, s.rig))
        curve[rate] = (float(np.median(errors)), max(errors))

    for rate, (median, worst) in curve.items():
        assert median < 1.0, f"rate {rate}: median error {median:.3f} mm\n{curve}"
        assert worst < 2.0, f"rate {rate}: worst error {worst:.3f} mm\n{curve}"
    assert curve[0.5][0] < 4.0 * curve[0.0][0] + 0.3


def _motion_budget(rate, confidence=0.99):
    w = max(1.0 - rate, 0.1)
    return max(1, int(np.ceil(np.log1p(-confidence) / np.log1p(-(w**2)))))


def _motion_level_msac(poses, *, n_trials, seed=0):
    motions = poses.motions("all")
    rng = np.random.default_rng(seed)
    best, best_cost = None, np.inf
    for _ in range(n_trials):
        sub = motions.subset(rng.choice(len(motions), 2, replace=False))
        with warnings.catch_warnings():
            warnings.simplefilter("error", DegenerateMotionWarning)
            try:
                X = park(sub)
            except (DegenerateMotionWarning, ValueError, np.linalg.LinAlgError):
                continue
        info = np.linalg.inv(U.motion_residual_blocks(poses, motions, X, SENSOR))
        r = mle.residual_axxb(X, motions)
        e2 = np.einsum("ni,nij,nj->n", r, info, r)
        cost = float(np.sum(np.minimum(e2, GATE)))
        if cost < best_cost:
            best_cost, best = cost, e2
    keep = best <= GATE
    if np.count_nonzero(keep) < 2:
        keep = best <= np.median(best)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DegenerateMotionWarning)
        sub = motions.subset(keep)
        X = park(sub)
    return mle.refine(sub, X, sigma=SENSOR)


def test_the_motion_level_contamination_is_worse_than_the_shot_level_one():
    for rate in (0.25, 0.45):
        for seed in SEEDS:
            s = contaminated(seed, rate=rate)
            if s.n_outliers == 0:
                continue
            m = s.poses.motions("all")
            bad = s.outliers[m.pairs[:, 0]] | s.outliers[m.pairs[:, 1]]
            assert bad.mean() > s.outliers.mean(), (
                f"seed {seed}: {s.outliers.mean():.0%} of shots but only "
                f"{bad.mean():.0%} of motions"
            )


def test_shot_level_versus_motion_level():
    summary = {}
    for rate in (0.25, 0.45):
        budget = _motion_budget(rate)
        shot, thrifty, generous = [], [], []
        for seed in SEEDS:
            s = contaminated(seed, rate=rate)
            best = robust.msac(s.poses, SENSOR, outlier_rate=rate, seed=0)
            shot.append(trans_mm(best.calibration.X, s.rig))
            thrifty.append(trans_mm(_motion_level_msac(s.poses, n_trials=budget).X, s.rig))
            generous.append(trans_mm(_motion_level_msac(s.poses, n_trials=200).X, s.rig))
        summary[rate] = (max(shot), max(thrifty), max(generous))

    assert summary[0.25][0] < 1.0 and summary[0.25][1] < 2.0, summary
    assert summary[0.45][0] < 1.0, f"shot level broke down at 0.45: {summary}"
    assert summary[0.45][1] > 10.0 * summary[0.45][0], (
        f"motion level at its own budget did NOT break down at 0.45: {summary}"
    )


def test_msac_names_the_bad_shot():
    s = contaminated(20260805)
    r = robust.msac(s.poses, SENSOR, seed=0)
    rejected = {s.poses.label(int(k)) for k in np.flatnonzero(~r.inliers)}
    planted = {s.poses.label(int(k)) for k in np.flatnonzero(s.outliers)}
    assert all(name.startswith("shot") for name in rejected)
    assert len(rejected & planted) >= len(planted) - 1, f"rejected {rejected}, planted {planted}"


def test_same_seed_same_answer():
    s = contaminated(20260803, rate=0.3)
    a = robust.msac(s.poses, SENSOR, seed=3)
    b = robust.msac(s.poses, SENSOR, seed=3)
    assert np.array_equal(a.calibration.X, b.calibration.X)
    assert np.array_equal(a.calibration.Z, b.calibration.Z)
    assert np.array_equal(a.scores, b.scores) and np.array_equal(a.inliers, b.inliers)
    assert a.n_trials == b.n_trials and a.support == b.support


def test_enumeration_is_taken_below_the_budget_and_ignores_the_seed():
    # 220 triples, the axis guard refuses 4
    s = contaminated(20260805, n=12)
    a = robust.msac(s.poses, SENSOR, seed=0)
    b = robust.msac(s.poses, SENSOR, seed=12345)
    assert a.exhaustive and b.exhaustive
    assert a.calibration.info["search"] == "exhaustive"
    assert np.array_equal(a.calibration.X, b.calibration.X)
    assert a.n_trials == b.n_trials == 216

    big = contaminated(20260805, n=24)
    r = robust.msac(big.poses, SENSOR, seed=0)
    assert not r.exhaustive and r.calibration.info["search"] == "random"


def test_an_explicit_trial_count_forces_the_random_path():
    s = contaminated(20260805, n=12)
    r = robust.msac(s.poses, SENSOR, n_trials=8, seed=0)
    assert not r.exhaustive and r.n_trials <= 8


def test_the_search_does_not_stop_while_nothing_has_any_support():
    s = contaminated(20260804, rate=0.15)
    r = robust.msac(s.poses, SENSOR, outlier_rate=0.0, seed=0)
    assert int(np.count_nonzero(r.inliers)) >= robust.MIN_SAMPLE
    assert trans_mm(r.calibration.X, s.rig) < 1.0


def test_the_minimal_sample_is_three_shots():
    assert robust.MIN_SAMPLE == 3
    s = contaminated(20260801, n=4, rate=0.0)
    r = robust.msac(s.poses, SENSOR, seed=0)
    assert r.exhaustive and r.n_trials <= 4


def test_a_rig_with_no_usable_sample_is_refused_rather_than_guessed():
    rng = np.random.default_rng(4)
    s = sim.session(rng, n=10, views="turntable", noise=sim.NoiseModel(0.05, 0.5))
    with pytest.raises(ValueError, match="rotation axes further apart"):
        robust.msac(s.poses, SENSOR)


def test_the_axis_guard_refuses_a_parallel_sample():
    rng = np.random.default_rng(4)
    s = sim.session(rng, n=6, views="turntable", noise=sim.NoiseModel(0, 0))
    assert robust._hypothesis(s.poses, np.array([0, 1, 2])) is None

    good = contaminated(20260801, n=6, rate=0.0)
    assert robust._hypothesis(good.poses, np.array([0, 1, 2])) is not None


def test_a_bumped_mount_is_reported_as_a_contiguous_run():
    rng = np.random.default_rng(20260801)
    s = sim.session(rng, n=24, noise=sim.NoiseModel(0.05, 0.5))
    D = se3.exp_se3(np.array([2e-3, -1.5e-3, 3e-3, 0.01, -0.008, 0.006]))
    broken = s.poses.cam_T_target.copy()
    broken[16:] = se3.inverse(D) @ broken[16:]
    bumped = PoseSet(s.poses.base_T_gripper, broken, s.poses.mount, labels=s.poses.labels)

    r = robust.msac(bumped, SENSOR, seed=0)
    assert np.array_equal(np.flatnonzero(~r.inliers), np.arange(16, 24))
    assert trans_mm(r.calibration.X, s.rig) < 1.0
    assert any("mount that moved" in w for w in r.calibration.warnings)
    assert not r.calibration.trustworthy


def test_a_minority_consensus_is_flagged():
    s = contaminated(20260803, rate=0.45)
    r = robust.msac(s.poses, SENSOR, outlier_rate=0.45, seed=0)
    assert 2 * int(np.count_nonzero(r.inliers)) < len(s.poses)
    assert any("a minority" in w for w in r.calibration.warnings)


def test_an_impossible_gate_leaves_nothing_and_says_so():
    s = contaminated(20260801, rate=0.0)
    r = robust.msac(s.poses, (1e-9, 1e-9), seed=0)
    assert int(np.count_nonzero(r.inliers)) < robust.MIN_SAMPLE
    assert any("fewer than the 3" in w for w in r.calibration.warnings)


def test_rejection_that_leaves_a_degenerate_set_is_flagged():
    rng = np.random.default_rng(4)
    turn = sim.turntable_views(rng, 14)
    orbit = sim.orbit_views(rng, 2)
    s = sim.session(rng, n=16, views=np.concatenate([turn, orbit]), noise=sim.NoiseModel(0.02, 0.2))
    turntable_only = s.poses.subset(np.arange(14))
    notes = robust._fit(turntable_only, SENSOR, True)[1]
    assert notes and "rank deficient" in notes[0]
    assert robust._audit(s.poses, np.arange(16) < 14)

    carried = robust.irls(turntable_only, sigma=SENSOR)
    assert any("rank deficient" in w for w in carried.warnings), (
        "irls swallowed the closed form's degeneracy warning"
    )


def test_irls_repairs_what_least_squares_breaks():
    for seed in SEEDS:
        s = contaminated(seed)
        plain = trans_mm(least_squares(s.poses).X, s.rig)
        robust_fit = robust.irls(s.poses, sigma=SENSOR)
        assert trans_mm(robust_fit.X, s.rig) < 1.0, (
            f"seed {seed}: irls {trans_mm(robust_fit.X, s.rig):.3f} mm, ls {plain:.3f} mm"
        )
        assert trans_mm(robust_fit.X, s.rig) < 0.1 * plain
        assert robust_fit.method == "irls+huber"
        assert robust_fit.info["outer_iterations"] <= 5


def test_irls_estimates_its_own_scale_and_the_floor_can_stop_it():
    s = contaminated(20260802, rate=0.0)
    free = robust.irls(s.poses)
    assert not free.info["scale_floored"]
    assert 0.2e-3 < free.info["scale_trans_m"] < 5e-3

    floored = robust.irls(s.poses, sigma=(1.0, 1.0))
    assert floored.info["scale_floored"]
    assert floored.info["scale_trans_m"] == 1.0
    assert any("hit its floor" in w for w in floored.warnings)


@pytest.mark.parametrize("loss", ["l2", "huber", "cauchy"])
def test_irls_accepts_the_three_losses_and_l2_is_the_one_that_fails(loss):
    s = contaminated(20260805)
    cal = robust.irls(s.poses, loss=loss, sigma=SENSOR)
    assert cal.method == f"irls+{loss}"
    if loss == "l2":
        assert trans_mm(cal.X, s.rig) > 5.0
    else:
        assert trans_mm(cal.X, s.rig) < 1.0


def test_irls_starts_where_it_is_told():
    s = contaminated(20260801, rate=0.0)
    exact = robust.irls(s.poses, s.rig.X, s.rig.Z, sigma=SENSOR)
    default = robust.irls(s.poses, sigma=SENSOR)
    assert se3.pose_error(exact.X, default.X)[1] < 1e-6


def test_irls_rejects_a_loss_it_does_not_have():
    s = contaminated(20260801, rate=0.0)
    with pytest.raises(ValueError, match="unknown loss"):
        robust.irls(s.poses, loss="lorentzian")
    with pytest.raises(TypeError, match="takes a PoseSet"):
        robust.irls(s.poses.motions("all"))


def test_the_flip_signature_is_invisible_to_reprojection():
    rng = np.random.default_rng(3)
    s = sim.session(rng, n=200, noise=sim.NoiseModel(0, 0))
    mirrored = robust.mirror_pose(s.poses.cam_T_target)
    rot, trans = se3.pose_error(mirrored, s.poses.cam_T_target)

    assert np.max(trans) == 0.0
    assert 45.0 < np.degrees(np.median(rot)) < 65.0
    assert np.degrees(rot).min() > 1.0


def test_mirroring_twice_is_the_identity():
    rng = np.random.default_rng(3)
    s = sim.session(rng, n=50, noise=sim.NoiseModel(0, 0))
    back = robust.mirror_pose(robust.mirror_pose(s.poses.cam_T_target))
    assert np.max(np.abs(back - s.poses.cam_T_target)) < 1e-12


def test_the_mirror_agrees_with_a_real_pnp_second_branch():
    # small board far away, the default 6x9 at 0.7 m has no second branch
    from rigcal import pnp
    from rigcal.camera import Camera, checkerboard

    rng = np.random.default_rng(11)
    camera = Camera.pinhole()
    board = checkerboard(rows=4, cols=4, spacing=0.012)
    views = sim.orbit_views(rng, 60, distance_m=(2.5, 2.75), tilt_deg=15.0, offaxis_deg=3.0)
    agree = []
    for view in views:
        uv = camera.project(se3.transform_points(view, board))
        if not np.all(camera.in_view(uv)):
            continue
        noisy = uv + rng.normal(scale=0.3, size=uv.shape)
        res = pnp.solve_planar_pnp(board, noisy, camera, sigma_px=0.3)
        if res.alternate is None:
            continue
        rot = se3.pose_error(
            robust.mirror_pose(res.best.cam_T_target), res.alternate.cam_T_target
        )[0]
        agree.append(float(np.degrees(rot)))
    assert len(agree) >= 40
    assert np.median(agree) < 2.0, f"weak-perspective mirror off by {np.median(agree):.2f} deg"


def test_relabel_flips_recovers_the_labels():
    for n in (16, 24):
        exact = correct = total = 0
        for seed in range(20260801, 20260826):
            s = contaminated(seed, n=n, kind="flip")
            _, mask = robust.relabel_flips(s.poses)
            exact += int(np.array_equal(mask, s.outliers))
            correct += int(np.count_nonzero(mask == s.outliers))
            total += n
        assert exact >= 22, f"n={n}: only {exact}/25 sessions labelled exactly"
        assert correct / total > 0.98, f"n={n}: {correct}/{total} shot labels"


def test_relabelling_turns_a_broken_session_into_a_good_one():
    for seed in SEEDS:
        s = contaminated(seed, kind="flip")
        fixed, mask = robust.relabel_flips(s.poses)
        assert np.array_equal(mask, s.outliers)
        assert trans_mm(least_squares(s.poses).X, s.rig) > 15.0
        assert trans_mm(least_squares(fixed).X, s.rig) < 1.0


def test_relabelling_leaves_a_clean_session_alone():
    for seed in SEEDS:
        s = contaminated(seed, rate=0.0)
        fixed, mask = robust.relabel_flips(s.poses)
        assert not np.any(mask)
        assert np.array_equal(fixed.cam_T_target, s.poses.cam_T_target)


def test_relabelling_detects_but_does_not_discriminate():
    touched_bad = touched_clean = 0
    for seed in range(20260801, 20260811):
        s = contaminated(seed, n=16, kind="gross")
        _, mask = robust.relabel_flips(s.poses)
        touched_bad += int(np.count_nonzero(mask & s.outliers))
        touched_clean += int(np.count_nonzero(mask & ~s.outliers))
    assert touched_clean == 0, f"{touched_clean} clean shots relabelled"
    assert touched_bad > 0


def test_the_pitch_residual_fires_on_a_flip_too():
    from rigcal.diagnostics import screw_congruence

    s = contaminated(20260802, n=16, kind="flip")
    m = s.poses.motions("all")
    c = screw_congruence(m)
    bad = s.outliers[m.pairs[:, 0]] | s.outliers[m.pairs[:, 1]]

    ratios = [float(np.median(c[bad, k]) / np.median(c[~bad, k])) for k in (0, 1)]
    assert ratios[0] > 10.0, f"screw angle only separated by {ratios[0]:.1f}x"
    assert ratios[1] > 10.0, (
        f"the pitch residual separated by {ratios[1]:.1f}x, so it fires on a flip as hard as "
        "the angle does and cannot be used to tell a flip from any other fault"
    )


def test_relabel_flips_uses_a_pnp_alternate_when_given_one():
    from rigcal.pnp import PnPResult, PnPSolution

    s = contaminated(20260801, n=8, kind="flip")
    exact = robust.mirror_pose(s.poses.cam_T_target)
    results = [
        PnPResult(
            best=PnPSolution(s.poses.cam_T_target[k], 0.2, 24),
            alternate=PnPSolution(exact[k], 0.21, 24),
            ambiguity_ratio=1.05,
            covariance=np.eye(6) * 1e-8,
        )
        for k in range(len(s.poses))
    ]
    fixed, mask = robust.relabel_flips(s.poses, results)
    assert np.array_equal(mask, s.outliers)
    assert np.allclose(fixed.cam_T_target[mask], exact[mask])


def test_a_shot_with_no_second_branch_is_never_relabelled():
    from rigcal.pnp import PnPResult, PnPSolution

    s = contaminated(20260801, n=8, kind="flip")
    k = int(np.flatnonzero(s.outliers)[0])
    results = [None] * len(s.poses)
    results[k] = PnPResult(
        best=PnPSolution(s.poses.cam_T_target[k], 0.2, 24),
        alternate=None,
        ambiguity_ratio=float("inf"),
        covariance=np.eye(6) * 1e-8,
    )
    _, mask = robust.relabel_flips(s.poses, results)
    assert not mask[k]

    with pytest.raises(ValueError, match="one per shot"):
        robust.relabel_flips(s.poses, results[:3])


def test_msac_needs_shots_not_motions():
    s = contaminated(20260801, rate=0.0)
    with pytest.raises(TypeError, match="takes a PoseSet"):
        robust.msac(s.poses.motions("all"), SENSOR)
    with pytest.raises(TypeError, match="takes a PoseSet"):
        robust.relabel_flips(s.poses.motions("all"))


def test_msac_rejects_arguments_it_cannot_use():
    s = contaminated(20260801, n=8, rate=0.0)
    with pytest.raises(ValueError, match="more than 3 shots"):
        robust.msac(s.poses.subset(slice(0, 3)), SENSOR)
    with pytest.raises(ValueError, match="outlier_rate"):
        robust.msac(s.poses, SENSOR, outlier_rate=0.95)
    with pytest.raises(ValueError, match="confidence"):
        robust.msac(s.poses, SENSOR, confidence=1.0)
    with pytest.raises(ValueError, match="threshold must be positive"):
        robust.msac(s.poses, SENSOR, threshold=0.0)
    with pytest.raises(ValueError, match="n_trials"):
        robust.msac(s.poses, SENSOR, n_trials=0)
    with pytest.raises(ValueError, match="sigma is all zeros"):
        robust.msac(s.poses, U.SensorNoise(0, 0))
    with pytest.raises(ValueError, match="SensorNoise or a positive"):
        robust.msac(s.poses, (1e-3, 0.0))


def test_a_plain_sigma_pair_works_and_the_default_is_the_sensor_noise():
    s = contaminated(20260802)
    pair = robust.msac(s.poses, (0.8e-3, np.radians(0.06)), seed=0)
    default = robust.msac(s.poses, seed=0)
    assert trans_mm(pair.calibration.X, s.rig) < 1.0
    assert trans_mm(default.calibration.X, s.rig) < 1.0


def test_the_unrefined_path_returns_the_closed_form():
    s = contaminated(20260802)
    raw = robust.msac(s.poses, SENSOR, seed=0, refine_result=False)
    polished = robust.msac(s.poses, SENSOR, seed=0)
    assert raw.calibration.method == "msac (unrefined)"
    assert raw.calibration.cov is None and polished.calibration.cov is not None
    assert trans_mm(raw.calibration.X, s.rig) > trans_mm(polished.calibration.X, s.rig)


def test_the_iteration_count_is_the_published_formula():
    # Fischler & Bolles, P = 0.99, s = 3
    assert [robust._iterations(w, 0.99) for w in (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2)] == [
        4,
        7,
        11,
        19,
        35,
        70,
        169,
        574,
    ]


def test_a_hand_built_motion_set_is_still_usable_for_the_congruence_cost():
    from rigcal.diagnostics import screw_congruence

    s = contaminated(20260801, n=6, rate=0.0)
    m = s.poses.motions("all")
    orphan = MotionSet(A=m.A, B=m.B, pairs=m.pairs)
    assert np.allclose(screw_congruence(orphan), screw_congruence(m))
