from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2

from rigcal import se3, sim
from rigcal import uncertainty as U
from rigcal.solvers import mle

RIG = sim.make_rig(np.random.default_rng(3))
VIEWS = sim.orbit_views(np.random.default_rng(4), 12)
NOISE = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5, robot_rot_deg=0.02, robot_trans_mm=0.1)
SENSOR = U.SensorNoise(
    cam_rot_deg=0.05, cam_trans_mm=0.5, robot_rot_deg=0.02, robot_trans_mm=0.1
)
FLAT = (0.5e-3, np.radians(0.05))


def _session(rng, mount="eye_in_hand"):
    rig = RIG if mount == "eye_in_hand" else sim.Rig(RIG.X, RIG.Z, mount)
    return sim.session(rng, mount=mount, views=VIEWS, rig=rig, noise=NOISE)


def test_sensor_noise_builds_the_right_covariance():
    n = U.SensorNoise(cam_rot_deg=0.1, cam_trans_mm=2.0)
    C = n.camera()
    assert np.allclose(np.diag(C)[:3], (2e-3) ** 2)
    assert np.allclose(np.diag(C)[3:], np.radians(0.1) ** 2)
    assert U.SensorNoise(0, 0).is_zero()
    assert not n.is_zero()


def test_explicit_covariance_overrides_the_scalars():
    C = np.diag(np.arange(1.0, 7.0))
    assert np.allclose(U.SensorNoise(cam_cov=C).camera(), C)
    with pytest.raises(ValueError, match=r"\(6, 6\)"):
        U.SensorNoise(cam_cov=np.eye(3)).camera()


@pytest.mark.parametrize("mount", ["eye_in_hand", "eye_to_hand"])
def test_shot_covariance_matches_sampling(mount):
    rng = np.random.default_rng(0)
    poses = _session(rng, mount).clean
    _, Sb = U.shot_covariance(poses, SENSOR)

    k = 3
    C = poses.cam_T_target[k]
    draws = 40_000
    xi = rng.normal(size=(draws, 6)) * np.sqrt(np.diag(SENSOR.camera()))
    noisy = C @ se3.exp_se3(xi)
    B_true = se3.inverse(C) if mount == "eye_in_hand" else C
    B = se3.inverse(noisy) if mount == "eye_in_hand" else noisy
    emp = np.cov(se3.log_se3(se3.inverse(B_true) @ B).T)
    assert np.linalg.norm(emp - Sb[k]) / np.linalg.norm(Sb[k]) < 0.05


def test_eye_in_hand_inversion_inflates_translation():
    rng = np.random.default_rng(1)
    poses = _session(rng, "eye_in_hand").clean
    _, Sb = U.shot_covariance(poses, U.SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5))
    raw = (0.5e-3) ** 2
    inflated = np.mean([np.trace(S[:3, :3]) for S in Sb]) / (3 * raw)
    assert inflated > 2.0, f"expected the adjoint to inflate translation, got {inflated:.2f}x"

    flat = _session(rng, "eye_to_hand").clean
    _, Sb_flat = U.shot_covariance(flat, U.SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5))
    assert np.allclose(Sb_flat[0][:3, :3], np.eye(3) * raw)


@pytest.mark.parametrize("mount", ["eye_in_hand", "eye_to_hand"])
def test_residual_covariance_matches_sampling(mount):
    rng = np.random.default_rng(2)
    rig = RIG if mount == "eye_in_hand" else sim.Rig(RIG.X, RIG.Z, mount)
    clean = _session(rng, mount).clean
    pred = U.residual_covariance(clean, rig.X, SENSOR)

    r = np.stack(
        [
            mle.residual_axzb(rig.X, rig.Z, _session(np.random.default_rng(100 + i), mount).poses)
            for i in range(3000)
        ]
    )
    for k in (0, 5, 11):
        emp = np.cov(r[:, k, :].T)
        assert np.linalg.norm(emp - pred[k]) / np.linalg.norm(pred[k]) < 0.12


def test_measurement_jacobian_matches_finite_differences():
    rng = np.random.default_rng(5)
    poses = _session(rng).clean
    motions = poses.motions("all")
    G = U.measurement_jacobian(poses, motions, RIG.X).reshape(len(motions), 6, len(poses), 12)

    h = 1e-7
    base = mle.residual_axxb(RIG.X, motions)
    for k in (0, 4, 9):
        for axis in range(6):
            d = np.zeros(6)
            d[axis] = h
            bumped = poses.base_T_gripper.copy()
            bumped[k] = bumped[k] @ se3.exp_se3(d)
            m2 = type(poses)(bumped, poses.cam_T_target, poses.mount).motions("all")
            num = (mle.residual_axxb(RIG.X, m2) - base) / h
            assert np.allclose(num, G[:, :, k, axis], atol=1e-5)


def test_motion_blocks_are_the_diagonal_of_the_full_covariance():
    rng = np.random.default_rng(6)
    poses = _session(rng).clean
    motions = poses.motions("consecutive")
    full = U.motion_residual_covariance(poses, motions, RIG.X, SENSOR)
    blocks = U.motion_residual_blocks(poses, motions, RIG.X, SENSOR)
    for k in range(len(motions)):
        assert np.allclose(full[6 * k : 6 * k + 6, 6 * k : 6 * k + 6], blocks[k], atol=1e-18)


def test_all_pairs_residual_covariance_is_rank_deficient():
    rng = np.random.default_rng(7)
    poses = _session(rng).clean
    motions = poses.motions("all")
    S = U.motion_residual_covariance(poses, motions, RIG.X, SENSOR)
    assert S.shape[0] == 6 * len(motions) > 12 * len(poses)
    s = np.linalg.svd(S, compute_uv=False)
    assert np.count_nonzero(s > s[0] * 1e-10) <= 12 * len(poses)


def test_effective_sample_size_matches_the_prediction():
    rng = np.random.default_rng(8)
    poses = _session(rng).poses
    motions = poses.motions("all")
    cal = mle.refine(motions, RIG.X, sigma=SENSOR)
    ratio = np.sqrt(
        np.trace(cal.cov[:3, :3]) / np.trace(cal.info["naive_cov"][:3, :3])
    )
    predicted = np.sqrt(len(motions) / (len(poses) - 1))
    assert 0.7 * predicted < ratio < 1.4 * predicted, f"{ratio:.2f} vs {predicted:.2f}"


def test_sandwich_collapses_to_the_inverse_hessian_when_residuals_are_independent():
    rng = np.random.default_rng(9)
    poses = _session(rng).poses
    S = U.residual_covariance(poses, RIG.X, SENSOR)
    W = np.linalg.inv(S)
    jx, jz = mle.jacobian_axzb(RIG.X, RIG.Z, poses)
    J = np.concatenate([jx, jz], axis=2)
    H = np.einsum("nki,nkl,nlj->ij", J, W, J)
    assert np.allclose(U.sandwich_covariance(J, W, S), np.linalg.inv(H), atol=1e-18)


def test_sandwich_accepts_both_block_and_flat_layouts():
    rng = np.random.default_rng(10)
    poses = _session(rng).poses
    S = U.residual_covariance(poses, RIG.X, SENSOR)
    W = np.linalg.inv(S)
    J = mle.jacobian_axzb(RIG.X, RIG.Z, poses)[0]
    flat = U.sandwich_covariance(
        J.reshape(-1, 6), _flat(W), _flat(S)
    )
    assert np.allclose(flat, U.sandwich_covariance(J, W, S), atol=1e-20)
    with pytest.raises(ValueError, match="blocks or a full square"):
        U.sandwich_covariance(J, np.zeros((len(poses), 4, 4)), S)


def _flat(blocks):
    n = len(blocks)
    out = np.zeros((6 * n, 6 * n))
    for k, b in enumerate(blocks):
        out[6 * k : 6 * k + 6, 6 * k : 6 * k + 6] = b
    return out


def test_nees_bounds_match_chi2():
    for n in (1, 25, 400):
        lo, hi = U.nees_bounds(n)
        assert np.isclose(lo, chi2.ppf(0.025, 6 * n) / n)
        assert np.isclose(hi, chi2.ppf(0.975, 6 * n) / n)
    assert U.nees_bounds(400)[0] < 6 < U.nees_bounds(400)[1]
    with pytest.raises(ValueError, match="at least 1"):
        U.nees_bounds(0)


def test_nees_of_samples_from_a_known_covariance_is_six():
    rng = np.random.default_rng(11)
    C = np.diag([1e-6, 2e-6, 4e-6, 1e-7, 1e-7, 3e-7])
    L = np.linalg.cholesky(C)
    e = (L @ rng.normal(size=(6, 20_000))).T
    lo, hi = U.nees_bounds(20_000)
    assert lo < np.mean(U.nees(e, C)) < hi


NEES_RUNS = 150


def _trial(weighting, form, cov_key=None):
    def run(rng):
        poses = sim.session(rng, views=VIEWS, rig=RIG, noise=NOISE).poses
        if form == "pose":
            cal = (
                mle.refine(poses, RIG.X, RIG.Z, sigma=SENSOR)
                if weighting == "sensor"
                else mle.refine(poses, RIG.X, RIG.Z, auto_weight=False, sigma=FLAT)
            )
        else:
            m = poses.motions("all")
            cal = (
                mle.refine(m, RIG.X, sigma=SENSOR)
                if weighting == "sensor"
                else mle.refine(m, RIG.X, auto_weight=False, sigma=FLAT)
            )
        return cal.X, (cal.info[cov_key] if cov_key else cal.cov)

    return run


def test_flat_sigma_is_overconfident_on_the_pose_form():
    rep = U.validate(_trial("flat", "pose"), RIG.X, n_runs=NEES_RUNS, seed=7)
    assert rep.verdict() == "overconfident"
    assert rep.mean_nees > 9.0


def test_transported_sigma_is_consistent_on_the_pose_form():
    rep = U.validate(_trial("sensor", "pose"), RIG.X, n_runs=NEES_RUNS, seed=7)
    assert rep.consistent, str(rep)
    assert rep.shape_error < 0.25


def test_naive_covariance_is_overconfident_on_all_pairs_motions():
    rep = U.validate(
        _trial("sensor", "motion", cov_key="naive_cov"), RIG.X, n_runs=NEES_RUNS, seed=7
    )
    assert rep.verdict() == "overconfident"
    assert rep.mean_nees > 15.0


def test_sandwich_covariance_is_consistent_on_all_pairs_motions():
    rep = U.validate(_trial("sensor", "motion"), RIG.X, n_runs=NEES_RUNS, seed=7)
    assert rep.consistent, str(rep)
    assert rep.shape_error < 0.25


def test_report_reads_sensibly():
    rep = U.validate(_trial("sensor", "pose"), RIG.X, n_runs=30, seed=1)
    text = str(rep)
    assert "NEES" in text and "1-sigma" in text and "mm" in text and "deg" in text
    assert "95% interval" in text
    assert rep.n_runs == 30 and rep.dof == 6
    assert rep.sigma_analytic.shape == (6,)


def test_report_states_the_significance_it_actually_used():
    rep = U.validate(_trial("sensor", "pose"), RIG.X, n_runs=30, seed=1, alpha=0.01)
    assert "99% interval" in str(rep)
    assert rep.bounds == U.nees_bounds(30, 6, 0.01)
