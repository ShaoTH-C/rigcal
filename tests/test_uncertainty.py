from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2

from rigcal import pnp, se3, sim
from rigcal import uncertainty as U
from rigcal.camera import Camera, checkerboard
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


def test_explicit_covariance_is_checked_for_being_one():
    good = np.diag([4e-8, 4e-8, 4e-8, 1e-6, 1e-6, 1e-6])

    skew = good.copy()
    skew[0, 4] = 1e-7
    with pytest.raises(ValueError, match="not symmetric"):
        U.SensorNoise(cam_cov=skew).camera()

    holey = good.copy()
    holey[2, 2] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        U.SensorNoise(robot_cov=holey).robot()

    bad_rot = good.copy()
    bad_rot[3, 3] = -1e-6
    with pytest.raises(ValueError, match=r"phi \(rotation\)"):
        U.SensorNoise(cam_cov=bad_rot).camera()

    bad_trans = good.copy()
    bad_trans[1, 1] = -4e-8
    with pytest.raises(ValueError, match=r"rho \(translation\)"):
        U.SensorNoise(cam_cov=bad_trans).camera()

    with pytest.raises(ValueError, match="robot_cov"):
        U.SensorNoise(robot_cov=bad_rot).robot()

    assert np.allclose(U.SensorNoise(cam_cov=np.zeros((6, 6))).camera(), 0.0)


def test_negative_sigmas_are_rejected_rather_than_squared_away():
    for kwargs in (
        {"cam_rot_deg": -0.05},
        {"cam_trans_mm": -0.5},
        {"robot_rot_deg": -0.02},
        {"robot_trans_mm": -0.1},
    ):
        with pytest.raises(ValueError, match="cannot be negative"):
            n = U.SensorNoise(**kwargs)
            n.camera()
            n.robot()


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


def test_a_pnp_covariance_survives_the_trip_into_shot_covariance(capsys):
    camera = Camera.pinhole()
    board = checkerboard()
    sigma_px = 0.3
    rng = np.random.default_rng(20260812)

    view = se3.from_Rt(
        se3.exp_so3(np.array([np.pi, 0.0, 0.0])) @ se3.exp_so3(np.array([0.35, -0.25, 0.15])),
        np.array([0.02, -0.01, 0.62]),
    )
    second = se3.from_Rt(
        se3.exp_so3(np.array([np.pi, 0.0, 0.0])) @ se3.exp_so3(np.array([-0.2, 0.3, -0.1])),
        np.array([-0.03, 0.04, 0.72]),
    )
    uv = camera.project(se3.transform_points(view, board))
    assert np.all(camera.in_view(uv))

    solved = pnp.solve_planar_pnp(
        board, uv + rng.normal(scale=sigma_px, size=uv.shape), camera, sigma_px=sigma_px
    )
    poses = sim.poses_from_views(RIG, np.stack([view, second]))
    _, Sb = U.shot_covariance(poses, U.SensorNoise(cam_cov=solved.covariance))

    draws = 1000
    B_true = se3.inverse(view)
    xi = np.empty((draws, 6))
    for k in range(draws):
        noisy = uv + rng.normal(scale=sigma_px, size=uv.shape)
        best = pnp.solve_planar_pnp(board, noisy, camera, sigma_px=sigma_px).best.cam_T_target
        xi[k] = se3.log_se3(se3.inverse(B_true) @ se3.inverse(best))
    emp = np.cov(xi.T)

    predicted = np.linalg.norm(Sb[0] - emp) / np.linalg.norm(emp)
    raw = np.linalg.norm(solved.covariance - emp) / np.linalg.norm(emp)
    with capsys.disabled():
        print(f"\n  {draws} rendered-and-solved boards at {sigma_px} px, 0.62 m away")
        print(f"    sampled  1-sigma of B  {np.sqrt(np.diag(emp))[:3] * 1e3} mm  "
              f"{np.degrees(np.sqrt(np.diag(emp))[3:])} deg")
        print(f"    predicted             {np.sqrt(np.diag(Sb[0]))[:3] * 1e3} mm  "
              f"{np.degrees(np.sqrt(np.diag(Sb[0]))[3:])} deg")
        print(f"    relative frobenius: transported {predicted:.4f}, "
              f"pnp covariance used raw {raw:.4f}")

    assert predicted < 0.12
    assert raw > 8.0 * predicted
    assert np.trace(Sb[0][:3, :3]) / np.trace(solved.covariance[:3, :3]) > 10.0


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


def test_residual_covariance_transports_the_robot_block_and_not_the_camera_one(capsys):
    poses = _session(np.random.default_rng(2)).clean
    Sa, Sb = U.shot_covariance(poses, SENSOR)
    Ad = se3.adjoint(se3.inverse(RIG.X))
    got = U.residual_covariance(poses, RIG.X, SENSOR)

    assert np.max(np.abs(got - Sb - Ad @ Sa @ Ad.T)) < 1e-18

    forward = se3.adjoint(RIG.X)
    wrong = {
        "Ad(X) instead of Ad(X^-1)": Sb + forward @ Sa @ forward.T,
        "no transport at all": Sb + Sa,
        "transporting the camera block": Sa + Ad @ Sb @ Ad.T,
    }
    with capsys.disabled():
        print(f"\n  |t_X| {np.linalg.norm(se3.to_Rt(RIG.X)[1]):.4f} m, robot 0.02 deg / 0.1 mm")
        for name, alt in wrong.items():
            rel = np.linalg.norm(alt[0] - got[0]) / np.linalg.norm(got[0])
            print(f"    {name:<28} differs by {rel:.2e} relative")
    for name, alt in wrong.items():
        assert not np.allclose(alt, got, rtol=1e-6, atol=0.0), name


LEVER = sim.make_rig(np.random.default_rng(3), mount_offset_m=0.5)
LEVER_NOISE = sim.NoiseModel(
    cam_rot_deg=0.05, cam_trans_mm=0.5, robot_rot_deg=0.2, robot_trans_mm=0.2
)
LEVER_SENSOR = U.SensorNoise(
    cam_rot_deg=0.05, cam_trans_mm=0.5, robot_rot_deg=0.2, robot_trans_mm=0.2
)


def test_the_robot_adjoint_term_is_visible_by_sampling_on_a_real_lever_arm(capsys):
    clean = sim.session(
        np.random.default_rng(2), views=VIEWS, rig=LEVER, noise=LEVER_NOISE
    ).clean
    pred = U.residual_covariance(clean, LEVER.X, LEVER_SENSOR)
    Sa, Sb = U.shot_covariance(clean, LEVER_SENSOR)
    Ad = se3.adjoint(se3.inverse(LEVER.X))
    untransported = Sb + Sa

    share = np.linalg.norm((Ad @ Sa @ Ad.T - Sa)[0]) / np.linalg.norm(pred[0])
    inflation = np.trace((Ad @ Sa @ Ad.T)[0][:3, :3]) / np.trace(Sa[0][:3, :3])
    r = np.stack(
        [
            mle.residual_axzb(
                LEVER.X,
                LEVER.Z,
                sim.session(
                    np.random.default_rng(400 + i), views=VIEWS, rig=LEVER, noise=LEVER_NOISE
                ).poses,
            )
            for i in range(3000)
        ]
    )

    rows = []
    for k in (0, 5, 11):
        emp = np.cov(r[:, k, :].T)
        rows.append(
            (
                k,
                np.linalg.norm(emp - pred[k]) / np.linalg.norm(pred[k]),
                np.linalg.norm(emp - untransported[k]) / np.linalg.norm(untransported[k]),
            )
        )
    with capsys.disabled():
        print(f"\n  |t_X| {np.linalg.norm(se3.to_Rt(LEVER.X)[1]):.4f} m, robot 0.2 deg / 0.2 mm")
        print(f"    the transport is {share:.3f} of the residual covariance, and inflates the "
              f"robot translation trace {inflation:.1f}x")
        print("    shot   transported   untransported   (relative frobenius vs 3000 samples)")
        for k, with_it, without in rows:
            print(f"    {k:4d}   {with_it:11.4f}   {without:13.4f}")

    assert share > 0.2, "the fixture has to make the term big enough to sample"
    for k, with_it, without in rows:
        assert with_it < 0.12, f"shot {k}"
        assert without > 3.0 * with_it, f"shot {k}: sampling cannot tell the two apart"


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
            m2 = type(poses)(bumped, poses.cam_T_target, mount=poses.mount).motions("all")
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
