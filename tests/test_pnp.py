from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chi2

from rigcal import se3
from rigcal.camera import Camera, checkerboard
from rigcal.pnp import (
    _homography,
    _jacobian,
    _mirror,
    _plane_frame,
    _pose_from_homography,
    _residuals,
    solve_planar_pnp,
)

SEED = 20260812
SIGMA_PX = 0.3

BOARD = checkerboard(6, 9, 0.03)


@pytest.fixture
def rng():
    return np.random.default_rng(SEED)


@pytest.fixture
def camera():
    return Camera.pinhole(fov_deg=60.0, width=1280, height=720)


def place(distance: float, tilt_deg: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    phi = np.array([np.radians(tilt_deg), np.radians(yaw_deg), 0.0])
    return se3.from_Rt(se3.exp_so3(phi), np.array([0.0, 0.0, float(distance)]))


def shoot(camera, T, obj, rng=None, sigma=0.0):
    uv = camera.project(se3.transform_points(T, obj))
    assert np.all(camera.in_view(uv)), "test geometry puts corners outside the image"
    if sigma > 0.0:
        uv = uv + rng.normal(scale=sigma, size=uv.shape)
    return uv


POSES = [
    place(d, tilt, yaw)
    for d in (0.4, 0.5, 1.0, 1.5, 2.5)
    for tilt in (0.0, 15.0, 35.0, 55.0)
    for yaw in (0.0, 25.0)
]


@pytest.mark.parametrize(
    ("board_shape", "distance", "tilt", "sigma_px", "safe"),
    [
        ((6, 9, 0.03), 2.0, 8.0, 0.3, True),
        ((6, 9, 0.03), 2.0, 8.0, 1.0, False),
        ((6, 9, 0.03), 3.0, 5.0, 1.0, False),
        ((4, 5, 0.012), 1.0, 8.0, 0.3, False),
    ],
)
def test_ambiguity_ratio_tracks_the_flip_rate_across_rigs(
    camera, board_shape, distance, tilt, sigma_px, safe
):
    board = checkerboard(*board_shape)
    T = place(distance, tilt)
    uv = shoot(camera, T, board)
    rng = np.random.default_rng(3)

    wrong, ratios = 0, []
    for _ in range(120):
        noisy = uv + rng.normal(scale=sigma_px, size=uv.shape)
        r = solve_planar_pnp(board, noisy, camera, sigma_px=sigma_px)
        ratios.append(r.ambiguity_ratio)
        wrong += np.degrees(se3.pose_error(r.best.cam_T_target, T)[0]) > 5.0
    rate = wrong / 120
    finite = [x for x in ratios if np.isfinite(x)]
    ratio = float(np.median(finite)) if finite else np.inf

    if safe:
        assert rate == 0.0, f"expected no flips, saw {rate:.1%} at ratio {ratio:.2f}"
        assert ratio > 1.15
    else:
        assert rate > 0.05, f"expected flips, saw none at ratio {ratio:.2f}"
        assert ratio < 1.10, f"a {rate:.0%} flip rate should report a ratio near 1, got {ratio:.2f}"


@pytest.mark.parametrize("T", POSES, ids=lambda T: f"z{T[2, 3]:.2f}")
def test_zero_noise_recovers_the_pose(camera, T):
    res = solve_planar_pnp(BOARD, shoot(camera, T, BOARD), camera, SIGMA_PX)
    rot, trans = se3.pose_error(res.best.cam_T_target, T)
    assert rot < 1e-9
    assert trans < 1e-9
    assert res.best.reprojection_rms < 1e-9
    assert res.best.n_points == len(BOARD)


@pytest.mark.parametrize("lens", ["pinhole", "distorted"])
def test_worst_zero_noise_recovery_over_the_pose_grid(camera, lens):
    if lens == "distorted":
        camera = Camera(
            camera.fx,
            camera.fy,
            camera.cx,
            camera.cy,
            camera.width,
            camera.height,
            np.array([-0.28, 0.10, 1.2e-3, -8.0e-4, 5.0e-3]),
        )
    errs = np.array(
        [
            se3.pose_error(
                solve_planar_pnp(
                    BOARD, shoot(camera, T, BOARD), camera, SIGMA_PX
                ).best.cam_T_target,
                T,
            )
            for T in POSES
        ]
    )
    print(f"\n{lens:9s} worst over {len(POSES)} poses: rot={errs[:, 0].max():.2e} rad  "
          f"trans={errs[:, 1].max():.2e} m")
    assert errs[:, 0].max() < 1e-9
    assert errs[:, 1].max() < 1e-9


def test_target_frame_need_not_be_the_plane_frame(camera, rng):
    T = place(0.6, 30.0, 15.0)
    G = se3.random_transform(rng, t_scale=0.5)
    obj = se3.transform_points(G, BOARD)
    uv = shoot(camera, T @ se3.inverse(G), obj)
    res = solve_planar_pnp(obj, uv, camera, SIGMA_PX)
    rot, trans = se3.pose_error(res.best.cam_T_target, T @ se3.inverse(G))
    assert rot < 1e-9
    assert trans < 1e-9


def test_analytic_jacobian_matches_finite_differences(camera, rng):
    h = 1e-7
    for T in (place(0.45, 50.0, 20.0), place(1.2, 10.0), place(2.0, 35.0, 25.0)):
        uv = shoot(camera, T, BOARD, rng, SIGMA_PX)
        J = _jacobian(T, BOARD, camera)
        for k in range(6):
            d = np.zeros(6)
            d[k] = h
            num = (
                _residuals(T @ se3.exp_se3(d), BOARD, uv, camera)
                - _residuals(T @ se3.exp_se3(-d), BOARD, uv, camera)
            ) / (2.0 * h)
            assert np.allclose(num, J[:, k], rtol=1e-6, atol=1e-5)


def test_jacobian_is_not_the_left_convention(camera, rng):
    T = place(0.8, 30.0, 20.0)
    left = _jacobian(T, BOARD, camera) @ se3.adjoint(se3.inverse(T))
    p_cam = se3.transform_points(T, BOARD)
    Jp = camera.project_jacobian(p_cam)
    expect = np.concatenate([Jp, -Jp @ se3.hat(p_cam)], axis=-1).reshape(-1, 6)
    assert np.allclose(left, expect, rtol=1e-9, atol=1e-9)
    assert not np.allclose(_jacobian(T, BOARD, camera), expect, rtol=1e-3)


def test_chained_jacobian_matches_finite_differences(camera, rng):
    h = 1e-7
    T0 = place(0.8, 25.0, 10.0)
    uv = shoot(camera, T0, BOARD, rng, SIGMA_PX)
    for _ in range(5):
        xi = rng.normal(size=6) * 0.15
        J = _jacobian(T0 @ se3.exp_se3(xi), BOARD, camera) @ se3.right_jacobian(xi)
        for k in range(6):
            d = np.zeros(6)
            d[k] = h
            num = (
                _residuals(T0 @ se3.exp_se3(xi + d), BOARD, uv, camera)
                - _residuals(T0 @ se3.exp_se3(xi - d), BOARD, uv, camera)
            ) / (2.0 * h)
            assert np.allclose(num, J[:, k], rtol=1e-5, atol=1e-4)


def test_homography_recovers_a_known_one_from_exact_correspondences(rng):
    H = np.array([[1.7, 0.31, -0.22], [-0.44, 1.35, 0.18], [0.09, -0.13, 1.0]])
    src = rng.uniform(-0.4, 0.4, size=(40, 2))
    hom = np.concatenate([src, np.ones((len(src), 1))], axis=1) @ H.T
    dst = hom[:, :2] / hom[:, 2:]

    got = _homography(src, dst)
    assert got.shape == (3, 3)
    scale = H[2, 2] / got[2, 2]
    assert np.max(np.abs(scale * got - H)) < 1e-12

    assert np.max(np.abs(_homography(src, dst) - got)) == 0.0

    # measured 5e-8 here against 4e-16 around the origin
    far = src + np.array([500.0, -300.0])
    hom2 = np.concatenate([far, np.ones((len(far), 1))], axis=1) @ H.T
    shifted = _homography(far, hom2[:, :2] / hom2[:, 2:])
    assert np.max(np.abs(shifted * (H[2, 2] / shifted[2, 2]) - H)) < 1e-6

    with pytest.raises(ValueError, match="all points coincide"):
        _homography(np.zeros((6, 2)), dst[:6])


def test_pose_from_homography_recovers_a_known_pose():
    R = se3.exp_so3(np.array([0.4, -0.3, 0.2]))
    t = np.array([0.05, -0.02, 0.75])
    H = np.stack([R[:, 0], R[:, 1], t], axis=1)

    for s in (1.0, 4.7, -0.31):
        got = _pose_from_homography(s * H)
        rot, trans = se3.pose_error(got, se3.from_Rt(R, t))
        assert rot < 1e-12, f"scale {s}"
        assert trans < 1e-12, f"scale {s}"

    assert se3.to_Rt(_pose_from_homography(-H))[1][2] > 0.0
    assert np.linalg.det(se3.to_Rt(_pose_from_homography(H))[0]) == pytest.approx(1.0, abs=1e-12)


def test_both_ambiguity_branches_exist_before_any_refinement(camera):
    T = place(0.6, 40.0, 25.0)
    uv = shoot(camera, T, BOARD)

    target_T_plane, plane_xy = _plane_frame(BOARD)
    plane_T_target = se3.inverse(target_T_plane)
    H = _homography(plane_xy, camera.normalize(uv))
    first = _pose_from_homography(H)
    second = _mirror(first)

    branch_a = first @ plane_T_target
    branch_b = second @ plane_T_target
    se3.assert_se3(branch_a, name="first branch")
    se3.assert_se3(branch_b, name="mirrored branch")

    rot, trans = se3.pose_error(branch_a, T)
    assert rot < 1e-9 and trans < 1e-9

    rot, trans = se3.pose_error(branch_b, branch_a)
    print(f"\nbefore refinement: the two branches differ by {np.degrees(rot):.1f} deg "
          f"and {trans * 1e3:.4f} mm")
    assert rot > np.radians(30.0)
    assert trans < 1e-12

    res = solve_planar_pnp(BOARD, uv, camera, SIGMA_PX)
    assert res.alternate is not None
    assert se3.pose_error(res.best.cam_T_target, T)[0] < 1e-9
    assert se3.pose_error(res.alternate.cam_T_target, branch_b)[0] < np.radians(15.0)
    assert res.alternate.reprojection_rms > res.best.reprojection_rms


AMBIGUOUS = dict(spacing=0.02, distance=3.0, tilt_deg=10.0)

RESOLVED = dict(spacing=0.03, distance=0.5, tilt_deg=55.0)

DRAWS = 60


def _regime(camera, rng, spacing, distance, tilt_deg):
    board = checkerboard(6, 9, spacing)
    T = place(distance, tilt_deg)
    ratios, flips = [], 0
    for _ in range(DRAWS):
        res = solve_planar_pnp(board, shoot(camera, T, board, rng, SIGMA_PX), camera, SIGMA_PX)
        ratios.append(res.ambiguity_ratio)
        if se3.pose_error(res.best.cam_T_target, T)[0] > np.radians(3.0):
            flips += 1
    return np.array(ratios), flips


@pytest.fixture(scope="module")
def regimes():
    cam = Camera.pinhole(fov_deg=60.0, width=1280, height=720)
    rng = np.random.default_rng(SEED)
    out = {
        "ambiguous": _regime(cam, rng, **AMBIGUOUS),
        "resolved": _regime(cam, rng, **RESOLVED),
    }
    for name, (ratios, flips) in out.items():
        print(f"\n{name:10s} median ratio={np.median(ratios):8.3f}  "
              f"min={ratios.min():8.3f}  max={ratios.max():8.3f}  "
              f"wrong branch {flips}/{DRAWS}")
    return out


def test_ambiguity_ratio_orders_the_two_regimes(regimes):
    weak = np.median(regimes["ambiguous"][0])
    strong = np.median(regimes["resolved"][0])
    assert weak < strong
    assert weak < 1.2, f"near-frontoparallel board should be ambiguous, got {weak}"
    assert strong > 10.0, f"oblique close board should be resolved, got {strong}"


def test_ambiguity_ratio_predicts_the_wrong_branch(regimes):
    ambiguous_ratios, ambiguous_flips = regimes["ambiguous"]
    _, resolved_flips = regimes["resolved"]
    assert ambiguous_flips > 0, "the ambiguous regime is meant to flip sometimes"
    assert resolved_flips == 0
    assert np.all(ambiguous_ratios < 1.5)


def test_frontoparallel_close_board_has_no_second_branch(camera, rng):
    res = solve_planar_pnp(
        BOARD, shoot(camera, place(0.5, 0.0), BOARD, rng, SIGMA_PX), camera, SIGMA_PX
    )
    assert res.alternate is None
    assert res.ambiguity_ratio == float("inf")
    assert not res.is_ambiguous


def test_branch_collapse_does_not_depend_on_the_length_unit(camera, rng):
    T = place(0.5, 0.0)
    uv = shoot(camera, T, BOARD, rng, SIGMA_PX)
    mm = solve_planar_pnp(BOARD * 1000.0, uv, camera, SIGMA_PX)
    assert mm.alternate is None
    assert np.allclose(se3.to_Rt(mm.best.cam_T_target)[1], np.array([0.0, 0.0, 500.0]), atol=0.5)


def test_alternate_is_a_genuine_second_minimum(camera, rng):
    T = place(2.0, 20.0)
    res = solve_planar_pnp(BOARD, shoot(camera, T, BOARD, rng, SIGMA_PX), camera, SIGMA_PX)
    assert res.alternate is not None
    rot, trans = se3.pose_error(res.alternate.cam_T_target, res.best.cam_T_target)
    assert rot > np.radians(10.0)
    assert trans < 0.05
    assert res.alternate.reprojection_rms >= res.best.reprojection_rms


MC_DRAWS = 2000

# distance and tilt make the left and right conventions differ by 10x in lateral sigma
MC_TILT = np.array([0.35, -0.25, 0.15])
MC_POSE = se3.from_Rt(se3.exp_so3(MC_TILT), np.array([0.0, 0.0, 0.8]))


@pytest.fixture(scope="module")
def monte_carlo():
    cam = Camera.pinhole(fov_deg=60.0, width=1280, height=720)
    rng = np.random.default_rng(SEED)
    clean = shoot(cam, MC_POSE, BOARD)
    analytic = solve_planar_pnp(BOARD, clean, cam, SIGMA_PX).covariance
    inv_true = se3.inverse(MC_POSE)
    right = np.empty((MC_DRAWS, 6))
    left = np.empty((MC_DRAWS, 6))
    for i in range(MC_DRAWS):
        uv = clean + rng.normal(scale=SIGMA_PX, size=clean.shape)
        est = solve_planar_pnp(BOARD, uv, cam, SIGMA_PX).best.cam_T_target
        right[i] = se3.log_se3(inv_true @ est)
        left[i] = se3.log_se3(est @ inv_true)
    return analytic, right, left


def test_covariance_is_in_the_right_perturbation_frame(monte_carlo):
    analytic, right, left = monte_carlo
    cov_right = np.cov(right, rowvar=False)
    cov_left = np.cov(left, rowvar=False)

    def rel(a, b):
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))

    lateral = np.sqrt(np.diag(cov_left)[:2] / np.diag(cov_right)[:2])
    print(f"\nrelative Frobenius error vs sampled right: {rel(analytic, cov_right):.3f}")
    print(f"relative Frobenius error vs sampled left:  {rel(analytic, cov_left):.3f}")
    print(f"left/right lateral translation sigma ratio: {np.array2string(lateral, precision=1)}")
    assert np.all(lateral > 10.0), "geometry no longer discriminates the two conventions"
    assert rel(analytic, cov_right) < 0.15
    assert rel(analytic, cov_left) > 0.5


def test_covariance_matches_the_monte_carlo_spread(monte_carlo):
    # Marchenko-Pastur support for 6 dims and 2000 draws is [0.89, 1.11]
    analytic, right, _ = monte_carlo
    L = np.linalg.cholesky(analytic)
    sample = np.cov(right, rowvar=False)
    whitened = np.linalg.solve(L, np.linalg.solve(L, sample).T).T
    ev = np.sort(np.linalg.eigvalsh(whitened))
    print(f"\nwhitened eigenvalues: {np.array2string(ev, precision=4)}")
    assert ev[0] > 0.85
    assert ev[-1] < 1.15


def test_nees_is_six(monte_carlo):
    analytic, right, _ = monte_carlo
    nees = float(np.einsum("ij,jk,ik->i", right, np.linalg.inv(analytic), right).mean())
    lo, hi = chi2.ppf([0.005, 0.995], 6 * MC_DRAWS) / MC_DRAWS
    print(f"NEES = {nees:.4f}   99% acceptance [{lo:.4f}, {hi:.4f}]   n={MC_DRAWS}")
    assert lo < nees < hi


def test_estimator_is_unbiased(monte_carlo):
    analytic, right, _ = monte_carlo
    z = right.mean(axis=0) / np.sqrt(np.diag(analytic) / MC_DRAWS)
    assert np.all(np.abs(z) < 4.0), f"bias in units of the standard error: {z}"


def test_quoted_magnitudes_are_frame_independent(camera):
    T = place(0.8, 30.0, 20.0)
    cov = solve_planar_pnp(BOARD, shoot(camera, T, BOARD), camera, SIGMA_PX).covariance
    Ad = se3.adjoint(T)
    left = Ad @ cov @ Ad.T
    A = np.hstack([np.eye(3), -se3.hat(se3.to_Rt(T)[1])])
    assert np.isclose(np.trace(cov[:3, :3]), np.trace(A @ left @ A.T), rtol=1e-9)
    assert np.isclose(np.trace(cov[3:, 3:]), np.trace(left[3:, 3:]), rtol=1e-9)
    assert not np.isclose(np.trace(cov[:3, :3]), np.trace(left[:3, :3]), rtol=0.5)


def test_covariance_scales_with_the_quoted_pixel_noise(camera):
    uv = shoot(camera, place(0.6, 30.0), BOARD)
    a = solve_planar_pnp(BOARD, uv, camera, 0.2).covariance
    b = solve_planar_pnp(BOARD, uv, camera, 0.6).covariance
    assert np.allclose(b, 9.0 * a, rtol=1e-9)


def test_covariance_is_symmetric_positive_definite(camera):
    uv = shoot(camera, place(0.7, 20.0), BOARD)
    cov = solve_planar_pnp(BOARD, uv, camera, SIGMA_PX).covariance
    assert cov.shape == (6, 6)
    assert np.allclose(cov, cov.T, rtol=1e-9)
    assert np.all(np.linalg.eigvalsh(cov) > 0.0)


DEPTHS = (0.5, 0.8, 1.2, 1.8)


def test_pose_error_grows_with_depth(camera, rng):
    rot, trans = [], []
    for d in DEPTHS:
        T = place(d, 30.0)
        clean = shoot(camera, T, BOARD)
        e = np.array(
            [
                se3.pose_error(
                    solve_planar_pnp(
                        BOARD,
                        clean + rng.normal(scale=SIGMA_PX, size=clean.shape),
                        camera,
                        SIGMA_PX,
                    ).best.cam_T_target,
                    T,
                )
                for _ in range(120)
            ]
        )
        rot.append(np.median(e[:, 0]))
        trans.append(np.median(e[:, 1]))
    print("\ndepth   median rot (mdeg)   median trans (mm)")
    for d, r, t in zip(DEPTHS, rot, trans, strict=True):
        print(f"  {d:.1f} m   {np.degrees(r) * 1e3:14.1f}   {t * 1e3:15.4f}")
    assert np.all(np.diff(rot) > 0.0)
    assert np.all(np.diff(trans) > 0.0)


def test_reported_sigma_for_the_readme_board(camera):
    print("\n6x9 board, 30 mm squares, sigma_px = 0.3, 60 deg hfov 1280x720")
    print("depth  tilt   rot sigma (mdeg)   pos sigma (mm)   ratio")
    out = {}
    for d in (0.5, 1.5):
        for tilt in (0.0, 30.0):
            T = place(d, tilt)
            res = solve_planar_pnp(BOARD, shoot(camera, T, BOARD), camera, SIGMA_PX)
            cov = res.covariance
            rot_mdeg = np.degrees(np.sqrt(np.trace(cov[3:, 3:]))) * 1e3
            pos_mm = np.sqrt(np.trace(cov[:3, :3])) * 1e3
            out[d, tilt] = (rot_mdeg, pos_mm)
            print(f"{d:4.1f} m  {tilt:4.0f}   {rot_mdeg:14.1f}   {pos_mm:14.4f}   "
                  f"{res.ambiguity_ratio:.3g}")
    for tilt in (0.0, 30.0):
        assert out[1.5, tilt][0] > out[0.5, tilt][0]
        assert out[1.5, tilt][1] > out[0.5, tilt][1]
    assert 0.05 < out[0.5, 30.0][1] < 0.5
    assert 0.5 < out[1.5, 30.0][1] < 5.0


def test_rejects_non_planar_targets(camera, rng):
    obj = BOARD.copy()
    obj[:, 2] = rng.normal(scale=0.02, size=len(obj))
    with pytest.raises(ValueError, match="not coplanar"):
        solve_planar_pnp(obj, np.zeros((len(obj), 2)), camera, SIGMA_PX)


def test_rejects_collinear_targets(camera):
    obj = np.stack([np.linspace(-0.1, 0.1, 12), np.zeros(12), np.zeros(12)], axis=1)
    with pytest.raises(ValueError, match="collinear"):
        solve_planar_pnp(obj, np.zeros((12, 2)), camera, SIGMA_PX)


def test_rejects_malformed_input(camera):
    uv = shoot(camera, place(0.6), BOARD)
    with pytest.raises(ValueError, match=r"\(N, 3\)"):
        solve_planar_pnp(BOARD[:, :2], uv, camera)
    with pytest.raises(ValueError, match="image points"):
        solve_planar_pnp(BOARD, uv[:-1], camera)
    with pytest.raises(ValueError, match="at least 4"):
        solve_planar_pnp(BOARD[:3], uv[:3], camera)
    with pytest.raises(ValueError, match="sigma_px"):
        solve_planar_pnp(BOARD, uv, camera, sigma_px=0.0)
    bad = uv.copy()
    bad[7] = np.nan
    with pytest.raises(ValueError, match="finite"):
        solve_planar_pnp(BOARD, bad, camera)
