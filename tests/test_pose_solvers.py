from __future__ import annotations

import numpy as np
import pytest

from rigcal import diagnostics, se3, sim
from rigcal.data import PoseSet
from rigcal.solvers import POSE_SOLVERS
from rigcal.solvers import pose as pose_solvers
from rigcal.solvers.pose import SOLVERS, dornaika, li, shah, solve_translations

SEED = 20260812
DEG = np.pi / 180.0
METHODS = ("shah", "li", "dornaika")

_REFUSES_WITH = {
    "shah": "rotation axes of these",
    "dornaika": "rotation axes of these",
    "li": "joint system is rank",
}

_GENERATORS = {
    "orbit": sim.orbit_views,
    "trajectory": sim.trajectory_views,
    "tremble": sim.tremble_views,
    "turntable": sim.turntable_views,
    "translation_only": sim.translation_only_views,
}


def _views(kind: str, rng: np.random.Generator, n: int) -> np.ndarray:
    if kind == "random":
        return se3.random_transform(rng, n, t_scale=0.6)
    return _GENERATORS[kind](rng, n)


def _clean(kind: str, mount: str, n: int, seed: int) -> tuple[sim.Rig, PoseSet]:
    rng = np.random.default_rng(seed)
    rig = sim.make_rig(rng, mount=mount)
    return rig, sim.poses_from_views(rig, _views(kind, rng, n))


def _errors(X, Z, rig) -> tuple[float, float, float, float]:
    rx, tx = se3.pose_error(X, rig.X)
    rz, tz = se3.pose_error(Z, rig.Z)
    return float(rx / DEG), float(tx * 1e3), float(rz / DEG), float(tz * 1e3)


def _rescale(poses: PoseSet, k: float) -> PoseSet:
    A = poses.base_T_gripper.copy()
    C = poses.cam_T_target.copy()
    A[:, :3, 3] *= k
    C[:, :3, 3] *= k
    return PoseSet(A, C, mount=poses.mount)


def _rescale_rig(rig: sim.Rig, k: float) -> sim.Rig:
    X, Z = rig.X.copy(), rig.Z.copy()
    X[:3, 3] *= k
    Z[:3, 3] *= k
    return sim.Rig(X=X, Z=Z, mount=rig.mount)


def _order(row: dict[str, np.ndarray], column: int) -> list[str]:
    return sorted(row, key=lambda name: row[name][column])


def _three_orthogonal_axes(theta_deg: float, seed: int) -> tuple[sim.Rig, PoseSet]:
    rng = np.random.default_rng(seed)
    rig = sim.make_rig(rng)
    base = se3.random_rotation(rng)
    R = np.stack([base, *(se3.exp_so3(a * theta_deg * DEG) @ base for a in np.eye(3))])
    t = np.array([0.0, 0.0, 0.7]) + rng.normal(scale=0.05, size=(4, 3))
    return rig, sim.poses_from_views(rig, se3.from_Rt(R, t))


def _k_gap(poses: PoseSet) -> float:
    R_A, R_B = se3.to_Rt(poses.A)[0], se3.to_Rt(poses.B)[0]
    s = np.linalg.svd(np.einsum("nij,nkl->ikjl", R_B, R_A).reshape(9, 9), compute_uv=False)
    return float(1.0 - s[1] / s[0])


def _joint_ratio(poses: PoseSet) -> float:
    R_A = se3.to_Rt(poses.A)[0]
    R_B, t_B = se3.to_Rt(poses.B)
    n = len(R_A)
    I3 = np.eye(3)
    M = np.zeros((12 * n, 24))
    for i in range(n):
        rot, trans = slice(12 * i, 12 * i + 9), slice(12 * i + 9, 12 * i + 12)
        M[rot, 0:9] = np.kron(R_A[i], I3)
        M[rot, 9:18] = np.kron(-I3, R_B[i].T)
        M[trans, 9:18] = np.kron(I3, t_B[i][None, :])
        M[trans, 18:21] = -R_A[i]
        M[trans, 21:24] = I3
    s = np.linalg.svd(M, compute_uv=False)
    return float(s[-1] / s[0])


def _repeated_shot(n: int, seed: int) -> tuple[sim.Rig, PoseSet]:
    rng = np.random.default_rng(seed)
    rig = sim.make_rig(rng)
    views = sim.orbit_views(rng, n)
    views[-1] = views[-2]
    return rig, sim.poses_from_views(rig, views)


def _sign_test(a: np.ndarray, b: np.ndarray, names: tuple[str, str]) -> tuple[int, str]:
    wins = int(np.sum(a < b))
    half = 0.5 * len(a)
    if abs(wins - half) <= 2.576 * np.sqrt(0.25 * len(a)):
        return wins, "tie"
    return wins, names[0] if wins > half else names[1]


@pytest.mark.parametrize("mount", ["eye_in_hand", "eye_to_hand"])
def test_translation_stage_is_the_equation_rearranged(mount):
    rig, poses = _clean("orbit", mount, 12, SEED)
    R_A, t_A = se3.to_Rt(poses.A)
    R_Z, t_Z = se3.to_Rt(rig.Z)
    _, t_B = se3.to_Rt(poses.B)
    t_X = se3.to_Rt(rig.X)[1]

    assert np.allclose((R_A @ t_X) - t_Z, (R_Z @ t_B[..., None])[..., 0] - t_A, atol=1e-14)

    got_X, got_Z = solve_translations(poses, R_Z)
    assert np.allclose(got_X, t_X, atol=1e-13)
    assert np.allclose(got_Z, t_Z, atol=1e-13)


def test_translation_stage_refuses_a_single_rotation_axis():
    rig, poses = _clean("turntable", "eye_in_hand", 20, SEED)
    with pytest.raises(ValueError, match="rank 5 of 6"):
        solve_translations(poses, se3.to_Rt(rig.Z)[0])


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("mount", ["eye_in_hand", "eye_to_hand"])
@pytest.mark.parametrize("views", ["orbit", "trajectory", "random"])
@pytest.mark.parametrize("n", [3, 20])
def test_exact_recovery(method, mount, views, n):
    solver = SOLVERS[method]
    worst = 0.0
    for seed in range(5):
        rig, poses = _clean(views, mount, n, SEED + seed)
        X, Z = solver(poses)
        worst = max(worst, *se3.pose_error(X, rig.X), *se3.pose_error(Z, rig.Z))
    assert worst < 1e-10, f"{method} {views} n={n}: worst error {worst:.2e}"


@pytest.mark.parametrize("method", METHODS)
def test_exact_recovery_survives_small_rotations(method):
    worst = 0.0
    for seed in range(5):
        rig, poses = _clean("tremble", "eye_in_hand", 8, SEED + seed)
        X, Z = SOLVERS[method](poses)
        worst = max(worst, *se3.pose_error(X, rig.X), *se3.pose_error(Z, rig.Z))
    assert worst < 1e-8, f"{method}: worst error {worst:.2e}"


@pytest.mark.parametrize("method", METHODS)
def test_exact_recovery_at_three_trembling_shots(method):
    # it takes a few hundred seeds to get two axes a tenth of a degree apart
    worst, refused, spread = 0.0, 0, 1.0
    for seed in range(200):
        rig, poses = _clean("tremble", "eye_in_hand", 3, SEED + seed)
        spread = min(spread, diagnostics.axis_spread(poses.motions("chain")))
        try:
            X, Z = SOLVERS[method](poses)
        except ValueError:
            refused += 1
            continue
        worst = max(worst, *se3.pose_error(X, rig.X), *se3.pose_error(Z, rig.Z))
    print(f"\n{method} on 200 noise-free tremble sessions of 3 shots: refused {refused}, "
          f"worst error {worst:.2e}, smallest axis spread seen {spread:.2e}")
    assert refused == 0, f"{method} refused {refused}/200 solvable noise-free sessions"
    assert worst < 1e-3, f"{method}: worst error {worst:.2e}"


@pytest.mark.parametrize("seed", [20271023, 20260902])
def test_three_shots_with_spread_axes_are_solved_however_small_the_rotation(seed):
    # both seeds were once refused as one shared rotation axis
    rng = np.random.default_rng(seed)
    rig = sim.make_rig(rng)
    poses = sim.poses_from_views(rig, sim.tremble_views(rng, 3))
    for name in METHODS:
        X, Z = SOLVERS[name](poses)
        worst = max(*se3.pose_error(X, rig.X), *se3.pose_error(Z, rig.Z))
        assert worst < 1e-3, f"{name} on seed {seed}: worst error {worst:.2e}"


@pytest.mark.parametrize("method", METHODS)
def test_a_shrinking_rotation_is_not_a_shrinking_axis_spread(method):
    rows = []
    for theta in (30.0, 3.0, 0.3, 0.03, 0.003):
        rig, poses = _three_orthogonal_axes(theta, SEED)
        X, Z = SOLVERS[method](poses)
        rows.append((theta, _k_gap(poses),
                     diagnostics.axis_spread(poses.motions("chain")),
                     max(*se3.pose_error(X, rig.X), *se3.pose_error(Z, rig.Z))))

    if method == "shah":
        print("\nthree mutually orthogonal relative rotation axes, angle swept")
        print(f"  {'theta deg':>10s} {'1 - s2/s1 of K':>16s} {'axis spread':>13s}")
        for theta, gap, spread, _ in rows:
            print(f"  {theta:10.3f} {gap:16.4e} {spread:13.6f}")

    gaps = np.array([r[1] for r in rows])
    spreads = np.array([r[2] for r in rows])
    assert np.allclose(gaps[:-1] / gaps[1:], 100.0, rtol=0.05), (
        f"the K gap should fall as theta^2: {gaps[:-1] / gaps[1:]}"
    )
    assert spreads.max() / spreads.min() < 1.01, (
        f"the axis spread should not move with the angle at all: {spreads}"
    )
    for theta, _, _, worst in rows:
        assert worst < 1e-2, f"{method} at theta={theta} deg: worst error {worst:.2e}"


@pytest.mark.parametrize("method", METHODS)
def test_output_is_a_valid_rigid_transform(method):
    _, poses = _clean("orbit", "eye_in_hand", 9, SEED)
    X, Z = SOLVERS[method](poses)
    assert se3.is_se3(X) and se3.is_se3(Z)
    assert X.shape == (4, 4) and Z.shape == (4, 4)


@pytest.mark.parametrize("method", METHODS)
def test_minimum_shot_count_is_three(method):
    solver = SOLVERS[method]
    _, two = _clean("orbit", "eye_in_hand", 2, SEED)
    with pytest.raises(ValueError, match="at least 3 shots"):
        solver(two)

    rig, three = _clean("orbit", "eye_in_hand", 3, SEED)
    X, Z = solver(three)
    assert max(*se3.pose_error(X, rig.X), *se3.pose_error(Z, rig.Z)) < 1e-10


@pytest.mark.parametrize("method", METHODS)
def test_a_motion_set_is_refused(method):
    _, poses = _clean("orbit", "eye_in_hand", 6, SEED)
    with pytest.raises(TypeError, match="PoseSet"):
        SOLVERS[method](poses.motions("consecutive"))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("views", ["turntable", "translation_only"])
def test_degenerate_geometry_is_refused(method, views):
    _, poses = _clean(views, "eye_in_hand", 20, SEED)
    with pytest.raises(ValueError, match=_REFUSES_WITH[method]):
        SOLVERS[method](poses)


@pytest.mark.parametrize("method", METHODS)
def test_a_repeated_shot_is_refused(method):
    _, poses = _repeated_shot(3, SEED)
    with pytest.raises(ValueError, match=_REFUSES_WITH[method]):
        SOLVERS[method](poses)


def test_the_axis_spread_threshold_has_the_margin_it_claims():
    exact = {
        "turntable": _clean("turntable", "eye_in_hand", 20, SEED)[1],
        "translation_only": _clean("translation_only", "eye_in_hand", 20, SEED)[1],
        "repeated shot": _repeated_shot(3, SEED)[1],
    }
    for name, poses in exact.items():
        got = diagnostics.axis_spread(poses.motions("chain"))
        assert got <= pose_solvers._MIN_SPREAD, f"{name} measured {got:.3e}"

    honest = min(
        diagnostics.axis_spread(_clean(kind, "eye_in_hand", 3, SEED + s)[1].motions("chain"))
        for kind in ("tremble", "orbit")
        for s in range(200)
    )
    noise = sim.NoiseModel(
        cam_rot_deg=0.05, cam_trans_mm=0.5, robot_rot_deg=0.02, robot_trans_mm=0.2
    )
    perturbed = min(
        diagnostics.axis_spread(
            sim.session(np.random.default_rng(SEED + s), n=20, views="turntable",
                        noise=noise).poses.motions("chain")
        )
        for s in range(30)
    )
    print(f"\naxis spread: exactly degenerate 0, threshold {pose_solvers._MIN_SPREAD:.0e}, "
          f"perturbed turntable {perturbed:.2e}, worst of 400 solvable 3-shot sessions "
          f"{honest:.2e}")
    assert 0.0 < pose_solvers._MIN_SPREAD < 1e-9, (
        "a rank tolerance of zero is not a tolerance; it happens to catch these sessions only "
        "because axis_spread clips a degenerate scatter to exactly 0.0"
    )
    assert perturbed > 100.0 * pose_solvers._MIN_SPREAD
    assert honest > 1e3 * pose_solvers._MIN_SPREAD


def test_the_joint_rank_threshold_has_the_margin_it_claims():
    for name, poses in (
        ("turntable", _clean("turntable", "eye_in_hand", 20, SEED)[1]),
        ("translation_only", _clean("translation_only", "eye_in_hand", 20, SEED)[1]),
        ("repeated shot", _repeated_shot(3, SEED)[1]),
    ):
        got = _joint_ratio(poses)
        assert got <= pose_solvers._JOINT_RCOND, f"{name} measured {got:.3e}"

    honest = min(
        _joint_ratio(_clean("tremble", "eye_in_hand", 3, SEED + s)[1]) for s in range(200)
    )
    print(f"joint rank ratio: threshold {pose_solvers._JOINT_RCOND:.0e}, worst of 200 "
          f"solvable 3-shot tremble sessions {honest:.2e}")
    assert honest > 1e3 * pose_solvers._JOINT_RCOND


def test_a_flat_rotation_block_is_refused_but_a_tiny_one_is_not():
    R = se3.random_rotation(np.random.default_rng(SEED))
    for scale in (1e-15, 1e-5, 1.0, 1e5):
        assert np.allclose(pose_solvers._to_rotation(scale * R, "shah", "R_X"), R, atol=1e-12)
        assert np.allclose(pose_solvers._to_rotation(-scale * R, "shah", "R_X"), R, atol=1e-12)

    for V in (np.diag([1.0, 1.0, 0.0]), np.diag([1.0, 1.0, 1e-9]), np.zeros((3, 3))):
        with pytest.raises(ValueError, match="is flat"):
            pose_solvers._to_rotation(V, "li", "R_Z")


def test_li_solves_a_rig_small_enough_to_underflow_its_own_determinant():
    noise = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5)
    s = sim.session(np.random.default_rng(SEED), n=20, views="orbit", noise=noise)
    print("\nthe same session at four rig scales, X rotation error in degrees")
    print(f"  {'scale':>9s} {'shah':>9s} {'li':>9s} {'dornaika':>9s}")
    for k in (1e0, 1e-2, 1e-4, 1e-6):
        poses, rig = _rescale(s.poses, k), _rescale_rig(s.rig, k)
        errs = {name: _errors(*SOLVERS[name](poses), rig)[0] for name in METHODS}
        print(f"  {k:9.0e}" + "".join(f"{errs[name]:9.4f}" for name in METHODS))
        for name in METHODS:
            assert errs[name] < 0.1, f"{name} at scale {k:.0e}: {errs[name]:.4f} deg"


@pytest.mark.parametrize("views", ["turntable", "translation_only"])
def test_degenerate_geometry_with_robot_noise_is_not_caught(views):
    noise = sim.NoiseModel(
        cam_rot_deg=0.05, cam_trans_mm=0.5, robot_rot_deg=0.02, robot_trans_mm=0.2
    )
    rows = {}
    for name in METHODS:
        refused, errs = 0, []
        for seed in range(30):
            s = sim.session(np.random.default_rng(SEED + seed), n=20, views=views, noise=noise)
            try:
                X, Z = SOLVERS[name](s.poses)
            except ValueError:
                refused += 1
                continue
            errs.append(_errors(X, Z, s.rig))
        rows[name] = (refused, np.median(np.array(errs), axis=0) if errs else None)

    print(f"\n{views} + 0.02 deg robot noise, 30 sessions of 20 shots, medians of what came back")
    print(f"  {'method':10s} {'refused':>8s} {'X rot deg':>13s} {'X t mm':>13s} "
          f"{'Z rot deg':>13s} {'Z t mm':>13s}")
    for name, (refused, med) in rows.items():
        cells = "".join(f"{v:13.2f}" for v in med) if med is not None else " " * 52
        print(f"  {name:10s} {refused:5d}/30 {cells}")

    for name in METHODS:
        refused, med = rows[name]
        assert refused < 30, f"{name} refused every noisy {views} session"
        assert med[1] > 50.0, f"{name} translation on {views} is only {med[1]:.1f} mm off"
    assert rows["shah"][1][0] > 10.0
    assert rows["dornaika"][1][0] > 10.0
    assert rows["li"][1][0] < 1.0


def test_dornaika_needs_its_quaternion_signs_recovered():
    naive_failures = 0
    naive_angles = []
    fixed_worst = 0.0
    trials = 40
    for seed in range(trials):
        rig, poses = _clean("orbit", "eye_in_hand", 12, SEED + seed)
        R_A = se3.to_Rt(poses.A)[0]
        R_B = se3.to_Rt(poses.B)[0]
        q_A = se3.rot_to_quat(R_A, scalar_first=True)
        q_B = se3.rot_to_quat(R_B, scalar_first=True)
        M = np.swapaxes(pose_solvers._qleft(q_A), -1, -2) @ pose_solvers._qright(q_B)
        U = np.linalg.svd(M.sum(0))[0]
        R_naive = se3.quat_to_rot(U[:, 0], scalar_first=True)
        off = se3.rotation_angle(se3.to_Rt(rig.X)[0].T @ R_naive) / DEG
        if off > 1e-6:
            naive_failures += 1
            naive_angles.append(float(off))

        X, Z = dornaika(poses)
        fixed_worst = max(fixed_worst, *se3.pose_error(X, rig.X), *se3.pose_error(Z, rig.Z))

    print(f"\ndornaika, {trials} noise-free 12-shot sessions: "
          f"signs left alone fails {naive_failures}/{trials} "
          f"(every failure by {min(naive_angles):.1f}-{max(naive_angles):.1f} deg), "
          f"signs recovered worst error {fixed_worst:.2e}")
    assert naive_failures >= 0.75 * trials, (
        f"the naive path failed only {naive_failures}/{trials}; the module docstring quotes "
        "this rate, so the floor is set near the measurement rather than at a quarter"
    )
    assert min(naive_angles) > 179.0, (
        f"the naive failure is a sign flip, so it should be 180 deg every time, not "
        f"{min(naive_angles):.1f}"
    )
    assert fixed_worst < 1e-10


def test_dornaika_sign_alternation_earns_its_loop():
    def one_pass(poses):
        R_A, R_B = se3.to_Rt(poses.A)[0], se3.to_Rt(poses.B)[0]
        q_A = se3.rot_to_quat(R_A, scalar_first=True)
        q_B = se3.rot_to_quat(R_B, scalar_first=True)
        M = np.swapaxes(pose_solvers._qleft(q_A), -1, -2) @ pose_solvers._qright(q_B)
        s = np.where(
            np.linalg.svd(-M - M[0], compute_uv=False)[..., -1]
            < np.linalg.svd(M - M[0], compute_uv=False)[..., -1], -1.0, 1.0)
        U, _, Vt = np.linalg.svd(np.einsum("n,nij->ij", s, M))
        return M, U[:, 0], Vt[0]

    def achieved(M, q_X, q_Z):
        return float(np.sum(np.abs(np.einsum("i,nij,j->n", q_X, M, q_Z))))

    print("\ndornaika sign alternation, 60 sessions of 12 shots")
    print(f"  {'cam deg':>8s} {'improved':>9s} {'degraded':>9s} {'best gain':>10s}")
    results = {}
    for deg in (0.05, 5.0, 20.0):
        noise = sim.NoiseModel(cam_rot_deg=deg, cam_trans_mm=10.0 * deg)
        gains = []
        for t in range(60):
            s = sim.session(np.random.default_rng(SEED + 977 * t), n=12, views="orbit",
                            noise=noise)
            M, q1_X, q1_Z = one_pass(s.poses)
            X, Z = dornaika(s.poses)
            q_X = se3.rot_to_quat(se3.to_Rt(X)[0], scalar_first=True)
            q_Z = se3.rot_to_quat(se3.to_Rt(Z)[0], scalar_first=True)
            gains.append(achieved(M, q_X, q_Z) / achieved(M, q1_X, q1_Z))
        gains = np.array(gains)
        results[deg] = gains
        print(f"  {deg:8.2f} {int(np.sum(gains > 1 + 1e-12)):6d}/60 "
              f"{int(np.sum(gains < 1 - 1e-12)):6d}/60 {gains.max():10.4f}")

    for deg, gains in results.items():
        assert gains.min() > 1.0 - 1e-9, f"the alternation lost ground at {deg} deg"
    assert np.sum(results[0.05] > 1 + 1e-12) == 0, (
        "at 0.05 deg the opening sign guess is already right, so the loop should be idle"
    )
    assert np.sum(results[20.0] > 1 + 1e-12) >= 10, (
        "at 20 deg the loop must be doing something, or it may as well be one pass"
    )
    assert results[20.0].max() > 1.2


def test_dornaika_returns_the_fit_that_belongs_to_its_final_signs():
    # the only seed in a 400 session sweep that runs out of sign rounds
    rng = np.random.default_rng(2321267)
    s = sim.session(
        rng, n=40, views=se3.random_transform(rng, 40, t_scale=0.6),
        noise=sim.NoiseModel(cam_rot_deg=60.0, cam_trans_mm=600.0),
    )
    q_A = se3.rot_to_quat(se3.to_Rt(s.poses.A)[0], scalar_first=True)
    q_B = se3.rot_to_quat(se3.to_Rt(s.poses.B)[0], scalar_first=True)
    M = np.swapaxes(pose_solvers._qleft(q_A), -1, -2) @ pose_solvers._qright(q_B)
    signs = np.where(
        np.linalg.svd(-M - M[0], compute_uv=False)[..., -1]
        < np.linalg.svd(M - M[0], compute_uv=False)[..., -1], -1.0, 1.0)

    stale, settled = None, False
    for _ in range(pose_solvers._SIGN_ROUNDS):
        stale = pose_solvers._leading_pair(M, signs)
        flip = np.where(np.einsum("i,nij,j->n", stale[0], M, stale[1]) < 0.0, -1.0, 1.0)
        if np.array_equal(flip, signs):
            settled = True
            break
        signs = flip
    assert not settled, "this session is supposed to run the alternation out of rounds"

    R_returned = se3.to_Rt(dornaika(s.poses)[0])[0]
    R_fresh = se3.quat_to_rot(pose_solvers._leading_pair(M, signs)[0], scalar_first=True)
    R_stale = se3.quat_to_rot(stale[0], scalar_first=True)
    gap = se3.rotation_angle(R_stale.T @ R_fresh) / DEG
    print(f"\ndornaika on a session that exhausts its {pose_solvers._SIGN_ROUNDS} sign rounds: "
          f"the fit left over from the round before differs by {gap:.2f} deg")
    assert se3.rotation_angle(R_fresh.T @ R_returned) < 1e-12
    assert gap > 1.0


def test_the_unresolved_path_is_the_paper_and_the_paper_is_exact_on_exact_data():
    worst = 0.0
    for seed in range(20):
        rig, poses = _clean("orbit", "eye_in_hand", 12, SEED + seed)
        X, Z = li(poses, resolve_translation=False)
        worst = max(worst, *se3.pose_error(X, rig.X), *se3.pose_error(Z, rig.Z))
    print(f"\nli as published, 20 noise-free 12-shot sessions: worst error {worst:.2e}")
    assert worst < 1e-12


def test_li_beats_its_own_paper_by_re_solving_the_translation():
    noise = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5)
    resolved, as_printed = [], []
    trials = 200
    for t in range(trials):
        s = sim.session(np.random.default_rng(SEED + t), n=20, views="orbit", noise=noise)
        resolved.append(_errors(*li(s.poses), s.rig))
        as_printed.append(_errors(*li(s.poses, resolve_translation=False), s.rig))
    a = np.median(np.array(resolved), axis=0)
    b = np.median(np.array(as_printed), axis=0)
    print(f"\nli translation, median of {trials} trials at 0.05 deg / 0.5 mm camera noise")
    print(f"  re-solved   t_X {a[1]:.4f} mm   t_Z {a[3]:.4f} mm")
    print(f"  as in Li    t_X {b[1]:.4f} mm   t_Z {b[3]:.4f} mm   ({b[1] / a[1]:.3f}x)")
    assert a[1] < b[1]
    assert b[1] < 1.0, f"the paper path should still be sub-millimetre here, got {b[1]:.4f} mm"
    assert 1.2 < b[1] / a[1] < 2.0, f"suspicious ratio {b[1] / a[1]:.3f}"
    assert np.allclose(a[0], b[0]) and np.allclose(a[2], b[2])


def test_li_is_bounded_by_the_size_of_the_numbers_it_is_given():
    noise = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5)
    sessions = [sim.session(np.random.default_rng(SEED + t), n=20, views="orbit", noise=noise)
                for t in range(30)]
    ref = {name: [se3.to_Rt(SOLVERS[name](s.poses)[0])[0] for s in sessions]
           for name in METHODS}

    print("\nrotation moved from the unit-scale answer, 30 orbit sessions of 20 shots")
    print(f"  {'lengths x':>10s} " + "".join(f"{n + ' median':>16s}{'worst':>10s}"
                                             for n in METHODS))
    table = {}
    for k in (1e6, 1e8, 1e9, 1e10):
        row = {}
        for name in METHODS:
            moved = [
                se3.rotation_angle(R0.T @ se3.to_Rt(SOLVERS[name](_rescale(s.poses, k))[0])[0])
                / DEG
                for s, R0 in zip(sessions, ref[name], strict=True)
            ]
            row[name] = (float(np.median(moved)), float(np.max(moved)))
        table[k] = row
        print(f"  {k:10.0e} " + "".join(f"{row[n][0]:16.4f}{row[n][1]:10.4f}"
                                        for n in METHODS))

    for k in table:
        for name in ("shah", "dornaika"):
            assert table[k][name][1] == 0.0, (
                f"{name} reads no translations, so it must not move by a single bit at {k:.0e}"
            )
    assert table[1e8]["li"][1] < 0.1, "li should still be usable with lengths 1e8 times out"
    assert abs(table[1e8]["li"][1] - table[1e6]["li"][1]) < 0.01, (
        "li's estimate settles long before 1e6, so nothing between 1e6 and 1e8 should move; "
        "what moves after it is arithmetic, not estimation"
    )
    assert table[1e9]["li"][1] > 1.0, "the 1e9 breakdown the docstring quotes has moved"
    assert table[1e10]["li"][0] > 90.0, "the 1e10 collapse the docstring quotes has moved"


def test_shah_and_dornaika_agree_to_far_more_digits_than_the_noise():
    gaps = []
    for seed in range(100):
        s = sim.session(
            np.random.default_rng(SEED + seed), n=20, views="orbit",
            noise=sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5),
        )
        Xs, Zs = shah(s.poses)
        Xd, Zd = dornaika(s.poses)
        gaps.append((se3.pose_error(Xs, Xd)[0] / DEG, se3.pose_error(Zs, Zd)[0] / DEG))
    gaps = np.array(gaps)
    print(f"\nshah vs dornaika at 0.05 deg camera noise, 100 sessions: "
          f"median {np.median(gaps[:, 0]):.2e} deg, max {gaps[:, 0].max():.2e} deg on X")
    assert gaps.max() < 1e-4


def test_noise_sweep():
    trials, n = 60, 20
    levels = (0.01, 0.05, 0.2, 1.0)
    table = {}
    for deg in levels:
        noise = sim.NoiseModel(cam_rot_deg=deg, cam_trans_mm=10.0 * deg)
        acc = {name: [] for name in METHODS}
        for t in range(trials):
            s = sim.session(np.random.default_rng(SEED + t), n=n, views="orbit", noise=noise)
            for name in METHODS:
                acc[name].append(_errors(*SOLVERS[name](s.poses), s.rig))
        table[deg] = {k: np.median(np.array(v), axis=0) for k, v in acc.items()}

    print(f"\nnoise sweep, {trials} trials, {n} shots, orbit views, eye-in-hand, seed {SEED}")
    print(f"  {'cam deg':>8s} {'cam mm':>7s} {'method':10s} {'X rot deg':>10s} {'X t mm':>9s} "
          f"{'Z rot deg':>10s} {'Z t mm':>9s}")
    for deg in levels:
        for name in METHODS:
            m = table[deg][name]
            print(f"  {deg:8.2f} {10 * deg:7.2f} {name:10s} "
                  f"{m[0]:10.4f} {m[1]:9.3f} {m[2]:10.4f} {m[3]:9.3f}")
    print("  shah and dornaika print the same numbers because they are the same estimator to "
          "8 digits here")

    for name in METHODS:
        errs = [table[deg][name][0] for deg in levels]
        assert errs == sorted(errs), f"{name} rotation error is not monotone in the noise"
        ratio = errs[-1] / errs[0]
        assert 50.0 < ratio < 200.0, f"{name} error grows by {ratio:.0f}x over 100x noise"
        assert table[1.0][name][1] < 20.0


SCALES = (1.0, 1e3, 1e6)
COLUMNS = ("X rot deg", "X t mm/scale", "Z rot deg", "Z t mm/scale")


def _scale_batch(seed: int, trials: int, n: int) -> tuple[dict, dict]:
    noise = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5)
    sessions = [
        sim.session(np.random.default_rng(seed + t), n=n, views="orbit", noise=noise)
        for t in range(trials)
    ]
    per_trial, table = {}, {}
    for k in SCALES:
        acc = {name: [] for name in METHODS}
        for s in sessions:
            poses, rig = _rescale(s.poses, k), _rescale_rig(s.rig, k)
            for name in METHODS:
                rx, tx, rz, tz = _errors(*SOLVERS[name](poses), rig)
                acc[name].append((rx, tx / k, rz, tz / k))
        per_trial[k] = {name: np.array(v) for name, v in acc.items()}
        table[k] = {name: np.median(v, axis=0) for name, v in per_trial[k].items()}
    return table, per_trial


def test_translation_scale_experiment():
    trials, n = 200, 20
    for seed in (SEED, 99):
        table, per_trial = _scale_batch(seed, trials, n)

        print(f"\ntranslation scale experiment, {trials} trials, {n} shots, orbit views,")
        print(f"0.05 deg / 0.5 mm camera noise at unit scale, scaled with it, seed {seed}")
        print(f"  {'scale':>7s} {'method':10s}" + "".join(f"{c:>14s}" for c in COLUMNS))
        for k in SCALES:
            for name in METHODS:
                print(f"  {k:7.0e} {name:10s}" + "".join(f"{v:14.5f}" for v in table[k][name]))
        print(f"  {'scale':>7s} {'column':14s} {'median order, best first':34s} "
              f"{'li wins':>9s}  verdict")
        verdict = {}
        for k in SCALES:
            for j, lab in enumerate(COLUMNS):
                wins, who = _sign_test(
                    per_trial[k]["li"][:, j], per_trial[k]["shah"][:, j], ("li", "shah")
                )
                verdict[k, j] = who
                print(f"  {k:7.0e} {lab:14s} {' < '.join(_order(table[k], j)):34s} "
                      f"{wins:5d}/{trials}  {who}")
        moved = sum(verdict[1.0, j] != verdict[1e3, j] for j in range(4))
        print(f"  li vs shah verdict changed in {moved} of 4 columns between scale 1 and 1e3")
        assert moved >= 2, "the scale did not change how the methods compare at all"
        assert all(verdict[1e3, j] == verdict[1e6, j] for j in range(4))

        for name in ("shah", "dornaika"):
            for k in (1e3, 1e6):
                assert np.allclose(table[k][name], table[1.0][name], rtol=1e-9), (
                    f"{name} is supposed to be exactly scale equivariant"
                )
        assert table[1e3]["li"][2] > 1.5 * table[1.0]["li"][2]
        assert table[1e3]["li"][3] > 1.5 * table[1.0]["li"][3]
        assert np.allclose(table[1e6]["li"], table[1e3]["li"], rtol=1e-3), (
            "li should have reached its translation-dominated limit by 1e3"
        )
        assert verdict[1.0, 2] == "tie" and verdict[1e3, 2] == "shah"


def test_solvers_are_registered_under_their_own_names():
    assert set(SOLVERS) == set(METHODS)
    for name in METHODS:
        assert POSE_SOLVERS[name] is SOLVERS[name]
