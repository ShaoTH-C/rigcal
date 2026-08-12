from __future__ import annotations

import contextlib
import itertools
import warnings

import numpy as np
import pytest

from rigcal import se3, sim
from rigcal.data import MotionSet
from rigcal.solvers.mle import residual_axxb
from rigcal.solvers.motion import (
    SOLVERS,
    DegenerateMotionWarning,
    _left_matrix,
    _pure,
    _right_matrix,
    _unit_axes,
    andreff,
    daniilidis,
    horaud,
    park,
    tsai,
    tsai_filtered,
)

SEED = 20260812
DEG = np.pi / 180.0
NAMES = tuple(SOLVERS)
MOUNTS = ("eye_in_hand", "eye_to_hand")

TWO_STAGE = ("tsai", "tsai_filtered", "park", "horaud")
SIMULTANEOUS = ("andreff", "daniilidis")


@pytest.fixture
def rng():
    return np.random.default_rng(SEED)


def _clean(rng, mount="eye_in_hand", views="orbit", n=12):
    return sim.session(
        rng,
        mount=mount,
        n=n,
        views=views,
        noise=sim.NoiseModel(cam_rot_deg=0.0, cam_trans_mm=0.0),
    )


def _handmade(X: np.ndarray, A: np.ndarray) -> MotionSet:
    return MotionSet(A=A, B=se3.inverse(X) @ A @ X, pairs=[[i, i + 1] for i in range(len(A))])


def _screw(angle_deg: float, axis, t) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    return se3.from_Rt(se3.exp_so3(a / np.linalg.norm(a) * angle_deg * DEG), np.asarray(t, float))


def _turn(angle_deg: float) -> np.ndarray:
    axis = np.array([0.3, -0.5, 0.81])
    return se3.from_Rt(
        se3.exp_so3(axis / np.linalg.norm(axis) * angle_deg * DEG),
        np.array([0.05, -0.02, 0.09]),
    )


def _errors(X: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    rot, trans = se3.pose_error(X, truth)
    return float(rot), float(trans)


def _warnings_from(solver, motions) -> list[warnings.WarningMessage]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with contextlib.suppress(ValueError):
            solver(motions)
    return [w for w in caught if issubclass(w.category, DegenerateMotionWarning)]


def _rescale_translations(motions: MotionSet, k: float) -> MotionSet:
    R_A, t_A = se3.to_Rt(motions.A)
    R_B, t_B = se3.to_Rt(motions.B)
    return MotionSet(
        A=se3.from_Rt(R_A, t_A * k), B=se3.from_Rt(R_B, t_B * k), pairs=motions.pairs
    )


def _andreff_block(motions: MotionSet) -> tuple[np.ndarray, np.ndarray]:
    # Andreff eq (10) only, before eq (15) and the projection
    R_A, t_A = se3.to_Rt(motions.A)
    R_B, t_B = se3.to_Rt(motions.B)
    m = len(motions)
    scale = float(np.sqrt(np.mean(np.sum(t_A**2, axis=-1) + np.sum(t_B**2, axis=-1))))
    kron = np.einsum("mij,mkl->mikjl", R_A, R_B).reshape(m, 9, 9)
    axes = np.zeros((m, 3, 9))
    for i in range(3):
        axes[:, i, 3 * i : 3 * i + 3] = t_B / scale
    M = np.concatenate(
        [
            np.concatenate([np.eye(9) - kron, np.zeros((m, 9, 3))], axis=2),
            np.concatenate([axes, np.eye(3) - R_A], axis=2),
        ],
        axis=1,
    ).reshape(12 * m, 12)
    rhs = np.concatenate([np.zeros((m, 9)), t_A / scale], axis=1).reshape(-1)
    s = np.linalg.svd(M, compute_uv=False)
    cut = 1e-8 * max(s[0], np.sqrt(m))
    x = np.linalg.lstsq(M, rhs, rcond=cut / s[0])[0]
    return x[:9].reshape(3, 3), x[9:] * scale


def _horaud_form(motions: MotionSet, full_quaternions: bool) -> np.ndarray:
    R_A = se3.to_Rt(motions.A)[0]
    R_B = se3.to_Rt(motions.B)[0]
    if full_quaternions:
        v_A, v_B = se3.rot_to_quat(R_A, scalar_first=True), se3.rot_to_quat(R_B, True)
    else:
        v_A, v_B = _pure(_unit_axes(R_A)), _pure(_unit_axes(R_B))
    D = _left_matrix(v_A) - _right_matrix(v_B)
    V = np.linalg.eigh(np.einsum("mij,mik->jk", D, D))[1]
    return se3.quat_to_rot(V[:, 0], scalar_first=True)


def test_registry_is_the_five_methods_plus_the_filtered_variant():
    assert set(SOLVERS) == {"tsai", "tsai_filtered", "park", "horaud", "andreff", "daniilidis"}
    assert all(callable(fn) for fn in SOLVERS.values())
    assert SOLVERS["tsai"] is tsai
    assert SOLVERS["tsai_filtered"] is tsai_filtered
    assert (SOLVERS["park"], SOLVERS["horaud"]) == (park, horaud)
    assert (SOLVERS["andreff"], SOLVERS["daniilidis"]) == (andreff, daniilidis)


@pytest.mark.parametrize("name", NAMES)
def test_returns_a_valid_rigid_transform(rng, name):
    X = SOLVERS[name](_clean(rng).poses.motions("all"))
    assert X.shape == (4, 4)
    assert se3.is_se3(X)
    assert np.isclose(np.linalg.det(se3.to_Rt(X)[0]), 1.0, atol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_too_few_motions_raises_something_actionable(rng, name):
    one = _clean(rng, n=2).poses.motions("consecutive")
    assert len(one) == 1
    with pytest.raises(ValueError, match="at least 2"):
        SOLVERS[name](one)


@pytest.mark.parametrize("name", NAMES)
def test_a_poseset_is_not_a_motionset(rng, name):
    with pytest.raises(TypeError, match="MotionSet"):
        SOLVERS[name](_clean(rng).poses)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("mount", MOUNTS)
@pytest.mark.parametrize("views", ["orbit", "trajectory"])
def test_exact_recovery_on_noise_free_data(rng, name, mount, views):
    session = _clean(rng, mount=mount, views=views)
    motions = session.poses.motions("all")
    X = SOLVERS[name](motions)
    rot, trans = _errors(X, session.rig.X)
    assert rot < 1e-9, f"{name}: {rot:.3e} rad"
    assert trans < 1e-9, f"{name}: {trans:.3e} m"
    assert np.max(np.abs(residual_axxb(X, motions))) < 1e-9


@pytest.mark.parametrize("name", [n for n in NAMES if n != "tsai_filtered"])
@pytest.mark.parametrize("pairing", ["consecutive", "chain", "all"])
def test_exact_recovery_survives_four_degree_motions(rng, name, pairing):
    session = _clean(rng, views="tremble")
    X = SOLVERS[name](session.poses.motions(pairing))
    rot, trans = _errors(X, session.rig.X)
    assert rot < 1e-9 and trans < 1e-9, f"{name}/{pairing}: {rot:.3e} rad, {trans:.3e} m"


@pytest.mark.parametrize("name", NAMES)
def test_two_motions_with_non_parallel_axes_are_enough(name):
    X = se3.from_Rt(se3.exp_so3(np.array([0.31, -0.22, 0.47])), np.array([0.05, -0.02, 0.09]))
    motions = _handmade(
        X,
        np.stack(
            [
                _screw(55.0, [1.0, 0.0, 0.0], [0.20, -0.05, 0.11]),
                _screw(70.0, [0.0, 1.0, 0.2], [-0.13, 0.24, -0.07]),
            ]
        ),
    )
    assert len(motions) == 2
    rot, trans = _errors(SOLVERS[name](motions), X)
    assert rot < 1e-9 and trans < 1e-9, f"{name}: {rot:.3e} rad, {trans:.3e} m"


@pytest.mark.parametrize("name", [n for n in NAMES if n != "tsai_filtered"])
def test_two_motions_from_three_simulated_shots(rng, name):
    session = _clean(rng, n=3)
    motions = session.poses.motions("consecutive")
    assert len(motions) == 2
    rot, trans = _errors(SOLVERS[name](motions), session.rig.X)
    assert rot < 1e-9 and trans < 1e-9, f"{name}: {rot:.3e} rad, {trans:.3e} m"


@pytest.mark.parametrize(
    "angle_deg, trans_tol", [(0.02, 1e-10), (0.005, 1e-9), (0.002, 1e-8), (0.001, 1e-7)]
)
def test_thousandth_of_a_degree_motions_are_small_not_degenerate(rng, angle_deg, trans_tol):
    # R_A - I is O(theta), the translation loses two digits per decade of angle
    axes = rng.normal(size=(8, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    offsets = rng.normal(size=(8, 3)) * 0.2
    X = _turn(37.0)
    motions = _handmade(
        X, np.stack([_screw(angle_deg, axes[i], offsets[i]) for i in range(8)])
    )
    for name in [n for n in NAMES if n != "tsai_filtered"]:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rot, trans = _errors(SOLVERS[name](motions), X)
        assert rot < 1e-11, f"{name} at {angle_deg} deg: {rot:.3e} rad"
        assert trans < trans_tol, f"{name} at {angle_deg} deg: {trans:.3e} m"


@pytest.mark.parametrize("angle_deg", [0.02, 0.005, 0.002, 0.001])
def test_small_motions_about_one_axis_are_still_caught(angle_deg):
    motions = _handmade(
        _turn(37.0),
        np.stack(
            [
                _screw(angle_deg * k, [0.0, 0.0, 1.0], [0.2 * k, -0.05, 0.11 * k])
                for k in (1, 2, 3)
            ]
        ),
    )
    said = [str(w.message) for w in _warnings_from(park, motions)]
    assert any("axis correlation" in s for s in said), said


def test_park_projects_away_a_reflection_that_park_m_returns():
    session = sim.session(
        np.random.default_rng([99, 0]),
        n=4,
        views="tremble",
        noise=sim.NoiseModel(cam_rot_deg=3.0, cam_trans_mm=0.0),
    )
    motions = session.poses.motions("all")
    alpha = se3.log_so3(se3.to_Rt(motions.A)[0])
    beta = se3.log_so3(se3.to_Rt(motions.B)[0])
    M = beta.T @ alpha
    w, Q = np.linalg.eigh(M.T @ M)
    raw = (Q * (1.0 / np.sqrt(w))) @ Q.T @ M.T

    assert np.linalg.det(M) < 0.0, "this seed is supposed to be the reflecting case"
    assert np.linalg.det(raw) < 0.0, "the unprojected polar factor should be improper here"
    X = park(motions)
    assert np.linalg.det(se3.to_Rt(X)[0]) > 0.0
    assert se3.is_se3(X)


def test_horaud_is_the_unit_axis_form_and_not_opencvs():
    session = sim.session(
        np.random.default_rng([SEED, 0, 1000]),
        n=12,
        views="orbit",
        noise=sim.NoiseModel(cam_rot_deg=1.0, cam_trans_mm=0.0),
    )
    motions = session.poses.motions("all")
    R_shipped = se3.to_Rt(horaud(motions))[0]
    unit = _horaud_form(motions, full_quaternions=False)
    full = _horaud_form(motions, full_quaternions=True)

    assert np.max(np.abs(R_shipped - unit)) < 1e-12
    gap = float(se3.rotation_angle(R_shipped.T @ full))
    assert gap / DEG > 1e-3, f"the two formulations agree to {gap / DEG:.2e} deg"
    print(f"\nhoraud, unit axes vs full quaternions on one session: {gap / DEG:.5f} deg apart")


def test_andreff_answers_the_same_rig_in_metres_and_in_millimetres():
    session = sim.session(
        np.random.default_rng([SEED, 0, 1000]),
        n=8,
        views="orbit",
        noise=sim.NoiseModel(cam_rot_deg=1.0, cam_trans_mm=0.5),
    )
    motions = session.poses.motions("all")
    in_m = andreff(motions)
    in_mm = andreff(_rescale_translations(motions, 1000.0))
    R_mm, t_mm = se3.to_Rt(in_mm)
    rot, trans = _errors(se3.from_Rt(R_mm, t_mm / 1000.0), in_m)
    assert rot < 1e-12, f"{rot:.3e} rad apart"
    assert trans < 1e-12, f"{trans:.3e} m apart"


def test_andreff_eq15_flips_a_reflected_rotation_block():
    session = sim.session(
        np.random.default_rng([SEED, 18, 3, 10]),
        n=3,
        views="orbit",
        noise=sim.NoiseModel(cam_rot_deg=10.0, cam_trans_mm=1.0),
    )
    motions = session.poses.motions("all")
    V, t = _andreff_block(motions)
    assert np.linalg.det(V) < 0.0, "this seed is supposed to produce an improper block"

    X = andreff(motions)
    assert np.allclose(X, se3.from_Rt(se3.project_so3(-V), t), atol=1e-12)
    unflipped = se3.project_so3(V)
    assert abs(float(se3.rotation_angle(se3.to_Rt(X)[0].T @ unflipped)) - np.pi) < 1e-9


@pytest.mark.parametrize("n_motions", [2, 3, 4])
def test_a_robot_that_only_rotates_about_its_own_origin(n_motions):
    axes = ([1.0, 0.0, 0.0], [0.0, 1.0, 0.2], [0.3, -0.4, 1.0], [-0.2, 0.7, 0.3])
    X = se3.from_Rt(se3.exp_so3(np.array([0.31, -0.22, 0.47])), np.array([0.05, -0.02, 0.09]))
    motions = _handmade(
        X, np.stack([_screw(50.0 + 15 * i, axes[i], [0.0, 0.0, 0.0]) for i in range(n_motions)])
    )
    assert np.max(np.abs(se3.to_Rt(motions.A)[1])) == 0.0, "the robot must not translate"
    assert np.max(np.abs(se3.to_Rt(motions.B)[1])) > 1e-3, "the camera must"

    for name in NAMES:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rot, trans = _errors(SOLVERS[name](motions), X)
        assert rot < 1e-9, f"{name}: {rot:.3e} rad"
        assert trans < 1e-9, f"{name}: {trans:.3e} m"


def test_tsai_filter_changes_the_estimator():
    X = se3.from_Rt(se3.exp_so3(np.array([0.31, -0.22, 0.47])), np.array([0.05, -0.02, 0.09]))
    motions = _handmade(
        X,
        np.stack(
            [
                _screw(60.0, [1.0, 0.0, 0.0], [0.20, -0.05, 0.11]),
                _screw(60.0, [0.0, 1.0, 0.0], [-0.13, 0.24, -0.07]),
                _screw(5.0, [0.0, 0.0, 1.0], [0.08, 0.03, -0.15]),
            ]
        ),
    )
    B = motions.B.copy()
    B[2] = B[2] @ se3.exp_se3(np.array([0.03, -0.02, 0.04, 0.11, -0.08, 0.06]))
    dirty = MotionSet(A=motions.A, B=B, pairs=motions.pairs)

    rot_all, trans_all = _errors(tsai(dirty), X)
    rot_kept, trans_kept = _errors(tsai_filtered(dirty), X)
    print(
        f"\ntsai on 3 motions incl. a corrupted 5 deg one: {rot_all / DEG:.4f} deg,"
        f" {trans_all * 1e3:.3f} mm"
        f"\ntsai_filtered, same data (1 motion dropped):   {rot_kept / DEG:.4f} deg,"
        f" {trans_kept * 1e3:.3f} mm"
    )
    assert rot_all > 1e-3 and trans_all > 1e-4
    assert rot_kept < 1e-9 and trans_kept < 1e-9


@pytest.mark.parametrize("angle", [179.0, 179.9])
def test_tsai_holds_up_next_to_the_half_turn_it_cannot_represent(angle):
    motions_A = np.stack(
        [
            _screw(55.0, [1.0, 0.0, 0.0], [0.20, -0.05, 0.11]),
            _screw(70.0, [0.0, 1.0, 0.2], [-0.13, 0.24, -0.07]),
            _screw(100.0, [0.3, -0.4, 1.0], [0.05, 0.02, -0.20]),
        ]
    )
    motions = _handmade(_turn(angle), motions_A)
    rot, trans = _errors(tsai(motions), _turn(angle))
    assert rot < 1e-11 and trans < 1e-11, f"{angle} deg: {rot:.3e} rad, {trans:.3e} m"

    with pytest.warns(DegenerateMotionWarning):
        broken = tsai(_handmade(_turn(180.0), motions_A))
    assert float(se3.pose_error(broken, _turn(180.0))[0]) > 1.0


def test_tsai_filter_refuses_a_set_it_cannot_use(rng):
    motions = _clean(rng, views="tremble").poses.motions("all")
    with pytest.raises(ValueError, match="survive"):
        tsai_filtered(motions)
    assert se3.is_se3(tsai(motions))


def test_tsai_filter_is_off_by_default(rng):
    session = _clean(rng)
    motions = session.poses.motions("all")
    P = 2.0 * se3.rot_to_quat(se3.to_Rt(motions.A)[0], scalar_first=True)[:, 1:]
    norms = np.linalg.norm(P, axis=-1)
    kept = int(np.count_nonzero((norms >= 0.3) & (norms <= 1.7)))
    print(f"\nOpenCV's Tsai window keeps {kept}/{len(motions)} of a clean orbit session")
    assert 0 < kept < len(motions)
    assert np.array_equal(tsai(motions), tsai(motions, filter_motions=False))
    assert np.allclose(tsai(motions), tsai_filtered(motions), atol=1e-9)

    noisy = sim.session(
        np.random.default_rng(SEED),
        n=12,
        views="orbit",
        noise=sim.NoiseModel(cam_rot_deg=0.1, cam_trans_mm=0.5),
    ).poses.motions("all")
    assert not np.allclose(tsai(noisy), tsai_filtered(noisy), atol=1e-6)


@pytest.mark.parametrize("mount", MOUNTS)
def test_turntable_loses_the_axial_translation_and_the_two_stage_rotations(rng, mount):
    session = _clean(rng, mount=mount, views="turntable")
    motions = session.poses.motions("all")
    axis = motions.screw_axes[0]
    assert np.max(np.abs(np.cross(axis, motions.screw_axes))) < 1e-9, "axes must be parallel"

    print(f"\nturntable, {mount}, {len(motions)} motions about one axis")
    print(f"{'solver':<14}{'rot err deg':>13}{'t along axis':>14}{'t perp':>12}{'max resid':>12}")
    rows = {}
    for name, solver in SOLVERS.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            X = solver(motions)
        dt = se3.to_Rt(X)[1] - se3.to_Rt(session.rig.X)[1]
        along = abs(float(dt @ axis))
        perp = float(np.linalg.norm(dt - (dt @ axis) * axis))
        rot = float(se3.pose_error(X, session.rig.X)[0])
        resid = float(np.max(np.abs(residual_axxb(X, motions))))
        rows[name] = (rot, along, perp, resid)
        print(
            f"{name:<14}{rot / DEG:>13.6f}{along:>14.3e}{perp:>12.3e}{resid:>12.2e}"
            f"   {'warned' if caught else 'silent'}"
        )
        assert caught and issubclass(caught[0].category, DegenerateMotionWarning)

    for name in SIMULTANEOUS:
        rot, along, perp, resid = rows[name]
        assert rot < 1e-9, f"{name} lost the rotation: {rot:.3e} rad"
        assert perp < 1e-9, f"{name} lost a perpendicular translation: {perp:.3e} m"
        assert resid < 1e-9, f"{name} is not even an exact solution: {resid:.3e}"
        assert along > 1e-3, f"{name} accidentally recovered the axial translation"
        assert along > 1e3 * max(perp, 1e-18)

    for name in TWO_STAGE:
        rot, along, perp, resid = rows[name]
        assert rot > 1e-3, f"{name} unexpectedly recovered the rotation: {rot:.3e} rad"
        assert resid > 1e-3, f"{name} unexpectedly satisfies A X = X B: {resid:.3e}"


def test_parallel_axes_warn_rather_than_return_a_confident_number():
    X = se3.from_Rt(se3.exp_so3(np.array([0.31, -0.22, 0.47])), np.array([0.05, -0.02, 0.09]))
    motions = _handmade(
        X,
        np.stack(
            [
                _screw(40.0, [0.0, 0.0, 1.0], [0.20, -0.05, 0.11]),
                _screw(75.0, [0.0, 0.0, 1.0], [-0.13, 0.24, -0.07]),
                _screw(110.0, [0.0, 0.0, 1.0], [0.02, 0.19, 0.05]),
            ]
        ),
    )
    for name, solver in SOLVERS.items():
        with pytest.warns(DegenerateMotionWarning):
            X_hat = solver(motions)
        assert se3.is_se3(X_hat), name


def test_the_warning_is_attributed_to_the_line_that_called_the_solver(rng):
    motions = _clean(rng, views="turntable").poses.motions("all")
    for name, solver in SOLVERS.items():
        found = _warnings_from(solver, motions)
        assert found, name
        for w in found:
            assert w.filename == __file__, f"{name} blamed {w.filename}:{w.lineno}"


def test_the_remedy_matches_the_degeneracy(rng):
    turntable = _clean(rng, views="turntable").poses.motions("all")
    gantry = _clean(np.random.default_rng(SEED), views="translation_only").poses.motions("all")
    assert np.max(gantry.angles) < 1e-12, "this generator must not rotate"

    for name, solver in SOLVERS.items():
        for w in _warnings_from(solver, turntable):
            assert "not parallel to the others" in str(w.message), name
        for w in _warnings_from(solver, gantry):
            assert "Add a motion that rotates" in str(w.message), name
            assert "not parallel" not in str(w.message), name


@pytest.mark.parametrize("mount", MOUNTS)
def test_pure_translation_is_never_answered_silently(rng, mount):
    session = _clean(rng, mount=mount, views="translation_only")
    motions = session.poses.motions("all")
    assert np.max(motions.angles) < 1e-9, "this generator must not rotate"
    truth_rot = float(se3.rotation_angle(se3.to_Rt(session.rig.X)[0]))
    truth_trans = float(np.linalg.norm(se3.to_Rt(session.rig.X)[1]))

    print(f"\npure translation, {mount}: |log R_X| = {truth_rot:.4f} rad, |t_X| = "
          f"{truth_trans:.4f} m")
    print(f"{'solver':<14}{'outcome':<10}{'rot err rad':>13}{'trans err m':>14}")
    outcome = {}
    for name, solver in SOLVERS.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                X = solver(motions)
                rot, trans = _errors(X, session.rig.X)
                outcome[name] = ("warned" if caught else "SILENT", rot, trans)
            except ValueError:
                outcome[name] = ("raised", float("nan"), float("nan"))
        how, rot, trans = outcome[name]
        print(f"{name:<14}{how:<10}{rot:>13.4f}{trans:>14.4f}")

    assert outcome["tsai_filtered"][0] == "raised"
    assert outcome["daniilidis"][0] == "raised"

    for name in ("tsai", "park", "horaud"):
        how, rot, trans = outcome[name]
        assert how == "warned", f"{name} answered a contentless system without saying so"
        assert abs(rot - truth_rot) < 1e-9, f"{name} did not return the identity rotation"
        assert abs(trans - truth_trans) < 1e-9, f"{name} did not return a zero translation"

    how, rot, trans = outcome["andreff"]
    assert how == "warned"
    assert rot < 1e-9, f"andreff should recover R_X from pure translations, got {rot:.3e}"
    assert abs(trans - truth_trans) < 1e-9


NOISE_LEVELS = (0.01, 0.05, 0.2, 1.0)
NOISE_TRIALS = 50

# median deg and mm at the lowest level, measured with these seeds
LEVEL0 = {
    "tsai": (0.00651, 0.06746),
    "tsai_filtered": (0.00716, 0.07589),
    "park": (0.00682, 0.06841),
    "horaud": (0.00750, 0.07015),
    "andreff": (0.00664, 0.09204),
    "daniilidis": (0.00664, 0.06552),
}


def test_noise_sweep(capsys):
    rot = {n: {lv: [] for lv in NOISE_LEVELS} for n in NAMES}
    trans = {n: {lv: [] for lv in NOISE_LEVELS} for n in NAMES}

    for trial in range(NOISE_TRIALS):
        for level in NOISE_LEVELS:
            session = sim.session(
                np.random.default_rng([SEED, trial, int(level * 1000)]),
                mount="eye_in_hand",
                n=12,
                views="orbit",
                noise=sim.NoiseModel(cam_rot_deg=level, cam_trans_mm=0.0),
            )
            motions = session.poses.motions("all")
            for name, solver in SOLVERS.items():
                r, t = _errors(solver(motions), session.rig.X)
                rot[name][level].append(r / DEG)
                trans[name][level].append(t * 1e3)

    def table(data, unit):
        head = f"{'solver':<14}" + "".join(f"{lv:>11.2f}" for lv in NOISE_LEVELS)
        lines = [f"median {unit}   (camera noise, deg)", head]
        for name in NAMES:
            lines.append(
                f"{name:<14}"
                + "".join(f"{np.median(data[name][lv]):>11.5f}" for lv in NOISE_LEVELS)
            )
        return "\n".join(lines)

    with capsys.disabled():
        print(f"\n{NOISE_TRIALS} trials, 12 shots, 66 motions, seed {SEED}")
        print(table(rot, "rotation error of X, deg"))
        print()
        print(table(trans, "translation error of X, mm"))

    med_r = {n: [float(np.median(rot[n][lv])) for lv in NOISE_LEVELS] for n in NAMES}
    med_t = {n: [float(np.median(trans[n][lv])) for lv in NOISE_LEVELS] for n in NAMES}

    for name in NAMES:
        ref_r, ref_t = LEVEL0[name]
        assert med_r[name][0] < 1.5 * ref_r, f"{name}: {med_r[name][0]:.5f} vs {ref_r} deg"
        assert med_t[name][0] < 1.5 * ref_t, f"{name}: {med_t[name][0]:.5f} vs {ref_t} mm"
        for series, label in ((med_r[name], "rotation"), (med_t[name], "translation")):
            for lo, hi in itertools.pairwise(series):
                assert hi > 3.0 * lo, f"{name} {label} is not monotone in noise: {series}"
            assert 20.0 < series[-1] / series[0] < 500.0, f"{name} {label}: {series}"

    for level in (2, 3):
        assert med_r["andreff"][level] == min(med_r[n][level] for n in NAMES), (
            f"andreff is no longer the best rotation at {NOISE_LEVELS[level]} deg"
        )
        assert med_r["park"][level] == min(med_r[n][level] for n in TWO_STAGE), (
            f"park is no longer the best two-stage rotation at {NOISE_LEVELS[level]} deg"
        )
    assert med_t["andreff"][3] > 2.0 * min(med_t[n][3] for n in NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_same_seed_same_bits(name):
    def solve():
        session = _clean(np.random.default_rng(SEED), views="trajectory")
        return SOLVERS[name](session.poses.motions("all"))

    first = solve()
    assert np.array_equal(first, solve())

    motions = _clean(np.random.default_rng(SEED), views="trajectory").poses.motions("all")
    assert np.array_equal(SOLVERS[name](motions), SOLVERS[name](motions))


def test_solvers_do_not_mutate_their_input(rng):
    motions = _clean(rng).poses.motions("all")
    A, B = motions.A.copy(), motions.B.copy()
    for solver in SOLVERS.values():
        solver(motions)
    assert np.array_equal(motions.A, A)
    assert np.array_equal(motions.B, B)
