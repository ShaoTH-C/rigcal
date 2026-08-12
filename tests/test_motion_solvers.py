from __future__ import annotations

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

    for name in NAMES:
        med_r = [float(np.median(rot[name][lv])) for lv in NOISE_LEVELS]
        med_t = [float(np.median(trans[name][lv])) for lv in NOISE_LEVELS]
        assert med_r[0] < 0.03, f"{name}: {med_r[0]:.4f} deg at 0.01 deg of camera noise"
        assert med_t[0] < 0.3, f"{name}: {med_t[0]:.4f} mm at 0.01 deg of camera noise"
        for series, label in ((med_r, "rotation"), (med_t, "translation")):
            for lo, hi in itertools.pairwise(series):
                assert hi > 1.5 * lo, f"{name} {label} is not monotone in noise: {series}"
            assert 20.0 < series[-1] / series[0] < 500.0, f"{name} {label}: {series}"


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
