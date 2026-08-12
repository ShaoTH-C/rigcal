from __future__ import annotations

import itertools
import tracemalloc

import numpy as np
import pytest

from rigcal import diagnostics as dg
from rigcal import se3, sim
from rigcal.data import MotionSet, PoseSet
from rigcal.solvers.mle import jacobian_axxb, refine, residual_axxb
from rigcal.uncertainty import SensorNoise

SEED = 20260812
DEG = np.pi / 180.0
NOISE = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5)
SIGMA = SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)
CLEAN = sim.NoiseModel(cam_rot_deg=0.0, cam_trans_mm=0.0)


@pytest.fixture
def rng():
    return np.random.default_rng(SEED)


def _session(rng, views, n=12, mount="eye_in_hand", noise=CLEAN, rig=None):
    return sim.session(rng, mount=mount, n=n, views=views, noise=noise, rig=rig)


def _motions(rng, views, **kw):
    return _session(rng, views, **kw).poses.motions("all")


def _b_axes(motions):
    phi = se3.log_so3(se3.to_Rt(motions.B)[0])
    n = np.linalg.norm(phi, axis=-1, keepdims=True)
    return np.divide(phi, n, out=np.zeros_like(phi), where=n > 1e-12)


def _descale(L):
    return np.concatenate([np.full(3, 1.0 / L), np.ones(3)])


def _stack(N, L):
    s = _descale(L)
    return (N * s[:, None] / s).reshape(-1, 6)


def _pairs(n):
    return np.stack([np.arange(n), np.arange(n) + 1], axis=-1)


def test_stack_is_the_mle_jacobian_at_the_optimum(rng, capsys):
    s = _session(rng, "orbit")
    m = s.poses.motions("all")
    inverted = se3.adjoint(se3.inverse(m.B)) - np.eye(6)
    forward = se3.adjoint(m.B) - np.eye(6)

    assert np.allclose(jacobian_axxb(s.rig.X, m), inverted, atol=1e-9)

    h = 1e-6
    fd = np.zeros((len(m), 6, 6))
    for k in range(6):
        d = np.zeros(6)
        d[k] = h
        plus = residual_axxb(s.rig.X @ se3.exp_se3(d), m)
        minus = residual_axxb(s.rig.X @ se3.exp_se3(-d), m)
        fd[:, :, k] = (plus - minus) / (2.0 * h)

    o = dg.observability(m)
    got = np.linalg.svd(_stack(inverted, o.length_scale), compute_uv=False)
    other = np.linalg.svd(_stack(forward, o.length_scale), compute_uv=False)
    with capsys.disabled():
        print(f"\n  central differences vs Ad(B^-1)-I: {np.max(np.abs(fd - inverted)):.3e}"
              f"   vs Ad(B)-I: {np.max(np.abs(fd - forward)):.3e}"
              f"   entry scale {np.max(np.abs(inverted)):.3f}")
        print(f"  condition {got[0] / got[-1]:.4f} shipped, {other[0] / other[-1]:.4f} "
              f"with Ad(B)-I")

    assert np.max(np.abs(fd - inverted)) < 1e-8
    assert np.max(np.abs(fd - forward)) > 1.0
    assert np.allclose(o.singular_values, got, rtol=1e-12)
    assert not np.allclose(o.singular_values, other, rtol=1e-3)


def test_observability_does_not_build_the_left_singular_matrix(capsys):
    m = _motions(np.random.default_rng(SEED), "orbit", n=40)
    tracemalloc.start()
    dg.observability(m)
    peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    full_u = (6 * len(m)) ** 2 * 8 / 2**20
    with capsys.disabled():
        print(f"\n  {len(m)} motions, stack ({6 * len(m)}, 6): peak {peak:.2f} MiB"
              f"   (a full U would be {full_u:.0f} MiB)")
    assert peak < 0.02 * full_u


def test_condition_number_is_invariant_to_the_length_unit(rng):
    m = _motions(rng, "orbit")
    R_a, t_a = se3.to_Rt(m.A)
    R_b, t_b = se3.to_Rt(m.B)
    in_mm = MotionSet(
        A=se3.from_Rt(R_a, t_a * 1e3), B=se3.from_Rt(R_b, t_b * 1e3), pairs=m.pairs
    )
    a, b = dg.observability(m), dg.observability(in_mm)
    assert b.length_scale == pytest.approx(a.length_scale * 1e3)
    assert b.condition == pytest.approx(a.condition, rel=1e-9)
    assert b.rank == a.rank


def test_length_scale_moves_the_condition_number_but_not_the_rank(rng):
    m = _motions(rng, "turntable")
    for L in (0.05, 0.5, 5.0):
        o = dg.observability(m, length_scale=L)
        assert o.rank == 5
        assert np.linalg.norm(np.cross(dg._unit(o.unobservable[0][:3]), _b_axes(m)[0])) < 1e-9


def test_orbit_is_well_posed(rng, capsys):
    o = dg.observability(_motions(rng, "orbit"))
    with capsys.disabled():
        print(f"\n  orbit: rank {o.rank}, cond {o.condition:.3f}, L {o.length_scale:.3f} m, "
              f"sv {np.array2string(o.singular_values, precision=3)}")
    assert o.rank == 6
    assert o.verdict == "well posed"
    assert o.condition < 5.0
    assert o.unobservable.shape == (0, 6)
    assert "all six degrees of freedom of gripper_T_cam are observable" in o.explain()


def test_turntable_loses_exactly_the_translation_along_the_shared_axis(rng, capsys):
    m = _motions(rng, "turntable")
    o = dg.observability(m)
    axes = _b_axes(m)
    assert np.max(np.linalg.norm(np.cross(axes, axes[0]), axis=-1)) < 1e-9

    with capsys.disabled():
        print(f"\n  turntable: rank {o.rank}, sv6/sv1 "
              f"{o.singular_values[-1] / o.singular_values[0]:.3e}, "
              f"null {np.array2string(o.unobservable[0], precision=4, suppress_small=True)}")

    assert o.rank == 5
    assert o.nullity == 1
    assert o.verdict == "rank deficient"
    assert not np.isfinite(o.condition)

    xi = o.unobservable[0]
    rho, phi = xi[:3], xi[3:]
    assert np.linalg.norm(phi) < 1e-9, "the lost direction must be a pure translation"
    assert np.linalg.norm(np.cross(rho / np.linalg.norm(rho), axes[0])) < 1e-9


def test_turntable_null_direction_is_an_exact_second_solution(rng):
    s = _session(rng, "turntable")
    m = s.poses.motions("all")
    xi = dg.observability(m).unobservable[0]
    xi = xi / np.linalg.norm(xi[:3])

    base = np.max(np.abs(m.A @ s.rig.X - s.rig.X @ m.B))
    for alpha in (0.37, -1.0, 5.0):
        X = s.rig.X @ se3.exp_se3(alpha * xi)
        assert np.max(np.abs(m.A @ X - X @ m.B)) < max(base, 1e-14) * 20
        shift = se3.to_Rt(X)[1] - se3.to_Rt(s.rig.X)[1]
        assert np.linalg.norm(shift) == pytest.approx(abs(alpha), rel=1e-9)


def test_null_direction_lives_in_the_b_frame_not_the_a_frame(rng):
    m = _motions(rng, "turntable")
    rho = dg._unit(dg.observability(m).unobservable[0][:3])
    n_b = _b_axes(m)[0]
    n_a = m.screw_axes[0]
    assert np.linalg.norm(np.cross(rho, n_b)) < 1e-9
    assert np.linalg.norm(np.cross(rho, n_a)) > 0.1


@pytest.mark.parametrize("mount", ["eye_in_hand", "eye_to_hand"])
def test_explain_names_the_axis_and_the_frame(rng, mount, capsys):
    m = _motions(rng, "turntable", mount=mount)
    o = dg.observability(m)
    text = o.explain()
    with capsys.disabled():
        print(f"\n  {mount}:\n    " + "\n    ".join(text.splitlines()))
    name = "gripper_T_cam" if mount == "eye_in_hand" else "gripper_T_target"
    frame = "cam" if mount == "eye_in_hand" else "target"
    assert f"the translation of {name} along" in text
    assert "(the shared rotation axis)" in text
    assert f"expressed in {frame} frame" in text
    assert dg._vec(dg._unit(_b_axes(m)[0])) in text
    assert "rotates about a different axis" in text


def test_explain_names_a_tilted_shared_axis(rng):
    axis = np.array([1.0, -2.0, 0.5])
    axis /= np.linalg.norm(axis)
    views = sim.turntable_views(rng, 10, axis=axis)
    o = dg.observability(_session(rng, views).poses.motions("all"))
    assert o.rank == 5
    assert np.linalg.norm(np.cross(dg._unit(o.unobservable[0][:3]), axis)) < 1e-9
    assert dg._vec(dg._unit(axis)) in o.explain()


def test_translation_only_loses_the_whole_translation(rng, capsys):
    s = _session(rng, "translation_only")
    m = s.poses.motions("all")
    o = dg.observability(m)
    with capsys.disabled():
        print(f"\n  translation_only: rank {o.rank}, sv "
              f"{np.array2string(o.singular_values, precision=3)}")

    assert o.rank == 3
    assert o.nullity == 3
    assert np.max(np.abs(o.unobservable[:, 3:])) < 1e-9
    assert np.linalg.matrix_rank(o.unobservable[:, :3], tol=1e-9) == 3
    assert "the whole translation of gripper_T_cam" in o.explain()

    for xi in o.unobservable:
        X = s.rig.X @ se3.exp_se3(2.0 * xi / np.linalg.norm(xi[:3]))
        rot, trans = se3.pose_error(X, s.rig.X)
        assert rot < 1e-12
        assert trans == pytest.approx(2.0, rel=1e-9)
        assert np.max(np.abs(m.A @ X - X @ m.B)) < 1e-13


def test_tremble_is_full_rank_with_a_bad_condition_number(rng, capsys):
    m = _motions(rng, "tremble")
    o = dg.observability(m)
    M = _stack(se3.adjoint(se3.inverse(m.B)) - np.eye(6), o.length_scale)
    scaled = o.weakest * _descale(o.length_scale)
    best = np.linalg.svd(M, full_matrices=False)[2][0]

    with capsys.disabled():
        print(f"\n  tremble: rank {o.rank}, cond {o.condition:.2f}, L {o.length_scale:.4f} m, "
              f"spread {o.spread:.3f}, median angle {np.degrees(o.median_angle):.2f} deg")
        print(f"    |M weakest| {np.linalg.norm(M @ scaled):.5f} = sigma_min "
              f"{o.singular_values[-1]:.5f}, against sigma_max {o.singular_values[0]:.5f} "
              f"{np.degrees(np.arccos(abs(scaled @ best))):.1f} deg away")
        print("    " + dg._describe(o.weakest, "gripper_T_cam", "cam", o.length_scale))

    assert o.rank == 6
    assert o.verdict == "ill conditioned"
    assert o.condition > dg.COND_WARN
    assert "barely constrained" in o.explain()

    assert np.linalg.norm(scaled) == pytest.approx(1.0, rel=1e-9)
    assert np.linalg.norm(M @ scaled) == pytest.approx(o.singular_values[-1], rel=1e-9)
    assert abs(scaled @ best) < 1e-9, "the weakest direction is not the strongest one"
    assert "mm per degree" in o.explain(), "a far-off screw axis is described by its components"


def _about_line(point, direction, angles):
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    p = np.asarray(point, float)
    R = se3.exp_so3(d * np.asarray(angles, float)[:, None])
    return se3.from_Rt(R, p - (R @ p))


def _closed_motions(rng, B):
    X = sim.make_rig(rng).X
    return X, MotionSet(A=X @ B @ se3.inverse(X), B=B, pairs=_pairs(len(B)))


def test_one_fixed_axis_line_loses_two_degrees_of_freedom(capsys):
    p = np.array([0.30, -0.20, 0.0])
    d = np.array([0.0, 0.0, 1.0])
    X, m = _closed_motions(
        np.random.default_rng(SEED),
        _about_line(p, d, [0.4, 0.9, -1.3, 2.0, -0.7, 1.6, -2.2, 1.1]),
    )
    o = dg.observability(m)

    with capsys.disabled():
        print(f"\n  fixed axis line: rank {o.rank}, L {o.length_scale:.4f} m, sv "
              f"{np.array2string(o.singular_values, precision=3)}")
        print("    " + "\n    ".join(o.explain().splitlines()))

    assert o.rank == 4
    assert o.nullity == 2
    assert o.verdict == "rank deficient"

    for xi in o.unobservable:
        Xn = X @ se3.exp_se3(xi)
        assert np.max(np.abs(m.A @ Xn - Xn @ m.B)) < 1e-13

    rot = o.unobservable[:, 3:]
    assert np.linalg.matrix_rank(rot, tol=1e-9) == 1, "one lost DOF rotates, one does not"

    for L in (None, 0.05, 5.0):
        basis = dg.observability(m, length_scale=L).unobservable
        turn = basis[np.argmax(np.linalg.norm(basis[:, 3:], axis=1))]
        rho, phi = turn[:3], turn[3:]
        point = np.cross(phi, rho) / (phi @ phi)
        assert np.allclose(point, p - (p @ d) * d, atol=1e-9), (L, point)
        assert np.linalg.norm(np.cross(dg._unit(phi), d)) < 1e-9

    text = o.explain()
    assert "2 of the 6 degrees of freedom" in text
    assert "the translation of X along [ 0.000,  0.000,  1.000]" in text
    assert "about the line through [ 0.300, -0.200,  0.000] m" in text


def test_translations_in_one_direction_lose_four_degrees_of_freedom(capsys):
    u = dg._unit(np.array([1.0, -2.0, 0.5]))
    shift = np.array([0.3, -0.5, 0.8, 1.1, -0.2, 0.65])
    B = se3.from_Rt(np.broadcast_to(np.eye(3), (len(shift), 3, 3)), shift[:, None] * u)
    X, m = _closed_motions(np.random.default_rng(SEED), B)
    o = dg.observability(m)

    with capsys.disabled():
        print(f"\n  single-direction gantry: rank {o.rank}, sv "
              f"{np.array2string(o.singular_values, precision=3)}")
        print("    " + "\n    ".join(o.explain().splitlines()))

    assert o.rank == 2
    assert o.nullity == 4
    for xi in o.unobservable:
        Xn = X @ se3.exp_se3(xi)
        assert np.max(np.abs(m.A @ Xn - Xn @ m.B)) < 1e-13

    rot = o.unobservable[:, 3:]
    assert np.linalg.matrix_rank(rot, tol=1e-9) == 1
    turn = dg._unit(rot[np.argmax(np.linalg.norm(rot, axis=1))])
    assert np.linalg.norm(np.cross(turn, u)) < 1e-9

    text = o.explain()
    assert "4 of the 6 degrees of freedom" in text
    assert "the whole translation of X" in text
    assert f"the rotation of X about {dg._vec(u)}" in text


def test_screw_congruence_is_zero_on_a_consistent_pair(rng):
    for views in ("orbit", "turntable", "translation_only", "tremble"):
        c = dg.screw_congruence(_motions(rng, views))
        assert np.max(c[:, 0]) < 1e-12
        assert np.max(c[:, 1]) < 1e-12


def test_screw_congruence_grows_with_noise(rng, capsys):
    rows = []
    for cam_rot, cam_trans in [(0.0, 0.0), (0.01, 0.1), (0.05, 0.5), (0.2, 2.0), (1.0, 10.0)]:
        m = _motions(
            np.random.default_rng(SEED), "orbit", noise=sim.NoiseModel(cam_rot, cam_trans)
        )
        c = dg.screw_congruence(m)
        rows.append(
            (cam_rot, cam_trans, np.degrees(_rms(c[:, 0])), _rms(c[:, 1]) * 1e3)
        )
    with capsys.disabled():
        print("\n  noise deg/mm -> congruence rms (deg, mm)")
        for r in rows:
            print(f"    {r[0]:5.2f} / {r[1]:5.2f}  ->  {r[2]:.4e} deg   {r[3]:.4e} mm")

    assert rows[0][2] < 1e-12 and rows[0][3] < 1e-9
    angle = [r[2] for r in rows[1:]]
    pitch = [r[3] for r in rows[1:]]
    assert angle == sorted(angle)
    assert pitch == sorted(pitch)
    assert angle[-1] / angle[0] == pytest.approx(100.0, rel=0.3)
    assert pitch[-1] / pitch[0] == pytest.approx(100.0, rel=0.3)


def test_screw_congruence_separates_flipped_shots(rng, capsys):
    s = _session(
        rng,
        "orbit",
        noise=sim.NoiseModel(0.05, 0.5, outlier_rate=0.2, outlier_kind="flip"),
    )
    m = s.poses.motions("all")
    c = dg.screw_congruence(m)
    touched = s.outliers[m.pairs].any(axis=1)
    assert touched.any()
    with capsys.disabled():
        print(f"\n  clean motions max: {np.degrees(c[~touched, 0].max()):.4f} deg, "
              f"{c[~touched, 1].max() * 1e3:.4f} mm")
        print(f"  flip-touched median: {np.degrees(np.median(c[touched, 0])):.4f} deg, "
              f"{np.median(c[touched, 1]) * 1e3:.4f} mm")
    assert np.median(c[touched, 0]) > 10.0 * c[~touched, 0].max()
    assert np.median(c[touched, 1]) > 10.0 * c[~touched, 1].max()


def _flip_one(poses, k):
    C = poses.cam_T_target.copy()
    C[k] = sim._flip_ambiguity(C[k : k + 1])[0]
    return PoseSet(poses.base_T_gripper, C, mount=poses.mount, labels=poses.labels)


def _swap_pair(poses, a, b):
    C = poses.cam_T_target.copy()
    C[[a, b]] = C[[b, a]]
    return PoseSet(poses.base_T_gripper, C, mount=poses.mount, labels=poses.labels)


def _drop_frame(poses, k):
    A = np.delete(poses.base_T_gripper, k, axis=0)
    C = np.delete(poses.cam_T_target, len(poses) - 1, axis=0)
    return PoseSet(A, C, mount=poses.mount)


def test_congruence_expectation_predicts_the_measured_spread(capsys):
    rig = sim.make_rig(np.random.default_rng(SEED))
    views = sim.orbit_views(np.random.default_rng(SEED + 1), 8)
    sensor = SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5, robot_rot_deg=0.02,
                         robot_trans_mm=0.1)
    noise = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5, robot_rot_deg=0.02,
                           robot_trans_mm=0.1)

    predicted = dg.congruence_expectation(
        sim.poses_from_views(rig, views).motions("all"), sensor
    )
    draws = np.stack(
        [
            dg.screw_congruence(
                sim.session(
                    np.random.default_rng(9000 + k), views=views, rig=rig, noise=noise
                ).poses.motions("all")
            )[:, 0]
            for k in range(1500)
        ]
    )
    sampled = np.sqrt(np.mean(draws**2, axis=0))
    ratio = sampled / predicted

    with capsys.disabled():
        print(f"\n  {len(predicted)} motions, 1500 draws, 0.05 deg / 0.5 mm + robot 0.02 / 0.1")
        print(f"    per-motion sampled/predicted: min {ratio.min():.4f}  "
              f"median {np.median(ratio):.4f}  max {ratio.max():.4f}")
        print(f"    rms sampled {np.degrees(_rms(sampled)):.5f} deg   "
              f"predicted {np.degrees(_rms(predicted)):.5f} deg")

    assert np.all(np.abs(ratio - 1.0) < 0.08), "first order has to hold motion by motion"
    assert _rms(sampled) / _rms(predicted) == pytest.approx(1.0, abs=0.03)

    cam_only = dg.congruence_expectation(
        sim.poses_from_views(rig, views).motions("all"),
        SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5),
    )
    assert np.all(cam_only < predicted)
    assert _rms(predicted) / _rms(cam_only) > 1.05


def test_congruence_gate_separates_broken_sessions(capsys):
    rotating, gantry = [], []
    for views in ("orbit", "trajectory", "tremble", "translation_only"):
        for cam_rot, cam_trans in ((0.01, 0.1), (0.05, 0.5), (1.0, 10.0)):
            sensor = SensorNoise(cam_rot_deg=cam_rot, cam_trans_mm=cam_trans)
            for n in (4, 8, 14):
                for seed in range(15):
                    s = sim.session(
                        np.random.default_rng(seed),
                        n=n,
                        views=views,
                        noise=sim.NoiseModel(cam_rot, cam_trans),
                    )
                    ratio = dg.congruence_ratio(s.poses.motions("all"), sensor)
                    (gantry if views == "translation_only" else rotating).append(ratio)
    rotating, gantry = np.array(rotating), np.array(gantry)

    sensor = SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)
    alt = {}
    for name, corrupt in (
        ("one flipped shot", lambda p: _flip_one(p, 4)),
        ("two shots swapped", lambda p: _swap_pair(p, 2, 9)),
        ("one dropped frame", lambda p: _drop_frame(p, 5)),
    ):
        vals = []
        for views in ("orbit", "trajectory"):
            for seed in range(20):
                s = sim.session(
                    np.random.default_rng(seed),
                    n=14,
                    views=views,
                    noise=sim.NoiseModel(0.05, 0.5),
                )
                vals.append(dg.congruence_ratio(corrupt(s.poses).motions("all"), sensor))
        alt[name] = np.array(vals)

    weakest = min(v.min() for v in alt.values())
    with capsys.disabled():
        print(f"\n  congruence ratio, threshold {dg.CONGRUENCE_RATIO}")
        print(f"    null rotating  {rotating.size:5d} sessions  median "
              f"{np.median(rotating):.3f}  max {rotating.max():.3f}")
        print(f"    null gantry    {gantry.size:5d} sessions  median "
              f"{np.median(gantry):.3f}  max {gantry.max():.3f}   (chi-3 norm, not a difference)")
        for name, v in alt.items():
            print(f"    {name:<20} median {np.median(v):9.2f}  min {v.min():9.2f}")
        print(f"    separation: worst clean {max(rotating.max(), gantry.max()):.3f} against "
              f"weakest broken {weakest:.2f}, a factor of "
              f"{weakest / max(rotating.max(), gantry.max()):.1f}")

    assert rotating.max() < dg.CONGRUENCE_RATIO, "a clean session must never fire"
    assert gantry.max() < dg.CONGRUENCE_RATIO
    assert np.median(rotating) == pytest.approx(1.0, abs=0.15), "the prediction has the right scale"
    assert np.median(gantry) == pytest.approx(np.sqrt(3.0), abs=0.35)

    for name, v in alt.items():
        assert v.min() > 2.5 * dg.CONGRUENCE_RATIO, f"{name} has to clear the gate with margin"
    assert weakest / max(rotating.max(), gantry.max()) > 4.0


def test_the_gate_is_blind_to_a_swap_on_a_rig_that_does_not_rotate(capsys):
    sensor = SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)
    rows = {}
    for name, corrupt in (
        ("clean", lambda p: p),
        ("one flipped shot", lambda p: _flip_one(p, 3)),
        ("two shots swapped", lambda p: _swap_pair(p, 2, 9)),
        ("one dropped frame", lambda p: _drop_frame(p, 5)),
    ):
        vals = []
        for seed in range(20):
            s = sim.session(
                np.random.default_rng(seed),
                n=14,
                views="translation_only",
                noise=sim.NoiseModel(0.05, 0.5),
            )
            vals.append(dg.congruence_ratio(corrupt(s.poses).motions("all"), sensor))
        rows[name] = np.array(vals)

    with capsys.disabled():
        print("\n  gantry, 14 shots, 0.05 deg / 0.5 mm")
        for name, v in rows.items():
            caught = float(np.mean(v > dg.CONGRUENCE_RATIO))
            print(f"    {name:<20} median {np.median(v):9.2f}  caught {caught:.2f}")

    assert np.all(rows["one flipped shot"] > dg.CONGRUENCE_RATIO)
    assert np.all(rows["two shots swapped"] < dg.CONGRUENCE_RATIO)
    assert np.all(rows["one dropped frame"] < dg.CONGRUENCE_RATIO)
    for name in ("two shots swapped", "one dropped frame"):
        assert np.median(rows[name]) == pytest.approx(np.median(rows["clean"]), rel=0.15)


def test_the_gate_is_what_check_was_missing(capsys):
    s = sim.session(np.random.default_rng(SEED), n=14, views="orbit", noise=NOISE)
    broken = _flip_one(s.poses, 4)
    sensor = SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)

    clean_rms = _rms(dg.screw_congruence(s.poses.motions("all"))[:, 0])
    broken_rms = _rms(dg.screw_congruence(broken.motions("all"))[:, 0])
    with capsys.disabled():
        print(f"\n  angle rms  clean {np.degrees(clean_rms):.4f} deg  ->  broken "
              f"{np.degrees(broken_rms):.4f} deg, {broken_rms / clean_rms:.0f}x")

    assert broken_rms / clean_rms > 20.0

    assert not [d for d in dg.degeneracies(s.poses.motions("all"), sensor)]
    flags = dg.degeneracies(broken.motions("all"), sensor)
    assert flags[0].name == "screw_incongruent"
    assert flags[0].severity == "severe"
    assert "shot004" in flags[0].detail

    text = dg.report(broken, noise=sensor)
    assert "screw_incongruent" in text
    assert "none of the cheap checks fired" not in text
    assert "NOT consistent with that noise" in text


def test_the_gate_reads_the_noise_you_state_and_not_the_noise_you_have(capsys):
    rows = []
    for k in (1.0, 2.0, 3.0, 5.0):
        vals = []
        for seed in range(20):
            s = sim.session(
                np.random.default_rng(1000 + seed),
                n=14,
                views="orbit",
                noise=sim.NoiseModel(0.05 * k, 0.5 * k),
            )
            vals.append(
                dg.congruence_ratio(
                    s.poses.motions("all"), SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)
                )
            )
        v = np.array(vals)
        rows.append((k, float(np.median(v)), float(np.mean(v > dg.CONGRUENCE_RATIO))))
    with capsys.disabled():
        print("\n  camera k times worse than the SensorNoise passed, clean data")
        for k, med, fires in rows:
            print(f"    {k:4.1f}x  median ratio {med:6.3f}   fires on {fires:.2f} of sessions")

    assert rows[0][2] == 0.0
    assert rows[2][2] == 0.0, "a rig 3x worse than stated still has to pass"
    assert rows[-1][2] > 0.5, "5x worse is indistinguishable from broken, and should be"
    assert rows[-1][1] / rows[0][1] == pytest.approx(5.0, rel=0.1)

    s = sim.session(np.random.default_rng(1000), n=14, views="orbit",
                    noise=sim.NoiseModel(0.2, 2.0))
    honest = dg.congruence_ratio(
        s.poses.motions("all"), SensorNoise(cam_rot_deg=0.2, cam_trans_mm=2.0)
    )
    assert honest < dg.CONGRUENCE_RATIO


def test_congruence_expectation_refuses_motions_it_cannot_scale(rng):
    m = _motions(rng, "orbit")
    orphan = MotionSet(A=m.A, B=m.B, pairs=m.pairs)
    assert orphan.source is None
    with pytest.raises(ValueError, match="source=None"):
        dg.congruence_expectation(orphan)
    assert "screw_incongruent" not in {d.name for d in dg.degeneracies(orphan)}


def test_pitch_is_noise_when_the_motions_do_not_turn(capsys):
    theta, pitch = [], []
    for scale in (1.0, 0.6, 0.3, 0.12, 0.05, 0.02):
        rng = np.random.default_rng(SEED)
        views = sim.orbit_views(rng, 16)
        R, t = se3.to_Rt(views)
        small = se3.from_Rt(se3.exp_so3(se3.log_so3(R) * scale), t)
        m = _session(np.random.default_rng(SEED), small, n=16, noise=NOISE).poses.motions("all")
        c = dg.screw_congruence(m)
        theta.append(np.minimum(dg._axes_angles(m.A)[1], dg._axes_angles(m.B)[1]))
        pitch.append(c[:, 1])
    theta, pitch = np.concatenate(theta), np.concatenate(pitch)

    edges = np.array([0.0, 1.0, 2.0, 5.0, 10.0, 20.0, 45.0, 180.0]) * DEG
    table = []
    for lo, hi in itertools.pairwise(edges):
        sel = (theta >= lo) & (theta < hi)
        table.append((np.degrees(lo), np.degrees(hi), int(sel.sum()), _rms(pitch[sel]) * 1e3))
    with capsys.disabled():
        print(f"\n  pitch residual by min(theta_A, theta_B), 0.05 deg / 0.5 mm, seed {SEED}")
        print("    band (deg)          n   rms (mm)   masked")
        for lo, hi, n, r in table:
            print(f"    {lo:6.1f} - {hi:6.1f}  {n:5d}   {r:8.3f}   "
                  f"{'yes' if lo < np.degrees(dg.MIN_ANGLE_RAD) else 'no'}")

    floor = table[-1][3]
    dropped = [r for lo, _, _, r in table if lo < np.degrees(dg.MIN_ANGLE_RAD)]
    kept = [r for lo, _, _, r in table if lo >= np.degrees(dg.MIN_ANGLE_RAD)]
    assert min(dropped) > 5.0 * floor, "the cut has to remove rows that are far off the floor"
    assert max(kept) < 6.0 * floor, "and keep rows that are within reach of it"
    assert dropped == sorted(dropped, reverse=True)

    s = _session(np.random.default_rng(SEED), "translation_only", n=8, noise=NOISE)
    m = s.poses.motions("all")
    c = dg.screw_congruence(m)
    text = dg.report(s.poses)
    with capsys.disabled():
        print(f"\n  clean 8-shot gantry, no outliers: unmasked pitch rms "
              f"{_rms(c[:, 1]) * 1e3:.4f} mm, max {c[:, 1].max() * 1e3:.4f} mm, "
              f"angle rms {np.degrees(_rms(c[:, 0])):.4f} deg")
        print("    report says: "
              + next(ln for ln in text.splitlines() if "pitch" in ln).strip())

    assert not dg.pitch_defined(m).any()
    assert c[:, 1].max() * 1e3 > 5.0 * 73.0, "the number report() would have printed"
    assert np.degrees(c[:, 0].max()) < 0.5, "while the angle column stays at the noise floor"
    assert "pitch  n/a" in text
    assert f"{c[:, 1].max() * 1e3:.4f}" not in text

    turntable = _motions(np.random.default_rng(SEED), "turntable", noise=NOISE)
    c = dg.screw_congruence(turntable)
    ok = dg.pitch_defined(turntable)
    with capsys.disabled():
        print(f"  turntable: {int(ok.sum())} of {len(ok)} motions defined, pitch max "
              f"{c[:, 1].max() * 1e3:.4f} mm unmasked, {c[ok, 1].max() * 1e3:.4f} mm masked")
    assert not ok.all() and ok.any()
    assert c[ok, 1].max() < 0.1 * c[:, 1].max()


def _half_turn_motions(rng, n, gap_deg):
    axis = rng.normal(size=(n, 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    X = sim.make_rig(rng).X
    B = se3.from_Rt(se3.exp_so3(axis * (np.pi - gap_deg * DEG)), rng.normal(size=(n, 3)) * 0.2)
    A = X @ B @ se3.inverse(X)
    sigma = np.array([0.5e-3] * 3 + [0.05 * DEG] * 3)
    return MotionSet(
        A=A @ se3.exp_se3(rng.normal(size=(n, 6)) * sigma),
        B=B @ se3.exp_se3(rng.normal(size=(n, 6)) * sigma),
        pairs=np.stack([np.arange(n), np.arange(n) + 1], axis=-1),
    )


def test_pitch_residual_survives_the_half_turn_sign_flip(capsys):
    rows = []
    for gap_deg in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        m = _half_turn_motions(np.random.default_rng(SEED), 400, gap_deg)
        naive = np.abs(dg.screw_pitch(m.A) - dg.screw_pitch(m.B))
        fixed = dg.screw_congruence(m)[:, 1]
        flipped = float(np.mean(fixed < naive - 1e-12))
        rows.append((gap_deg, flipped, float(np.median(naive)), float(np.median(fixed))))

    with capsys.disabled():
        print("\n  distance below pi -> fraction whose axis sign flipped, median pitch residual")
        for gap, flipped, naive, fixed in rows:
            print(f"    {180 - gap:8.3f} deg   {flipped:.3f}   naive {naive * 1e3:.4f} mm   "
                  f"corrected {fixed * 1e3:.4f} mm")

    assert rows[0][1] > 0.3, "the flip has to be common right at pi, or there is nothing to fix"
    assert rows[-1][1] == 0.0, "and absent a degree away, or the band is wider than claimed"
    assert all(gap < np.degrees(dg.NEAR_PI_RAD) for gap, f, *_ in rows if f > 0.0)
    assert all(fixed < 1e-3 for *_, fixed in rows), "corrected residual stays at the noise floor"
    assert rows[0][2] > 2.0 * rows[0][3], "the raw residual does not"


def test_axis_spread_endpoints(rng):
    n = 60
    parallel = np.tile(np.array([0.0, 0.0, 1.0]), (n, 1))
    isotropic = rng.normal(size=(n, 3))
    isotropic /= np.linalg.norm(isotropic, axis=-1, keepdims=True)
    pairs = np.stack([np.arange(n), np.arange(n) + 1], axis=-1)
    still = se3.identity(n)

    def spread_of(axes):
        A = se3.from_Rt(se3.exp_so3(axes * 1.2), np.zeros((n, 3)))
        return dg.axis_spread(MotionSet(A=A, B=A, pairs=pairs))

    assert spread_of(parallel) == pytest.approx(0.0, abs=1e-9)
    assert spread_of(isotropic) > 0.9
    assert dg.axis_spread(MotionSet(A=still, B=still, pairs=pairs)) == 0.0


def test_axis_spread_on_the_scenarios(capsys):
    out = {}
    for views in ("orbit", "trajectory", "tremble", "turntable", "translation_only"):
        out[views] = dg.axis_spread(_motions(np.random.default_rng(SEED), views))
    with capsys.disabled():
        print("\n  axis spread: " + "  ".join(f"{k} {v:.3f}" for k, v in out.items()))
    assert out["orbit"] > dg.MIN_AXIS_SPREAD
    assert out["trajectory"] > dg.MIN_AXIS_SPREAD
    assert out["tremble"] > dg.MIN_AXIS_SPREAD
    assert out["turntable"] < 1e-9
    assert out["translation_only"] == 0.0


def test_axis_spread_weights_by_the_rotation_angle(capsys):
    rng = np.random.default_rng(SEED)
    tiny = rng.normal(size=(40, 3))
    tiny /= np.linalg.norm(tiny, axis=-1, keepdims=True)
    phi = np.concatenate([np.tile([0.0, 0.0, 86.0 * DEG], (4, 1)), tiny * 0.2 * DEG])
    A = se3.from_Rt(se3.exp_so3(phi), np.zeros((len(phi), 3)))
    m = MotionSet(A=A, B=A, pairs=_pairs(len(phi)))

    axes = dg._axes_angles(m.A)[0]
    scatter = axes.T @ axes
    unweighted = float(np.clip(
        1.5 * (1.0 - np.linalg.eigvalsh(scatter)[-1] / np.trace(scatter)), 0.0, 1.0
    ))
    weighted = dg.axis_spread(m)
    with capsys.disabled():
        print(f"\n  4 x 86 deg about z + 40 x 0.2 deg random: weighted {weighted:.4f}, "
              f"unweighted {unweighted:.4f}, threshold {dg.MIN_AXIS_SPREAD}")

    assert weighted < dg.MIN_AXIS_SPREAD, "the set is degenerate and has to score as degenerate"
    assert unweighted > 0.8, "and it looks isotropic to an unweighted count"
    assert "parallel_axes" in {d.name for d in dg.degeneracies(m)}


def test_rotation_angles_come_from_the_robot_stream(rng, capsys):
    clean = _motions(np.random.default_rng(SEED), "orbit")
    a_clean = se3.rotation_angle(se3.to_Rt(clean.A)[0])
    b_clean = se3.rotation_angle(se3.to_Rt(clean.B)[0])

    m = _motions(rng, "orbit", noise=NOISE)
    got = dg.rotation_angles(m)
    a_side = se3.rotation_angle(se3.to_Rt(m.A)[0])
    b_side = se3.rotation_angle(se3.to_Rt(m.B)[0])
    with capsys.disabled():
        print(f"\n  noise-free |A - B| {np.max(np.abs(a_clean - b_clean)):.3e} rad, "
              f"at 0.05 deg / 0.5 mm {np.max(np.abs(a_side - b_side)):.3e} rad")

    assert np.max(np.abs(a_clean - b_clean)) < 1e-14
    assert np.max(np.abs(a_side - b_side)) > 1e-4, "the streams have to disagree to pin a choice"
    assert np.array_equal(got, a_side)
    assert not np.allclose(got, b_side, atol=1e-6)
    assert np.array_equal(got, m.angles)


def test_degeneracies_fire_on_the_right_scenarios(rng):
    def names(views, **kw):
        return {d.name for d in dg.degeneracies(_motions(rng, views, **kw))}

    assert names("orbit") == set()
    assert "parallel_axes" in names("turntable")
    assert {"no_rotation", "parallel_axes"} <= names("translation_only")
    assert "small_rotations" in names("tremble")
    assert "weak_rotation" in names("tremble")


def test_degeneracies_are_ordered_worst_first(rng):
    flags = dg.degeneracies(_motions(rng, "translation_only"))
    severities = [d.severity for d in flags]
    assert severities == sorted(severities, key=lambda s: {"severe": 0, "warning": 1}[s])
    assert all(d.remedy for d in flags)


def test_report_covers_both_mounts(rng):
    for mount in ("eye_in_hand", "eye_to_hand"):
        text = dg.report(_session(rng, "turntable", mount=mount).poses)
        assert "rank deficient" in text
        assert "axis spread" in text
        assert "screw congruence" in text
        assert ("gripper_T_cam" if mount == "eye_in_hand" else "gripper_T_target") in text
    assert "none of the cheap checks fired" in dg.report(_session(rng, "orbit").poses)


def test_observability_survives_ordinary_python(rng):
    m = _motions(rng, "orbit")
    a, b = dg.observability(m), dg.observability(m)
    assert a == a and a != b
    assert len({a, b}) == 2
    assert np.array_equal(a.singular_values, b.singular_values)


def test_errors_say_what_to_do(rng):
    poses = _session(rng, "orbit").poses
    with pytest.raises(TypeError, match=r"poses\.motions"):
        dg.observability(poses)
    with pytest.raises(TypeError, match="observability"):
        dg.report(poses.motions("all"))
    with pytest.raises(ValueError, match="at least one motion"):
        dg.observability(MotionSet(A=np.zeros((0, 4, 4)), B=np.zeros((0, 4, 4)), pairs=[]))
    with pytest.raises(ValueError, match="must be positive"):
        dg.observability(poses.motions("all"), length_scale=0.0)


def _cone_views(rng, n, kappa):
    z = np.array([0.0, 0.0, 1.0])
    v = rng.normal(size=(n, 3))
    v -= v @ z[:, None] * z
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    axes = np.cos(kappa) * z + np.sin(kappa) * v
    R = se3.exp_so3(axes * rng.uniform(-np.pi, np.pi, size=(n, 1)))
    R = R @ se3.exp_so3(np.array([np.pi, 0.0, 0.0])) @ se3.exp_so3(np.array([0.2, -0.15, 0.1]))
    t = np.stack(
        [
            rng.uniform(-0.1, 0.1, size=n),
            rng.uniform(-0.1, 0.1, size=n),
            rng.uniform(0.4, 1.0, size=n),
        ],
        axis=-1,
    )
    return se3.from_Rt(R, t)


def _refined_error(rng, views, n_shots):
    rig = sim.make_rig(rng)
    s = _session(rng, views, n=n_shots, noise=NOISE, rig=rig)
    m = s.poses.motions("all")
    cal = refine(m, rig.X, sigma=SIGMA, auto_weight=False)
    rot, trans = se3.pose_error(cal.X, rig.X)
    return float(rot / DEG), float(trans * 1e3), m


def _rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def _monotone_to_the_floor(errors, floor, band=1.5):
    steep = [e for e in errors if e > band * floor]
    assert steep == sorted(steep, reverse=True), errors
    assert errors[len(steep):] == [e for e in errors if e <= band * floor], errors


def test_axis_spread_threshold_fires_where_the_error_blows_up(capsys):
    table = []
    for kappa_deg in (0.0, 0.5, 2.0, 4.0, 8.0, 15.0, 30.0, 60.0):
        rng = np.random.default_rng(SEED + int(kappa_deg * 100))
        rot, trans, spread, cond = [], [], [], []
        for _ in range(20):
            r, t, m = _refined_error(rng, _cone_views(rng, 12, kappa_deg * DEG), 12)
            o = dg.observability(m)
            rot.append(r)
            trans.append(t)
            spread.append(o.spread)
            cond.append(o.condition)
        table.append(
            (
                kappa_deg,
                float(np.median(spread)),
                float(np.median(cond)),
                float(np.median(rot)),
                float(np.median(trans)),
            )
        )

    with capsys.disabled():
        print(f"\n  axis-spread sweep (20 trials, 12 shots, 0.05 deg / 0.5 mm, seed {SEED})")
        print("    cone_deg  spread   cond      rot_err_deg  trans_err_mm  fires")
        for k, sp, cd, r, t in table:
            print(f"    {k:7.1f}   {sp:.4f}  {cd:8.1f}  {r:10.4f}   {t:11.3f}"
                  f"   {'yes' if sp < dg.MIN_AXIS_SPREAD else 'no'}")

    floor = min(row[4] for row in table)
    fires = [row[4] for row in table if row[1] < dg.MIN_AXIS_SPREAD]
    quiet = [row[4] for row in table if row[1] >= dg.MIN_AXIS_SPREAD]

    assert fires and quiet, "the threshold has to split the sweep, not sit outside it"
    assert max(quiet) < min(fires), "the threshold has to order the sweep, not straddle it"
    assert min(fires) > 2.0 * floor, "every warned row is well above the noise floor"
    assert max(quiet) < 3.0 * floor, "no quiet row is far from the noise floor"
    assert table[0][4] > 100.0 * floor, "exactly parallel axes must be catastrophic"
    _monotone_to_the_floor([row[4] for row in table], floor)


def test_rotation_angle_threshold_fires_where_the_error_blows_up(capsys):
    table = []
    for swing_deg in (1.0, 5.0, 20.0, 45.0, 90.0, 180.0):
        rng = np.random.default_rng(SEED + int(swing_deg * 10))
        rot, trans, median = [], [], []
        for _ in range(20):
            views = _cone_views(rng, 12, 70 * DEG)
            R, t = se3.to_Rt(views)
            phi = se3.log_so3(R)
            small = se3.exp_so3(phi * (swing_deg / 180.0))
            r, tr, m = _refined_error(rng, se3.from_Rt(small, t), 12)
            rot.append(r)
            trans.append(tr)
            median.append(float(np.median(dg.rotation_angles(m))))
        table.append(
            (swing_deg, np.degrees(np.median(median)), float(np.median(rot)),
             float(np.median(trans)))
        )

    with capsys.disabled():
        print(f"\n  rotation-angle sweep (20 trials, 12 shots, 0.05 deg / 0.5 mm, seed {SEED})")
        print("    scale  median_angle_deg  rot_err_deg  trans_err_mm  flag")
        for sc, ang, r, t in table:
            flag = (
                "no_rotation" if ang < np.degrees(dg.MIN_ANGLE_RAD)
                else "weak" if ang < np.degrees(dg.WEAK_ANGLE_RAD)
                else "-"
            )
            print(f"    {sc:5.1f}  {ang:15.2f}  {r:11.4f}  {t:12.3f}  {flag}")

    floor = min(row[3] for row in table)
    below = [row for row in table if row[1] < np.degrees(dg.MIN_ANGLE_RAD)]
    weak = [row for row in table if np.degrees(dg.MIN_ANGLE_RAD) <= row[1]
            < np.degrees(dg.WEAK_ANGLE_RAD)]
    strong = [row for row in table if row[1] >= np.degrees(dg.WEAK_ANGLE_RAD)]

    assert below and weak and strong, "all three bands have to be exercised"
    assert min(row[3] for row in below) > 10.0 * floor
    assert min(row[3] for row in weak) > 2.0 * floor
    assert max(row[3] for row in strong) < 2.5 * floor
    _monotone_to_the_floor([row[3] for row in table], floor)


def test_noisy_turntable_is_full_rank_and_still_wrong(capsys):
    rng = np.random.default_rng(SEED)
    rig = sim.make_rig(rng)
    m = _session(rng, "turntable", noise=NOISE, rig=rig).poses.motions("all")
    o = dg.observability(m)
    _, trans = se3.pose_error(refine(m, rig.X, sigma=SIGMA, auto_weight=False).X, rig.X)

    clean = dg.observability(_motions(np.random.default_rng(SEED), "turntable"))
    conds, ratios, errs = [], [], []
    for k in range(20):
        r = np.random.default_rng(SEED + 1000 * k)
        rig_k = sim.make_rig(r)
        m_k = _session(r, "turntable", noise=NOISE, rig=rig_k).poses.motions("all")
        o_k = dg.observability(m_k)
        conds.append(o_k.condition)
        ratios.append(o_k.singular_values[-1] / o_k.singular_values[0])
        errs.append(se3.pose_error(refine(m_k, rig_k.X, sigma=SIGMA, auto_weight=False).X,
                                   rig_k.X)[1])

    with capsys.disabled():
        print(f"\n  turntable, 12 shots, seed {SEED}")
        print(f"    noise free: rank {clean.rank}, sv6/sv1 "
              f"{clean.singular_values[-1] / clean.singular_values[0]:.3e}")
        print(f"    0.05 deg / 0.5 mm: rank {o.rank}, cond {o.condition:.1f}, sv6/sv1 "
              f"{o.singular_values[-1] / o.singular_values[0]:.3e}, refined from truth "
              f"{trans:.4f} m off")
        print(f"    20 fresh rigs: median cond {np.median(conds):.1f}, median sv6/sv1 "
              f"{np.median(ratios):.3e}, median error {np.median(errs):.4f} m "
              f"(best {min(errs):.4f}, worst {max(errs):.4f})")

    assert clean.rank == 5
    assert o.rank == 6, "noise fills in the rank deficiency, which is the whole point"
    assert o.singular_values[-1] / o.singular_values[0] > 1e3 * dg.RANK_TOL
    assert trans > 1.0, "and the answer is still metres wrong"
    assert min(errs) > 0.1
    assert o.condition > 300.0
    assert "treat this as rank deficient rather than merely bad" in o.explain()


def test_condition_number_predicts_the_error(capsys):
    rows = []
    for kappa_deg in (0.5, 1.0, 2.0, 4.0):
        rng = np.random.default_rng(SEED + int(kappa_deg * 100))
        trans, cond = [], []
        for _ in range(20):
            _, t, m = _refined_error(rng, _cone_views(rng, 12, kappa_deg * DEG), 12)
            trans.append(t)
            cond.append(dg.observability(m).condition)
        rows.append((float(np.median(cond)), float(np.median(trans))))

    with capsys.disabled():
        print("\n  cond -> trans err: " + "  ".join(f"{c:.0f}->{t:.2f}mm ({t / c:.3f})"
                                                    for c, t in rows))
    ratios = [t / c for c, t in rows]
    assert all(0.05 < r < 0.25 for r in ratios), ratios
