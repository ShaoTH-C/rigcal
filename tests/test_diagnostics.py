from __future__ import annotations

import numpy as np
import pytest

from rigcal import diagnostics as dg
from rigcal import se3, sim
from rigcal.data import MotionSet
from rigcal.solvers.mle import jacobian_axxb, refine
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


def test_stack_is_the_mle_jacobian_at_the_optimum(rng):
    s = _session(rng, "orbit")
    m = s.poses.motions("all")
    exact = jacobian_axxb(s.rig.X, m)
    linear = se3.adjoint(se3.inverse(m.B)) - np.eye(6)
    assert np.allclose(exact, linear, atol=1e-9)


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
    o = dg.observability(_motions(rng, "tremble"))
    with capsys.disabled():
        print(f"\n  tremble: rank {o.rank}, cond {o.condition:.2f}, L {o.length_scale:.4f} m, "
              f"spread {o.spread:.3f}, median angle {np.degrees(o.median_angle):.2f} deg")
    assert o.rank == 6
    assert o.verdict == "ill conditioned"
    assert o.condition > dg.COND_WARN
    assert "barely constrained" in o.explain()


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


def test_rotation_angles_agree_with_both_streams(rng):
    m = _motions(rng, "orbit")
    assert np.allclose(dg.rotation_angles(m), m.angles, atol=1e-15)
    assert np.allclose(
        dg.rotation_angles(m), se3.rotation_angle(se3.to_Rt(m.B)[0]), atol=1e-12
    )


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
