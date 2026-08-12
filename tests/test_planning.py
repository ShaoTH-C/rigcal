from __future__ import annotations

import numpy as np
import pytest

from rigcal import planning, se3, sim
from rigcal.data import MotionSet, PoseSet
from rigcal.planning import (
    a_optimality,
    d_optimality,
    e_optimality,
    greedy_plan,
    information,
    next_best_motion,
    score_candidate,
    suggest_views,
)
from rigcal.solvers import mle

DEG = np.pi / 180.0

SIGMA = (0.5e-3, 0.05 * DEG)


@pytest.fixture
def rng():
    return np.random.default_rng(4)


def _orbit(rng, n=8):
    rig = sim.make_rig(rng)
    return rig, sim.poses_from_views(rig, sim.orbit_views(rng, n))


def _omega(sigma):
    var = np.concatenate([np.full(3, sigma[0] ** 2), np.full(3, sigma[1] ** 2)])
    return np.diag(1.0 / var)


def _whitener(sigma):
    return np.diag(np.concatenate([np.full(3, sigma[0]), np.full(3, sigma[1])]))


def _axes(B):
    phi = se3.log_so3(se3.to_Rt(B)[0])
    n = np.linalg.norm(phi, axis=-1, keepdims=True)
    return np.divide(phi, n, out=np.zeros_like(phi), where=n > 1e-12)


def _angle_to(axes, ref):
    return np.degrees(np.arccos(np.clip(np.abs(axes @ ref), 0.0, 1.0)))


def _all_pairs(B):
    i, j = np.triu_indices(len(B), k=1)
    return se3.inverse(B[j]) @ B[i]


def _regularised(info):
    return info + planning._prior_matrix(planning.PRIOR, info)


@pytest.mark.parametrize("sigma", [None, SIGMA, (2e-3, 0.2 * DEG)])
def test_information_matches_the_mle_jacobian(rng, sigma):
    rig, poses = _orbit(rng)
    motions = poses.motions("all")
    J = mle.jacobian_axxb(rig.X, motions)
    omega = np.eye(6) if sigma is None else _omega(sigma)
    expected = np.einsum("nki,kl,nlj->ij", J, omega, J)

    got = information(motions, sigma, whiten=False)
    assert np.max(np.abs(got - expected)) <= 1e-8 * max(1.0, np.max(np.abs(expected)))


def test_whitened_information_is_the_same_matrix_in_sigma_units(rng):
    rig, poses = _orbit(rng)
    motions = poses.motions("all")
    J = mle.jacobian_axxb(rig.X, motions)
    H = np.einsum("nki,kl,nlj->ij", J, _omega(SIGMA), J)
    L = _whitener(SIGMA)

    got = information(motions, SIGMA)
    assert np.allclose(got, L.T @ H @ L, rtol=1e-10, atol=1e-12)


def test_information_accepts_a_bare_stack_of_motions(rng):
    _, poses = _orbit(rng)
    motions = poses.motions("all")
    assert np.allclose(information(motions, SIGMA), information(motions.B, SIGMA))


def test_information_is_symmetric_and_positive_semidefinite(rng):
    _, poses = _orbit(rng)
    info = information(poses.motions("all"), SIGMA)
    assert np.allclose(info, info.T, atol=1e-12)
    assert np.min(np.linalg.eigvalsh(info)) > 0.0


def test_information_accepts_a_full_covariance(rng):
    _, poses = _orbit(rng)
    motions = poses.motions("all")
    scale = np.concatenate([np.full(3, SIGMA[0]), np.full(3, SIGMA[1])])
    A = rng.normal(size=(6, 6))
    Sigma = scale[:, None] * (A @ A.T + 6.0 * np.eye(6)) * scale[None, :]
    L = np.linalg.cholesky(Sigma)
    N = se3.adjoint(se3.inverse(motions.B)) - np.eye(6)

    raw = information(motions, Sigma, whiten=False)
    assert np.allclose(raw, np.einsum("nki,kl,nlj->ij", N, np.linalg.inv(Sigma), N), rtol=1e-9)

    whitened = information(motions, Sigma)
    assert np.allclose(whitened, L.T @ raw @ L, rtol=1e-9, atol=1e-12)
    assert not np.allclose(whitened, L @ raw @ L.T, rtol=1e-2)


@pytest.mark.parametrize(
    ("kind", "rank"), [("orbit", 4), ("translation_only", 2), ("identity", 0)]
)
def test_a_single_motion_has_the_rank_its_screw_allows(rng, kind, rank):
    if kind == "identity":
        one = np.eye(4)[None]
    else:
        rig = sim.make_rig(rng)
        views = getattr(sim, f"{kind}_views")(rng, 4)
        one = sim.poses_from_views(rig, views).motions("consecutive").subset([0])
    assert np.linalg.matrix_rank(information(one, SIGMA), tol=1e-9) == rank
    assert (d_optimality(information(one, SIGMA)) == -np.inf) == (rank < 6)


def test_a_degenerate_design_is_reported_as_degenerate(rng):
    rig = sim.make_rig(rng)
    poses = sim.poses_from_views(rig, sim.turntable_views(rng, 8, axis=(0.0, 0.0, 1.0)))
    info = information(poses.motions("all"), SIGMA)

    assert d_optimality(info) == -np.inf
    assert a_optimality(info) == np.inf
    assert e_optimality(info) == 0.0
    assert np.linalg.matrix_rank(info, tol=1e-9) == 5


def test_the_gain_separates_a_redundant_candidate_from_a_complementary_one(rng):
    rig = sim.make_rig(rng)
    views = sim.turntable_views(rng, 28, axis=(0.0, 0.0, 1.0))
    poses = sim.poses_from_views(rig, views[:8])
    info = _regularised(information(poses.motions("all"), SIGMA))

    def gain(view):
        return score_candidate(info, view @ poses.B, "d", sigma=SIGMA)

    same_axis = [gain(v) for v in views[8:]]
    off_axis = [gain(v) for v in suggest_views(rng, 20)]
    print(
        f"\nlog-det gain against a rank-5 turntable: another turntable view "
        f"{min(same_axis):.2f}-{max(same_axis):.2f} nats, a pool view "
        f"{min(off_axis):.2f}-{max(off_axis):.2f}"
    )

    assert max(same_axis) < 5.0
    assert min(off_axis) > 3.0 * max(same_axis)
    assert min(same_axis) >= 0.0


@pytest.mark.parametrize("criterion", ["d", "a", "e"])
def test_score_candidate_agrees_with_recomputing_the_criterion(rng, criterion):
    _, poses = _orbit(rng)
    info = information(poses.motions("all"), SIGMA)
    L = _whitener(SIGMA)
    sign = {"d": 1.0, "a": -1.0, "e": 1.0}[criterion]
    fn = {"d": d_optimality, "a": a_optimality, "e": e_optimality}[criterion]

    for B in se3.inverse(suggest_views(rng, 20)):
        N = se3.adjoint(se3.inverse(B)) - np.eye(6)
        G = np.linalg.solve(L, N) @ L
        want = sign * (fn(info + G.T @ G) - fn(info))
        got = score_candidate(info, B, criterion, sigma=SIGMA)
        assert got == pytest.approx(want, rel=1e-9, abs=1e-12)
        assert got >= -1e-12


def test_score_candidate_survives_a_singular_starting_information(rng):
    rig = sim.make_rig(rng)
    poses = sim.poses_from_views(rig, sim.turntable_views(rng, 6, axis=(0.0, 0.0, 1.0)))
    info = information(poses.motions("all"), SIGMA)
    motions = poses.motions("all")

    assert score_candidate(info, motions.B[0], "d", sigma=SIGMA) == 0.0
    fix = se3.inverse(suggest_views(rng, 30))
    assert np.isinf(max(score_candidate(info, B, "d", sigma=SIGMA) for B in fix))


def test_criteria_are_unit_invariant_only_after_whitening(rng):
    _, poses = _orbit(rng)
    B_m = poses.motions("all").B
    B_mm = B_m.copy()
    B_mm[:, :3, 3] *= 1000.0
    sigma_mm = (SIGMA[0] * 1000.0, SIGMA[1])

    whitened_m = information(B_m, SIGMA)
    whitened_mm = information(B_mm, sigma_mm)
    assert np.allclose(whitened_m, whitened_mm, rtol=1e-9, atol=1e-12)
    for fn in (d_optimality, a_optimality, e_optimality):
        assert fn(whitened_mm) == pytest.approx(fn(whitened_m), rel=1e-9)

    raw_m = information(B_m, SIGMA, whiten=False)
    raw_mm = information(B_mm, sigma_mm, whiten=False)
    shift = d_optimality(raw_mm) - d_optimality(raw_m)
    assert shift == pytest.approx(-6.0 * np.log(1000.0), rel=1e-9)
    assert a_optimality(raw_mm) / a_optimality(raw_m) > 1e5


def test_unwhitened_a_optimality_reorders_designs_when_the_unit_changes(rng):
    rig = sim.make_rig(rng)
    pool = suggest_views(rng, 20 * 6)
    designs = [pool[i * 6 : (i + 1) * 6] for i in range(20)]

    def to_mm(B):
        out = B.copy()
        out[:, :3, 3] *= 1000.0
        return out

    def ranking(sigma, whiten, mm):
        scores = []
        for views in designs:
            B = sim.poses_from_views(rig, views).motions("all").B
            scores.append(a_optimality(information(to_mm(B) if mm else B, sigma, whiten=whiten)))
        return np.argsort(scores)

    sigma_mm = (SIGMA[0] * 1000.0, SIGMA[1])
    raw_m, raw_mm = ranking(SIGMA, False, False), ranking(sigma_mm, False, True)
    wht_m, wht_mm = ranking(SIGMA, True, False), ranking(sigma_mm, True, True)

    assert not np.array_equal(raw_m, raw_mm)
    assert np.array_equal(wht_m, wht_mm)


@pytest.mark.parametrize("criterion", ["d", "a", "e"])
def test_greedy_plan_is_deterministic_and_never_repeats(rng, criterion):
    pool = suggest_views(rng, 60)
    first = greedy_plan(pool, 10, criterion, SIGMA)
    second = greedy_plan(pool, 10, criterion, SIGMA)

    assert np.array_equal(first, second)
    assert len(np.unique(first)) == 10
    assert first.dtype.kind == "i"
    assert np.all((first >= 0) & (first < len(pool)))


def test_greedy_plan_beats_random_subsets_on_its_own_criterion(rng):
    pool = suggest_views(rng, 80)
    plan = greedy_plan(pool, 8, "d", SIGMA)
    rig = sim.make_rig(rng)

    def logdet(idx):
        poses = sim.poses_from_views(rig, pool[idx])
        return d_optimality(information(poses.motions("all"), SIGMA))

    planned = logdet(plan)
    draws = [logdet(rng.choice(len(pool), size=8, replace=False)) for _ in range(200)]
    print(f"\ngreedy-8 {planned:.3f} nats vs best of 200 random 8-subsets {max(draws):.3f}")
    assert planned > max(draws)


def test_greedy_plan_scores_candidates_against_every_shot_already_chosen(rng):
    pool = suggest_views(rng, 12)
    B = se3.inverse(pool)
    k = 4
    plan = greedy_plan(pool, k, "d", SIGMA)

    for s in range(1, k):
        chosen = list(plan[:s])
        design = information(_all_pairs(B[chosen]), SIGMA)
        base = _regularised(design)
        rest = [c for c in range(len(pool)) if c not in chosen]
        score = {
            c: d_optimality(base + information(_all_pairs(B[[*chosen, c]]), SIGMA) - design)
            for c in rest
        }
        ranked = sorted(rest, key=score.__getitem__, reverse=True)
        assert plan[s] == ranked[0], f"round {s + 1}: greedy took {plan[s]}, best is {ranked[0]}"
        assert score[ranked[0]] - score[ranked[1]] > 1e-6, "round decided inside float noise"


def test_pair_update_pairs_a_new_shot_the_way_poseset_does(rng):
    _, poses = _orbit(rng, n=9)
    motions = poses.motions("all")
    against_new = motions.subset(motions.pairs[:, 1] == 8)
    assert np.array_equal(np.sort(against_new.pairs[:, 0]), np.arange(8))

    got = planning._pair_update(poses.B[:8], poses.B[8:], _whitener(SIGMA))[0]
    assert np.allclose(got, information(against_new, SIGMA), rtol=1e-10, atol=1e-12)

    reversed_direction = se3.inverse(poses.B[:8]) @ poses.B[8:]
    assert not np.allclose(got, information(reversed_direction, SIGMA), rtol=1e-3)


def test_motion_selection_is_submodular_but_shot_selection_is_not(rng):
    rig = sim.make_rig(rng)
    pool = suggest_views(rng, 30)
    prior = planning.PRIOR * np.eye(6)

    motions = sim.poses_from_views(rig, pool).motions("all").B
    probe = motions[0]
    gains = [
        score_candidate(information(motions[5 : 5 + m], SIGMA) + prior, probe, "d", sigma=SIGMA)
        for m in range(2, 12)
    ]
    assert np.all(np.diff(gains) < 0.0), f"marginal gains did not diminish: {gains}"

    B = se3.inverse(pool)

    def value(idx, p=planning.PRIOR):
        return d_optimality(p * np.eye(6) + information(_all_pairs(B[list(idx)]), SIGMA))

    alone = value([1]) - value([])
    with_one = value([0, 1]) - value([0])
    thinner = value([0, 1], 1e-12) - value([0], 1e-12)
    print(f"\nshot 1 alone {alone} nats, shot 1 given shot 0 {with_one:.3f} nats")

    assert alone == 0.0
    assert with_one > 0.0
    assert not alone >= with_one
    assert thinner - with_one == pytest.approx(4.0 * np.log(1e3), rel=1e-5)


def test_greedy_plan_grows_monotonically(rng):
    pool = suggest_views(rng, 40)
    rig = sim.make_rig(rng)
    plan = greedy_plan(pool, 8, "d", SIGMA)

    prev = -np.inf
    for k in range(2, 9):
        poses = sim.poses_from_views(rig, pool[plan[:k]])
        value = d_optimality(information(poses.motions("all"), SIGMA))
        assert value >= prev - 1e-9
        prev = value


@pytest.mark.parametrize("seed", [0, 3, 7])
def test_next_best_motion_breaks_a_turntable_degeneracy(seed):
    rng = np.random.default_rng(seed)
    rig = sim.make_rig(rng)
    shared = np.array([0.0, 0.0, 1.0])
    poses = sim.poses_from_views(rig, sim.turntable_views(rng, 8, axis=shared))
    info = information(poses.motions("all"), SIGMA)

    assert d_optimality(info) == -np.inf
    assert np.allclose(_angle_to(_axes(poses.motions("all").B), shared), 0.0, atol=1e-6)

    pool = suggest_views(rng, 200)
    pick = next_best_motion(poses, pool, "d", SIGMA)

    B_cand = se3.inverse(pool)
    created = se3.inverse(B_cand[:, None]) @ poses.B[None, :]
    angles = _angle_to(_axes(created).reshape(-1, 3), shared).reshape(len(pool), -1)
    per_candidate = np.median(angles, axis=1)
    rank = int(np.count_nonzero(per_candidate < per_candidate[pick]))

    after = np.concatenate([poses.cam_T_target, pool[pick : pick + 1]])
    fixed = information(sim.poses_from_views(rig, after).motions("all"), SIGMA)
    print(
        f"\nseed {seed}: chose #{pick}, axis {per_candidate[pick]:.1f} deg off the shared axis "
        f"(pool median {np.median(per_candidate):.1f}, max {per_candidate.max():.1f}, "
        f"rank {rank}/{len(pool)}); lambda_min {e_optimality(info):.2e} -> "
        f"{e_optimality(fixed):.3f}, log det -inf -> {d_optimality(fixed):.2f}"
    )

    assert per_candidate[pick] > 30.0
    assert per_candidate[pick] > 1.4 * np.median(per_candidate)
    assert rank >= 0.75 * len(pool)
    assert np.isfinite(d_optimality(fixed))
    assert e_optimality(fixed) > 1.0


def test_planned_beats_random_calibration_error():
    trials = 40
    k = 8
    pool_size = 100
    noise = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5)
    errors = {"planned": [], "random": []}

    for t in range(trials):
        rng = np.random.default_rng(1000 + t)
        rig = sim.make_rig(rng)
        pool = suggest_views(rng, pool_size)
        picks = {
            "planned": greedy_plan(pool, k, "d", SIGMA),
            "random": rng.choice(pool_size, size=k, replace=False),
        }
        for name, idx in picks.items():
            session = sim.session(rng, views=pool[idx], noise=noise, rig=rig)
            cal = mle.refine(session.poses.motions("all"), rig.X, sigma=SIGMA, auto_weight=False)
            rot, trans = se3.pose_error(cal.X, rig.X)
            errors[name].append((np.degrees(rot), trans * 1e3))

    planned = np.array(errors["planned"])
    random = np.array(errors["random"])
    med = {n: np.median(a, axis=0) for n, a in (("planned", planned), ("random", random))}
    ratio = med["planned"] / med["random"]
    wins = np.count_nonzero(planned[:, 1] < random[:, 1])

    print(
        f"\n{trials} trials, {k} shots each from a {pool_size}-view pool,"
        f" seeds 1000..{999 + trials}"
        f"\n  planned  {med['planned'][0]:.5f} deg  {med['planned'][1]:.4f} mm  (median)"
        f"\n  random   {med['random'][0]:.5f} deg  {med['random'][1]:.4f} mm"
        f"\n  ratio    {ratio[0]:.3f} rot     {ratio[1]:.3f} trans"
        f"\n  planning won the translation error in {wins}/{trials} individual trials"
    )

    assert ratio[1] < 0.95, f"planning did not reduce translation error: ratio {ratio[1]:.3f}"
    # rotation need not improve, Hu et al. found the same
    assert ratio[0] < 1.5


def test_suggest_views_are_visible(rng):
    views = suggest_views(rng, 300, distance_m=(0.35, 0.9), offaxis_deg=15.0, tilt_deg=40.0)
    R, t = se3.to_Rt(views)

    d = np.linalg.norm(t, axis=-1)
    assert np.all((d >= 0.35 - 1e-12) & (d <= 0.9 + 1e-12))

    los = t / d[:, None]
    offaxis = np.degrees(np.arccos(np.clip(los[:, 2], -1.0, 1.0)))
    assert np.all(offaxis <= 15.0 + 1e-9)

    normal = R[:, :, 2]
    tilt = np.degrees(np.arccos(np.clip(np.sum(normal * -los, axis=-1), -1.0, 1.0)))
    assert np.all(tilt <= 40.0 + 1e-9)


def test_suggest_views_spread_the_rotation_axes(rng):
    views = suggest_views(rng, 60)
    B = se3.inverse(views)
    motions = se3.inverse(B[:1]) @ B[1:]
    axes = _axes(motions)
    assert np.ptp(_angle_to(axes, np.array([0.0, 0.0, 1.0]))) > 45.0


def test_suggest_views_are_deterministic_in_the_generator():
    a = suggest_views(np.random.default_rng(11), 25)
    b = suggest_views(np.random.default_rng(11), 25)
    assert np.array_equal(a, b)
    assert np.all(se3.is_se3(a))


def test_information_refuses_a_poseset(rng):
    _, poses = _orbit(rng)
    with pytest.raises(TypeError, match=r"poses\.motions"):
        information(poses, SIGMA)


def test_next_best_motion_refuses_anything_but_a_poseset(rng):
    pool = suggest_views(rng, 10)
    with pytest.raises(TypeError, match="PoseSet"):
        next_best_motion(pool, pool, "d", SIGMA)


@pytest.mark.parametrize("bad", [(1.0,), np.zeros((6, 6)), np.zeros((3, 6, 6))])
def test_bad_sigma_says_what_to_pass_instead(rng, bad):
    _, poses = _orbit(rng)
    with pytest.raises(ValueError, match="sigma"):
        information(poses.motions("all"), bad)


def test_negative_sigma_is_rejected(rng):
    _, poses = _orbit(rng)
    with pytest.raises(ValueError, match="positive"):
        information(poses.motions("all"), (-1e-3, 1e-3))


def test_unknown_criterion_is_rejected(rng):
    pool = suggest_views(rng, 10)
    with pytest.raises(ValueError, match="unknown criterion"):
        greedy_plan(pool, 3, "g", SIGMA)


@pytest.mark.parametrize("k", [0, 11])
def test_greedy_plan_rejects_impossible_k(rng, k):
    pool = suggest_views(rng, 10)
    with pytest.raises(ValueError, match="pool size"):
        greedy_plan(pool, k, "d", SIGMA)


def test_greedy_plan_rejects_a_zero_prior(rng):
    pool = suggest_views(rng, 10)
    with pytest.raises(ValueError, match="prior must be positive"):
        greedy_plan(pool, 3, "d", SIGMA, prior=0.0)


def test_unknown_mount_is_rejected(rng):
    pool = suggest_views(rng, 10)
    with pytest.raises(ValueError, match="mount must be"):
        greedy_plan(pool, 3, "d", SIGMA, mount="eye_on_stick")


def test_mount_changes_the_answer(rng):
    pool = suggest_views(rng, 40)
    a = greedy_plan(pool, 6, "d", SIGMA, mount="eye_in_hand")
    b = greedy_plan(pool, 6, "d", SIGMA, mount="eye_to_hand")
    assert not np.array_equal(a, b)


def test_non_rigid_candidates_are_rejected(rng):
    pool = suggest_views(rng, 10)
    pool[3, :3, :3] *= 1.7
    with pytest.raises(ValueError, match="not valid rigid transforms"):
        greedy_plan(pool, 3, "d", SIGMA)


def test_criteria_reject_the_wrong_shape():
    with pytest.raises(ValueError, match=r"\(6, 6\)"):
        d_optimality(np.eye(12))


def test_suggest_views_rejects_a_bad_range(rng):
    with pytest.raises(ValueError, match="distance_m"):
        suggest_views(rng, 5, distance_m=(0.9, 0.3))
    with pytest.raises(ValueError, match="n must be"):
        suggest_views(rng, 0)


def test_information_of_a_hand_built_motionset(rng):
    _, poses = _orbit(rng, n=4)
    m = poses.motions("consecutive")
    hand = MotionSet(A=m.A, B=m.B, pairs=m.pairs)
    assert np.allclose(information(hand, SIGMA), information(m, SIGMA))
    assert isinstance(poses, PoseSet)


def test_planning_module_exports_what_it_documents():
    assert set(planning.__all__) >= {
        "information",
        "d_optimality",
        "a_optimality",
        "e_optimality",
        "score_candidate",
        "next_best_motion",
        "greedy_plan",
        "suggest_views",
    }
