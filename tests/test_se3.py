from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import expm, logm
from scipy.spatial.transform import Rotation

from rigcal import se3

SEED = 20260812


@pytest.fixture
def rng():
    return np.random.default_rng(SEED)


def test_hat_is_cross_product(rng):
    a, b = rng.normal(size=(200, 3)), rng.normal(size=(200, 3))
    got = (se3.hat(a) @ b[..., None])[..., 0]
    assert np.allclose(got, np.cross(a, b), atol=1e-14)


def test_vee_inverts_hat(rng):
    v = rng.normal(size=(50, 3))
    assert np.allclose(se3.vee(se3.hat(v)), v, atol=1e-15)
    xi = rng.normal(size=(50, 6))
    assert np.allclose(se3.vee6(se3.hat6(xi)), xi, atol=1e-15)


def test_hat_rejects_bad_shape():
    with pytest.raises(ValueError):
        se3.hat(np.zeros(4))
    with pytest.raises(ValueError):
        se3.hat6(np.zeros(3))


@pytest.mark.parametrize("theta", [0.0, 1e-12, 1e-8, 1e-6, 1e-4, 0.3, 1.5, 3.0, np.pi - 1e-9])
def test_so3_exp_matches_scipy_expm(rng, theta):
    axis = rng.normal(size=(20, 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    phi = axis * theta
    ref = np.stack([expm(se3.hat(p)) for p in phi])
    assert np.allclose(se3.exp_so3(phi), ref, atol=1e-13)


@pytest.mark.parametrize("theta", [0.0, 1e-9, 1e-6, 0.5, 2.0, 3.0, np.pi - 1e-8, np.pi])
def test_so3_log_round_trip(rng, theta):
    axis = rng.normal(size=(200, 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    R = se3.exp_so3(axis * theta)
    assert np.allclose(se3.exp_so3(se3.log_so3(R)), R, atol=1e-12)


def test_so3_log_returns_shortest_rotation(rng):
    axis = rng.normal(size=(100, 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    R = se3.exp_so3(axis * 1.5 * np.pi)
    phi = se3.log_so3(R)
    assert np.all(np.linalg.norm(phi, axis=-1) <= np.pi + 1e-12)
    assert np.allclose(se3.exp_so3(phi), R, atol=1e-12)


def test_se3_exp_matches_scipy_expm(rng):
    xi = rng.normal(size=(64, 6)) * 1.5
    ref = np.stack([expm(se3.hat6(x)) for x in xi])
    assert np.allclose(se3.exp_se3(xi), ref, atol=1e-12)


def test_se3_log_matches_scipy_logm(rng):
    xi = rng.normal(size=(64, 6))
    T = se3.exp_se3(xi)
    ref = np.stack([se3.vee6(np.real(logm(t))) for t in T])
    assert np.allclose(se3.log_se3(T), ref, atol=1e-9)


def test_exp_log_are_inverse_on_random_transforms(rng):
    T = se3.random_transform(rng, 500, t_scale=2.0)
    assert np.allclose(se3.exp_se3(se3.log_se3(T)), T, atol=1e-12)


def test_left_jacobian_so3_matches_finite_difference(rng):
    h = 1e-6
    for _ in range(20):
        phi = rng.normal(size=3) * 1.2
        J = se3.left_jacobian_so3(phi)
        for k in range(3):
            d = np.zeros(3)
            d[k] = h
            num = se3.log_so3(se3.exp_so3(phi + d) @ se3.exp_so3(phi).T) / h
            assert np.allclose(num, J[:, k], atol=5e-6)


def test_left_jacobian_se3_matches_finite_difference(rng):
    h = 1e-6
    for _ in range(20):
        xi = rng.normal(size=6) * 1.2
        J = se3.left_jacobian(xi)
        for k in range(6):
            d = np.zeros(6)
            d[k] = h
            num = se3.log_se3(se3.exp_se3(xi + d) @ se3.inverse(se3.exp_se3(xi))) / h
            assert np.allclose(num, J[:, k], atol=5e-6)


def test_right_jacobian_matches_finite_difference(rng):
    h = 1e-6
    for _ in range(20):
        xi = rng.normal(size=6) * 1.2
        J = se3.right_jacobian(xi)
        for k in range(6):
            d = np.zeros(6)
            d[k] = h
            num = se3.log_se3(se3.inverse(se3.exp_se3(xi)) @ se3.exp_se3(xi + d)) / h
            assert np.allclose(num, J[:, k], atol=5e-6)


def test_so3_right_jacobian_is_the_left_transposed(rng):
    phi = rng.normal(size=(50, 3)) * 1.2
    assert np.allclose(
        se3.right_jacobian_so3(phi), np.swapaxes(se3.left_jacobian_so3(phi), -1, -2)
    )
    xi = rng.normal(size=(50, 6)) * 1.2
    assert not np.allclose(se3.right_jacobian(xi), np.swapaxes(se3.left_jacobian(xi), -1, -2))
    assert np.allclose(
        se3.inv_right_jacobian_so3(phi) @ se3.right_jacobian_so3(phi), np.eye(3), atol=1e-12
    )
    assert np.allclose(
        se3.inv_right_jacobian(xi) @ se3.right_jacobian(xi), np.eye(6), atol=1e-11
    )


def test_left_jacobian_relates_to_right_by_the_adjoint(rng):
    xi = rng.normal(size=(50, 6))
    lhs = se3.left_jacobian(xi)
    rhs = se3.adjoint(se3.exp_se3(xi)) @ se3.right_jacobian(xi)
    assert np.allclose(lhs, rhs, atol=1e-11)


def test_inv_left_jacobians_are_inverses(rng):
    phi = rng.normal(size=(200, 3)) * 1.2
    got = se3.left_jacobian_so3(phi) @ se3.inv_left_jacobian_so3(phi)
    assert np.allclose(got, np.eye(3), atol=1e-12)
    xi = rng.normal(size=(200, 6)) * 1.2
    got = se3.left_jacobian(xi) @ se3.inv_left_jacobian(xi)
    assert np.allclose(got, np.eye(6), atol=1e-11)


@pytest.mark.parametrize(
    "theta",
    [1e-9, 1e-6, 1e-3, 0.05, se3._TAYLOR * 0.999, se3._TAYLOR * 1.001, 1.0, np.pi - 1e-7],
)
def test_jacobian_series_branch_agrees_with_reference(rng, theta):
    axis = rng.normal(size=(8, 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    phi = axis * theta
    ref = np.stack([expm(se3.hat(p)) for p in phi])
    assert np.allclose(se3.exp_so3(phi), ref, atol=1e-14)

    nodes, weights = np.polynomial.legendre.leggauss(16)
    a = 0.5 * (nodes + 1.0)
    w = 0.5 * weights
    num = np.zeros((len(phi), 3, 3))
    for ai, wi in zip(a, w, strict=True):
        num += wi * se3.exp_so3(phi * ai)
    assert np.allclose(se3.left_jacobian_so3(phi), num, atol=1e-13)
    assert np.allclose(
        se3.inv_left_jacobian_so3(phi), np.linalg.inv(num), atol=1e-11
    )


def test_left_jacobian_at_identity_is_identity():
    assert np.allclose(se3.left_jacobian(np.zeros(6)), np.eye(6), atol=1e-15)
    assert np.allclose(se3.inv_left_jacobian(np.zeros(6)), np.eye(6), atol=1e-15)


def test_adjoint_identity(rng):
    T = se3.random_transform(rng, 100, t_scale=0.8)
    xi = rng.normal(size=(100, 6)) * 0.4
    lhs = se3.exp_se3((se3.adjoint(T) @ xi[..., None])[..., 0])
    rhs = T @ se3.exp_se3(xi) @ se3.inverse(T)
    assert np.allclose(lhs, rhs, atol=1e-11)


def test_adjoint_is_a_homomorphism(rng):
    A = se3.random_transform(rng, 40, t_scale=0.8)
    B = se3.random_transform(rng, 40, t_scale=0.8)
    assert np.allclose(se3.adjoint(A @ B), se3.adjoint(A) @ se3.adjoint(B), atol=1e-12)


def test_inverse(rng):
    T = se3.random_transform(rng, 200, t_scale=3.0)
    assert np.allclose(T @ se3.inverse(T), np.eye(4), atol=1e-13)
    assert np.allclose(se3.inverse(T), np.linalg.inv(T), atol=1e-13)


def test_compose_is_associative(rng):
    A, B, C = (se3.random_transform(rng, 20) for _ in range(3))
    assert np.allclose(se3.compose(A, B, C), (A @ B) @ C, atol=1e-13)
    with pytest.raises(ValueError):
        se3.compose()


def test_transform_points_agrees_with_homogeneous_product(rng):
    T = se3.random_transform(rng, t_scale=2.0)
    p = rng.normal(size=(50, 3))
    ph = np.concatenate([p, np.ones((50, 1))], axis=-1)
    assert np.allclose(se3.transform_points(T, p), (ph @ T.T)[:, :3], atol=1e-13)


def test_from_to_Rt_round_trip(rng):
    R = se3.random_rotation(rng, 20)
    t = rng.normal(size=(20, 3))
    R2, t2 = se3.to_Rt(se3.from_Rt(R, t))
    assert np.allclose(R2, R) and np.allclose(t2, t)


def test_identity_shapes():
    assert se3.identity().shape == (4, 4)
    assert se3.identity(5).shape == (5, 4, 4)
    assert se3.identity((2, 3)).shape == (2, 3, 4, 4)


def test_quaternion_round_trip(rng):
    R = se3.random_rotation(rng, 5000)
    for scalar_first in (False, True):
        q = se3.rot_to_quat(R, scalar_first=scalar_first)
        assert np.allclose(np.linalg.norm(q, axis=-1), 1.0, atol=1e-14)
        assert np.allclose(se3.quat_to_rot(q, scalar_first=scalar_first), R, atol=1e-13)


@pytest.mark.parametrize("axis", np.eye(3).tolist() + [[1, 1, 1], [1, -1, 0]])
def test_quaternion_all_shepperd_branches(axis):
    a = np.array(axis, dtype=float)
    a /= np.linalg.norm(a)
    R = se3.exp_so3(a * np.pi)
    assert np.allclose(se3.quat_to_rot(se3.rot_to_quat(R)), R, atol=1e-13)
    assert np.allclose(se3.exp_so3(se3.log_so3(R)), R, atol=1e-13)


def test_scalar_last_matches_scipy(rng):
    R = se3.random_rotation(rng, 500)
    ours = se3.rot_to_quat(R, scalar_first=False)
    theirs = Rotation.from_matrix(R).as_quat()
    theirs = np.where(theirs[:, 3:] < 0, -theirs, theirs)
    assert np.allclose(ours, theirs, atol=1e-12)


def test_scalar_first_is_a_rotation_of_scalar_last(rng):
    R = se3.random_rotation(rng, 100)
    first = se3.rot_to_quat(R, scalar_first=True)
    last = se3.rot_to_quat(R, scalar_first=False)
    assert np.allclose(first, np.concatenate([last[:, 3:], last[:, :3]], axis=-1))


def test_quat_to_rot_normalises_input(rng):
    q = rng.normal(size=(50, 4))
    R = se3.quat_to_rot(q)
    assert np.all(se3.is_se3(se3.from_Rt(R, np.zeros(3))))


@pytest.mark.parametrize("theta", [0.02, 0.08, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 1.0, 3.0])
def test_se3_jacobian_holds_across_both_series_thresholds(rng, theta):
    def ad(xi):
        out = np.zeros((6, 6))
        out[:3, :3] = se3.hat(xi[3:])
        out[3:, 3:] = se3.hat(xi[3:])
        out[:3, 3:] = se3.hat(xi[:3])
        return out

    for _ in range(8):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        xi = np.concatenate([rng.normal(size=3), axis * theta])
        M = np.zeros((12, 12))
        M[:6, :6] = ad(xi)
        M[:6, 6:] = np.eye(6)
        assert np.allclose(se3.left_jacobian(xi), expm(M)[:6, 6:], atol=5e-14)


def test_is_se3_accepts_and_rejects(rng):
    T = se3.random_transform(rng, 10)
    assert np.all(se3.is_se3(T))
    bad = T.copy()
    bad[3, :3, :3] *= 1.01
    assert not se3.is_se3(bad)[3]
    bad = T.copy()
    bad[2, 3, 0] = 0.5
    assert not se3.is_se3(bad)[2]
    reflected = T.copy()
    reflected[1, :3, 0] *= -1
    assert not se3.is_se3(reflected)[1]


def test_assert_se3_message_points_at_the_offender(rng):
    T = se3.random_transform(rng, 6)
    T[4, :3, :3] += 0.2
    with pytest.raises(ValueError, match=r"index \(4,\)"):
        se3.assert_se3(T, name="poses")
    with pytest.raises(ValueError, match="expected"):
        se3.assert_se3(np.zeros((3, 3)))


def test_assert_se3_names_the_cause_and_gives_advice_that_fits_it(rng):
    T = se3.random_transform(rng)

    nan = T.copy()
    nan[0, 3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        se3.assert_se3(nan)

    reflected = T.copy()
    reflected[:3, 0] *= -1
    with pytest.raises(ValueError, match="reflection") as exc:
        se3.assert_se3(reflected)
    assert "project_so3() will NOT fix this" in str(exc.value)

    rounded = T.copy()
    rounded[:3, :3] += 1e-4
    with pytest.raises(ValueError, match="off orthonormal") as exc:
        se3.assert_se3(rounded)
    assert "project_so3() repairs it" in str(exc.value)

    projective = T.copy()
    projective[3, 0] = 0.5
    with pytest.raises(ValueError, match="bottom row"):
        se3.assert_se3(projective)


def test_project_so3_recovers_a_perturbed_rotation(rng):
    R = se3.random_rotation(rng, 200)
    noisy = R + rng.normal(scale=1e-3, size=R.shape)
    fixed = se3.project_so3(noisy)
    assert np.all(se3.is_se3(se3.from_Rt(fixed, np.zeros(3))))
    assert np.max(se3.rotation_angle(np.swapaxes(R, -1, -2) @ fixed)) < 5e-3


def test_project_so3_never_returns_a_reflection(rng):
    M = rng.normal(size=(200, 3, 3))
    assert np.allclose(np.linalg.det(se3.project_so3(M)), 1.0, atol=1e-12)


def test_pose_error_is_zero_on_itself(rng):
    T = se3.random_transform(rng, 50)
    rot, trans = se3.pose_error(T, T)
    assert np.allclose(rot, 0.0, atol=1e-14) and np.allclose(trans, 0.0, atol=1e-14)


def test_pose_error_recovers_a_known_perturbation(rng):
    T = se3.random_transform(rng, 100)
    ang = 0.03
    axis = rng.normal(size=(100, 3))
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    dt = rng.normal(size=(100, 3))
    dt = 0.01 * dt / np.linalg.norm(dt, axis=-1, keepdims=True)
    T2 = se3.from_Rt(se3.to_Rt(T)[0] @ se3.exp_so3(axis * ang), se3.to_Rt(T)[1] + dt)
    rot, trans = se3.pose_error(T2, T)
    assert np.allclose(rot, ang, atol=1e-12)
    assert np.allclose(trans, 0.01, atol=1e-12)


def test_mean_satisfies_the_karcher_condition(rng):
    centre = se3.random_transform(rng, t_scale=0.4)
    cluster = centre @ se3.exp_se3(
        rng.normal(size=(40, 6)) * np.array([0.05, 0.05, 0.05, 0.08, 0.08, 0.08])
    )

    M = se3.mean(cluster)
    assert np.abs(np.mean(se3.log_se3(se3.inverse(M) @ cluster), axis=0)).max() < 1e-13
    se3.assert_se3(M, name="mean")

    naive = cluster.mean(axis=0)
    assert not np.allclose(naive, M, atol=1e-6)
    assert not np.all(se3.is_se3(naive)), "the arithmetic mean is not a rigid transform"
    projected = se3.from_Rt(se3.project_so3(naive[:3, :3]), naive[:3, 3])
    assert se3.pose_error(projected, M)[0] > 1e-9

    G = se3.random_transform(rng, t_scale=0.3)
    assert np.allclose(se3.mean(G @ cluster), G @ M, atol=1e-12)
    assert np.allclose(se3.mean(cluster @ G), M @ G, atol=1e-12)
    assert np.allclose(se3.mean(cluster[rng.permutation(len(cluster))]), M, atol=1e-12)

    one = se3.random_transform(rng)
    assert np.array_equal(se3.mean(one), one)
    assert np.allclose(se3.mean(one[None]), one, atol=1e-14)


def test_random_rotation_is_uniform(rng):
    R = se3.random_rotation(rng, 200_000)
    ang = se3.rotation_angle(R)
    edges = np.linspace(0, np.pi, 13)
    seen = np.histogram(ang, bins=edges)[0] / len(ang)
    want = ((edges[1:] - np.sin(edges[1:])) - (edges[:-1] - np.sin(edges[:-1]))) / np.pi
    assert np.max(np.abs(seen - want)) < 5e-3


def test_random_helpers_are_seeded():
    a = se3.random_transform(np.random.default_rng(7), 5)
    b = se3.random_transform(np.random.default_rng(7), 5)
    assert np.array_equal(a, b)
    assert se3.random_rotation(np.random.default_rng(1)).shape == (3, 3)
    assert se3.random_transform(np.random.default_rng(1)).shape == (4, 4)


@pytest.mark.parametrize("shape", [(), (1,), (4,), (2, 3)])
def test_batch_shapes_propagate(rng, shape):
    xi = rng.normal(size=shape + (6,))
    T = se3.exp_se3(xi)
    assert T.shape == shape + (4, 4)
    assert se3.log_se3(T).shape == shape + (6,)
    assert se3.adjoint(T).shape == shape + (6, 6)
    assert se3.inverse(T).shape == shape + (4, 4)
    assert se3.left_jacobian(xi).shape == shape + (6, 6)
    assert se3.rotation_angle(se3.to_Rt(T)[0]).shape == shape


def test_batched_matches_looped(rng):
    xi = rng.normal(size=(37, 6))
    batched = se3.exp_se3(xi)
    looped = np.stack([se3.exp_se3(x) for x in xi])
    assert np.allclose(batched, looped, rtol=0, atol=1e-12)
