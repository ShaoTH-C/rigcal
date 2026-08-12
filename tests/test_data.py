from __future__ import annotations

import numpy as np
import pytest

from rigcal import se3
from rigcal.data import MotionSet, PoseSet


@pytest.fixture
def rng():
    return np.random.default_rng(4)


def _consistent(rng, mount, n=6):
    X = se3.random_transform(rng, t_scale=0.1)
    Z = se3.random_transform(rng, t_scale=1.0)
    A = se3.random_transform(rng, n, t_scale=0.5)
    if mount == "eye_in_hand":
        cam_T_target = se3.inverse(X) @ se3.inverse(A) @ Z
    else:
        cam_T_target = se3.inverse(Z) @ A @ X
    return PoseSet(A, cam_T_target, mount=mount), X, Z


@pytest.mark.parametrize("mount", ["eye_in_hand", "eye_to_hand"])
def test_canonical_form_holds(rng, mount):
    poses, X, Z = _consistent(rng, mount)
    assert np.allclose(poses.A @ X, Z @ poses.B, atol=1e-12)


@pytest.mark.parametrize("mount", ["eye_in_hand", "eye_to_hand"])
@pytest.mark.parametrize("pairing", ["consecutive", "chain", "all"])
def test_motions_satisfy_axxb(rng, mount, pairing):
    poses, X, _ = _consistent(rng, mount, n=7)
    m = poses.motions(pairing)
    assert np.allclose(m.A @ X, X @ m.B, atol=1e-12)


def test_pairing_counts(rng):
    poses, _, _ = _consistent(rng, "eye_in_hand", n=8)
    assert len(poses.motions("consecutive")) == 7
    assert len(poses.motions("chain")) == 7
    assert len(poses.motions("all")) == 28


def test_max_pairs_subsamples_deterministically(rng):
    poses, _, _ = _consistent(rng, "eye_in_hand", n=10)
    a = poses.motions("all", max_pairs=12)
    b = poses.motions("all", max_pairs=12)
    assert len(a) <= 12
    assert np.array_equal(a.pairs, b.pairs)


def test_motion_rotation_angles_match_between_a_and_b(rng):
    poses, _, _ = _consistent(rng, "eye_to_hand", n=6)
    m = poses.motions("all")
    ang_a = se3.rotation_angle(se3.to_Rt(m.A)[0])
    ang_b = se3.rotation_angle(se3.to_Rt(m.B)[0])
    assert np.allclose(ang_a, ang_b, atol=1e-12)


def test_screw_axes_are_unit_or_zero(rng):
    poses, _, _ = _consistent(rng, "eye_in_hand", n=6)
    m = poses.motions("all")
    n = np.linalg.norm(m.screw_axes, axis=-1)
    assert np.allclose(n, 1.0, atol=1e-12)

    still = se3.identity(3)
    m0 = MotionSet(A=still, B=still, pairs=[[0, 1], [1, 2], [0, 2]])
    assert np.allclose(m0.screw_axes, 0.0)
    assert np.allclose(m0.angles, 0.0)


def test_rejects_mismatched_lengths(rng):
    A = se3.random_transform(rng, 5)
    B = se3.random_transform(rng, 4)
    with pytest.raises(ValueError, match="pose count mismatch"):
        PoseSet(A, B, mount="eye_in_hand")


def test_rejects_too_few_shots(rng):
    A = se3.random_transform(rng, 1)
    with pytest.raises(ValueError, match="at least 2"):
        PoseSet(A, A, mount="eye_in_hand")


def test_rejects_bad_mount(rng):
    A = se3.random_transform(rng, 3)
    with pytest.raises(ValueError, match="mount must be"):
        PoseSet(A, A, mount="eye_on_stick")


def test_rejects_non_rigid_input(rng):
    A = se3.random_transform(rng, 3)
    B = se3.random_transform(rng, 3)
    B[1, :3, :3] *= 1.5
    with pytest.raises(ValueError, match="not valid rigid transforms"):
        PoseSet(A, B, mount="eye_in_hand")


def test_rejects_wrong_shape(rng):
    with pytest.raises(ValueError, match=r"expected \(N, 4, 4\)"):
        PoseSet(np.zeros((3, 3, 3)), np.zeros((3, 3, 3)), mount="eye_in_hand")


def test_input_is_copied_not_aliased(rng):
    A = se3.random_transform(rng, 3)
    B = se3.random_transform(rng, 3)
    poses = PoseSet(A, B, mount="eye_in_hand")
    A[0, 0, 3] = 99.0
    assert poses.base_T_gripper[0, 0, 3] != 99.0


def test_single_pose_is_promoted_but_still_rejected(rng):
    T = se3.random_transform(rng)
    with pytest.raises(ValueError, match="at least 2"):
        PoseSet(T, T, mount="eye_in_hand")


def test_mount_has_no_default_because_the_wrong_one_is_silent(rng):
    A = se3.random_transform(rng, 3)
    B = se3.random_transform(rng, 3)
    with pytest.raises(ValueError, match="PoseSet needs mount="):
        PoseSet(A, B)
    assert PoseSet(A, B, mount="eye_to_hand").mount == "eye_to_hand"


def test_labels_and_timestamps_survive_subsetting(rng):
    poses, _, _ = _consistent(rng, "eye_in_hand", n=5)
    poses = PoseSet(
        poses.base_T_gripper,
        poses.cam_T_target,
        mount="eye_in_hand",
        timestamps=np.arange(5) * 0.1,
        labels=[f"img{i:02d}" for i in range(5)],
    )
    keep = poses.subset([0, 3, 4])
    assert len(keep) == 3
    assert keep.labels == ("img00", "img03", "img04")
    assert np.allclose(keep.timestamps, [0.0, 0.3, 0.4])
    assert keep.mount == "eye_in_hand"

    mask = np.array([True, False, True, False, True])
    assert keep.subset(mask[[0, 3, 4]]).labels == ("img00", "img04")


def test_subset_keeps_labels_lined_up_with_an_unordered_index(rng):
    poses, _, _ = _consistent(rng, "eye_in_hand", n=6)
    poses = PoseSet(
        poses.base_T_gripper,
        poses.cam_T_target,
        mount="eye_in_hand",
        timestamps=np.arange(6) * 0.25,
        labels=[f"img{i:02d}" for i in range(6)],
    )

    order = np.array([4, 0, 5, 2])
    keep = poses.subset(order)
    assert keep.labels == ("img04", "img00", "img05", "img02")
    for k, src in enumerate(order):
        assert np.array_equal(keep.base_T_gripper[k], poses.base_T_gripper[src])
        assert np.array_equal(keep.cam_T_target[k], poses.cam_T_target[src])
        assert keep.label(k) == poses.label(int(src))
        assert keep.timestamps[k] == poses.timestamps[src]

    twice = poses.subset([3, 3, 1])
    assert twice.labels == ("img03", "img03", "img01")
    assert np.array_equal(twice.base_T_gripper[0], twice.base_T_gripper[1])

    mask = np.zeros(6, dtype=bool)
    mask[[5, 1, 3]] = True
    assert poses.subset(mask).labels == ("img01", "img03", "img05")


def test_screw_axes_survive_a_motion_that_barely_turns(rng):
    axis = np.array([0.3, -0.6, 0.74])
    axis /= np.linalg.norm(axis)
    theta = np.radians(0.5)
    A = se3.from_Rt(
        se3.exp_so3(axis * theta)[None], np.array([[0.12, -0.04, 0.31]])
    )
    m = MotionSet(A=A, B=A, pairs=[[0, 1]])

    assert np.allclose(np.linalg.norm(m.screw_axes, axis=-1), 1.0, atol=1e-12)
    assert np.allclose(m.screw_axes[0], axis, atol=1e-12)
    assert m.angles[0] == pytest.approx(theta, rel=1e-12)

    back = MotionSet(A=se3.inverse(A), B=se3.inverse(A), pairs=[[1, 0]])
    assert np.allclose(back.screw_axes[0], -axis, atol=1e-12)

    still = se3.from_Rt(np.eye(3)[None], np.array([[0.2, 0.0, -0.1]]))
    assert np.allclose(MotionSet(A=still, B=still, pairs=[[0, 1]]).screw_axes, 0.0)


def test_label_falls_back_to_index(rng):
    poses, _, _ = _consistent(rng, "eye_in_hand", n=3)
    assert poses.label(1) == "#1"


def test_wrong_metadata_length_is_rejected(rng):
    poses, _, _ = _consistent(rng, "eye_in_hand", n=4)
    with pytest.raises(ValueError, match="timestamps"):
        PoseSet(
            poses.base_T_gripper,
            poses.cam_T_target,
            mount="eye_in_hand",
            timestamps=[0.0, 1.0],
        )
    with pytest.raises(ValueError, match="labels"):
        PoseSet(
            poses.base_T_gripper, poses.cam_T_target, mount="eye_in_hand", labels=["a"]
        )


def test_describe_unknowns_names_the_right_transforms(rng):
    a, _, _ = _consistent(rng, "eye_in_hand")
    b, _, _ = _consistent(rng, "eye_to_hand")
    assert a.describe_unknowns() == ("gripper_T_cam", "base_T_target")
    assert b.describe_unknowns() == ("gripper_T_target", "base_T_cam")
    assert "eye_in_hand" in repr(a)


def test_motion_pairs_trace_back_to_shots(rng):
    poses, _, _ = _consistent(rng, "eye_in_hand", n=5)
    m = poses.motions("all")
    assert m.shot_count() == 5
    assert np.all(m.pairs[:, 0] < m.pairs[:, 1])
    sub = m.subset(m.pairs[:, 0] == 0)
    assert len(sub) == 4
    assert set(sub.pairs[:, 1].tolist()) == {1, 2, 3, 4}


def test_motion_set_rejects_ragged_input(rng):
    A = se3.random_transform(rng, 3)
    with pytest.raises(ValueError, match="ragged"):
        MotionSet(A=A, B=A[:2], pairs=[[0, 1], [1, 2]])


def test_unknown_pairing_is_rejected(rng):
    poses, _, _ = _consistent(rng, "eye_in_hand")
    with pytest.raises(ValueError, match="unknown pairing"):
        poses.motions("every-other-tuesday")
