from __future__ import annotations

import numpy as np
import pytest
import real_arm
import usda

import rigcal
from rigcal import se3, sim
from rigcal.solvers.pose import dornaika, shah

HAVE_DATA = (usda.DATA / "DS1" / "corners.npz").exists()
needs_data = pytest.mark.skipif(not HAVE_DATA, reason="python bench/usda.py fetches it")


def _write(path, T, count):
    blocks = ["\n".join(" ".join(f"{v:.6f}" for v in row) for row in M) for M in T]
    path.write_text("\n\n".join([str(count), *blocks]) + "\n")
    return path


def test_robot_poses_come_back_inverted_and_in_metres(tmp_path):
    base_T_gripper = se3.random_transform(np.random.default_rng(0), 5)
    stored = se3.inverse(base_T_gripper)
    stored[:, :3, 3] *= 1e3
    got = usda.robot_poses(_write(tmp_path / "robot_cali.txt", stored, 5))
    rot, trans = se3.pose_error(got, base_T_gripper)
    assert rot.max() < 1e-5 and trans.max() < 1e-5


def test_a_truncated_robot_file_is_refused(tmp_path):
    T = se3.random_transform(np.random.default_rng(0), 4)
    with pytest.raises(ValueError, match="announces 5 poses"):
        usda.robot_poses(_write(tmp_path / "robot_cali.txt", T, 5))


def test_disjoint_pairs_share_no_shot():
    pairs = list(real_arm.disjoint(88, 20, 3))
    assert len(pairs) == 6
    for a, b in pairs:
        assert len(a) == len(b) == 20 and not set(a) & set(b)


def test_paper_form_is_the_same_rig():
    s = sim.session(np.random.default_rng(1), n=12, noise=sim.NoiseModel(0.0, 0.0))
    inverse = real_arm.in_paper_form(s.poses)
    X, Z = shah(inverse)
    assert np.allclose(X, se3.inverse(s.rig.Z), atol=1e-9)
    assert np.allclose(Z, se3.inverse(s.rig.X), atol=1e-9)
    assert max(real_arm.paper_residuals(inverse, X, Z)) < 1e-9


def test_eigen_quaternions_are_the_same_rotation_and_can_have_negative_w():
    R = se3.random_rotation(np.random.default_rng(2), 200)
    q = real_arm.eigen_quaternion(R)
    assert np.allclose(se3.quat_to_rot(q, scalar_first=True), R, atol=1e-12)
    assert (q[:, 0] < 0.0).any()


@needs_data
def test_sign_handling_is_what_separates_dornaika_from_the_others():
    poses = real_arm.in_paper_form(usda.load().poses)
    fixed, _ = real_arm.paper_residuals(poses, *dornaika(poses))
    raw, _ = real_arm.paper_residuals(poses, *real_arm.dornaika_as_published(poses))
    assert fixed < 0.35 and raw > 10.0


@needs_data
def test_default_noise_is_rejected_and_the_transported_bar_fits_the_scatter():
    poses = usda.load().poses
    assert not rigcal.solve(poses, sigma=real_arm.DEFAULT).trustworthy
    sigma, k = real_arm.noise_from_residuals(poses)
    assert 3.0 < k < 6.0
    pairs = list(real_arm.disjoint(len(poses), 20, 6))
    ratio = {}
    for label, estimate in real_arm.estimators(sigma):
        _, claimed, actual = real_arm.disagreement(poses, estimate, pairs)
        ratio[label] = actual / claimed
    assert ratio["AX=XB   transported, (J'WJ)^-1"] > 2.0
    assert ratio["AX=XB   sigma as given"] > 4.0
    assert 0.6 < ratio["AX=XB   transported, sandwich"] < 1.4

    _, claimed, actual = real_arm.disagreement(poses, real_arm.unstated, pairs)
    assert claimed > actual, "guessing the noise is meant to cost width, not honesty"
