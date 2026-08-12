from __future__ import annotations

import numpy as np
import pytest

from rigcal.camera import Camera, checkerboard

SEED = 20260812

DIST = np.array([-0.28, 0.10, 1.2e-3, -8.0e-4, 5.0e-3])


@pytest.fixture
def rng():
    return np.random.default_rng(SEED)


@pytest.fixture(params=["pinhole", "distorted"])
def camera(request):
    cam = Camera.pinhole(fov_deg=60.0, width=1280, height=720)
    if request.param == "pinhole":
        return cam
    return Camera(cam.fx, cam.fy, cam.cx, cam.cy, cam.width, cam.height, DIST)


def _pixels(rng, cam, n=2000):
    return np.stack(
        [rng.uniform(0.0, cam.width, n), rng.uniform(0.0, cam.height, n)], axis=-1
    )


def test_pinhole_puts_the_half_fov_ray_on_the_image_border():
    cam = Camera.pinhole(fov_deg=60.0, width=1280, height=720)
    edge = cam.project(np.array([np.tan(np.radians(30.0)), 0.0, 1.0]))
    assert np.allclose(edge, [cam.width, cam.cy], atol=1e-9)


def test_K_reproduces_the_undistorted_projection(rng):
    cam = Camera.pinhole()
    p = np.concatenate([rng.normal(size=(500, 2)) * 0.3, rng.uniform(0.4, 3.0, (500, 1))], axis=1)
    ref = p @ cam.K.T
    assert np.allclose(cam.project(p), ref[:, :2] / ref[:, 2:], atol=1e-12)


def test_rejects_bad_intrinsics():
    with pytest.raises(ValueError):
        Camera(0.0, 900.0, 640.0, 360.0, 1280, 720)
    with pytest.raises(ValueError):
        Camera(900.0, 900.0, 640.0, 360.0, 0, 720)
    with pytest.raises(ValueError):
        Camera(900.0, 900.0, 640.0, 360.0, 1280, 720, np.zeros(4))
    with pytest.raises(ValueError):
        Camera.pinhole(fov_deg=180.0)


def test_normalize_inverts_project(rng, camera):
    uv = _pixels(rng, camera)
    xy = camera.normalize(uv)
    z = rng.uniform(0.2, 4.0, (len(uv), 1))
    p = np.concatenate([xy * z, z], axis=1)
    assert np.max(np.abs(camera.project(p) - uv)) < 1e-9


def test_project_then_normalize_recovers_the_ray(rng, camera):
    xy = rng.uniform(-0.5, 0.5, (2000, 2))
    z = rng.uniform(0.2, 4.0, (2000, 1))
    p = np.concatenate([xy * z, z], axis=1)
    assert np.max(np.abs(camera.normalize(camera.project(p)) - xy)) < 1e-12


def test_distortion_actually_moves_pixels(rng):
    cam = Camera.pinhole()
    lens = Camera(cam.fx, cam.fy, cam.cx, cam.cy, cam.width, cam.height, DIST)
    p = np.concatenate([rng.uniform(-0.6, 0.6, (200, 2)), np.ones((200, 1))], axis=1)
    assert np.max(np.abs(cam.project(p) - lens.project(p))) > 10.0


def test_shapes_are_preserved(camera):
    assert camera.project(np.array([0.0, 0.0, 1.0])).shape == (2,)
    assert camera.project(np.ones((4, 5, 3))).shape == (4, 5, 2)
    assert camera.normalize(np.zeros((4, 5, 2))).shape == (4, 5, 2)
    assert camera.project_jacobian(np.ones((7, 3))).shape == (7, 2, 3)
    with pytest.raises(ValueError):
        camera.project(np.zeros(2))
    with pytest.raises(ValueError):
        camera.normalize(np.zeros(3))


@pytest.mark.parametrize("z", [0.0, -1e-12, -0.5, -100.0])
def test_points_behind_the_camera_are_nan(camera, z):
    p = np.array([[0.1, 0.2, z], [-3.0, 4.0, z]])
    uv = camera.project(p)
    assert np.all(np.isnan(uv))
    assert np.all(np.isnan(camera.project_jacobian(p)))
    assert not np.any(camera.in_view(uv))


def test_mixed_batch_keeps_the_visible_points(camera):
    p = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, -1.0], [0.05, -0.05, 2.0]])
    uv = camera.project(p)
    assert np.all(np.isfinite(uv[[0, 2]]))
    assert np.all(np.isnan(uv[1]))


def test_in_view_is_the_image_rectangle(camera):
    uv = np.array(
        [
            [0.0, 0.0],
            [camera.width, camera.height],
            [camera.width / 2, camera.height / 2],
            [-1e-9, 10.0],
            [camera.width + 1e-9, 10.0],
            [10.0, -0.5],
            [10.0, camera.height + 0.5],
            [np.nan, 10.0],
        ]
    )
    assert camera.in_view(uv).tolist() == [True, True, True, False, False, False, False, False]


def test_project_jacobian_matches_finite_differences(rng, camera):
    h = 1e-7
    p = np.concatenate(
        [rng.uniform(-0.6, 0.6, (200, 2)), rng.uniform(0.4, 3.0, (200, 1))], axis=1
    )
    p[:, :2] *= p[:, 2:]
    J = camera.project_jacobian(p)
    for k in range(3):
        d = np.zeros(3)
        d[k] = h
        num = (camera.project(p + d) - camera.project(p - d)) / (2.0 * h)
        assert np.allclose(num, J[:, :, k], rtol=2e-5, atol=1e-4)


def test_checkerboard_shape_and_placement():
    b = checkerboard(6, 9, 0.03)
    assert b.shape == (54, 3)
    assert np.allclose(b[:, 2], 0.0)
    assert np.allclose(b.mean(axis=0), 0.0, atol=1e-15)
    assert np.isclose(b[:, 0].max() - b[:, 0].min(), 8 * 0.03)
    assert np.isclose(b[:, 1].max() - b[:, 1].min(), 5 * 0.03)


def test_checkerboard_is_row_major():
    b = checkerboard(3, 4, 0.1)
    assert np.allclose(np.diff(b[:4, 0]), 0.1)
    assert np.allclose(b[:4, 1], b[0, 1])
    assert np.isclose(b[4, 1] - b[0, 1], 0.1)


def test_checkerboard_rejects_degenerate_boards():
    with pytest.raises(ValueError):
        checkerboard(1, 9)
    with pytest.raises(ValueError):
        checkerboard(6, 9, 0.0)
