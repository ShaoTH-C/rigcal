# Tabb & Ahmad Yousef, dataset 1, US public domain, https://doi.org/10.15482/USDA.ADC/1340592

from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import rigcal
from rigcal import se3
from rigcal.camera import Camera, checkerboard
from rigcal.pnp import solve_planar_pnp

URL = "https://ndownloader.figshare.com/files/44531195"
MD5 = "4d30dc56893af02271a6a5d395bdf174"
DATA = Path(__file__).resolve().parent / "data"

ROWS, COLS, SQUARE_M = 6, 8, 0.0285
IMAGE = (640, 480)
# half window in px, the squares are about 14 px so 7 is the widest that fits
DETECTORS = {"subpix 7": 7, "subpix 5": 5, "sector": None}


@dataclass(frozen=True)
class Session:
    poses: rigcal.PoseSet
    reprojection_px: np.ndarray
    camera: Camera
    focal_sd: float


def fetch(root: Path = DATA) -> Path:
    folder = root / "DS1"
    if (folder / "robot_cali.txt").exists():
        return folder
    root.mkdir(parents=True, exist_ok=True)
    archive = root / "DS1.zip"
    print(f"downloading {URL} (37 MB)")
    urllib.request.urlretrieve(URL, archive)
    digest = hashlib.md5(archive.read_bytes()).hexdigest()
    if digest != MD5:
        archive.unlink()
        raise SystemExit(f"checksum mismatch: got {digest}, expected {MD5}. Try again.")
    with zipfile.ZipFile(archive) as z:
        z.extractall(root)
    archive.unlink()
    return folder


def robot_poses(path: Path) -> np.ndarray:
    # the file has gripper_T_base in mm, to 6 decimals
    numbers = np.array(Path(path).read_text().split(), dtype=float)
    n = int(numbers[0])
    if numbers.size != 1 + 16 * n:
        raise ValueError(
            f"{path} announces {n} poses, which is {16 * n} numbers, and holds {numbers.size - 1}"
        )
    T = numbers[1:].reshape(n, 4, 4)
    return se3.inverse(se3.from_Rt(se3.project_so3(T[:, :3, :3]), T[:, :3, 3] * 1e-3))


def find_corners(folder: Path, n: int, window: int | None) -> np.ndarray:
    import cv2

    stop = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-4)
    out = []
    for i in range(n):
        image = cv2.imread(str(folder / "images" / "camera0" / f"image{i}.png"), 0)
        if window is None:
            flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
            ok, uv = cv2.findChessboardCornersSB(image, (COLS, ROWS), flags=flags)
        else:
            ok, uv = cv2.findChessboardCorners(image, (COLS, ROWS))
            if ok:
                uv = cv2.cornerSubPix(image, uv, (window, window), (-1, -1), stop)
        if not ok:
            raise SystemExit(f"no board found in image{i}.png")
        out.append(np.asarray(uv, dtype=float).reshape(-1, 2))
    return np.stack(out)


def fit_lens(uv: np.ndarray) -> tuple[Camera, float]:
    import cv2

    board = checkerboard(ROWS, COLS, SQUARE_M).astype(np.float32)
    _, K, dist, _, _, sd, _, _ = cv2.calibrateCameraExtended(
        [board] * len(uv), [p.astype(np.float32)[:, None] for p in uv], IMAGE, None, None
    )
    camera = Camera(K[0, 0], K[1, 1], K[0, 2], K[1, 2], *IMAGE, dist.ravel()[:5])
    return camera, float(sd.ravel()[0])


def prepare(root: Path = DATA) -> Path:
    cache = root / "DS1" / "corners.npz"
    if cache.exists():
        return cache
    folder = fetch(root)
    n = len(robot_poses(folder / "robot_cali.txt"))
    out = {}
    for name, window in DETECTORS.items():
        uv = find_corners(folder, n, window)
        camera, focal_sd = fit_lens(uv)
        out[f"{name} uv"] = uv
        out[f"{name} lens"] = np.r_[
            camera.fx, camera.fy, camera.cx, camera.cy, camera.dist, focal_sd
        ]
    np.savez_compressed(cache, **out)
    return cache


def load(detector: str = "subpix 7", root: Path = DATA) -> Session:
    with np.load(prepare(root)) as z:
        uv, lens = z[f"{detector} uv"], z[f"{detector} lens"]
    camera = Camera(*lens[:4], *IMAGE, lens[4:9])
    board = checkerboard(ROWS, COLS, SQUARE_M)
    solved = [solve_planar_pnp(board, p, camera).best for p in uv]
    poses = rigcal.PoseSet(
        robot_poses(root / "DS1" / "robot_cali.txt"),
        np.stack([s.cam_T_target for s in solved]),
        mount="eye_in_hand",
        labels=[f"image{i}" for i in range(len(uv))],
    )
    return Session(
        poses, np.array([s.reprojection_rms for s in solved]), camera, float(lens[9])
    )


def main() -> None:
    session = load()
    out = DATA / "DS1" / "poses.json"
    rigcal.io.save_poses(session.poses, out)
    print(f"{session.poses}\nwrote {out}")


if __name__ == "__main__":
    main()
