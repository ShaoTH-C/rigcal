from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import rigcal
from rigcal import diagnostics, planning, se3, sim, uncertainty
from rigcal.solvers import mle

RING, PLANNED = 12, 2
NOISE = rigcal.SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)
BOX_MM = 3.0
FPS = 10
SIZE = (900, 400)
WORKERS = 4

THEMES = {
    "light": dict(bg="#ffffff", ink="#000000", grid="#dcdcdc", square="#404040", gap="#ffffff",
                  ring="#0072bd", planned="#d62728"),
    "dark": dict(bg="#0d1117", ink="#e6edf3", grid="#30363d", square="#c9d1d9", gap="#161b22",
                 ring="#58a6ff", planned="#ff7b72"),
}

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                     "font.size": 10})


def ring_views(rng: np.random.Generator) -> np.ndarray:
    eye = np.array([0.42, 0.0, 0.5])
    z = -eye / np.linalg.norm(eye)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    tilt = np.stack([x, np.cross(z, x), z], axis=1)

    around = np.linspace(0.0, 2.0 * np.pi, RING, endpoint=False) + rng.uniform(-0.12, 0.12, RING)
    out = []
    for a in around[(np.arange(RING) * 5) % RING]:
        turn = se3.exp_so3(np.array([0.0, 0.0, a]))
        shift = np.array([rng.uniform(-0.05, 0.05), 0.0, rng.uniform(-0.08, 0.08)])
        out.append(se3.from_Rt(turn @ tilt, turn @ (eye + shift)))
    return se3.inverse(np.array(out))


def shoot(seed: int) -> tuple[rigcal.PoseSet, sim.Rig]:
    rng = np.random.default_rng(seed)
    s = sim.session(rng, views=ring_views(rng))
    poses = s.poses
    pool = planning.suggest_views(np.random.default_rng(0), 200)
    for _ in range(PLANNED):
        pick = planning.next_best_motion(
            poses, pool, sigma=(NOISE.cam_trans_mm * 1e-3, np.radians(NOISE.cam_rot_deg))
        )
        shot = sim.session(rng, views=pool[pick : pick + 1].repeat(2, axis=0), rig=s.rig).poses
        poses = rigcal.PoseSet(
            np.concatenate([poses.base_T_gripper, shot.base_T_gripper[:1]]),
            np.concatenate([poses.cam_T_target, shot.cam_T_target[:1]]),
            mount=poses.mount,
        )
        pool = np.delete(pool, pick, axis=0)
    return poses, s.rig


def position_cov(poses: rigcal.PoseSet, rig: sim.Rig, last: float) -> np.ndarray:
    """mm^2, along the board's axes in the first shot. last fades the newest shot in"""
    weight = np.linalg.inv(uncertainty.residual_covariance(poses, rig.X, NOISE))
    weight[-1] *= last
    J = np.concatenate(mle.jacobian_axzb(rig.X, rig.Z, poses), axis=2)
    H = np.einsum("nki,nkl,nlj->ij", J, weight, J)
    H = H[:6, :6] - H[:6, 6:] @ np.linalg.solve(H[6:, 6:], H[6:, :6])
    w, V = np.linalg.eigh(H)
    C = (V / np.maximum(w, 1e-9 * w[-1])) @ V.T
    R = se3.inverse(poses.cam_T_target[0])[:3, :3]
    return R @ C[:3, :3] @ R.T * 1e6


def surface(C: np.ndarray, n: int = 40) -> np.ndarray:
    w, V = np.linalg.eigh(C)
    r = np.sqrt(np.maximum(w, 0.0))
    u = np.linspace(0.0, 2.0 * np.pi, n)
    if r[2] > 4.0 * BOX_MM:
        tube = r[0] * np.outer(V[:, 0], np.cos(u)) + r[1] * np.outer(V[:, 1], np.sin(u))
        tube *= np.minimum(1.0, BOX_MM / np.abs(tube).max(axis=0))
        along = np.linspace(-BOX_MM, BOX_MM, n)
        return tube[:, :, None] + (V[:, 2] / abs(V[2, 2]))[:, None, None] * along
    v = np.linspace(0.0, np.pi, n)
    ball = np.stack(
        [np.outer(np.cos(u), np.sin(v)), np.outer(np.sin(u), np.sin(v)),
         np.outer(np.ones(n), np.cos(v))]
    )
    return np.einsum("ij,jkl->ikl", V * r, ball)


def dress(ax, t: dict, half: float, height: tuple[float, float], ticks, z_ticks, unit: str) -> None:
    ax.patch.set_visible(False)
    ax.set_xlim(-half, half)
    ax.set_ylim(-half, half)
    ax.set_zlim(*height)
    for axis, marks in ((ax.xaxis, ticks), (ax.yaxis, ticks), (ax.zaxis, z_ticks)):
        axis.set_ticks(marks)
        axis.pane.set_facecolor(t["bg"])
        axis.pane.set_edgecolor(t["grid"])
        axis.line.set_color(t["ink"])
        axis._axinfo["grid"].update(color=t["grid"], linewidth=0.7)
    ax.tick_params(colors=t["ink"], pad=-2, labelsize=9)
    ax.set_xlabel(f"x ({unit})", color=t["ink"], labelpad=-3)
    ax.set_ylabel(f"y ({unit})", color=t["ink"], labelpad=-3)
    ax.set_zlabel(f"z ({unit})", color=t["ink"], labelpad=-5)


def draw_board(ax, t: dict, square: float = 0.03, cols: int = 10, rows: int = 7) -> None:
    tiles, fill = [], []
    for i in range(cols):
        for j in range(rows):
            x, y = (i - cols / 2) * square, (j - rows / 2) * square
            tiles.append([(x, y, 0), (x + square, y, 0), (x + square, y + square, 0),
                          (x, y + square, 0)])
            fill.append(t["gap"] if (i + j) % 2 else t["square"])
    ax.add_collection3d(
        Poly3DCollection(tiles, facecolors=fill, edgecolors=t["square"], linewidths=0.3)
    )


def draw_camera(ax, target_T_cam: np.ndarray, color: str, depth: float = 0.11) -> None:
    w, h = depth * np.tan(np.radians(30.0)), depth * np.tan(np.radians(20.0))
    corners = np.array([[-w, -h, depth], [w, -h, depth], [w, h, depth], [-w, h, depth]])
    corners = se3.transform_points(target_T_cam, corners)
    eye = target_T_cam[:3, 3]
    sides = [[eye, corners[k], corners[(k + 1) % 4]] for k in range(4)]
    for faces, alpha in ((sides, 0.18), ([corners], 0.35)):
        ax.add_collection3d(
            Poly3DCollection(faces, facecolors=color, edgecolors=color, linewidths=0.9, alpha=alpha)
        )


def frame(job: tuple) -> Image.Image:
    poses, rig, n, last, sway, theme = job
    t = THEMES[theme]
    seen = rigcal.PoseSet(poses.base_T_gripper[:n], poses.cam_T_target[:n], mount=poses.mount)
    extra = n - RING
    color = t["planned"] if extra > 0 else t["ring"]
    fig = plt.figure(figsize=(SIZE[0] / 100, SIZE[1] / 100), dpi=100, facecolor=t["bg"])

    ax = fig.add_axes((0.0, 0.0, 0.56, 1.0), projection="3d", computed_zorder=False)
    dress(ax, t, 0.55, (0.0, 0.7), (-0.4, 0.0, 0.4), (0.0, 0.3, 0.6), "m")
    ax.set_box_aspect((1.1, 1.1, 0.7), zoom=1.12)
    ax.view_init(25, -58 + sway)
    draw_board(ax, t)
    for k, T in enumerate(se3.inverse(seen.cam_T_target)):
        draw_camera(ax, T, t["ring"] if k < RING else t["planned"])
    handles = [Patch(facecolor=t["ring"], alpha=0.5, label=f"{min(n, RING)} shots in a ring")]
    if extra > 0:
        handles.append(Patch(facecolor=t["planned"], alpha=0.5, label=f"{extra} from rigcal plan"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=False,
              labelcolor=t["ink"], handlelength=1.1)

    bx = fig.add_axes((0.55, 0.0, 0.45, 0.86), projection="3d", computed_zorder=False)
    dress(bx, t, BOX_MM, (-BOX_MM, BOX_MM), (-2, 0, 2), (-2, 0, 2), "mm")
    bx.set_box_aspect((1.0, 1.0, 0.9), zoom=0.96)
    bx.view_init(20, -58 + sway)
    q = surface(position_cov(seen, rig, last))
    q = np.where(np.all(np.abs(q) <= BOX_MM * 1.001, axis=0)[None], q, np.nan)
    bx.plot_surface(*q, color=color, alpha=0.3, linewidth=0, shade=False)
    bx.plot_wireframe(*q, color=color, linewidth=0.6, rcount=10, ccount=10)

    condition = diagnostics.observability(seen.motions("all")).condition
    sigma = np.sqrt(np.linalg.eigvalsh(position_cov(seen, rig, 1.0))[-1])
    lines = (
        "camera position on the gripper",
        f"condition {condition:.0f}" if condition > 100.0 else f"condition {condition:.1f}",
        f"1 sigma {sigma:.2f} mm" if sigma < 100.0 else "1 sigma unbounded",
    )
    for k, line in enumerate(lines):
        fig.text(0.60, 0.94 - 0.055 * k, line, color=t["ink"], va="center")

    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    plt.close(fig)
    return image


def timeline() -> list[tuple[int, float]]:
    def hold(seconds: float) -> int:
        return round(seconds * FPS)

    # opens on the last picture, some viewers only show the first frame
    out = [(RING + PLANNED, 1.0)] * hold(1.4)
    out += [(n, 1.0) for n in range(3, RING + 1) for _ in range(hold(0.3))]
    out += [(RING, 1.0)] * hold(1.2)
    for n in range(RING + 1, RING + PLANNED + 1):
        out += [(n, w) for w in np.geomspace(1e-6 if n == RING + 1 else 1e-2, 1.0, hold(1.0))]
        out += [(n, 1.0)] * hold(0.8)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "docs" / "img"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    poses, rig = shoot(3)
    steps = timeline()
    sway = 8.0 * np.sin(2.0 * np.pi * np.arange(len(steps)) / len(steps))
    with ProcessPoolExecutor(WORKERS) as pool:
        for theme in THEMES:
            jobs = [(poses, rig, n, w, s, theme) for (n, w), s in zip(steps, sway, strict=True)]
            first, *rest = pool.map(frame, jobs, chunksize=4)
            path = out / f"ring_{theme}.webp"
            first.save(path, save_all=True, append_images=rest, duration=1000 // FPS, loop=0,
                       quality=75, method=4)
            print(f"{path}  {len(jobs)} frames, {path.stat().st_size / 1e6:.2f} MB")
    print(rigcal.solve(poses, sigma=NOISE).summary())


if __name__ == "__main__":
    main()
