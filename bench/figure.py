from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conditioning import CONES, cone_views

from rigcal import diagnostics, metrics, se3, sim
from rigcal import uncertainty as U
from rigcal.solvers import mle

TRIALS = 150
N_SHOTS = 12
SENSOR = U.SensorNoise(cam_rot_deg=0.05, cam_trans_mm=0.5)
NOISE = sim.NoiseModel(cam_rot_deg=0.05, cam_trans_mm=0.5)

THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", muted="#52514e", grid="#e2e1dd",
                  series=("#2a78d6", "#eb6834")),
    "dark": dict(surface="#1a1a19", ink="#ffffff", muted="#c3c2b7", grid="#383835",
                 series=("#3987e5", "#d95926")),
}


def measure() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    spread, residual, truth = [], [], []
    for cone in CONES:
        sp, res, tr = [], [], []
        for trial in range(TRIALS):
            rng = np.random.default_rng(10_000 + trial)
            rig = sim.make_rig(rng)
            views = cone_views(rng, N_SHOTS, cone)
            s = sim.session(rng, views=views, rig=rig, noise=NOISE)
            cal = mle.refine(s.poses, rig.X, rig.Z, sigma=SENSOR)
            sp.append(diagnostics.axis_spread(s.poses.motions("all")))
            res.append(metrics.eR2(s.poses, cal))
            tr.append(se3.pose_error(cal.X, rig.X)[1] * 1e3)
        spread.append(np.median(sp))
        residual.append(np.median(res))
        truth.append(np.median(tr))
    return np.array(spread), np.array(residual), np.array(truth)


def draw(spread, residual, truth, theme: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(7.6, 4.3), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    ax.set_facecolor(t["surface"])

    x = np.arange(len(spread))
    series = [
        ("what you report\nresidual eR2", residual / residual[0], t["series"][0]),
        ("what is happening\ntrue error in X", truth / truth[0], t["series"][1]),
    ]
    for label, y, color in series:
        ax.plot(x, y, color=color, linewidth=2.0, marker="o", markersize=6.5,
                markeredgecolor=t["surface"], markeredgewidth=1.5, clip_on=False, zorder=3)
        ax.annotate(label, (x[-1], y[-1]), xytext=(9, 0), textcoords="offset points",
                    color=color, fontsize=10, va="center", linespacing=1.35)

    ax.set_yscale("log")
    ax.set_ylim(0.82, 11.0)
    ax.set_yticks([1, 2, 4, 8])
    ax.set_yticklabels(["same", "2x", "4x", "8x"])
    ax.minorticks_off()
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s:.3f}".rstrip("0").rstrip(".") for s in spread])
    ax.set_xlim(-0.25, len(x) - 1 + 0.25)
    ax.set_xlabel("rotation-axis spread of the motions   (1 = isotropic, 0 = degenerate)",
                  color=t["muted"], fontsize=10, labelpad=9)

    ax.grid(axis="y", color=t["grid"], linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], labelsize=9.5, length=0)

    ax.set_title(
        "the calibration residual cannot see your geometry",
        color=t["ink"], fontsize=13.5, loc="left", pad=26,
    )
    ax.text(
        0, 1.035,
        f"{N_SHOTS} shots, camera noise fixed at 0.05 deg / 0.5 mm, {TRIALS} trials per point, "
        "relative to the best-conditioned design",
        transform=ax.transAxes, color=t["muted"], fontsize=9.5, va="bottom",
    )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=t["surface"], bbox_inches="tight", pad_inches=0.35)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "docs" / "img"))
    out = Path(ap.parse_args().out)

    spread, residual, truth = measure()
    for theme in THEMES:
        path = out / f"conditioning_{theme}.png"
        draw(spread, residual, truth, theme, path)
        print(path)
    print(
        f"residual {residual.max() / residual.min():.2f}x, "
        f"true error {truth.max() / truth.min():.2f}x over the sweep"
    )


if __name__ == "__main__":
    main()
