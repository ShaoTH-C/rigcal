from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from conditioning import CACHE, CONES, measure

THEMES = {
    "light": dict(bg="#ffffff", ink="#000000", colors=("#000000", "#ff0000", "#0000ff")),
    "dark": dict(bg="#0d1117", ink="#e6edf3", colors=("#e6edf3", "#ff7b72", "#79b8ff")),
}
SERIES = (
    ("condition", "s", "condition number, rigcal check"),
    ("trans", "o", "translation error of X"),
    ("residual", "^", "residual of AX = XB"),
)


def draw(m: dict[str, np.ndarray], theme: str, path: Path) -> None:
    t = THEMES[theme]
    fig, ax = plt.subplots(figsize=(7.0, 4.4), dpi=200, facecolor=t["bg"])
    ax.set_facecolor(t["bg"])
    for (name, marker, label), color in zip(SERIES, t["colors"], strict=True):
        ax.plot(CONES, m[name] / m[name][0], color=color, marker=marker, label=label)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(100.0, 0.12)
    ax.set_ylim(0.6, 60.0)
    ax.set_xticks(CONES, [f"{c:g}" for c in CONES])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax.set_xlabel("Half-angle of the cone of rotation axes (deg)", color=t["ink"])
    ax.set_ylabel("Ratio to the 60 deg cone", color=t["ink"])
    ax.tick_params(which="both", direction="in", top=True, right=True, colors=t["ink"], width=1.1)
    ax.tick_params(which="major", length=6)
    ax.tick_params(which="minor", length=3, labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set(color=t["ink"], linewidth=1.1)
    ax.legend(loc="upper left", frameon=False, labelcolor=t["ink"])

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor=t["bg"])
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "docs" / "img"))
    ap.add_argument("--fresh", action="store_true", help="measure again")
    args = ap.parse_args()

    if CACHE.exists() and not args.fresh:
        with np.load(CACHE) as z:
            m = dict(z)
    else:
        m = measure()

    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 13, "axes.labelsize": 14, "legend.fontsize": 13,
        "lines.linewidth": 1.5, "lines.markersize": 7,
    })
    for theme in THEMES:
        path = Path(args.out) / f"conditioning_{theme}.png"
        draw(m, theme, path)
        print(path)
    print(", ".join(f"{name} {m[name].max() / m[name].min():.2f}x" for name, _, _ in SERIES))


if __name__ == "__main__":
    main()
