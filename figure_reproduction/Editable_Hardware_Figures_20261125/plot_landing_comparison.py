"""Draw the two landing panels from the bundled hardware data."""

import argparse
from pathlib import Path

from landing_data import COLORS, LABELS, MARKERS, OUT, load_points
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np


def draw_boxplot(ax, points):
    rng = np.random.default_rng(7)
    series = [points.loc[points["controller"].eq(label), "radial_error_m"].to_numpy() for label in LABELS]
    positions = np.arange(1, len(LABELS) + 1)
    boxes = ax.boxplot(
        series,
        positions=positions,
        widths=0.48,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#202C39", "linewidth": 1.8},
        whiskerprops={"linewidth": 1.3},
        capprops={"linewidth": 1.3},
    )
    for position, label, values, patch in zip(positions, LABELS, series, boxes["boxes"]):
        patch.set_facecolor(COLORS[label])
        patch.set_edgecolor(COLORS[label])
        patch.set_alpha(0.28)
        patch.set_linewidth(1.6)
        jitter = rng.normal(position, 0.045, len(values))
        ax.scatter(jitter, values, s=16, color=COLORS[label], alpha=0.36, edgecolors="none", zorder=3)
        ax.text(
            position,
            max(values) + 0.012,
            f"median {np.median(values):.3f} m\nn={len(values)}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_xticks(positions, ["End-to-end\nPPO", "PPO (CTBR)\n+ LQR"])
    ax.set_ylabel("Radial landing error (m)")
    ax.set_ylim(0, max(max(values) for values in series) + 0.065)
    ax.grid(True, axis="y", color="#DDE3E8", linewidth=0.8)


def draw_target_plot(ax, points):
    ax.axhline(0, color="#C4CDD5", linewidth=0.8)
    ax.axvline(0, color="#C4CDD5", linewidth=0.8)
    ax.add_patch(Circle((0, 0), 0.10, fill=False, color="#9AA9B8", linestyle=":", linewidth=1.25))
    ax.annotate("0.10 m", (0.10, 0), xytext=(4, 4), textcoords="offset points",
                color="#62768A", fontsize=8)
    ax.scatter(0, 0, marker="+", s=96, linewidths=1.5, color="#202C39", zorder=5)
    ax.set(
        xlim=(-0.20, 0.20), ylim=(-0.20, 0.20),
        xticks=np.arange(-0.2, 0.21, 0.1), yticks=np.arange(-0.2, 0.21, 0.1),
        xlabel="Target-relative X error (m)", ylabel="Target-relative Y error (m)",
    )
    ax.set_aspect("equal")
    ax.grid(True, color="#DDE3E8", linewidth=0.7, alpha=0.7)

    zoom = ax.inset_axes([0.66, 0.62, 0.42, 0.42])
    for radius in (1, 2.5):
        zoom.add_patch(Circle((0, 0), radius, fill=False, color="#92A5B8",
                              linestyle=":", linewidth=0.85))
    zoom.axhline(0, color="#C4CDD5", linewidth=0.6)
    zoom.axvline(0, color="#C4CDD5", linewidth=0.6)
    zoom.scatter(0, 0, marker="+", s=38, linewidths=0.9, color="#202C39", zorder=5)
    zoom.set(xlim=(-3.1, 3.1), ylim=(-1.5, 4.7), xticks=[-3, 0, 3], yticks=[-1, 0, 2, 4])
    zoom.set_xlabel("cm", fontsize=7, labelpad=0)
    zoom.tick_params(labelsize=7, length=2, pad=2)
    zoom.set_aspect("equal")
    for spine in zoom.spines.values():
        spine.set_visible(True)
        spine.set_color("#ADB9C5")
        spine.set_linewidth(0.6)

    for zorder, controller in enumerate(LABELS, start=3):
        data = points.loc[points["controller"].eq(controller)]
        error = data["radial_error_m"].to_numpy()
        stats = f"n={len(data)}   P95={np.percentile(error, 95):.3f} m   RMS={np.sqrt(np.mean(error**2)):.3f} m"
        style = {
            "marker": MARKERS[controller],
            "facecolors": "none" if MARKERS[controller] == "o" else COLORS[controller],
            "edgecolors": COLORS[controller],
            "alpha": 0.75,
            "zorder": zorder,
        }
        ax.scatter(data["dx_m"], data["dy_m"], s=27, linewidths=0.9,
                   label=f"{controller}\n{stats}", **style)
        zoom_style = {**style, "alpha": 0.42 if MARKERS[controller] == "o" else 0.85}
        zoom.scatter(100 * data["dx_m"], 100 * data["dy_m"], s=17, linewidths=0.55, **zoom_style)

    ax.legend(loc="lower left", fontsize=8, framealpha=0.95, edgecolor="#D7DEE5")


def save_figure(fig, filename, output_dir=OUT):
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{filename}.png", dpi=240, bbox_inches="tight")
    fig.savefig(output_dir / f"{filename}.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot the landing error and distribution.")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    args = parser.parse_args()
    points = load_points()
    fig, (target_ax, box_ax) = plt.subplots(1, 2, figsize=(10.4, 5.9), layout="constrained")
    draw_target_plot(target_ax, points)
    draw_boxplot(box_ax, points)
    target_ax.set_box_aspect(1)
    box_ax.set_box_aspect(1)
    save_figure(fig, "landing_error_and_distribution", args.output_dir)


if __name__ == "__main__":
    main()
