import argparse
from importlib import import_module
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "shared_v41_square_run"
HARDWARE = HERE.parent / "Editable_Hardware_Figures_20261125"
sys.path[:0] = [str(HARDWARE), str(SHARED)]

import analyze_square_ab as analysis
from matplotlib import pyplot as plt
from plot_square_turn_dynamics import create_split_figure_layouts, plot_square_route

trajectory = import_module("03_jump_trajectory")


def plot_square_route_3d(flight, hops):
    model = trajectory.load_hopper_model_geometry(trajectory.HOPPER_MODEL_DIR)
    display_model = trajectory.load_display_model()
    figure = plt.figure(figsize=(10.0, 8.5))
    axis = figure.add_subplot(projection="3d", computed_zorder=False)
    figure.subplots_adjust(left=0.02, right=0.97, bottom=0.03, top=0.98)

    targets = analysis.target_path(hops)[["target_x_m", "target_y_m"]].to_numpy()
    axis.plot(*targets.T, zs=0.0, color="#b45c17", linestyle="--",
              linewidth=1.35, label="Target route", zorder=2)
    direction = np.diff(targets, axis=0)
    unit = direction / np.linalg.norm(direction, axis=1, keepdims=True)
    corners = np.r_[0, np.flatnonzero(np.sum(unit[:-1] * unit[1:], axis=1) < 0.999) + 1, len(targets) - 1]
    center = targets[corners[:-1]].mean(axis=0)
    for start, end in zip(targets[corners[:-1]], targets[corners[1:]]):
        delta = end - start
        inward = center - (start + end) / 2
        origin = start + 0.36 * delta + 0.15 * inward / np.linalg.norm(inward)
        axis.quiver(*origin, 0, *(0.28 * delta), 0, color="#b45c17", linewidth=1.7,
                    arrow_length_ratio=0.23, zorder=3)

    angle = np.linspace(0, 2 * np.pi, 129)
    circle = 0.05 * np.column_stack((np.cos(angle), np.sin(angle)))
    segments = list(analysis.completed_segments(flight, hops))
    foot_paths = [trajectory.foot_positions(segment, model) for segment in segments]
    for i, (hop, segment, feet) in enumerate(zip(hops.itertuples(), segments, foot_paths)):
        axis.plot(*feet.T, color="#606871", linewidth=1.6, alpha=0.87,
                  label="Foot trajectory" if i == 0 else None, zorder=3)
        landing = feet[-1]
        axis.plot(*(landing[:2] + circle).T, zs=landing[2], color="#1e536a", linewidth=1.25,
                  label="Landing circle (5 cm radius)" if i == 0 else None, zorder=4)
        if hop.type == "translation":
            apex = int(segment["fused_z"].argmax())
            trajectory.draw_hopper_at_foot(axis, display_model, segment.iloc[apex], feet[apex], 0.82)

    all_xy = np.vstack([targets, *(feet[:, :2] for feet in foot_paths)])
    lower = all_xy.min(axis=0) - 0.15
    upper = all_xy.max(axis=0) + 0.15
    height = max(float(segment["fused_z"].max()) for segment in segments) + 0.11
    axis.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), zlim=(0, height),
             xlabel="World X (m)", ylabel="World Y (m)", zlabel="Height (m)")
    axis.set_box_aspect((*tuple(upper - lower), height), zoom=1.10)
    axis.set_proj_type("ortho")
    axis.view_init(elev=32, azim=-123)
    axis.text2D(0.96, 0.93, f"{len(hops)} jumps", transform=axis.transAxes,
                ha="right", va="top", fontsize=10, color="#334155")
    axis.legend(loc="upper left", bbox_to_anchor=(0.02, 0.96), frameon=False, fontsize=9)
    return figure


def main():
    parser = argparse.ArgumentParser(description="Export the square route as PNG and PDF.")
    parser.add_argument("--3d", dest="three_dimensional", action="store_true",
                        help="Render the 3D trajectory instead of the default XY view.")
    parser.add_argument("--output", type=Path,
                        default=HERE.parent / "reproduced_figures" / "06_square_route_hardware_trajectory",
                        help="Output base path without extension.")
    args = parser.parse_args()
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.unicode_minus": False,
        "axes.grid": True, "grid.alpha": 0.20, "font.size": 10.0,
    })
    _, flight, commands, _ = analysis.load_run(analysis.RUNS["square"]["id"])
    hops = analysis.segment_hops(flight, commands)
    if args.three_dimensional:
        figure = plot_square_route_3d(flight, hops)
    else:
        figure, axis, dynamics, _, _ = create_split_figure_layouts()
        plt.close(dynamics)
        plot_square_route(axis, figure, flight, hops.loc[hops["hop"].le(21)], show_hop_index=False)
    for extension in (".png", ".pdf"):
        figure.savefig(output.with_suffix(extension), dpi=220, bbox_inches="tight")
    plt.close(figure)


if __name__ == "__main__":
    main()
