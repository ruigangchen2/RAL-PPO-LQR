"""Render the supplied V41 hardware jump log with the Isaac hopper geometry."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, patheffects
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
LOG_DIR = ROOT / "data" / "jump" / "logs"
import jump_analysis
from hopper_model_geometry import HopperModelGeometry, load_hopper_model_geometry
HOPPER_MODEL_DIR = ROOT / "data" / "jump" / "model"
from usd_hopper_geometry import UsdHopperGeometry, load_usd_hopper


FLIGHT_CSV = LOG_DIR / "ppo_flight_20261108_112722_414905600.csv.gz"
COMMAND_CSV = LOG_DIR / "ppo_commands_20261108_112722_414905600.csv.gz"


def rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def draw_hopper(
    axis,
    model: HopperModelGeometry | UsdHopperGeometry,
    position: np.ndarray,
    rotation: np.ndarray,
    joint_position_m: float,
    alpha: float = 0.82,
) -> None:
    world_parts = []
    face_colors = []
    for local_triangles, part_color in model.local_mesh_parts(joint_position_m):
        world_parts.append(position + local_triangles @ rotation.T)
        face_colors.extend([part_color] * len(local_triangles))
    axis.add_collection3d(
        Poly3DCollection(
            np.concatenate(world_parts),
            facecolors=face_colors,
            edgecolors="none",
            alpha=alpha,
            rasterized=True,
        )
    )


def load_run() -> tuple[pd.DataFrame, pd.DataFrame, HopperModelGeometry]:
    flight = pd.read_csv(FLIGHT_CSV)
    commands = pd.read_csv(COMMAND_CSV)
    hops = jump_analysis.segment_hops(flight, commands)
    return flight, hops, load_hopper_model_geometry(HOPPER_MODEL_DIR)


def load_display_model() -> UsdHopperGeometry:
    with np.load(ROOT / "data" / "jump" / "display_model" / "meshes.npz") as meshes:
        parts = tuple((meshes[f"mesh_{i}"], tuple(color), on_leg)
                      for i, (color, on_leg) in enumerate(zip(meshes["colors"], meshes["on_leg"])))
        return UsdHopperGeometry(parts, meshes["foot_at_rest"])


def foot_positions(frame: pd.DataFrame, model: HopperModelGeometry) -> np.ndarray:
    body_positions = frame[["fused_x", "fused_y", "fused_z"]].to_numpy(dtype=float)
    feet = np.empty_like(body_positions)
    for index, row in enumerate(frame.itertuples(index=False)):
        rotation = rotation_matrix(row.roll, row.pitch, row.yaw)
        feet[index] = body_positions[index] + rotation @ model.foot_center_local(
            float(row.spring_position)
        )
    return feet


def landing_foot_positions(
    flight: pd.DataFrame,
    hops: pd.DataFrame,
    model: HopperModelGeometry,
) -> np.ndarray:
    landing_rows = []
    for hop in hops.itertuples(index=False):
        landing_index = (flight["monotonic"] - hop.landing_time_s).abs().idxmin()
        landing_rows.append(flight.loc[landing_index])
    return foot_positions(pd.DataFrame(landing_rows), model)


def incoming_descent(
    flight: pd.DataFrame, hop: pd.DataFrame, model: HopperModelGeometry,
) -> tuple[pd.DataFrame, np.ndarray]:
    segment = next(jump_analysis.completed_segments(flight, hop))
    feet = foot_positions(segment, model)
    apex_index = feet[:, 2].argmax()
    descent = feet[apex_index:].copy()
    times = segment["monotonic"].to_numpy()[apex_index:]
    phase = (times - times[0]) / (times[-1] - times[0])
    # The ground in the diagram is Z=0, so taper the foot-center offset at contact.
    descent[:, 2] -= descent[-1, 2] * phase
    return segment.iloc[apex_index:], descent


def draw_hopper_at_foot(
    axis, model, sample: pd.Series, foot: np.ndarray, alpha: float,
    *, tangent: np.ndarray | None = None,
) -> np.ndarray:
    roll, pitch, yaw = sample[["roll", "pitch", "yaw"]].to_numpy(dtype=float)
    joint = float(sample["spring_position"])
    if tangent is not None:
        # Express the upward tangent in the yaw-aligned frame, keeping the logged yaw.
        direction = tangent / np.linalg.norm(tangent)
        local_direction = rotation_matrix(0.0, 0.0, -yaw) @ direction
        roll = -np.arcsin(np.clip(local_direction[1], -1.0, 1.0))
        pitch = np.arctan2(local_direction[0], local_direction[2])
    rotation = rotation_matrix(roll, pitch, yaw)
    position = foot - rotation @ model.foot_center_local(joint)
    draw_hopper(axis, model, position, rotation, joint, alpha=alpha)
    return position


def parabolic_display_arc(start: np.ndarray, apex: np.ndarray, finish: np.ndarray) -> np.ndarray:
    direction = finish[:2] - start[:2]
    direction /= np.linalg.norm(direction)
    u = np.linspace(0.0, 1.0, 65)[:, None]
    branches = []
    for endpoint in (start, finish):
        control = apex.copy()
        # A shared horizontal tangent joins the rising and falling arcs at the model's foot.
        control[:2] += 0.54 * np.dot(endpoint[:2] - apex[:2], direction) * direction
        branches.append((1 - u)**2 * apex + 2 * u * (1 - u) * control + u**2 * endpoint)
    return np.vstack((branches[0][::-1], branches[1][1:]))


def near_vertical_display_arc(foot_trajectory: np.ndarray) -> np.ndarray:
    display_arc = foot_trajectory.copy()
    chord = np.linspace(foot_trajectory[0, :2], foot_trajectory[-1, :2], len(foot_trajectory))
    # Match the apparent width of hop 6 while retaining the original sideways motion.
    display_arc[:, :2] = chord + 0.38 * (foot_trajectory[:, :2] - chord)
    return display_arc


def draw_wooden_step(axis, x: float, y: float, surface_z: float, *, open_base: bool) -> None:
    x0, x1 = x - 0.14, x + 0.14
    y0, y1 = y - 0.10, y + 0.10
    if open_base:
        board = 0.017
        underside = surface_z - board
        # Extrude an open-bottom profile so each outer side is a continuous face.
        profile = [
            (x0, 0.0), (x0 + board, 0.0), (x0 + board, underside),
            (x1 - board, underside), (x1 - board, 0.0), (x1, 0.0),
            (x1, surface_z), (x0, surface_z),
        ]
        side_colors = ["#a47853", "#ca9f70", "#a47853", "#bb9067",
                       "#a47853", "#ca9f70", "#dfbd91", "#bb9067"]
    else:
        profile = [(x0, 0.0), (x1, 0.0), (x1, surface_z), (x0, surface_z)]
        side_colors = ["#a47853", "#ca9f70", "#dfbd91", "#bb9067"]
    near = [(vx, y0, vz) for vx, vz in profile]
    far = [(vx, y1, vz) for vx, vz in profile]
    faces = [near, far]
    for i in range(len(profile)):
        j = (i + 1) % len(profile)
        faces.append([near[i], near[j], far[j], far[i]])
    face_colors = ["#b98a5c", "#b98a5c", *side_colors]
    axis.add_collection3d(
        Poly3DCollection(faces, facecolors=face_colors, edgecolors="#926b49", linewidths=0.45)
    )


def draw_step_height(axis, x: float, y: float, height: float) -> None:
    dimension_x, dimension_y = x + 0.14, y + 0.145
    color = "#78350f"
    half_height = height / 2
    axis.quiver(
        [dimension_x, dimension_x], [dimension_y, dimension_y], [half_height, half_height],
        [0, 0], [0, 0], [-half_height, half_height], color=color, linewidth=1.1,
        arrow_length_ratio=0.012 / half_height, zorder=6,
    )
    for z in (0.0, height):
        axis.plot([dimension_x, dimension_x], [y + 0.105, y + 0.157], [z, z],
                  color=color, linewidth=0.7, zorder=6)
    axis.text(dimension_x, y + 0.168, half_height, f"{height * 100:.0f} cm",
              color=color, fontsize=8, ha="left", va="center")


def render(
    flight: pd.DataFrame,
    hops: pd.DataFrame,
    model: HopperModelGeometry,
    output_dir: Path,
    focused: bool = False,
    display_model: HopperModelGeometry | UsdHopperGeometry | None = None,
    entry_descent: tuple[pd.DataFrame, np.ndarray] | None = None,
) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    first_hop, last_hop = int(hops["hop"].iloc[0]), int(hops["hop"].iloc[-1])
    obstacle_section = focused and first_hop == 7 and last_hop in (10, 11)
    four_pose_section = obstacle_section and last_hop == 10

    figure = plt.figure(figsize=(12.0, 8.0), dpi=220, facecolor="white")
    axis = figure.add_axes(
        (0.03, 0.06, 0.94 if four_pose_section else 0.86, 0.86),
        projection="3d", computed_zorder=not focused,
    )

    wooden_heights = {7: 0.05, 8: 0.05, 9: 0.15} if focused else {}
    centerline_x = hops.loc[hops["hop"].isin(wooden_heights), "target_x_m"].mean() if obstacle_section else None
    display_model = model if display_model is None else display_model
    hop_norm = colors.Normalize(vmin=first_hop, vmax=max(first_hop + 1, last_hop))
    color_map = plt.colormaps["viridis"]
    if four_pose_section:
        color_map = colors.ListedColormap(["#626870"])
    elif obstacle_section:
        color_map = colors.ListedColormap(color_map(np.linspace(1 / 6, (last_hop - 6) / 6, 256)))
    segments = list(jump_analysis.completed_segments(flight, hops))
    foot_segments = [foot_positions(segment, model) for segment in segments]
    time_origin = float(hops["takeoff_time_s"].iloc[0])
    if four_pose_section:
        for feet in foot_segments:
            feet[:, 0] = centerline_x
    start = foot_segments[0][0]
    if entry_descent is not None:
        descent_samples, descent_feet = entry_descent
        if four_pose_section:
            descent_feet = descent_feet.copy()
            descent_feet[:, 0] = centerline_x
        start = descent_feet[-1]
        if not four_pose_section:
            axis.plot(*descent_feet.T, color="#687b9c", linestyle="--", linewidth=2.2,
                      label="Incoming descent")
        times = descent_samples["monotonic"].to_numpy()
        descent_phases = () if four_pose_section else (0.18, 0.70)
        for phase in descent_phases:
            sample_time = times[0] + phase * (times[-1] - times[0])
            index = int(np.abs(times - sample_time).argmin())
            sample = descent_samples.iloc[index]
            position = draw_hopper_at_foot(axis, display_model, sample, descent_feet[index], 0.58)
            label_z = position[2] + (0.035 if phase < 0.5 else -0.022)
            label_y = position[1] - (0.13 if phase < 0.5 else 0.16)
            axis.text(position[0], label_y, label_z,
                      f"{sample.monotonic - time_origin:.2f} s", ha="right", fontsize=7.5,
                      color="#465778", path_effects=[patheffects.withStroke(linewidth=1.6, foreground="white")])
    translation_hops = hops[hops["type"].eq("translation")]
    for hop, segment, foot_trajectory in zip(hops.itertuples(index=False), segments, foot_segments):
        apex_index = segment["fused_z"].argmax()
        display_arc = foot_trajectory
        fitted_arc = focused and 7 <= hop.hop <= 11
        if fitted_arc:
            ghost_foot = foot_trajectory[apex_index]
            arc_start = start if hop.hop == first_hop else foot_trajectory[0]
            display_arc = parabolic_display_arc(arc_start, ghost_foot, foot_trajectory[-1])
        elif focused and hop.hop == 12:
            display_arc = near_vertical_display_arc(foot_trajectory)
        axis.plot(
            display_arc[:, 0],
            display_arc[:, 1],
            display_arc[:, 2],
            color=color_map(hop_norm(hop.hop)),
            linewidth=2.7,
            alpha=0.94,
        )
        axis.plot(
            foot_trajectory[:, 0],
            foot_trajectory[:, 1],
            np.full(len(foot_trajectory), 0.02),
            color="#9aa3ab",
            linewidth=0.8,
            alpha=0.18,
        )

        if not focused and hop.type != "translation":
            continue
        apex_foot = foot_trajectory[apex_index]
        if focused and hop.hop == 12:
            apex_foot = display_arc[display_arc[:, 2].argmax()]
        ghosts = [(apex_index, apex_foot, None)]
        sample_times = []
        times = segment["monotonic"].to_numpy()
        if four_pose_section:
            ghosts = []
            apex_time = times[apex_index]
            sample_times = [
                times[0] + 0.24 * (apex_time - times[0]),
                times[-1] - 0.24 * (times[-1] - apex_time),
            ]
        elif focused and 6 <= hop.hop <= 12:
            # Use the descent for hop 6 to separate its extra pose from hop 7's takeoff.
            phase = 0.90 if hop.hop == 6 else 0.18
            sample_times = [times[0] + phase * (times[-1] - times[0])]
        for sample_time in sample_times:
            sample_index = int(np.abs(times - sample_time).argmin())
            tangent = None
            if fitted_arc:
                middle = len(display_arc) // 2
                branch = display_arc[:middle + 1] if sample_index < apex_index else display_arc[middle:][::-1]
                height = np.clip(foot_trajectory[sample_index, 2], branch[0, 2], branch[-1, 2])
                x = np.interp(height, branch[:, 2], branch[:, 0])
                y = np.interp(height, branch[:, 2], branch[:, 1])
                sample_foot = np.array((x, y, height))
                if four_pose_section:
                    # Each branch is ordered from its base to the apex.
                    upper = np.clip(np.searchsorted(branch[:, 2], height), 1, len(branch) - 1)
                    tangent = branch[upper] - branch[upper - 1]
            else:
                sample_foot = display_arc[sample_index]
            ghosts.append((sample_index, sample_foot, tangent))

        for sample_index, displayed_foot, tangent in ghosts:
            sample = segment.iloc[sample_index]
            at_apex = sample_index == apex_index
            alpha = 0.82 if at_apex or four_pose_section else 0.58
            position = draw_hopper_at_foot(axis, display_model, sample, displayed_foot, alpha, tangent=tangent)
            label = f"{sample.monotonic - time_origin:.2f} s" if focused else str(hop.hop)
            label_y = position[1]
            label_z = position[2] + (0.09 if at_apex else 0.015)
            alignment = "center"
            if four_pose_section:
                label_z += 0.06
            elif not at_apex:
                right_side = sample_index > apex_index or hop.hop == 12
                label_y += 0.12 if right_side else -0.12
                alignment = "left" if right_side else "right"
            axis.text(
                position[0],
                label_y,
                label_z,
                label,
                fontsize=7.5,
                fontweight="bold" if at_apex else "normal",
                color="#1f2933",
                ha=alignment,
                path_effects=[] if at_apex else [patheffects.withStroke(linewidth=1.6, foreground="white")],
            )

    landing_feet = landing_foot_positions(flight, hops, model)
    if four_pose_section:
        landing_feet[:, 0] = centerline_x
    target_xy = hops[["target_x_m", "target_y_m"]].to_numpy(dtype=float)
    changed_targets = np.r_[
        True,
        np.hypot(np.diff(target_xy[:, 0]), np.diff(target_xy[:, 1])) > 0.25,
    ]
    targets = target_xy[changed_targets]
    target_heights = landing_feet[changed_targets, 2]
    target_hops = hops.loc[changed_targets, "hop"].to_numpy()
    if four_pose_section:
        # Retain the controller's world XY at each takeoff; the route ends on the ground.
        target_heights[target_hops == last_hop] = 0.0
    elif obstacle_section:
        obstacle_mask = np.isin(target_hops, tuple(wooden_heights))
        targets[obstacle_mask, 0] = centerline_x
        targets = np.vstack(((centerline_x, start[1]), targets))
        target_heights = np.r_[0.0, target_heights]
        target_hops = np.r_[first_hop - 1, target_hops]
    platform_half_size = 0.11
    for index, (target_hop, (target_x, target_y), target_z) in enumerate(
        zip(target_hops, targets, target_heights)
    ):
        if target_hop in wooden_heights:
            surface_z = wooden_heights[target_hop]
            step_x = centerline_x if four_pose_section else target_x
            draw_wooden_step(axis, step_x, target_y, surface_z, open_base=obstacle_section or target_hop == 9)
            target_heights[index] = surface_z
            if four_pose_section:
                draw_step_height(axis, step_x, target_y, surface_z)
            else:
                axis.text(
                    step_x, target_y + 0.08, surface_z + 0.072,
                    f"{surface_z * 100:.0f} cm", color="#92400e", fontsize=8, ha="left",
                )
            continue
        if four_pose_section:
            continue
        platform = np.array(
            [
                (target_x - platform_half_size, target_y - platform_half_size, target_z),
                (target_x + platform_half_size, target_y - platform_half_size, target_z),
                (target_x + platform_half_size, target_y + platform_half_size, target_z),
                (target_x - platform_half_size, target_y + platform_half_size, target_z),
            ]
        )
        axis.add_collection3d(
            Poly3DCollection(
                [platform],
                facecolor="#f3f4f6",
                edgecolor="#d97706",
                linewidth=1.1,
                alpha=0.68,
            )
        )
        axis.plot(
            [target_x, target_x],
            [target_y, target_y],
            [0.0, target_z],
            color="#9ca3af",
            linestyle=":",
            linewidth=1.0,
            alpha=0.65,
        )
        if target_z > 0.10:
            axis.text(
                target_x,
                target_y,
                target_z + (0.09 if focused else 0.035),
                f"{target_z:.2f} m",
                fontsize=8.0 if focused else 7.0,
                color="#92400e",
                ha="center",
            )
    if not four_pose_section:
        axis.plot(
            targets[:, 0],
            targets[:, 1],
            target_heights,
            color="#d97706",
            linestyle="--",
            linewidth=2.0,
            marker="s",
            markersize=4.5,
            markerfacecolor="white",
            label="Target sequence",
        )
    if four_pose_section:
        angle = np.linspace(0.0, 2.0 * np.pi, 129)
        radius = 0.05
        step_mask = np.isin(target_hops, tuple(wooden_heights))
        step_targets = np.column_stack((targets[step_mask], target_heights[step_mask]))
        for i, (x, y, z) in enumerate(step_targets):
            axis.plot(
                x + radius * np.cos(angle), y + radius * np.sin(angle),
                zs=z, color="#334155", linewidth=1.5, zorder=3,
                label="5 cm radius" if i == 0 else "_nolegend_",
            )
        axis.scatter(
            *step_targets.T,
            marker="x", s=48, color="#78350f", linewidths=1.6, depthshade=False,
            path_effects=[patheffects.withStroke(linewidth=3.0, foreground="white")],
            label="Commanded landing targets (XY)", zorder=6,
        )
    axis.scatter(
        landing_feet[:, 0],
        landing_feet[:, 1],
        landing_feet[:, 2],
        c=hops["hop"],
        cmap=color_map,
        norm=hop_norm,
        s=20,
        depthshade=False,
        label="Landing points",
        zorder=4,
    )

    axis.scatter(
        [start[0]],
        [start[1]],
        [start[2]],
        marker="o",
        s=75,
        facecolor="white",
        edgecolor="#155e75",
        linewidth=2.2,
        depthshade=False,
        label="First ground contact" if entry_descent is not None else "Start",
        zorder=5,
    )
    finish = foot_segments[-1][-1]
    axis.scatter(
        [finish[0]],
        [finish[1]],
        [finish[2]],
        marker="^" if four_pose_section else "s",
        s=72,
        facecolor="white",
        edgecolor="#b45309",
        linewidth=2.2,
        depthshade=False,
        label="Finish",
        zorder=5,
    )

    if focused:
        xy = np.vstack([*(segment[:, :2] for segment in foot_segments), targets])
        center_x = 0.5 * (xy[:, 0].min() + xy[:, 0].max())
        half_x = max(0.32, 0.5 * np.ptp(xy[:, 0]) + 0.16)
        x_limits = (center_x - half_x, center_x + half_x)
        y_limits = (xy[:, 1].min() - 0.16, xy[:, 1].max() + 0.16)
        axis.set_proj_type("ortho")
        axis.xaxis.set_major_locator(MaxNLocator(nbins=3))
    else:
        xy = flight.loc[flight["mode"].eq("JUMP"), ["fused_x", "fused_y"]]
        x_limits = (xy["fused_x"].min() - 0.16, xy["fused_x"].max() + 0.16)
        y_limits = (xy["fused_y"].min() - 0.16, xy["fused_y"].max() + 0.16)
    z_limits = (0.0, 1.24)
    axis.set_xlim(*x_limits)
    axis.set_ylim(*y_limits)
    axis.set_zlim(*z_limits)
    axis.set_box_aspect(
        (
            x_limits[1] - x_limits[0],
            y_limits[1] - y_limits[0],
            z_limits[1] - z_limits[0],
        ),
        zoom=1.12 if focused else 0.90,
    )
    axis.view_init(elev=25, azim=-20 if focused else -54)
    if four_pose_section:
        y_ticks = np.arange(-0.50, 1.51, 0.25)
        axis.set_xticks([2.0, 2.25, 2.5], labels=["−0.25", "0", "0.25"])
        axis.set_yticks(y_ticks, labels=[f"{y + 0.50:g}" for y in y_ticks])
        axis.set_xlabel("Relative X position (m)", labelpad=10)
        axis.set_ylabel("Relative Y position (m)", labelpad=10)
    else:
        axis.set_xlabel("World X (m)", labelpad=10)
        axis.set_ylabel("World Y (m)", labelpad=10)
    axis.set_zlabel("Height (m)", labelpad=8)
    axis.grid(True, alpha=0.20)
    axis.legend(loc="upper left", bbox_to_anchor=(0.00, 0.98), frameon=False)

    if not four_pose_section:
        subtitle = f"{len(hops)} completed hops | {len(translation_hops)} translation hops"
        if not focused:
            mean_error_cm = 100.0 * float(translation_hops["landing_error_m"].mean())
            mean_apex = float(translation_hops["apex_m"].mean())
            subtitle += f" | mean apex {mean_apex:.3f} m | mean landing error {mean_error_cm:.2f} cm"
        height_label = "logged foot-center height at landing" if focused else "foot contact height"
        subtitle += f" | {height_label} {landing_feet[:, 2].min():.2f}–{landing_feet[:, 2].max():.2f} m"
        title = "V41-600 Hardware 3D Jump Trajectory"
        if focused:
            title += f" · Hops {first_hop}–{last_hop}"
        figure.suptitle(title, fontsize=20, fontweight="bold", y=0.97)
        figure.text(0.50, 0.925, subtitle, ha="center", fontsize=10.5, color="#4b5563")

        colorbar_axis = figure.add_axes((0.90, 0.24, 0.018, 0.48))
        colorbar = figure.colorbar(
            ScalarMappable(norm=hop_norm, cmap=color_map),
            cax=colorbar_axis,
        )
        colorbar.set_label("Hop index")
        if focused:
            colorbar.set_ticks(hops["hop"])

    filename = "hardware_3d_jump_trajectory"
    if focused:
        filename += f"_hops_{first_hop:02d}_{last_hop:02d}"
    png_path = output_dir / f"{filename}.png"
    pdf_path = png_path.with_suffix(".pdf")
    figure.savefig(png_path, dpi=220)
    figure.savefig(pdf_path, dpi=220)
    plt.close(figure)
    return png_path, pdf_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    parser.add_argument("--hops", type=int, nargs=2, default=(7, 10), metavar=("FIRST", "LAST"))
    parser.add_argument("--model-usd", type=Path)
    args = parser.parse_args()
    flight, hops, model = load_run()
    entry_descent = None
    if args.hops is not None:
        first, last = args.hops
        if (first, last) == (7, 10):
            entry_descent = incoming_descent(flight, hops[hops["hop"].eq(6)], model)
        hops = hops[hops["hop"].between(first, last)]
        if hops.empty or first != hops["hop"].iloc[0] or last != hops["hop"].iloc[-1]:
            parser.error("--hops must specify an ascending range of recorded hops")
    translation_hops = hops[hops["type"].eq("translation")]
    if args.model_usd:
        display_model = load_usd_hopper(args.model_usd)
    else:
        display_model = load_display_model()
    parts = display_model.local_mesh_parts(0.0)
    triangle_count = sum(len(triangles) for triangles, _ in parts)
    png_path, pdf_path = render(
        flight, hops, model, args.output_dir, focused=args.hops is not None,
        display_model=display_model, entry_descent=entry_descent,
    )
    print(f"{len(hops)} complete hops")
    print(f"{len(translation_hops)} translation hops")
    print(f"{len(parts)} model parts")
    print(f"{triangle_count} triangles")
    landing_feet = landing_foot_positions(flight, hops, model)
    print(
        f"foot contact height {landing_feet[:, 2].min():.3f}-"
        f"{landing_feet[:, 2].max():.3f} m"
    )
    print(png_path)
    print(pdf_path)


if __name__ == "__main__":
    main()
