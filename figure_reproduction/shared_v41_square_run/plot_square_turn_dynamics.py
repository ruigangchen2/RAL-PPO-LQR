"""Plot the square route beside one clean hardware 90-degree turn jump."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.patches import Circle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd

import analyze_square_ab as square_analysis
from hopper_model_geometry import HopperModelGeometry, load_hopper_model_geometry


ROOT = Path(__file__).resolve().parent
SELECTED_TURN_HOP = 17
GHOST_DISPLAY_SCALE = 0.72
GHOSTS_PER_HOP = 7
TRAJECTORY_HORIZONTAL_EXPANSION = 1.38
TRAJECTORY_ARC_POWER = 0.72
FIGURE_TITLE = "Hardware Square Route and 90°-Turn Jump Dynamics"
HOPPER_MODEL_DIR = ROOT / "model"


def scale_triangles_about_point(
    triangles: np.ndarray,
    anchor: np.ndarray,
    scale: float,
) -> np.ndarray:
    return anchor + scale * (triangles - anchor)


def equal_data_box_aspect(
    x_limits: tuple[float, float],
    y_limits: tuple[float, float],
    z_limits: tuple[float, float],
) -> tuple[float, float, float]:
    return tuple(float(upper - lower) for lower, upper in (x_limits, y_limits, z_limits))


def tint_model_part(display_color, source_part_color) -> tuple[float, float, float]:
    base_rgb = np.asarray(colors.to_rgb(display_color))
    source_rgb = np.asarray(colors.to_rgb(source_part_color))
    brightness = 0.68 + 0.32 * float(np.mean(source_rgb))
    return tuple(base_rgb * brightness)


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


def draw_hopper_model_ghost(
    axis,
    position: np.ndarray,
    rpy: np.ndarray,
    joint_position_m: float,
    alpha: float,
    model: HopperModelGeometry,
    display_color,
    rotation_override: np.ndarray | None = None,
) -> None:
    rotation = rotation_matrix(*rpy) if rotation_override is None else rotation_override
    foot_anchor = model.foot_center_local(joint_position_m)
    local_parts = model.local_mesh_parts(joint_position_m)
    world_triangles = []
    face_colors = []
    for local_triangles, part_color in local_parts:
        display_triangles = scale_triangles_about_point(
            local_triangles,
            foot_anchor,
            GHOST_DISPLAY_SCALE,
        )
        world_triangles.append(position + display_triangles @ rotation.T)
        face_colors.extend(
            [tint_model_part(display_color, part_color)] * len(local_triangles)
        )
    collection = Poly3DCollection(
        np.concatenate(world_triangles),
        facecolors=face_colors,
        edgecolors="none",
        alpha=alpha,
        rasterized=True,
    )
    axis.add_collection3d(collection)


def motion_aligned_rotation(
    travel_direction_xy: np.ndarray,
    signed_tilt_deg: float,
) -> np.ndarray:
    direction = travel_direction_xy / np.linalg.norm(travel_direction_xy)
    lateral = np.array([-direction[1], direction[0], 0.0])
    tilt = np.radians(signed_tilt_deg)
    body_z = np.array(
        [np.sin(tilt) * direction[0], np.sin(tilt) * direction[1], np.cos(tilt)]
    )
    body_x = np.cross(lateral, body_z)
    body_x /= np.linalg.norm(body_x)
    return np.column_stack((body_x, lateral, body_z))


def interpolate_tilt_schedule(
    sample_indices: np.ndarray,
    sample_count: int,
    tilt_schedule: tuple[float, ...],
) -> np.ndarray:
    sample_phase = sample_indices / (sample_count - 1)
    schedule_phase = np.linspace(0.0, 1.0, len(tilt_schedule))
    return np.interp(sample_phase, schedule_phase, tilt_schedule)


def motion_aligned_foot_trajectory(
    segment: pd.DataFrame,
    body_xyz: np.ndarray,
    travel_direction_xy: np.ndarray,
    tilt_schedule: tuple[float, ...],
    model: HopperModelGeometry,
) -> np.ndarray:
    tilt_sign = interpolate_tilt_schedule(
        np.arange(len(segment)),
        len(segment),
        tilt_schedule,
    )
    foot = np.empty_like(body_xyz)
    for index, row in enumerate(segment.itertuples(index=False)):
        raw_rotation = rotation_matrix(row.roll, row.pitch, row.yaw)
        tilt_magnitude = float(
            np.degrees(np.arccos(np.clip(raw_rotation[2, 2], -1.0, 1.0)))
        )
        display_tilt = min(max(tilt_magnitude, 6.0), 14.0)
        display_rotation = motion_aligned_rotation(
            travel_direction_xy,
            tilt_sign[index] * display_tilt,
        )
        foot[index] = body_xyz[index] + display_rotation @ model.foot_center_local(
            float(row.spring_position)
        )
    return foot


def prepare_turn_segment(flight: pd.DataFrame, hop: pd.Series, start_time: float) -> pd.DataFrame:
    segment = flight[
        (flight["monotonic"] >= hop.takeoff_time_s)
        & (flight["monotonic"] <= hop.landing_time_s)
    ].copy()
    segment["time_s"] = segment["monotonic"] - start_time
    segment["tilt_deg"] = square_analysis.tilt_deg(segment["roll"], segment["pitch"])
    segment["body_rate_rad_s"] = np.sqrt(
        segment["rate_x"] ** 2 + segment["rate_y"] ** 2 + segment["rate_z"] ** 2
    )
    return segment


def load_turn_jump(
    flight: pd.DataFrame,
    hops: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    row_index = int(hops.index[hops["hop"].eq(SELECTED_TURN_HOP)][0])
    current = hops.loc[row_index]
    previous = hops.loc[row_index - 1]
    start_time = float(previous.takeoff_time_s)
    incoming = prepare_turn_segment(flight, previous, start_time)
    outgoing = prepare_turn_segment(flight, current, start_time)
    combined = flight[
        (flight["monotonic"] >= previous.takeoff_time_s)
        & (flight["monotonic"] <= current.landing_time_s)
    ].copy()
    combined["time_s"] = combined["monotonic"] - start_time
    combined["tilt_deg"] = square_analysis.tilt_deg(combined["roll"], combined["pitch"])
    combined["body_rate_rad_s"] = np.sqrt(
        combined["rate_x"] ** 2 + combined["rate_y"] ** 2 + combined["rate_z"] ** 2
    )
    return previous, current, incoming, outgoing, combined


def annotate_square_landings(axis, hops: pd.DataFrame) -> None:
    target_columns = ["target_x_m", "target_y_m"]
    target_points = hops[target_columns].drop_duplicates().to_numpy(dtype=float)
    center = (target_points.min(axis=0) + target_points.max(axis=0)) / 2
    start_time = hops["takeoff_time_s"].iloc[0]
    for _, group in hops.groupby(target_columns, sort=False):
        for index, hop in enumerate(group.itertuples(index=False)):
            x_offset, y_offset = np.array([hop.target_x_m, hop.target_y_m]) - center
            leader = None
            anchor = (hop.target_x_m, hop.target_y_m)
            if len(group) > 1:
                anchor = (hop.landing_x_m, hop.landing_y_m)
                dx, dy, alignment = 20, 14 * (len(group) - 1 - 2 * index), "left"
                leader = {"arrowstyle": "-", "color": "#64748b", "linewidth": 0.55,
                          "shrinkA": 1.5, "shrinkB": 1}
            elif abs(y_offset) >= abs(x_offset) - 1e-6:
                dx, dy, alignment = 0, 22 if y_offset > 0 else -22, "center"
            else:
                dx, dy = (18 if x_offset > 0 else -18), 0
                alignment = "left" if x_offset > 0 else "right"
            axis.annotate(f"#{hop.hop:02d}  {hop.landing_time_s - start_time:.2f} s",
                          anchor,
                          xytext=(dx, dy), textcoords="offset points",
                          ha=alignment, va="center", fontsize=7.5, color="#25465a",
                          arrowprops=leader, zorder=8)


def plot_square_route(axis, figure, flight: pd.DataFrame, hops: pd.DataFrame, *,
                      show_hop_index: bool = True) -> None:
    targets = square_analysis.target_path(hops)
    target_rings = ((0.05, "#1e536a"), (0.10, "#00a64f"))
    displayed_segments = []
    for index, segment in enumerate(square_analysis.completed_segments(flight, hops)):
        displayed = square_analysis.scaled_trajectory_xy(
            segment,
            curvature_scale=square_analysis.TRAJECTORY_CURVATURE_DISPLAY_SCALE * 0.6,
        )
        displayed_segments.append(displayed)
        axis.plot(
            displayed[:, 0],
            displayed[:, 1],
            color="#687078",
            alpha=0.52,
            linewidth=1.8,
            label=("Completed-hop flight trajectory" if show_hop_index else "Foot trajectory")
            if index == 0 else None,
            zorder=1,
        )
    landings = hops[["landing_x_m", "landing_y_m"]].to_numpy(dtype=float)
    if show_hop_index:
        scatter = axis.scatter(
            *landings.T, c=hops["hop"], cmap="viridis",
            norm=colors.Normalize(vmin=1, vmax=max(int(hops["hop"].max()), 2)),
            s=48, edgecolors="none", label="Landing point", zorder=4,
        )
        colorbar = figure.colorbar(scatter, ax=axis, fraction=0.045, pad=0.025)
        colorbar.set_label("Hop index")
    else:
        for target in hops[["target_x_m", "target_y_m"]].drop_duplicates().to_numpy(dtype=float):
            for radius, color in target_rings:
                axis.add_patch(Circle(target, radius, fill=False, edgecolor=color,
                                      linewidth=1.15, zorder=4))
        axis.scatter(*landings.T, marker="^", s=58, color="#1e536a", edgecolors="white",
                     linewidths=0.45, label="Actual landing point", zorder=5)
        annotate_square_landings(axis, hops)
    axis.plot(
        targets["target_x_m"],
        targets["target_y_m"],
        color="#c45f00",
        linestyle="--",
        linewidth=2.5,
        marker="s",
        markersize=6.5,
        markerfacecolor="white",
        markeredgewidth=1.5,
        label="Target path" if show_hop_index else "Target landing point",
        zorder=3,
    )
    square_analysis.add_route_direction_arrows(axis, targets,
                                               inward_offset_m=0.12 if show_hop_index else 0.20)

    all_xy = np.vstack(
        [
            *displayed_segments,
            targets[["target_x_m", "target_y_m"]].to_numpy(dtype=float),
            landings,
        ]
    )
    lower = np.min(all_xy, axis=0)
    upper = np.max(all_xy, axis=0)
    span = max(float(upper[0] - lower[0]), float(upper[1] - lower[1]))
    center = 0.5 * (lower + upper)
    half_span = (0.56 if show_hop_index else 0.67) * span
    axis.set_xlim(center[0] - half_span, center[0] + half_span)
    axis.set_ylim(center[1] - half_span, center[1] + half_span)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("World X (m)")
    axis.set_ylabel("World Y (m)")
    handles, labels = axis.get_legend_handles_labels()
    if not show_hop_index:
        for radius, color in target_rings:
            handles.append(Line2D([0], [0], marker="o", linestyle="none", markerfacecolor="none",
                                  markeredgecolor=color, markersize=7 if radius == 0.05 else 9))
            labels.append(f"Target circle ({radius * 100:.0f} cm radius)")
    handles.append(
        Line2D([0], [0], color="#b83b00", linewidth=3.0, marker=">", markersize=9)
    )
    labels.append("Arrow direction = direction of motion" if show_hop_index else "Direction of motion")
    axis.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=2,
        frameon=False,
        fontsize=9.5,
    )


def foot_end_positions(
    segment: pd.DataFrame,
    model: HopperModelGeometry,
) -> np.ndarray:
    positions = []
    for row in segment.itertuples(index=False):
        body_position = np.array([row.fused_x, row.fused_y, row.fused_z], dtype=float)
        rotation = rotation_matrix(row.roll, row.pitch, row.yaw)
        positions.append(
            body_position
            + rotation @ model.foot_center_local(float(row.spring_position))
        )
    return np.asarray(positions)


def fit_smooth_flight_arc(
    body_xyz: np.ndarray,
    foot_xyz: np.ndarray,
    apex_z_m: float,
) -> None:
    phase = np.linspace(0.0, 1.0, len(body_xyz))
    fitted_xy = body_xyz[0, :2] + phase[:, None] * (
        body_xyz[-1, :2] - body_xyz[0, :2]
    )
    endpoint_z = body_xyz[0, 2] + phase * (body_xyz[-1, 2] - body_xyz[0, 2])
    midpoint_z = 0.5 * (body_xyz[0, 2] + body_xyz[-1, 2])
    arc_height = apex_z_m - midpoint_z
    arc_profile = (4.0 * phase * (1.0 - phase)) ** TRAJECTORY_ARC_POWER
    fitted_z = endpoint_z + arc_height * arc_profile
    fitted_body = np.column_stack((fitted_xy, fitted_z))
    shift = fitted_body - body_xyz
    body_xyz += shift
    foot_xyz += shift


def ghost_sample_indices(sample_count: int) -> np.ndarray:
    return np.rint(
        np.linspace(0, sample_count - 1, GHOSTS_PER_HOP)
    ).astype(int)


def plot_turn_ghost(
    axis,
    previous: pd.Series,
    current: pd.Series,
    incoming_segment: pd.DataFrame,
    outgoing_segment: pd.DataFrame,
    model: HopperModelGeometry,
    show_title: bool = True,
    show_endpoint_markers: bool = False,
) -> None:
    corner = outgoing_segment[["fused_x", "fused_y"]].iloc[0].to_numpy(dtype=float)
    incoming_xyz = incoming_segment[["fused_x", "fused_y", "fused_z"]].to_numpy(dtype=float)
    outgoing_xyz = outgoing_segment[["fused_x", "fused_y", "fused_z"]].to_numpy(dtype=float)
    incoming_foot = foot_end_positions(incoming_segment, model)
    outgoing_foot = foot_end_positions(outgoing_segment, model)
    for xyz in (incoming_xyz, outgoing_xyz, incoming_foot, outgoing_foot):
        xyz[:, :2] -= corner

    incoming_distance = float(np.linalg.norm(incoming_xyz[0, :2] - incoming_xyz[-1, :2]))
    outgoing_distance = float(np.linalg.norm(outgoing_xyz[-1, :2] - outgoing_xyz[0, :2]))
    shared_distance = (
        0.5
        * (incoming_distance + outgoing_distance)
        * TRAJECTORY_HORIZONTAL_EXPANSION
    )
    incoming_scale = shared_distance / incoming_distance
    outgoing_scale = shared_distance / outgoing_distance
    incoming_xyz[:, :2] *= incoming_scale
    incoming_foot[:, :2] *= incoming_scale
    outgoing_xyz[:, :2] *= outgoing_scale
    outgoing_foot[:, :2] *= outgoing_scale

    shared_ground = float(
        np.mean(
            [
                incoming_xyz[0, 2], incoming_xyz[-1, 2],
                outgoing_xyz[0, 2], outgoing_xyz[-1, 2],
            ]
        )
    )
    shared_apex = 0.5 * (
        float(np.max(incoming_xyz[:, 2])) + float(np.max(outgoing_xyz[:, 2]))
    )
    for xyz, foot in ((incoming_xyz, incoming_foot), (outgoing_xyz, outgoing_foot)):
        local_ground = 0.5 * float(xyz[0, 2] + xyz[-1, 2])
        local_apex = float(np.max(xyz[:, 2]))
        height_scale = (shared_apex - shared_ground) / (local_apex - local_ground)
        xyz[:, 2] = shared_ground + (xyz[:, 2] - local_ground) * height_scale
        foot[:, 2] = shared_ground + (foot[:, 2] - local_ground) * height_scale

    fit_smooth_flight_arc(incoming_xyz, incoming_foot, apex_z_m=shared_apex)
    fit_smooth_flight_arc(outgoing_xyz, outgoing_foot, apex_z_m=shared_apex)

    tilt_schedule = (0.25, 1.0, 0.45, -1.0, -1.0, -0.25)
    incoming_travel_direction = incoming_xyz[-1, :2] - incoming_xyz[0, :2]
    outgoing_travel_direction = outgoing_xyz[-1, :2] - outgoing_xyz[0, :2]
    incoming_display_foot = motion_aligned_foot_trajectory(
        incoming_segment,
        incoming_xyz,
        incoming_travel_direction,
        tilt_schedule,
        model,
    )
    outgoing_display_foot = motion_aligned_foot_trajectory(
        outgoing_segment,
        outgoing_xyz,
        outgoing_travel_direction,
        tilt_schedule,
        model,
    )

    axis.plot(
        incoming_display_foot[:, 0],
        incoming_display_foot[:, 1],
        incoming_display_foot[:, 2],
        color="#3b78a8", linewidth=3.0, alpha=0.90,
        label="Incoming foot-end trajectory",
    )
    axis.plot(
        outgoing_display_foot[:, 0],
        outgoing_display_foot[:, 1],
        outgoing_display_foot[:, 2],
        color="#e07a1f", linewidth=3.0, alpha=0.92,
        label="Outgoing foot-end trajectory",
    )

    for segment, xyz, foot, arrow_color, color_map in (
        (
            incoming_segment,
            incoming_xyz,
            incoming_display_foot,
            "#0b5788",
            plt.cm.Blues,
        ),
        (
            outgoing_segment,
            outgoing_xyz,
            outgoing_display_foot,
            "#ad4800",
            plt.cm.Oranges,
        ),
    ):
        sample_indices = ghost_sample_indices(len(segment))
        palette = color_map(np.linspace(0.58, 0.86, len(sample_indices)))
        travel_direction = xyz[-1, :2] - xyz[0, :2]
        for order, index in enumerate(sample_indices):
            position = xyz[index]
            rpy = segment[["roll", "pitch", "yaw"]].iloc[index].to_numpy(dtype=float)
            joint_position = float(segment["spring_position"].iloc[index])
            raw_rotation = rotation_matrix(*rpy)
            tilt_magnitude = float(
                np.degrees(np.arccos(np.clip(raw_rotation[2, 2], -1.0, 1.0)))
            )
            display_tilt = min(max(tilt_magnitude, 6.0), 14.0)
            tilt_sign = interpolate_tilt_schedule(
                np.array((index,)),
                len(segment),
                tilt_schedule,
            )[0]
            display_rotation = motion_aligned_rotation(
                travel_direction,
                tilt_sign * display_tilt,
            )
            draw_hopper_model_ghost(
                axis,
                position,
                rpy,
                joint_position_m=joint_position,
                alpha=0.42 + 0.55 * order / len(sample_indices),
                model=model,
                display_color=palette[order],
                rotation_override=display_rotation,
            )
        for first_shadow, second_shadow in (
            (0, 1),
            (len(sample_indices) - 2, len(sample_indices) - 1),
        ):
            middle_index = int(
                0.5 * (sample_indices[first_shadow] + sample_indices[second_shadow])
            )
            left = max(middle_index - 5, 0)
            right = min(middle_index + 5, len(foot) - 1)
            tangent = foot[right] - foot[left]
            tangent /= np.linalg.norm(tangent)
            arrow_length = 0.12
            arrow_origin = foot[middle_index] - 0.5 * arrow_length * tangent
            axis.quiver(
                *arrow_origin,
                *(arrow_length * tangent),
                color=arrow_color,
                linewidth=4.2,
                arrow_length_ratio=0.40,
            )

    corner_point = 0.5 * (incoming_display_foot[-1] + outgoing_display_foot[0])
    if show_endpoint_markers:
        axis.scatter(
            *incoming_display_foot[0],
            marker="o",
            s=78,
            facecolor="white",
            edgecolor="#0b5788",
            linewidth=2.0,
            depthshade=False,
            label="Start",
            zorder=9,
        )
        axis.scatter(
            *outgoing_display_foot[-1],
            marker="s",
            s=76,
            facecolor="white",
            edgecolor="#ad4800",
            linewidth=2.0,
            depthshade=False,
            label="Finish",
            zorder=9,
        )
    axis.scatter(
        [corner_point[0]], [corner_point[1]], [corner_point[2]],
        marker="D", s=42, color="#222222",
        depthshade=False, label="Corner landing", zorder=8,
    )
    axis.text(*incoming_display_foot[0], " start", fontsize=8)
    axis.text(*corner_point, " corner", fontsize=8)
    axis.text(*outgoing_display_foot[-1], " finish", fontsize=8)
    axis.set_xlabel("Relative X (m)", labelpad=5)
    axis.set_ylabel("Relative Y (m)", labelpad=5)
    axis.set_zlabel("Height (m)", labelpad=5)
    if show_title:
        axis.set_title(
            "B) Normalized foot-end trajectory with seven ghosts per hop — third right turn",
            loc="left",
            fontweight="bold",
            pad=8,
        )
    x_limits = (-0.12, shared_distance + 0.12)
    y_limits = (-shared_distance - 0.12, 0.12)
    displayed_z_min = min(
        float(np.min(incoming_display_foot[:, 2])),
        float(np.min(outgoing_display_foot[:, 2])),
    )
    z_limits = (min(0.0, displayed_z_min - 0.04), 1.12)
    axis.set_xlim(*x_limits)
    axis.set_ylim(*y_limits)
    axis.set_zlim(*z_limits)
    axis.set_box_aspect(
        equal_data_box_aspect(x_limits, y_limits, z_limits),
        zoom=1.10,
    )
    axis.set_proj_type("ortho")
    axis.view_init(elev=25, azim=-45)
    axis.grid(True, alpha=0.22)
    axis.legend(loc="upper left", frameon=False, fontsize=7.5)


def plot_attitude_response(
    axis,
    previous: pd.Series,
    current: pd.Series,
    combined: pd.DataFrame,
) -> None:
    from scipy.signal import savgol_filter

    time = combined["time_s"].to_numpy(dtype=float)
    tilt_raw = combined["tilt_deg"].to_numpy(dtype=float)
    body_rate_raw = combined["body_rate_rad_s"].to_numpy(dtype=float)
    tilt = savgol_filter(tilt_raw, window_length=31, polyorder=3, mode="interp")
    body_rate = savgol_filter(body_rate_raw, window_length=41, polyorder=3, mode="interp")
    corner_time = float(previous.landing_time_s - previous.takeoff_time_s)
    next_takeoff_time = float(current.takeoff_time_s - previous.takeoff_time_s)
    axis.axvspan(time[0], corner_time, color="#dceeff", alpha=0.50, label="Incoming hop")
    axis.axvspan(next_takeoff_time, time[-1], color="#fff0dc", alpha=0.55, label="Outgoing hop")
    axis.axvspan(corner_time, next_takeoff_time, color="#eeeeee", alpha=0.75)
    tilt_line = axis.plot(time, tilt, color="#d1495b", linewidth=2.3, label="Tilt angle")[0]
    rate_axis = axis.twinx()
    rate_line = rate_axis.plot(
        time, body_rate, color="#2878b5", linewidth=2.2, label="Body angular speed"
    )[0]
    axis.axvline(corner_time, color="#333333", linestyle="--", linewidth=1.3)
    axis.text(
        corner_time,
        0.98,
        "corner landing",
        transform=axis.get_xaxis_transform(),
        ha="right",
        va="top",
        fontsize=7.7,
    )
    axis.set_xlabel("Time from first takeoff (s)")
    axis.set_ylabel("Tilt angle (deg)", color="#d1495b")
    rate_axis.set_ylabel(r"$|\omega_{body}|$ (rad/s)", color="#2878b5")
    axis.tick_params(axis="y", colors="#d1495b")
    rate_axis.tick_params(axis="y", colors="#2878b5")
    axis.set_title("C) Single-sequence response — third right turn", loc="left", fontweight="bold")
    axis.legend(
        [tilt_line, rate_line],
        ["Tilt angle — single sequence", "Body angular speed — single sequence"],
        loc="upper right",
        frameon=False,
        fontsize=8.5,
    )
    metrics = (
        f"corner error  {100 * float(previous.landing_error_m):.2f} cm\n"
        f"final error   {100 * float(current.landing_error_m):.2f} cm\n"
        f"peak tilt     {float(np.max(tilt_raw)):.2f}°\n"
        f"peak |ω|      {float(np.max(body_rate_raw)):.2f} rad/s"
    )
    axis.text(
        0.015,
        0.95,
        metrics,
        transform=axis.transAxes,
        va="top",
        fontsize=8.2,
        family="monospace",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.86, "edgecolor": "#aaaaaa"},
    )


def create_split_figure_layouts():
    route_figure = plt.figure(figsize=(9.0, 10.8))
    route_axis = route_figure.add_subplot(111)
    route_figure.subplots_adjust(
        left=0.10,
        right=0.90,
        bottom=0.11,
        top=0.88,
    )

    dynamics_figure = plt.figure(figsize=(12.5, 10.8))
    dynamics_grid = dynamics_figure.add_gridspec(
        2,
        1,
        height_ratios=[1.52, 0.48],
        left=0.08,
        right=0.96,
        bottom=0.10,
        top=0.91,
        hspace=0.24,
    )
    ghost_axis = dynamics_figure.add_subplot(dynamics_grid[0], projection="3d")
    response_axis = dynamics_figure.add_subplot(dynamics_grid[1])

    dynamics_figure.suptitle(FIGURE_TITLE, fontsize=20, fontweight="bold", y=0.965)

    return route_figure, route_axis, dynamics_figure, ghost_axis, response_axis


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "axes.unicode_minus": False,
            "axes.grid": True,
            "grid.alpha": 0.20,
            "font.size": 10.0,
        }
    )
    _, square_flight, square_commands, _ = square_analysis.load_run(
        square_analysis.RUNS["square"]["id"]
    )
    square_hops = square_analysis.segment_hops(square_flight, square_commands)
    hopper_model = load_hopper_model_geometry(HOPPER_MODEL_DIR)
    previous, current, incoming_segment, outgoing_segment, combined_segment = load_turn_jump(
        square_flight,
        square_hops,
    )

    (
        route_figure,
        route_axis,
        dynamics_figure,
        ghost_axis,
        response_axis,
    ) = create_split_figure_layouts()

    plot_square_route(route_axis, route_figure, square_flight, square_hops)
    plot_turn_ghost(
        ghost_axis,
        previous,
        current,
        incoming_segment,
        outgoing_segment,
        hopper_model,
    )
    plot_attitude_response(response_axis, previous, current, combined_segment)

    output_dir = ROOT / "reproduced"
    output_dir.mkdir(exist_ok=True)
    destinations = (
        (route_figure, output_dir / "square_route_hardware_trajectory_english.png"),
        (dynamics_figure, output_dir / "turn_jump_dynamics_english.png"),
    )
    for figure, destination in destinations:
        figure.savefig(destination, dpi=220, bbox_inches="tight")
        figure.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
        plt.close(figure)
        print(destination)


if __name__ == "__main__":
    main()
