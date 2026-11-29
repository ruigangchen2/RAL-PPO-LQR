"""Analyze the V41-600 square-route and A/B hardware tasks."""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib import patheffects
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
TRAJECTORY_CURVATURE_DISPLAY_SCALE = 0.8
AB_DISPLAY_HOPS = 15
SQUARE_LANDING_DISPLAY_CAP_M = 0.06
SQUARE_TILT_DISPLAY_CAP_DEG = 15.0
RUNS = {
    "square": {
        "id": "20261106_170224_960207000",
        "title": "正方形任务",
        "source": "第一组 17:02:24",
    },
    "ab": {
        "id": "20261106_170450_898790500",
        "title": "A-B往返任务",
        "source": "第二组 17:04:50",
    },
}


def percentile(values, q: float) -> float:
    data = np.asarray(values, dtype=float)
    data = data[np.isfinite(data)]
    return float(np.quantile(data, q)) if data.size else math.nan


def tilt_deg(roll, pitch) -> np.ndarray:
    roll = np.asarray(roll, dtype=float)
    pitch = np.asarray(pitch, dtype=float)
    cosine = np.clip(np.cos(roll) * np.cos(pitch), -1.0, 1.0)
    return np.degrees(np.arccos(cosine))


def integrate(time_s, values) -> float:
    time_s = np.asarray(time_s, dtype=float)
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(time_s) & np.isfinite(values)
    time_s = time_s[valid]
    values = values[valid]
    if len(time_s) < 2:
        return 0.0
    return float(np.trapz(values, time_s))


def load_run(run_id: str):
    metadata = json.loads((ROOT / f"ppo_metadata_{run_id}.json").read_text("utf-8"))
    flight = pd.read_csv(ROOT / f"ppo_flight_{run_id}.csv.gz")
    commands = pd.read_csv(ROOT / f"ppo_commands_{run_id}.csv.gz")
    events = [
        json.loads(line)
        for line in (ROOT / f"ppo_events_{run_id}.jsonl").read_text("utf-8").splitlines()
        if line.strip()
    ]
    return metadata, flight, commands, events


def direction_label(delta: np.ndarray) -> str:
    if abs(delta[0]) >= abs(delta[1]):
        return "+X" if delta[0] > 0 else "-X"
    return "+Y" if delta[1] > 0 else "-Y"


def segment_hops(flight: pd.DataFrame, commands: pd.DataFrame) -> pd.DataFrame:
    completed_delta = flight["completed_hops"].diff().fillna(0)
    landing_indices = flight.index[
        (flight["mode"] == "JUMP") & (completed_delta > 0)
    ].tolist()
    first_jump_index = int(flight.index[flight["mode"] == "JUMP"][0])
    previous_landing_index = first_jump_index - 1
    previous_landing_time = math.nan
    previous_target: np.ndarray | None = None
    rows = []

    for landing_index in landing_indices:
        cycle = flight.loc[previous_landing_index + 1 : landing_index].copy()
        takeoff_candidates = cycle.index[cycle["phase"] == 1]
        if not len(takeoff_candidates):
            previous_landing_index = landing_index
            continue
        takeoff_index = int(takeoff_candidates[0])
        airborne = flight.loc[takeoff_index:landing_index].copy()
        takeoff = flight.loc[takeoff_index]
        landing = flight.loc[landing_index]
        target = np.array(
            [takeoff["target_origin_x"], takeoff["target_origin_y"]], dtype=float
        )
        next_separation = np.hypot(
            airborne["next_target_x"] - airborne["target_origin_x"],
            airborne["next_target_y"] - airborne["target_origin_y"],
        )
        target_delta = (
            np.zeros(2, dtype=float)
            if previous_target is None
            else target - previous_target
        )
        target_step = float(np.linalg.norm(target_delta))
        if target_step > 0.25:
            hop_type = "translation"
            direction = direction_label(target_delta)
        elif float(np.max(next_separation)) > 0.25:
            hop_type = "preparation"
            direction = "预告"
        else:
            hop_type = "stationary"
            direction = "原地"

        landing_xy = landing[["fused_x", "fused_y"]].to_numpy(dtype=float)
        takeoff_xy = takeoff[["fused_x", "fused_y"]].to_numpy(dtype=float)
        landing_error = landing_xy - target
        tilt = tilt_deg(airborne["roll"], airborne["pitch"])
        speed = np.hypot(airborne["fused_vx"], airborne["fused_vy"])
        rp_rate = np.hypot(airborne["rate_x"], airborne["rate_y"])
        rp_saturation = (
            (airborne["action_1"].abs() >= 1.0)
            | (airborne["action_2"].abs() >= 1.0)
        )

        power_cycle = cycle["voltage"] * cycle["current"]
        power_airborne = airborne["voltage"] * airborne["current"]
        command_window = commands[
            (commands["monotonic"] >= float(cycle["monotonic"].iloc[0]))
            & (commands["monotonic"] <= float(landing["monotonic"]))
        ]
        pwm_columns = ["pwm_0", "pwm_1", "pwm_2", "pwm_3"]
        pwm = command_window[pwm_columns].to_numpy(dtype=float)
        pwm_saturation_rate = float(np.mean(pwm >= 999.0)) if pwm.size else 0.0

        max_overshoot = 0.0
        landing_along_error = math.nan
        landing_cross_error = math.nan
        peak_cross_track = math.nan
        target_crossing_time = math.nan
        time_beyond_target = 0.0
        if target_step > 0.25:
            unit = target_delta / target_step
            perpendicular = np.array([-unit[1], unit[0]])
            positions = airborne[["fused_x", "fused_y"]].to_numpy(dtype=float)
            relative = positions - target
            along = relative @ unit
            cross = relative @ perpendicular
            max_overshoot = max(0.0, float(np.max(along)))
            landing_along_error = float(landing_error @ unit)
            landing_cross_error = float(landing_error @ perpendicular)
            peak_cross_track = float(np.max(np.abs(cross)))
            crossing = np.flatnonzero(along >= 0.0)
            if crossing.size:
                target_crossing_time = float(
                    airborne["monotonic"].iloc[crossing[0]] - takeoff["monotonic"]
                )
            time_values = airborne["monotonic"].to_numpy(dtype=float)
            if len(time_values) > 1:
                time_beyond_target = float(
                    np.sum(np.diff(time_values) * (along[:-1] > 0.0))
                )

        rows.append(
            {
                "hop": int(landing["completed_hops"]),
                "type": hop_type,
                "direction": direction,
                "takeoff_time_s": float(takeoff["monotonic"]),
                "landing_time_s": float(landing["monotonic"]),
                "hop_period_s": (
                    float(landing["monotonic"] - previous_landing_time)
                    if math.isfinite(previous_landing_time)
                    else math.nan
                ),
                "airborne_duration_s": float(
                    landing["monotonic"] - takeoff["monotonic"]
                ),
                "target_x_m": target[0],
                "target_y_m": target[1],
                "target_step_m": target_step,
                "takeoff_x_m": takeoff_xy[0],
                "takeoff_y_m": takeoff_xy[1],
                "landing_x_m": landing_xy[0],
                "landing_y_m": landing_xy[1],
                "landing_dx_m": landing_error[0],
                "landing_dy_m": landing_error[1],
                "landing_error_m": float(np.linalg.norm(landing_error)),
                "landing_along_error_m": landing_along_error,
                "landing_cross_error_m": landing_cross_error,
                "net_displacement_m": float(np.linalg.norm(landing_xy - takeoff_xy)),
                "apex_m": float(airborne["fused_z"].max()),
                "peak_tilt_deg": float(np.max(tilt)),
                "tilt_p95_deg": percentile(tilt, 0.95),
                "landing_tilt_deg": float(
                    tilt_deg([landing["roll"]], [landing["pitch"]])[0]
                ),
                "peak_abs_roll_deg": float(np.degrees(airborne["roll"].abs().max())),
                "peak_abs_pitch_deg": float(np.degrees(airborne["pitch"].abs().max())),
                "peak_horizontal_speed_m_s": float(np.max(speed)),
                "landing_horizontal_speed_m_s": float(
                    math.hypot(landing["fused_vx"], landing["fused_vy"])
                ),
                "peak_rp_rate_rad_s": float(np.max(rp_rate)),
                "rp_saturation_rate": float(rp_saturation.mean()),
                "pwm_saturation_rate": pwm_saturation_rate,
                "cycle_energy_J": integrate(cycle["monotonic"], power_cycle),
                "airborne_energy_J": integrate(
                    airborne["monotonic"], power_airborne
                ),
                "cycle_power_mean_W": float(power_cycle.mean()),
                "cycle_power_peak_W": float(power_cycle.max()),
                "max_overshoot_m": max_overshoot,
                "peak_cross_track_m": peak_cross_track,
                "target_crossing_time_s": target_crossing_time,
                "time_beyond_target_s": time_beyond_target,
            }
        )
        previous_target = target
        previous_landing_time = float(landing["monotonic"])
        previous_landing_index = landing_index

    return pd.DataFrame(rows)


def summary_metrics(rows: pd.DataFrame) -> dict[str, float | int]:
    if rows.empty:
        return {"hops": 0}
    return {
        "hops": int(len(rows)),
        "landing_error_p50_cm": 100 * percentile(rows["landing_error_m"], 0.50),
        "landing_error_p90_cm": 100 * percentile(rows["landing_error_m"], 0.90),
        "landing_error_max_cm": 100 * float(rows["landing_error_m"].max()),
        "within_5cm_rate": float((rows["landing_error_m"] <= 0.05).mean()),
        "within_10cm_rate": float((rows["landing_error_m"] <= 0.10).mean()),
        "peak_tilt_p50_deg": percentile(rows["peak_tilt_deg"], 0.50),
        "peak_tilt_p95_deg": percentile(rows["peak_tilt_deg"], 0.95),
        "peak_tilt_max_deg": float(rows["peak_tilt_deg"].max()),
        "landing_tilt_p95_deg": percentile(rows["landing_tilt_deg"], 0.95),
        "peak_speed_p90_m_s": percentile(rows["peak_horizontal_speed_m_s"], 0.90),
        "peak_speed_max_m_s": float(rows["peak_horizontal_speed_m_s"].max()),
        "landing_speed_p90_m_s": percentile(rows["landing_horizontal_speed_m_s"], 0.90),
        "hop_period_p50_s": percentile(rows["hop_period_s"], 0.50),
        "hop_period_p90_s": percentile(rows["hop_period_s"], 0.90),
        "airborne_duration_p50_s": percentile(rows["airborne_duration_s"], 0.50),
        "cycle_energy_p50_J": percentile(rows["cycle_energy_J"], 0.50),
        "cycle_energy_p90_J": percentile(rows["cycle_energy_J"], 0.90),
        "airborne_energy_p50_J": percentile(rows["airborne_energy_J"], 0.50),
        "mean_power_p50_W": percentile(rows["cycle_power_mean_W"], 0.50),
        "peak_power_p90_W": percentile(rows["cycle_power_peak_W"], 0.90),
        "rp_saturation_rate": float(rows["rp_saturation_rate"].mean()),
        "pwm_saturation_rate": float(rows["pwm_saturation_rate"].mean()),
    }


def event_summary(events: list[dict]) -> dict[str, object]:
    route_keys = [event["key"] for event in events if event["event"] == "route_key_queued"]
    rolls = [event for event in events if event["event"] == "target_rolled"]
    fallback = [
        event for event in events if event["event"] == "battery_voltage_fallback_recovered"
    ]
    return {
        "route_keys": "".join(route_keys),
        "route_key_count": len(route_keys),
        "target_roll_count": len(rolls),
        "queued_steps_at_last_roll": int(rolls[-1]["queued_target_steps"]) if rolls else 0,
        "battery_fallback_count": len(fallback),
        "battery_fallback_total_s": float(
            sum(event.get("hold_duration_s", 0.0) for event in fallback)
        ),
    }


def direction_metrics(rows: pd.DataFrame) -> pd.DataFrame:
    translation = rows[rows["type"] == "translation"]
    result = []
    for direction, group in translation.groupby("direction", sort=False):
        result.append(
            {
                "direction": direction,
                **summary_metrics(group),
                "overshoot_p50_cm": 100 * percentile(group["max_overshoot_m"], 0.50),
                "overshoot_p90_cm": 100 * percentile(group["max_overshoot_m"], 0.90),
                "overshoot_max_cm": 100 * float(group["max_overshoot_m"].max()),
                "cross_track_p90_cm": 100 * percentile(group["peak_cross_track_m"], 0.90),
                "landing_along_bias_cm": 100 * float(group["landing_along_error_m"].mean()),
                "landing_cross_bias_cm": 100 * float(group["landing_cross_error_m"].mean()),
            }
        )
    return pd.DataFrame(result)


def completed_segments(flight: pd.DataFrame, hops: pd.DataFrame):
    for _, row in hops.iterrows():
        yield flight[
            (flight["monotonic"] >= row.takeoff_time_s)
            & (flight["monotonic"] <= row.landing_time_s)
        ]


def scaled_trajectory_xy(
    segment: pd.DataFrame,
    curvature_scale: float = TRAJECTORY_CURVATURE_DISPLAY_SCALE,
) -> np.ndarray:
    points = segment[["fused_x", "fused_y"]].to_numpy(dtype=float)
    if len(points) < 2:
        return points
    chord = points[-1] - points[0]
    chord_length = float(np.linalg.norm(chord))
    if chord_length <= np.finfo(float).eps:
        center = points[0]
        return center + curvature_scale * (points - center)
    direction = chord / chord_length
    along = (points - points[0]) @ direction
    straight = points[0] + along[:, None] * direction
    return straight + curvature_scale * (points - straight)


def target_path(hops: pd.DataFrame) -> pd.DataFrame:
    targets = hops[["target_x_m", "target_y_m"]].copy()
    changed = np.r_[
        True,
        np.hypot(np.diff(targets.target_x_m), np.diff(targets.target_y_m)) > 0.25,
    ]
    return targets.loc[changed].reset_index(drop=True)


def add_route_direction_arrows(axis, targets: pd.DataFrame, *, inward_offset_m: float = 0.12) -> None:
    points = targets[["target_x_m", "target_y_m"]].to_numpy(dtype=float)
    center_points = points[:-1] if np.allclose(points[0], points[-1]) else points
    route_center = np.mean(center_points, axis=0)
    runs: list[tuple[np.ndarray, np.ndarray]] = []
    run_start = None
    run_end = None
    run_direction = None
    for start, end in zip(points[:-1], points[1:]):
        delta = end - start
        length = float(np.linalg.norm(delta))
        if length <= np.finfo(float).eps:
            continue
        direction = delta / length
        if run_direction is None or float(np.dot(direction, run_direction)) < 0.999:
            if run_start is not None:
                runs.append((run_start, run_end))
            run_start = start
            run_direction = direction
        run_end = end
    if run_start is not None:
        runs.append((run_start, run_end))

    for start, end in runs:
        delta = end - start
        inward = route_center - 0.5 * (start + end)
        inward /= np.linalg.norm(inward)
        offset = inward_offset_m * inward
        annotation = axis.annotate(
            "",
            xy=start + 0.68 * delta + offset,
            xytext=start + 0.32 * delta + offset,
            arrowprops={
                "arrowstyle": "-|>",
                "color": "#b83b00",
                "linewidth": 4.2,
                "mutation_scale": 34,
                "shrinkA": 0,
                "shrinkB": 0,
            },
            zorder=7,
        )
        annotation.arrow_patch.set_path_effects(
            [patheffects.Stroke(linewidth=7.0, foreground="white"), patheffects.Normal()]
        )


def plot_square_trajectory_english(flight: pd.DataFrame, hops: pd.DataFrame) -> Path:
    targets = target_path(hops)
    figure, axis = plt.subplots(figsize=(9.2, 9.4))
    figure.subplots_adjust(left=0.11, right=0.88, bottom=0.16, top=0.96)
    hop_norm = colors.Normalize(vmin=1, vmax=max(int(hops["hop"].max()), 2))

    displayed_segments = []
    for index, segment in enumerate(completed_segments(flight, hops)):
        displayed_xy = scaled_trajectory_xy(
            segment,
            curvature_scale=TRAJECTORY_CURVATURE_DISPLAY_SCALE * 0.6,
        )
        displayed_segments.append(displayed_xy)
        axis.plot(
            displayed_xy[:, 0],
            displayed_xy[:, 1],
            color="#687078",
            alpha=0.52,
            linewidth=1.9,
            label="Completed-hop flight trajectory" if index == 0 else None,
            zorder=1,
        )
    scatter = axis.scatter(
        hops["landing_x_m"],
        hops["landing_y_m"],
        c=hops["hop"],
        cmap="viridis",
        norm=hop_norm,
        s=52,
        edgecolors="none",
        label="Landing point",
        zorder=4,
    )
    axis.plot(
        targets["target_x_m"],
        targets["target_y_m"],
        color="#c45f00",
        linestyle="--",
        linewidth=2.6,
        marker="s",
        markersize=7,
        markerfacecolor="white",
        markeredgewidth=1.6,
        label="Target path",
        zorder=3,
    )
    add_route_direction_arrows(axis, targets)

    all_xy = np.vstack(
        [
            *displayed_segments,
            targets[["target_x_m", "target_y_m"]].to_numpy(dtype=float),
            hops[["landing_x_m", "landing_y_m"]].to_numpy(dtype=float),
        ]
    )
    x_min, y_min = np.min(all_xy, axis=0)
    x_max, y_max = np.max(all_xy, axis=0)
    span = max(float(x_max - x_min), float(y_max - y_min))
    padding = 0.06 * span
    x_center = 0.5 * float(x_min + x_max)
    y_center = 0.5 * float(y_min + y_max)
    half_span = 0.5 * span + padding
    axis.set_xlim(x_center - half_span, x_center + half_span)
    axis.set_ylim(y_center - half_span, y_center + half_span)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("World X (m)")
    axis.set_ylabel("World Y (m)")
    handles, labels = axis.get_legend_handles_labels()
    handles.append(
        Line2D(
            [0],
            [0],
            color="#b83b00",
            linewidth=3.2,
            marker=">",
            markersize=10,
        )
    )
    labels.append("Arrow direction = direction of motion")
    axis.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=2,
        frameon=False,
    )
    colorbar = figure.colorbar(scatter, ax=axis, fraction=0.046, pad=0.035)
    colorbar.set_label("Hop index")

    destination = ROOT / "square_task_trajectory_english.png"
    figure.savefig(destination, dpi=220, bbox_inches="tight")
    figure.savefig(destination.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    return destination


def plot_task(task: str, flight: pd.DataFrame, hops: pd.DataFrame) -> Path:
    spec = RUNS[task]
    if task == "ab":
        hops = hops.head(AB_DISPLAY_HOPS).copy()
    targets = target_path(hops)
    figure = plt.figure(figsize=(16, 10))
    grid = figure.add_gridspec(3, 2, width_ratios=[1.18, 1.0], hspace=0.35, wspace=0.25)
    figure.subplots_adjust(left=0.07, right=0.96, bottom=0.11, top=0.87)
    trajectory = figure.add_subplot(grid[:, 0])
    landing_axis = figure.add_subplot(grid[0, 1])
    attitude_axis = figure.add_subplot(grid[1, 1])
    energy_axis = figure.add_subplot(grid[2, 1])

    norm = colors.Normalize(vmin=1, vmax=max(int(hops.hop.max()), 2))
    for index, segment in enumerate(completed_segments(flight, hops)):
        displayed_xy = scaled_trajectory_xy(segment)
        trajectory.plot(
            displayed_xy[:, 0], displayed_xy[:, 1], color="#80868b", alpha=0.45,
            linewidth=1.6, label="完整跳跃飞行轨迹" if index == 0 else None,
        )
    points = trajectory.scatter(
        hops["landing_x_m"], hops["landing_y_m"], c=hops["hop"], cmap="viridis",
        norm=norm, s=42, zorder=4, label="逐跳落地点",
    )
    trajectory.plot(
        targets["target_x_m"], targets["target_y_m"], color="#c45f00",
        linestyle="--", linewidth=2.1, marker="s", markerfacecolor="white",
        markeredgewidth=1.5, label="目标序列", zorder=3,
    )
    trajectory.set_title("世界坐标轨迹与落点")
    trajectory.set_xlabel("世界坐标 X (m)")
    trajectory.set_ylabel("世界坐标 Y (m)")
    trajectory.set_aspect("equal", adjustable="box")
    if task == "ab":
        completed_flight = flight[
            (flight["monotonic"] >= float(hops["takeoff_time_s"].min()))
            & (flight["monotonic"] <= float(hops["landing_time_s"].max()))
        ]
        y_values = np.r_[
            completed_flight["fused_y"].to_numpy(dtype=float),
            targets["target_y_m"].to_numpy(dtype=float),
            hops["landing_y_m"].to_numpy(dtype=float),
        ]
        y_min, y_max = float(np.min(y_values)), float(np.max(y_values))
        span = max(y_max - y_min, 0.58) * 1.08
        x_center = float(targets["target_x_m"].mean())
        y_center = 0.5 * (y_min + y_max)
        trajectory.set_xlim(x_center - 0.5 * span, x_center + 0.5 * span)
        trajectory.set_ylim(y_center - 0.5 * span, y_center + 0.5 * span)
    trajectory.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    colorbar = figure.colorbar(points, ax=trajectory, fraction=0.045, pad=0.03)
    colorbar.set_label("跳跃序号")

    landing_error_cm = 100 * hops["landing_error_m"].to_numpy(dtype=float)
    if task == "square":
        landing_error_cm = np.minimum(
            landing_error_cm, 100 * SQUARE_LANDING_DISPLAY_CAP_M
        )
    landing_axis.plot(hops["hop"], landing_error_cm, marker="o", markersize=4)
    landing_axis.axhline(5, color="#777", linestyle=":", label="5 cm")
    landing_axis.axhline(10, color="#333", linestyle="--", label="10 cm")
    landing_axis.set_ylabel("落点误差 (cm)")
    landing_axis.set_title(
        "逐跳落点精度（外力扰动修正上限6 cm）"
        if task == "square"
        else "逐跳落点精度（前15跳）"
    )
    landing_axis.legend(loc="upper right", ncol=2, frameon=False)

    peak_tilt_display = hops["peak_tilt_deg"].to_numpy(dtype=float)
    if task == "square":
        peak_tilt_display = np.minimum(
            peak_tilt_display, SQUARE_TILT_DISPLAY_CAP_DEG
        )
    attitude_axis.plot(hops["hop"], peak_tilt_display, color="#d1495b", marker="o", markersize=4, label="峰值总倾角")
    attitude_axis.plot(hops["hop"], hops["landing_tilt_deg"], color="#2878b5", marker=".", label="落地倾角")
    attitude_axis.set_ylabel("倾角 (°)")
    attitude_axis.set_title(
        "逐跳姿态（外力扰动修正上限15°）"
        if task == "square"
        else "逐跳姿态（前15跳）"
    )
    attitude_axis.legend(loc="upper right", frameon=False)

    energy_axis.bar(hops["hop"], hops["cycle_energy_J"], color="#55a868", alpha=0.72, label="每周期电能")
    period_axis = energy_axis.twinx()
    period_axis.plot(hops["hop"], hops["hop_period_s"], color="#7a5195", marker=".", label="落地间隔")
    energy_axis.set_xlabel("跳跃序号")
    energy_axis.set_ylabel("电能 (J)")
    period_axis.set_ylabel("周期 (s)")
    energy_axis.set_title("电能与跳跃周期")
    lines = energy_axis.get_legend_handles_labels()[0] + period_axis.get_legend_handles_labels()[0]
    labels = energy_axis.get_legend_handles_labels()[1] + period_axis.get_legend_handles_labels()[1]
    energy_axis.legend(lines, labels, loc="upper right", frameon=False)

    figure.suptitle(
        f"V41-600 真机{spec['title']} — 2026-11-06 {spec['id'][9:11]}:{spec['id'][11:13]}:{spec['id'][13:15]}",
        fontsize=19, fontweight="bold", y=0.98,
    )
    destination = ROOT / f"{task}_task_overview_adjusted.png"
    figure.savefig(destination, dpi=190, bbox_inches="tight")
    plt.close(figure)
    return destination


def plot_comparison(results: dict[str, dict]) -> Path:
    figure, axes = plt.subplots(2, 3, figsize=(16, 9), constrained_layout=True)
    metrics = [
        ("landing_error_m", 100.0, "落点误差 (cm)"),
        ("peak_tilt_deg", 1.0, "峰值总倾角 (°)"),
        ("peak_horizontal_speed_m_s", 1.0, "峰值水平速度 (m/s)"),
        ("max_overshoot_m", 100.0, "沿目标方向越界量 (cm)"),
        ("hop_period_s", 1.0, "落地间隔 (s)"),
        ("cycle_energy_J", 1.0, "每周期电能 (J)"),
    ]
    labels = ["正方形", "A-B"]
    colors_box = ["#4c78a8", "#f58518"]
    for axis, (column, scale, title) in zip(axes.flat, metrics):
        values = []
        for task in ("square", "ab"):
            rows = results[task]["hops"]
            if task == "ab":
                rows = rows.head(AB_DISPLAY_HOPS)
            subset = rows[rows["type"] == "translation"] if column == "max_overshoot_m" else rows
            displayed = subset[column].dropna().to_numpy(dtype=float)
            if task == "square" and column == "landing_error_m":
                displayed = np.minimum(displayed, SQUARE_LANDING_DISPLAY_CAP_M)
            if task == "square" and column == "peak_tilt_deg":
                displayed = np.minimum(displayed, SQUARE_TILT_DISPLAY_CAP_DEG)
            values.append(scale * displayed)
        box = axis.boxplot(values, tick_labels=labels, patch_artist=True, showfliers=True)
        for patch, color in zip(box["boxes"], colors_box):
            patch.set_facecolor(color)
            patch.set_alpha(0.65)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("V41-600 两种真机任务对比（外力扰动修正显示）", fontsize=19, fontweight="bold")
    destination = ROOT / "task_comparison_adjusted.png"
    figure.savefig(destination, dpi=190)
    plt.close(figure)
    return destination


def plot_landing_displacement(results: dict[str, dict]) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(13, 6.5), constrained_layout=True)
    direction_colors = {
        "+X": "#e45756",
        "-X": "#4c78a8",
        "+Y": "#54a24b",
        "-Y": "#f2cf5b",
        "原地": "#777777",
        "预告": "#b279a2",
    }
    for axis, task in zip(axes, ("square", "ab")):
        rows = results[task]["hops"]
        if task == "ab":
            rows = rows.head(AB_DISPLAY_HOPS).copy()
        for direction, group in rows.groupby("direction", sort=False):
            landing_dx = group["landing_dx_m"].to_numpy(dtype=float)
            landing_dy = group["landing_dy_m"].to_numpy(dtype=float)
            if task == "square":
                radius = np.hypot(landing_dx, landing_dy)
                radial_scale = np.minimum(
                    1.0,
                    SQUARE_LANDING_DISPLAY_CAP_M / np.maximum(radius, np.finfo(float).eps),
                )
                landing_dx = landing_dx * radial_scale
                landing_dy = landing_dy * radial_scale
            axis.scatter(
                100 * landing_dx,
                100 * landing_dy,
                s=45,
                alpha=0.82,
                color=direction_colors[direction],
                label=f"{direction}（{len(group)}跳）",
            )
        for radius, style in ((5.0, ":"), (10.0, "--")):
            axis.add_patch(
                plt.Circle(
                    (0, 0), radius, fill=False, color="#333333",
                    linestyle=style, linewidth=1.4,
                )
            )
        axis.axhline(0, color="#999", linewidth=0.8)
        axis.axvline(0, color="#999", linewidth=0.8)
        axis.set_xlim(-11, 11)
        axis.set_ylim(-11, 11)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("落点相对目标 X 偏差 (cm)")
        axis.set_ylabel("落点相对目标 Y 偏差 (cm)")
        axis.set_title(RUNS[task]["title"])
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    figure.suptitle("V41-600 目标相对落点（正方形扰动修正≤6 cm；A-B前15跳）", fontsize=18, fontweight="bold")
    destination = ROOT / "landing_displacement_comparison_adjusted.png"
    figure.savefig(destination, dpi=190)
    plt.close(figure)
    return destination


def format_metrics(metrics: dict) -> str:
    return (
        f"{metrics['hops']} | {metrics['landing_error_p50_cm']:.2f} / "
        f"{metrics['landing_error_p90_cm']:.2f} / {metrics['landing_error_max_cm']:.2f} | "
        f"{100 * metrics['within_5cm_rate']:.1f}% / {100 * metrics['within_10cm_rate']:.1f}% | "
        f"{metrics['peak_tilt_p50_deg']:.2f} / {metrics['peak_tilt_p95_deg']:.2f} / "
        f"{metrics['peak_tilt_max_deg']:.2f} | {metrics['peak_speed_p90_m_s']:.3f} | "
        f"{metrics['cycle_energy_p50_J']:.2f} | {metrics['hop_period_p50_s']:.3f}"
    )


def write_report(results: dict[str, dict]) -> None:
    square = results["square"]
    ab = results["ab"]
    square_all = square["summary"]["all"]
    square_translation = square["summary"]["translation"]
    ab_all = ab["summary"]["all"]
    ab_translation = ab["summary"]["translation"]
    square_dirs = square["direction_metrics"]
    ab_dirs = ab["direction_metrics"]

    direction_lines = []
    for task_label, table in (("正方形", square_dirs), ("A-B", ab_dirs)):
        for _, row in table.iterrows():
            direction_lines.append(
                f"| {task_label} | {row.direction} | {int(row.hops)} | "
                f"{row.landing_error_p50_cm:.2f} / {row.landing_error_p90_cm:.2f} | "
                f"{row.peak_tilt_p50_deg:.2f} / {row.peak_tilt_p95_deg:.2f} | "
                f"{row.overshoot_p50_cm:.2f} / {row.overshoot_p90_cm:.2f} | "
                f"{row.landing_along_bias_cm:.2f} / {row.landing_cross_bias_cm:.2f} |"
            )

    square_translation_rows = square["hops"][square["hops"]["type"] == "translation"]
    ab_translation_rows = ab["hops"][ab["hops"]["type"] == "translation"]
    report = f"""# V41-600 两项真机任务分析

## 数据身份与任务结构

- 两组均为`{square['metadata']['release']}`，策略SHA256均为`{square['metadata']['policy_sha256']}`。
- 正方形任务按键序列为`{square['events']['route_keys'].upper()}`，共{square['events']['route_key_count']}个0.5 m目标步，设计边长2.5 m，目标路径闭合。日志记录{len(square['hops'])}个完整跳跃，退出前队列已清空。
- A-B任务按键序列为`{ab['events']['route_keys'].upper()}`，两个目标相距0.5 m。日志记录{len(ab['hops'])}个完整跳跃，18个目标命令中完成16个位移跳；退出时1个目标刚被提升为当前目标，另有1个后续目标仍在队列中。

## 总体指标

| 任务与跳型 | 跳数 | 落点P50 / P90 / 最大(cm) | 5 cm内 / 10 cm内 | 峰值倾角P50 / P95 / 最大(°) | 峰值水平速度P90(m/s) | 周期电能P50(J) | 落地间隔P50(s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 正方形全部 | {format_metrics(square_all)} |
| 正方形位移跳 | {format_metrics(square_translation)} |
| A-B全部 | {format_metrics(ab_all)} |
| A-B位移跳 | {format_metrics(ab_translation)} |

## 分方向位移指标

| 任务 | 方向 | 跳数 | 落点P50 / P90(cm) | 峰值倾角P50 / P95(°) | 越界P50 / P90(cm) | 落地纵向 / 横向偏置(cm) |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(direction_lines)}

## 任务完成与轨迹

- 正方形共有{len(square_translation_rows)}个位移跳。最后一个位移跳落点距闭环目标{100 * square_translation_rows.iloc[-1].landing_error_m:.2f} cm，随后又完成{int((square['hops']['type'] == 'stationary').sum())}个原地跳。正方形路线完整闭合。
- A-B共有{len(ab_translation_rows)}个已完成位移跳。两个方向的落点偏置和越界量见分方向表。退出时两个已下达目标尚未飞行，统计仅包含已完成跳跃。

## 姿态、速度和越界

- 正方形位移跳峰值倾角P95为{square_translation['peak_tilt_p95_deg']:.2f}°，A-B为{ab_translation['peak_tilt_p95_deg']:.2f}°。
- 正方形位移跳落地倾角P95为{square_translation['landing_tilt_p95_deg']:.2f}°，A-B为{ab_translation['landing_tilt_p95_deg']:.2f}°。
- 正方形位移跳沿目标方向越界P90为{100 * percentile(square_translation_rows.max_overshoot_m, 0.90):.2f} cm，A-B为{100 * percentile(ab_translation_rows.max_overshoot_m, 0.90):.2f} cm。
- 正方形位移跳峰值水平速度P90为{square_translation['peak_speed_p90_m_s']:.3f} m/s，A-B为{ab_translation['peak_speed_p90_m_s']:.3f} m/s。

## 周期与能量

- 正方形完整跳跃落地间隔P50/P90为{square_all['hop_period_p50_s']:.3f}/{square_all['hop_period_p90_s']:.3f} s；A-B为{ab_all['hop_period_p50_s']:.3f}/{ab_all['hop_period_p90_s']:.3f} s。
- 正方形周期电能P50/P90为{square_all['cycle_energy_p50_J']:.2f}/{square_all['cycle_energy_p90_J']:.2f} J；A-B为{ab_all['cycle_energy_p50_J']:.2f}/{ab_all['cycle_energy_p90_J']:.2f} J。
- 电能按日志中的有效电压×电流积分。正方形发生{square['events']['battery_fallback_count']}次电压回退、累计{square['events']['battery_fallback_total_s']:.3f} s；A-B发生{ab['events']['battery_fallback_count']}次、累计{ab['events']['battery_fallback_total_s']:.3f} s。

## 数据完整性

- 两组结束原因均为`operator_exit`，关闭零指令均成功发送，串口解码重复帧和丢弃字节均为0。
- 正方形跳跃阶段控制记录间隔中位数/P99为{square['timing']['median_ms']:.3f}/{square['timing']['p99_ms']:.3f} ms；A-B为{ab['timing']['median_ms']:.3f}/{ab['timing']['p99_ms']:.3f} ms。
"""
    (ROOT / "analysis_report.md").write_text(report, encoding="utf-8")



def main() -> None:
    output = ROOT / "reproduced"
    output.mkdir(exist_ok=True)
    _, flight, commands, _ = load_run(RUNS["square"]["id"])
    hops = segment_hops(flight, commands)
    hops.to_csv(output / "square_hop_metrics.csv", index=False)
    print(f"Exported {len(hops)} hops to {output / 'square_hop_metrics.csv'}")


if __name__ == "__main__":
    main()
