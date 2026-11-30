import argparse
import io
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.signal import savgol_filter



HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "reproduced_figures" / "02_power_and_motor_thrust.pdf"
SOURCE = HERE / "source_data"
LATEST_LOG_ZIP = HERE / "raw" / "v40_600_power_inputs.zip"
LATEST_RUN_ID = "20261107_103706_257967200"
LATEST_HOP_METRICS = SOURCE / "ppo_ctbr_all_cycle_metrics.csv"

MOTOR_COLORS = {1: "#0072BD", 2: "#D95319", 3: "#EDB120", 4: "#7E2F8E"}
GRAVITY_M_S2 = 9.81
POWER_COLOR = "#a12a2a"
THRUST_MEAN_COLOR = "#51565a"
PHASE_COLORS = {0: "#f6ead6", 1: "#e4f0fb", 2: "#ebf5e5"}
# The digitized files store normalized x-coordinates on [0, 6.5].
# The source panel's world-time labels run from 7 to 14 seconds.
PAPER_X_LEFT, PAPER_X_RIGHT = 849.7149336, 1359.8244544
PAPER_BOUNDARY_X = np.array([901.49, 982.05, 1060.47, 1139.59, 1217.60, 1297.11])
PAPER_LIMITS = (7.0, 14.0)
PAPER_BOUNDARIES = 7.0 + 7.0 * (PAPER_BOUNDARY_X - PAPER_X_LEFT) / (PAPER_X_RIGHT - PAPER_X_LEFT)
# The digitizer mapped the full PPO panel height to 1.3. Recalibrate using
# the original PDF's right-axis ticks at 0.0 and 1.2 instead.
PAPER_THRUST_SCALE = ((1322.080673536 - 1151.9160308736) / 1.3
                      * 1.2 / (1302.101113088 - 1152.0158336256))
# Phase edges read from the supplied reference panel, to display precision.
PAPER_PHASE_EDGES = 7.0 + 7.0 * (np.array([
    87, 114, 163, 168, 233, 286, 291, 351, 407, 413, 473,
    527, 533, 596, 645, 652, 713, 768, 773, 834, 866,
]) - 87) / (866 - 87)
PAPER_PHASES = (1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2)
# Published power summary for the upper PPO panel.
PAPER_POWER_STATS = (11.27, 0.78)


def force_from_normalized_command(command, coefficients, support):
    command = np.maximum(np.asarray(command, dtype=np.float64), 0.0)
    a, b, c = coefficients
    low, high = support
    force_low = a * low**2 + b * low + c
    force_high = a * high**2 + b * high + c
    return np.where(
        command < low,
        force_low / low * command,
        np.where(
            command > high,
            force_high + (2 * a * high + b) * (command - high),
            a * command**2 + b * command + c,
        ),
    )


def smooth_trace(values, median_window=5, savgol_window=11):
    median = pd.Series(values).rolling(median_window, center=True, min_periods=1).median().to_numpy()
    window = min(savgol_window, len(median) if len(median) % 2 else len(median) - 1)
    return savgol_filter(median, window_length=max(window, 3), polyorder=2, mode="interp")


def motor_response_filter(values, time_s, time_constant_s=0.08):
    values = np.asarray(values, dtype=np.float64)
    time_s = np.asarray(time_s, dtype=np.float64)
    filtered = np.empty_like(values)
    filtered[0] = values[0]
    for index in range(1, len(values)):
        dt = max(time_s[index] - time_s[index - 1], 0.0)
        alpha = dt / (time_constant_s + dt)
        filtered[index] = filtered[index - 1] + alpha * (values[index] - filtered[index - 1])
    return filtered


def selected_ctbr_power():
    with zipfile.ZipFile(LATEST_LOG_ZIP) as archive:
        flight_name = next(
            name for name in archive.namelist()
            if name.endswith(f"ppo_flight_{LATEST_RUN_ID}.csv")
        )
        command_name = next(
            name for name in archive.namelist()
            if name.endswith(f"ppo_commands_{LATEST_RUN_ID}.csv")
        )
        flight = pd.read_csv(io.BytesIO(archive.read(flight_name)))
        commands = pd.read_csv(io.BytesIO(archive.read(command_name)))
        metadata_name = next(
            name for name in archive.namelist()
            if name.endswith(f"ppo_metadata_{LATEST_RUN_ID}.json")
        )
        motor_model = json.loads(archive.read(metadata_name))["identified_model"]
    latest_hops = pd.read_csv(LATEST_HOP_METRICS)
    run_hops = latest_hops[latest_hops["run_id"].astype(str).eq(LATEST_RUN_ID)]
    selected = run_hops[run_hops["hop"].between(37, 43)].sort_values("hop")
    if selected["hop"].tolist() != list(range(37, 44)):
        raise ValueError("The comparison requires hardware hops 37 through 43.")
    flight["power_w"] = flight["voltage"] * flight["current"]
    lowest_times = []
    for row in selected.itertuples(index=False):
        stance = flight.loc[
            flight["monotonic"].between(row.cycle_start_s, row.takeoff_time_s)
            & flight["contact"].eq(1)
        ]
        lowest_times.append(float(stance.loc[stance["fused_z"].idxmin(), "monotonic"]))
    first_jump = flight.loc[flight["mode"].eq("JUMP"), "monotonic"].iloc[0]
    boundaries = np.asarray(lowest_times) - first_jump
    limits = (boundaries[0] - 0.29, boundaries[-1] - 0.03)
    # Include padding so smoothing and the motor response settle before the window.
    segment = flight.loc[flight["monotonic"].between(first_jump + limits[0] - 0.8,
                                                     first_jump + boundaries[-1] + 0.15)].copy()
    segment["time_s"] = segment["monotonic"] - first_jump
    segment["power_smoothed_w"] = np.clip(smooth_trace(segment["power_w"], 5, 11), 0, None)
    aligned = pd.merge_asof(
        segment[["monotonic", "time_s", "voltage"]].sort_values("monotonic"),
        commands.sort_values("monotonic"),
        on="monotonic",
        direction="backward",
    )
    physical_time_s = aligned["time_s"].to_numpy()
    weight_n = motor_model["nominal_total_mass_kg"] * GRAVITY_M_S2
    total_thrust = np.zeros(len(aligned))
    for motor in range(4):
        command = aligned[f"pwm_{motor}"].to_numpy() / 1000.0
        effective_command = command * aligned["voltage"].to_numpy() / motor_model["voltage_reference_V"]
        normalized_thrust = force_from_normalized_command(
            effective_command, motor_model["thrust_coefficients_N"], motor_model["thrust_support_w"]
        ) / weight_n
        physical_thrust = motor_response_filter(normalized_thrust, physical_time_s, motor_model["motor_tau_s"])
        total_thrust += physical_thrust
        aligned[f"motor_{motor + 1}_thrust"] = np.clip(smooth_trace(physical_thrust, 3, 11), 0, None)
    aligned["normalized_total_thrust"] = total_thrust
    return segment, aligned, boundaries[:-1], limits


def cycle_means(time, values, boundaries):
    time, values = np.asarray(time), np.asarray(values)
    means = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        inside = (time > start) & (time < end)
        x = np.r_[start, time[inside], end]
        y = np.r_[np.interp(start, time, values), values[inside], np.interp(end, time, values)]
        means.append(np.trapz(y, x) / (end - start))
    return np.asarray(means)


def mean_and_sample_std(means):
    return float(np.mean(means)), float(np.std(means, ddof=1))


def measured_phase_spans(time, phase):
    changes = np.flatnonzero(phase[1:] != phase[:-1]) + 1
    edges = np.r_[time[0], time[changes], time[-1]]
    phases = phase[np.r_[0, changes]]
    return [(start, end, int(p) if p in (1, 2) else 0)
            for start, end, p in zip(edges[:-1], edges[1:], phases)]


def plot_panel(ax, controller, power, motors, boundaries, limits, phases, power_stats, thrust_stats, power_max,
               *, mean_callout_positions):
    for start, end, phase in phases:
        ax.axvspan(start, end, facecolor=PHASE_COLORS[phase], linewidth=0, zorder=0)
    for index, boundary in enumerate(boundaries, start=1):
        ax.axvline(boundary, color="#656565", linestyle=(0, (2, 2)), lw=0.65, zorder=2)
        ax.annotate(f"B{index}", (boundary, 1), xycoords=ax.get_xaxis_transform(),
                    xytext=(0, 1), textcoords="offset points", ha="center", va="bottom",
                    fontsize=8, annotation_clip=False)

    thrust_axis = ax.twinx()
    for motor, (time, values) in enumerate(motors, start=1):
        thrust_axis.plot(time, values, color=MOTOR_COLORS[motor], linewidth=1.05, zorder=3)
    ax.plot(*power, color=POWER_COLOR, linewidth=1.7, zorder=4)
    ax.text(0.018, 0.96, controller, transform=ax.transAxes,
            fontsize=14, fontweight="bold", ha="left", va="top", zorder=8)
    ax.set(xlim=limits, ylim=(0, power_max), ylabel="Power (W)")
    ax.yaxis.label.set_color(POWER_COLOR)
    ax.set_yticks(np.arange(0, power_max, 20))
    ax.spines["left"].set_color(POWER_COLOR)
    ax.tick_params(axis="y", colors=POWER_COLOR)
    ax.grid(axis="y", color="#aeb7bb", linestyle=":", linewidth=0.55)
    ax.set_axisbelow(True)
    thrust_axis.set_ylim(0, 1.36)
    thrust_axis.set_yticks([0.0, 0.3, 0.6, 0.9, 1.2])
    thrust_axis.set_ylabel(r"$F_z/mg$", labelpad=7)
    thrust_axis.spines["right"].set_visible(True)
    for axis in (ax, thrust_axis):
        axis.spines["top"].set_visible(False)
        axis.tick_params(direction="in")
    ax.set_xticks(np.arange(np.ceil(limits[0] + 0.2), limits[1] - 0.1, 1))

    for axis, (mean, std), color, x_fraction, decimals in (
        (thrust_axis, thrust_stats, THRUST_MEAN_COLOR, mean_callout_positions[0], 3),
        (ax, power_stats, POWER_COLOR, mean_callout_positions[1], 2),
    ):
        axis.axhspan(max(0, mean - std), mean + std, color=color, alpha=0.12, lw=0, zorder=1)
        axis.axhline(mean, color=color, linestyle=(0, (2, 2)), lw=1.15, zorder=3)
        x = limits[0] + x_fraction * (limits[1] - limits[0])
        text_y = min(mean + 0.21 * axis.get_ylim()[1], 0.78 * axis.get_ylim()[1])
        axis.annotate(f"{mean:.{decimals}f} ± {std:.{decimals}f}", (x, mean),
                      xytext=(x - 0.28, text_y), ha="center", va="bottom", fontsize=9.5,
                      color=color, arrowprops={"arrowstyle": "-|>", "color": color, "lw": 1.2},
                      zorder=8)


def save_power_plot(paper_power, paper_motors, output):
    ctbr, ctbr_motors, boundaries, limits = selected_ctbr_power()
    paper_power = paper_power.loc[paper_power["controller"].eq("End-to-end PPO")]
    paper_motors = paper_motors.loc[paper_motors["controller"].eq("End-to-end PPO")]
    ppo_power = (7.0 + paper_power["time_s"] * (7.0 / 6.5), paper_power["power_w"])
    ppo_motors = [(7.0 + trace["time_s"] * (7.0 / 6.5), trace["normalized_thrust"] * PAPER_THRUST_SCALE)
                  for _, trace in paper_motors.groupby("motor", sort=True)]
    paper_thrust_means = np.sum(
        [cycle_means(time, thrust, PAPER_BOUNDARIES) for time, thrust in ppo_motors], axis=0
    )
    paper_thrust_stats = mean_and_sample_std(paper_thrust_means)
    ppo_phases = list(zip(PAPER_PHASE_EDGES[:-1], PAPER_PHASE_EDGES[1:], PAPER_PHASES))

    thrust_columns = [f"motor_{i}_thrust" for i in range(1, 5)]
    hardware_power_stats = mean_and_sample_std(cycle_means(ctbr["time_s"], ctbr["power_w"], boundaries))
    hardware_thrust_means = cycle_means(
        ctbr_motors["time_s"], ctbr_motors["normalized_total_thrust"], boundaries
    )
    hardware_thrust_stats = mean_and_sample_std(hardware_thrust_means)
    hardware_motors = [(ctbr_motors["time_s"], ctbr_motors[name]) for name in thrust_columns]
    hardware_phases = measured_phase_spans(ctbr["time_s"].to_numpy(), ctbr["phase"].to_numpy())
    for name, stats in (("PPO total thrust / weight", paper_thrust_stats),
                        ("PPO + LQR power (W)", hardware_power_stats),
                        ("PPO + LQR total thrust / weight", hardware_thrust_stats)):
        print(f"{name}: {stats[0]:.6f} ± {stats[1]:.6f}")

    fig, (upper, lower) = plt.subplots(2, 1, figsize=(10.3, 7.35))
    fig.subplots_adjust(left=0.115, right=0.885, top=0.855, bottom=0.105, hspace=0.18)
    plot_panel(upper, "A) PPO", ppo_power, ppo_motors, PAPER_BOUNDARIES, PAPER_LIMITS, ppo_phases,
               PAPER_POWER_STATS, paper_thrust_stats, 67.5, mean_callout_positions=(0.38, 0.54))
    visible = ctbr.loc[ctbr["time_s"].between(*limits), "power_smoothed_w"]
    hardware_power_max = max(52.0, visible.max() + 4.0)
    plot_panel(lower, "B) PPO + LQR", (ctbr["time_s"], ctbr["power_smoothed_w"]), hardware_motors,
               boundaries, limits, hardware_phases, hardware_power_stats, hardware_thrust_stats,
               hardware_power_max, mean_callout_positions=(0.35, 0.67))
    lower.set_xlabel("time (s)", fontsize=17)

    handles = [
        *[Line2D([0], [0], color=color, lw=1.2, label=f"motor {motor} thrust")
          for motor, color in MOTOR_COLORS.items()],
        Line2D([0], [0], color=THRUST_MEAN_COLOR, lw=1.15, linestyle=(0, (2, 2)),
               label="cycle-average total thrust"),
        Line2D([0], [0], color=POWER_COLOR, lw=1.15, linestyle=(0, (2, 2)),
               label="cycle-average power"),
        Line2D([0], [0], color=POWER_COLOR, lw=1.7, label="total power"),
        Line2D([0], [0], color="#656565", lw=0.65, linestyle=(0, (2, 2)),
               label="lowest-point cycle boundary"),
        Patch(facecolor=PHASE_COLORS[0], label="ground phase"),
        Patch(facecolor=PHASE_COLORS[1], label="ascending aerial phase"),
        Patch(facecolor=PHASE_COLORS[2], label="descending aerial phase"),
    ]
    legend = fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9,
                        bbox_to_anchor=(0.5, 0.975), columnspacing=1.0, handlelength=2.7,
                        handletextpad=0.5, labelspacing=0.4)
    for label, handle in zip(legend.get_texts(), handles):
        if isinstance(handle, Line2D):
            label.set_color(handle.get_color())
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare PPO and PPO + LQR power and motor thrust.")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 13,
        "axes.labelsize": 16, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42,
    })
    paper_power = pd.read_csv(SOURCE / "paper_1p2m_power_traces_digitized.csv")
    paper_motors = pd.read_csv(SOURCE / "paper_1p2m_motor_thrusts_digitized.csv")
    save_power_plot(paper_power, paper_motors, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
