import math

import numpy as np
import pandas as pd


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


def completed_segments(flight: pd.DataFrame, hops: pd.DataFrame):
    for _, row in hops.iterrows():
        yield flight[
            (flight["monotonic"] >= row.takeoff_time_s)
            & (flight["monotonic"] <= row.landing_time_s)
        ]
