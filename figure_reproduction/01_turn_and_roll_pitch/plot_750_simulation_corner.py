"""Render the Isaac 750 corner-jump figure from the project's local logs."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageColor, ImageDraw

from plot_logged_turn import (
    BLUE, GHOST_SCALE, GRAY, ORANGE, ROOT, Canvas, font, rotation_matrix_xyz,
)
from hopper_model_geometry import HopperModelGeometry

ASCENDING = (69, 164, 136)
DESCENDING = (151, 110, 185)
STANCE = (232, 236, 239)
PHASE_ALPHA = 40
PHASE_NAMES = {
    ASCENDING: "Ascending phase",
    DESCENDING: "Descending phase",
    STANCE: "Stance phase",
}
SIZE = (2552, 3923)
DPI = 300
PLOT_LEFT, PLOT_RIGHT = 245, 2465
PLOT_CENTER = (PLOT_LEFT + PLOT_RIGHT) / 2
INPUT = ROOT / "logs/750_sim_ctbr_motors"
GEOMETRY = ROOT / "logs/G6_750_corner_plots/assets/hopper_geometry.npz"
OUTPUT = ROOT / "reproduced_figures/QH45_750_simulation_corner.png"
# Match the four traces in the motor thrust comparison, in simulator order M0–M3.
MOTOR_COLORS = ("#0072BD", "#D95319", "#EDB120", "#7E2F8E")
# User-specified total robot mass for thrust normalization.
ROBOT_MASS_KG = 0.163
GRAVITY_M_S2 = 9.81


class SimulationCanvas(Canvas):
    def __init__(self):
        self.image = Image.new("RGB", SIZE, "white")
        self.draw = ImageDraw.Draw(self.image)

    def arrow(self, start, finish, color):
        length = np.linalg.norm(finish - start)
        direction = (finish - start) / length
        normal = np.array([-direction[1], direction[0]])
        head_length = min(57, 0.80 * length)
        head_base = finish - head_length * direction
        self.line([start, head_base + 6 * direction], color, 18)
        self.polygon([finish, head_base + 24 * normal, head_base - 24 * normal], color)

def draw_trajectory(canvas, body, foot, rotations, spring, model, touchdown, takeoff,
                    *, time, phases, apex_indices, bounds):
    (x0, x1), (y0, y1), (z0, z1) = bounds
    elev, azim = np.radians([25, -45])
    screen_x = [-np.sin(azim), np.cos(azim), 0.0]
    screen_y = [np.cos(azim)*np.sin(elev), np.sin(azim)*np.sin(elev), -np.cos(elev)]
    depth = np.array([np.cos(azim)*np.cos(elev), np.sin(azim)*np.cos(elev), np.sin(elev)])
    projection = np.column_stack([screen_x, screen_y])
    box = np.array(list(product((x0,x1), (y0,y1), (z0,z1)))) @ projection
    center = (box.min(axis=0) + box.max(axis=0)) / 2
    scale = min(2050 / np.ptp(box[:, 0]), 1940 / np.ptp(box[:, 1]))

    def screen(xyz):
        return (np.asarray(xyz) @ projection - center) * scale + [PLOT_CENTER, 1020]

    def ticks(low, high, spacing):
        return np.round(np.arange(np.ceil(low / spacing) * spacing, high + 1e-9, spacing), 10)

    for face, fill in (
        ([(x0,y0,z0), (x0,y1,z0), (x0,y1,z1), (x0,y0,z1)], "#f4f4f4"),
        ([(x0,y1,z0), (x1,y1,z0), (x1,y1,z1), (x0,y1,z1)], "#eeeeee"),
        ([(x0,y0,z0), (x1,y0,z0), (x1,y1,z0), (x0,y1,z0)], "#f3f3f3"),
    ):
        canvas.polygon(screen(face), fill, "#cbcbcb")
    for x in ticks(x0, x1, 0.1):
        canvas.line(screen([(x,y0,z0), (x,y1,z0), (x,y1,z1)]), "#b8b8b8")
    for y in ticks(y0, y1, 0.1):
        canvas.line(screen([(x0,y,z1), (x0,y,z0), (x1,y,z0)]), "#b8b8b8")
    for z in ticks(max(0.2, z0), z1, 0.2):
        canvas.line(screen([(x0,y0,z), (x0,y1,z), (x1,y1,z)]), "#b8b8b8")
    canvas.line(screen([(x0,y0,z0), (x1,y0,z0), (x1,y1,z0), (x1,y1,z1)]), "#303030", 4)
    for x in ticks(x0, x1, 0.2):
        canvas.text(screen((x,y0,z0)) + [-18,18], f"{x+0.0:.1f}", 39, anchor="mt")
    for y in ticks(y0, y1, 0.2):
        canvas.text(screen((x1,y,z0)) + [24,19], f"{y+0.0:.1f}", 39, anchor="mt")
    for z in ticks(z0, z1, 0.2):
        canvas.text(screen((x1,y1,z)) + [30,0], f"{z+0.0:.1f}", 39,
                    anchor="lm")
    canvas.rotated_text(screen(((x0+x1)/2,y0,z0)) + [-70,106], "Relative X (m)", -18)
    canvas.rotated_text(screen((x1,(y0+y1)/2,z0)) + [78,113], "Relative Y (m)", 18)
    canvas.rotated_text(screen((x1,y1,0.55)) + [117,0], "Height (m)", 90)

    ground = foot * [1, 1, 0]
    # The silhouette of each vertical surface is bounded by the foot path,
    # its projection at z=0, and the connecting vertical edges.
    translucent = ImageDraw.Draw(canvas.image, "RGBA")
    for start, end, color in phases:
        flight_path = screen(foot[start:end+1])
        ground_path = screen(ground[start:end+1])
        perimeter = np.concatenate((flight_path, ground_path[::-1]))
        opacity = 190 if color == STANCE else PHASE_ALPHA
        edge = ImageColor.getrgb(GRAY) if color == STANCE else color
        translucent.polygon([tuple(point) for point in perimeter], fill=(*color, opacity))
        translucent.line([tuple(point) for point in ground_path], fill=(*edge, 190), width=6)
        translucent.line([tuple(ground_path[0]), tuple(flight_path[0])], fill=(*edge, 145), width=4)
        translucent.line([tuple(ground_path[-1]), tuple(flight_path[-1])], fill=(*edge, 145), width=4)

    for apex in apex_indices:
        top, base = screen([foot[apex], ground[apex]])
        # Both points share the same x and y in world coordinates.
        np.testing.assert_allclose(top[0], base[0], atol=1e-9)
        for y in np.arange(top[1], base[1], 24):
            canvas.line([(top[0], y), (base[0], min(y+13, base[1]))], "#5c626b", 5)
        canvas.draw.ellipse(tuple(np.r_[base-8, base+8]), outline="#5c626b", width=3, fill="white")

    meshes, silhouettes, arrows = [], [], []
    for start, end, color in ((0, touchdown, BLUE), (takeoff, len(foot)-1, ORANGE)):
        canvas.line(screen(foot[start:end+1]), color, 15)
        ghost_indices = np.rint(np.linspace(start, end, 7)).astype(int)
        silhouettes.append(ghost_indices)
        base_color = np.asarray(ImageColor.getrgb(color))
        for order, i in enumerate(ghost_indices):
            anchor = model.foot_center_local(spring[i])
            alpha = 0.42 + 0.55 * order / len(ghost_indices)
            triangles, colors = [], []
            for part, part_color in model.local_mesh_parts(spring[i]):
                geometry = anchor + GHOST_SCALE * (part - anchor)
                triangles.append(body[i] + (geometry @ rotations[i].T))
                tint = 0.68 + 0.32 * np.mean(ImageColor.getrgb(part_color)) / 255
                rgb = tuple(np.rint(255*(1-alpha) + alpha*tint*base_color).astype(int))
                colors.extend([rgb] * len(part))
            meshes.append((np.concatenate(triangles), colors))
        arrow_color = "#174b78" if color == BLUE else "#93430d"
        for a, b in ((0.09, 0.18), (0.82, 0.92)):
            i, j = np.rint(start + (end-start)*np.array([a,b])).astype(int)
            arrows.append((screen(foot[[i,j]]), arrow_color))

    for triangles, colors in sorted(meshes, key=lambda mesh: np.mean(mesh[0] @ depth)):
        pixels = screen(triangles)
        for i in np.argsort((triangles @ depth).mean(axis=1)):
            canvas.polygon(pixels[i], colors[i])

    for points, color in arrows:
        canvas.arrow(*points, color)

    stance_path = screen(foot[touchdown:takeoff+1])
    canvas.line(stance_path, "white", 14)
    canvas.line(stance_path, GRAY, 8)

    ink = "#25313b"
    def symbol(point, name, size=21):
        px, py = point
        if name == "Start":
            shape = [(px, py-size), (px-size, py+size*0.78), (px+size, py+size*0.78)]
        elif name == "Corner":
            shape = [(px, py-size), (px+size, py), (px, py+size), (px-size, py)]
            canvas.draw.polygon(shape, outline=ink, width=5)
            return
        else:
            shape = [(px-size*0.79, py-size*0.79), (px+size*0.79, py-size*0.79),
                     (px+size*0.79, py+size*0.79), (px-size*0.79, py+size*0.79)]
        canvas.polygon(shape, ink, "white")

    legend_label = "Jump corner"
    legend_left = PLOT_LEFT
    for y, color in ((96, BLUE), (154, ORANGE)):
        canvas.line([(legend_left, y), (legend_left+90, y)], color, 12)
        canvas.text((legend_left+113, y), legend_label, 43)
        sign_x = legend_left + 121 + font(43).getlength(legend_label)
        sign_y = y - 13
        canvas.line([(sign_x - 8, sign_y), (sign_x + 8, sign_y)], ink, 3)
        if color == ORANGE:
            canvas.line([(sign_x, sign_y - 8), (sign_x, sign_y + 8)], ink, 3)
    for offset, i, label in ((14, 0, "Start"), (182, touchdown, "Corner"), (375, len(foot)-1, "Finish")):
        xpos = legend_left + offset
        symbol(screen(foot[i]), label)
        symbol((xpos, 220), label, 17)
        canvas.text((xpos + 32, 220), label, 37)

    for y, color in ((92, ASCENDING), (145, DESCENDING), (198, STANCE)):
        opacity = 255 if color == STANCE else PHASE_ALPHA
        edge = ImageColor.getrgb(GRAY) if color == STANCE else color
        swatch_left = legend_left + 536
        translucent.rectangle((swatch_left, y-13, swatch_left+63, y+13), fill=(*color, opacity))
        translucent.line([(swatch_left, y+13), (swatch_left+63, y+13)], fill=(*edge, 190), width=4)
        canvas.text((swatch_left+85, y), PHASE_NAMES[color], 39)

    stance_base = screen(ground[touchdown])
    label_center = stance_base + [0, 101]
    label = PHASE_NAMES[STANCE]
    margin = np.array([font(33).getlength(label) / 2 + 13, 23])
    canvas.line([stance_base + [0, 22], label_center - [0, margin[1]]], GRAY, 4)
    canvas.draw.rounded_rectangle(tuple(np.r_[label_center-margin, label_center+margin]),
                                  radius=7, fill=STANCE, outline="#c7cdd2", width=2)
    canvas.text(label_center, label, 33, ink, anchor="mm")

    for apex in apex_indices:
        point = screen(foot[apex])
        canvas.draw.ellipse(tuple(np.r_[point-10, point+10]), fill=ink, outline="white", width=3)
        ground_point = screen(ground[apex])
        label_center = point + 0.46 * (ground_point - point)
        label = f"Apex {foot[apex, 2]:.3f} m"
        margin = np.array([font(33).getlength(label)/2 + 11, 23])
        canvas.draw.rounded_rectangle(tuple(np.r_[label_center-margin, label_center+margin]),
                                      radius=7, fill="white", outline="#c7cdd2", width=2)
        canvas.text(label_center, label, 33, ink, anchor="mm")

    offsets = (
        ((-125,-75), (-140,-72), (-120,-70), (-120,-81), (25,-100), (8,-92), (-136,-55)),
        ((158,24), (155,-30), (-36,-102), (55,-115), (153,-67), (142,-65), (138,-60)),
    )
    for indices, label_offsets, color in zip(silhouettes, offsets, ("#285a83", "#9b4a10")):
        for i, offset in zip(indices, label_offsets):
            anchor = model.foot_center_local(spring[i])
            displayed_center = body[i] + (rotations[i] @ ((1-GHOST_SCALE) * anchor))
            point = screen(displayed_center)
            xy = screen(body[i]) + offset
            label = f"{time[i]:.3f} s"
            half_width = font(35).getlength(label) / 2 + 9
            if abs(offset[0]) < half_width:
                edge = xy + [0, 24]
            else:
                edge = xy + [-np.sign(offset[0]) * half_width, 0]
            canvas.line([point, edge], color, 3)
            canvas.draw.ellipse(tuple(np.r_[point-6, point+6]), fill=color, outline="white", width=1)
            box = (xy[0]-half_width, xy[1]-24, xy[0]+half_width, xy[1]+24)
            canvas.draw.rounded_rectangle(box, radius=7, fill="#ffffff", outline="#d8dfe4", width=2)
            canvas.text(xy, label, 35, color, anchor="mm")


def draw_histories(canvas, trace, td, to, phases, apex_indices):
    time = trace.t.to_numpy()
    angles = trace[["pitch_deg", "roll_deg"]].to_numpy()
    rates = trace[["measured_p_rad_s", "measured_q_rad_s"]].to_numpy()
    velocity = trace[["body_vx_world_m_s", "body_vy_world_m_s"]].to_numpy()
    thrust_n = trace[[f"motor{motor}_thrust_N" for motor in range(4)]].to_numpy()
    normalized_thrust = thrust_n / (ROBOT_MASS_KG * GRAVITY_M_S2)
    if not np.isfinite(np.column_stack((angles, rates, velocity, normalized_thrust))).all():
        raise ValueError("The attitude, velocity, and thrust channels must be finite.")
    angle_limit = 4 * np.ceil(np.abs(angles).max() / 4)
    angle_ticks = np.linspace(-angle_limit, angle_limit, 5)
    groups = (
        ("θ (°)", angles[:, :1], (ORANGE,), angle_ticks),
        ("φ (°)", angles[:, 1:], (BLUE,), angle_ticks),
        ("ω (rad/s)", rates, (BLUE, ORANGE), np.arange(-2, 3)),
        ("v (m/s)", velocity, (ORANGE, BLUE), np.arange(-.25, 1.251, .25)),
        ("Motor thrust Fᵢ/(mg)", normalized_thrust, MOTOR_COLORS, np.linspace(0, 0.30, 7)),
    )
    left, right = PLOT_LEFT, PLOT_RIGHT
    tick_step = 0.25
    x_ticks = np.r_[np.arange(0, time[-1] - tick_step / 2, tick_step), time[-1]]

    def x(seconds):
        return left + (right - left) * np.asarray(seconds) / time[-1]

    phase_fill = ImageDraw.Draw(canvas.image, "RGBA")
    for start, end, color in phases:
        center = x((time[start] + time[end]) / 2)
        title = PHASE_NAMES[color]
        half_width = font(35).getlength(title) / 2 + 16
        pill_color = (*color, 255 if color == STANCE else PHASE_ALPHA)
        ink = "#46515a" if color == STANCE else tuple(round(0.55 * channel) for channel in color)
        connector = "#a5afb8" if color == STANCE else color
        phase_fill.rounded_rectangle((center-half_width, 2048, center+half_width, 2092),
                                     radius=9, fill=pill_color)
        canvas.text((center, 2070), title, 35, ink, anchor="mm")
        canvas.line([(center, 2092), (center, 2110)], connector, 3)

    for row, (label, values, colors, y_ticks) in enumerate(groups):
        top = 2110 + row * 338
        bottom = top + 268
        lower = min(y_ticks[0], values.min())
        upper = max(y_ticks[-1], values.max())
        padding = 0.025 * (upper - lower)
        y_min, y_max = lower - padding, upper + padding

        def y(value):
            return top + (bottom - top) * (y_max - np.asarray(value)) / (y_max - y_min)

        canvas.draw.rectangle((left, top, right, bottom), fill="#fbfcfd")
        canvas.draw.rectangle((x(time[td]), top, x(time[to]), bottom), fill=STANCE)
        for start, end, color in phases:
            if color != STANCE:
                phase_fill.rectangle((x(time[start]), top, x(time[end]), bottom), fill=(*color, PHASE_ALPHA))
        for tick in x_ticks:
            canvas.line([(x(tick), top), (x(tick), bottom)], "#e5eaed", 2)
            if row == len(groups) - 1:
                tick_label = f"{tick:.3f}" if tick == time[-1] else f"{tick:.2f}"
                canvas.text((x(tick), bottom + 18), tick_label, 33, anchor="mt")
        for tick in y_ticks:
            color = "#b1bec7" if tick == 0 else "#e5eaed"
            canvas.line([(left, y(tick)), (right, y(tick))], color, 2)
            canvas.text((left-19, y(tick)), f"{tick:g}", 32, anchor="rm")
        for event in (td, to):
            canvas.line([(x(time[event]), top), (x(time[event]), bottom)], "#a5afb8", 3)
        for apex in apex_indices:
            x_apex = x(time[apex])
            for y_top in range(top, bottom, 19):
                canvas.line([(x_apex, y_top), (x_apex, min(y_top+10, bottom))], "#626c75", 3)
        width = 4 if row == len(groups) - 1 else 7
        for component, color in zip(values.T, colors):
            canvas.line(np.column_stack((x(time), y(component))), color, width)
        canvas.draw.rectangle((left, top, right, bottom), outline="#687582", width=3)
        canvas.rotated_text(np.array([82, (top+bottom)/2]), label, 90, 40)
    canvas.text(((left+right)/2, bottom+80), "t (s)", 42, anchor="mt")


def save_figure(image, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix.lower() != ".pdf":
        image.save(output, dpi=(DPI, DPI), optimize=True)
        return

    from reportlab.lib.utils import ImageReader
    from reportlab.pdfgen.canvas import Canvas as PdfCanvas

    width, height = (pixels * 72 / DPI for pixels in image.size)
    pdf = PdfCanvas(str(output), pagesize=(width, height), invariant=True)
    pdf.drawImage(ImageReader(image), 0, 0, width=width, height=height)
    pdf.showPage()
    pdf.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Output image or PDF (PDF requires ReportLab).")
    args = parser.parse_args()

    trace = pd.read_csv(INPUT / "750_trace_ctbr_motors.csv")
    events = json.loads((INPUT / "750_replay_events.json").read_text(encoding="utf-8"))
    touchdown, takeoff, final_touchdown = (events[key] for key in ("B_index", "W_takeoff_index", "C_index"))
    if not (0 < touchdown < takeoff < final_touchdown - 1 < len(trace) - 1):
        raise ValueError("The event indices must span two jumps and one stance.")
    # End both views one sample before the final touchdown impact.
    trace = trace.iloc[:final_touchdown]
    time = trace.t.to_numpy()
    finish = len(time) - 1
    if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
        raise ValueError("The trace must have finite, strictly increasing timestamps.")
    position = trace[["root_x", "root_y", "root_z"]].to_numpy()
    foot = trace[["foot_x", "foot_y", "foot_z"]].to_numpy(copy=True)
    origin = np.r_[foot[touchdown, :2], 0.0]
    foot -= origin
    body = position - origin
    spring = trace.spring.to_numpy()
    with np.load(GEOMETRY) as asset:
        model = HopperModelGeometry(**{name: value.item() if value.ndim == 0 else value
                                      for name, value in asset.items()})

    rpy = trace[["roll_deg", "pitch_deg", "yaw_deg"]].to_numpy()
    rotations = np.stack([rotation_matrix_xyz(angles) for angles in rpy])
    points = np.concatenate((body, foot))
    low = np.floor((points.min(axis=0) - [0.14, 0.14, 0]) * 10) / 10
    high = np.ceil((points.max(axis=0) + [0.16, 0.16, 0.10]) * 10) / 10
    low[2] = 0
    air_intervals = ((0, touchdown), (takeoff, finish))
    apex_indices = tuple(start + np.argmax(foot[start:end+1, 2]) for start, end in air_intervals)
    assert all(start < apex < end for (start, end), apex in zip(air_intervals, apex_indices))
    first_apex, second_apex = apex_indices
    phases = [
        (0, first_apex, ASCENDING),
        (first_apex, touchdown, DESCENDING),
        (touchdown, takeoff, STANCE),
        (takeoff, second_apex, ASCENDING),
        (second_apex, finish, DESCENDING),
    ]
    canvas = SimulationCanvas()
    draw_trajectory(canvas, body, foot, rotations, spring, model, touchdown, takeoff,
                    time=time, phases=phases, apex_indices=apex_indices, bounds=tuple(zip(low, high)))
    draw_histories(canvas, trace, touchdown, takeoff, phases, apex_indices)

    save_figure(canvas.image, args.output)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
