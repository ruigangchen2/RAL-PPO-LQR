"""Render the hardware turn and its directional attitude from one flight log."""

from __future__ import annotations

import argparse
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image, ImageColor, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "shared_v41_square_run"
sys.path.insert(0, str(SHARED))
from hopper_model_geometry import load_hopper_model_geometry, rotation_matrix_xyz

RUN = "20261106_170224_960207000"
BLUE, ORANGE = "#3b78a8", "#e07a1f"
GRAY = "#727981"
GHOST_SCALE = 0.72
SIZE = (2552, 2840)


def load_samples():
    flight = pd.read_csv(SHARED / f"ppo_flight_{RUN}.csv.gz")
    hops = pd.read_csv(SHARED / "square_hop_metrics.csv").set_index("hop")
    start, end = hops.at[16, "takeoff_time_s"], hops.at[17, "landing_time_s"]
    rows = flight.loc[flight.monotonic.between(start, end)].copy()
    time = rows.monotonic.to_numpy() - start
    contact = rows.contact.to_numpy()
    edges = np.flatnonzero(np.diff(contact)) + 1
    if len(edges) != 3 or contact[edges].tolist() != [1, 0, 1] or np.any(np.diff(time) <= 0):
        raise ValueError("Expected one stance between the two logged hops")
    np.testing.assert_allclose(
        rows.monotonic.iloc[edges], [hops.at[16, "landing_time_s"], hops.at[17, "takeoff_time_s"], end],
        rtol=0, atol=1e-8,
    )
    touchdown, takeoff, _ = map(int, edges)
    return rows, time, touchdown, takeoff


@lru_cache
def font(size):
    for face in ("/System/Library/Fonts/Supplemental/Arial.ttf", "Arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            continue
    from matplotlib import get_data_path

    return ImageFont.truetype(Path(get_data_path()) / "fonts/ttf/DejaVuSans.ttf", size)


class Canvas:
    def __init__(self):
        self.image = Image.new("RGB", SIZE, "white")
        self.draw = ImageDraw.Draw(self.image)

    def text(self, position, label, size=37, color="#232a31", anchor="lm"):
        self.draw.text(tuple(position), label, font=font(size), fill=color, anchor=anchor)

    def rotated_text(self, position, label, angle, size=46):
        left, _, right, bottom = font(size).getbbox(label)
        layer = Image.new("RGBA", (right-left+16, bottom+16))
        ImageDraw.Draw(layer).text((8, 2), label, font=font(size), fill="#232a31")
        layer = layer.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
        x, y = position - np.array(layer.size) / 2
        self.image.paste(layer, (round(x), round(y)), layer)

    def line(self, positions, color, width=3):
        self.draw.line([tuple(point) for point in positions], fill=color, width=width, joint="curve")

    def polygon(self, positions, color, outline=None):
        self.draw.polygon([tuple(point) for point in positions], fill=color, outline=outline)

    def arrow(self, start, finish, color):
        direction = (finish-start) / np.linalg.norm(finish-start)
        normal = np.array([-direction[1], direction[0]])
        self.line([start, finish-18*direction], color, 13)
        self.polygon([finish, finish-42*direction+18*normal, finish-42*direction-18*normal], color)

    def diamond(self, position, color):
        self.polygon(np.asarray(position) + [[0,-15],[15,0],[0,15],[-15,0]], color)


def draw_trajectory(canvas, body, foot, rotations, spring, model, touchdown, takeoff,
                    *, legend=None, caption=None, local_axes=False, bounds=None, left_turn=False):
    # Keep the enlarged orthographic view, mesh scale, and wall padding of the
    # existing figure. The origin moves to the corner in XY only.
    x0, x1 = -0.24, 0.78
    y0, y1 = -0.78, 0.24
    z0, z1 = min(0.0, float(foot[:, 2].min()) - 0.02), 1.12
    if bounds is not None:
        (x0, x1), (y0, y1), (z0, z1) = bounds
    # Left turns use the symmetric camera so the two arcs stay distinct.
    side = -1 if left_turn else 1
    view_flip = np.array([side, 1, 1])
    elev, azim = np.radians([25, -45])
    screen_x = [-np.sin(azim), np.cos(azim), 0.0]
    screen_y = [np.cos(azim)*np.sin(elev), np.sin(azim)*np.sin(elev), -np.cos(elev)]
    depth = np.array([np.cos(azim)*np.cos(elev), np.sin(azim)*np.cos(elev), np.sin(elev)])
    projection = np.column_stack([screen_x, screen_y])
    box = np.array(list(product((x0,x1), (y0,y1), (z0,z1)))) @ projection
    center = (box.min(axis=0) + box.max(axis=0)) / 2
    scale = min(2050 / np.ptp(box[:, 0]), 1940 / np.ptp(box[:, 1]))

    def screen(xyz):
        return (np.asarray(xyz) @ projection - center) * scale * [side, 1] + [1241, 1020]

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
        canvas.text(screen((x,y0,z0)) + [-18*side,18], f"{side*x+0.0:.1f}", 39, anchor="mt")
    for y in ticks(y0, y1, 0.2):
        canvas.text(screen((x1,y,z0)) + [24*side,19], f"{y+0.0:.1f}", 39, anchor="mt")
    for z in ticks(z0, z1, 0.2):
        canvas.text(screen((x1,y1,z)) + [30*side,0], f"{z+0.0:.1f}", 39,
                    anchor="lm" if side == 1 else "rm")
    x_name, y_name = ("Local X (m)", "Local Y (m)") if local_axes else ("Relative X (m)", "Relative Y (m)")
    canvas.rotated_text(screen(((x0+x1)/2,y0,z0)) + [-70*side,106], x_name, -18*side)
    canvas.rotated_text(screen((x1,(y0+y1)/2,z0)) + [78*side,113], y_name, 18*side)
    canvas.rotated_text(screen((x1,y1,0.55)) + [139*side,0], "Height (m)", 90)

    body, foot = body * view_flip, foot * view_flip
    canvas.line(screen(foot[touchdown:takeoff+1]), GRAY, 9)
    meshes = []
    for start, end, color in ((0, touchdown, BLUE), (takeoff, len(foot)-1, ORANGE)):
        canvas.line(screen(foot[start:end+1]), color, 15)
        ghost_indices = np.rint(np.linspace(start, end, 7)).astype(int)
        base_color = np.asarray(ImageColor.getrgb(color))
        for order, i in enumerate(ghost_indices):
            anchor = model.foot_center_local(spring[i])
            alpha = 0.42 + 0.55 * order / len(ghost_indices)
            triangles, colors = [], []
            for part, part_color in model.local_mesh_parts(spring[i]):
                geometry = anchor + GHOST_SCALE * (part - anchor)
                triangles.append(body[i] + (geometry @ rotations[i].T) * view_flip)
                tint = 0.68 + 0.32 * np.mean(ImageColor.getrgb(part_color)) / 255
                rgb = tuple(np.rint(255*(1-alpha) + alpha*tint*base_color).astype(int))
                colors.extend([rgb] * len(part))
            meshes.append((np.concatenate(triangles), colors))
        for a, b in ((0.10, 0.17), (0.83, 0.90)):
            i, j = np.rint(start + (end-start)*np.array([a,b])).astype(int)
            canvas.arrow(*screen(foot[[i,j]]), color)

    for triangles, colors in sorted(meshes, key=lambda mesh: np.mean(mesh[0] @ depth)):
        pixels = screen(triangles)
        for i in np.argsort((triangles @ depth).mean(axis=1)):
            canvas.polygon(pixels[i], colors[i])
    canvas.diamond(screen(foot[touchdown]), "#222222")
    for i, label, offset in ((0, "start", (17,23)), (touchdown, "corner", (20,-14)),
                             (len(foot)-1, "finish", (20,22))):
        canvas.text(screen(foot[i]) + offset, label, 36)
    legend = legend or ("Hop 16   •   Pitch direction (+Y)", "Hop 17   •   Roll direction (+X)")
    for y, color, label in zip((95, 150), (BLUE, ORANGE), legend):
        canvas.line([(132,y), (228,y)], color, 13)
        canvas.text((248,y), label, 43)
    if caption:
        canvas.text((132, 220), caption, 33, color="#54616c")


def directional_tilts(rotations):
    """Signed tilt toward the incoming (+Y) and lateral (+X) axes."""
    body_up = rotations[:, :, 2]
    return np.degrees(np.arctan2(body_up[:, [1, 0]], body_up[:, 2:3]))


def draw_angles(canvas, time, height, rotations, touchdown, takeoff, *, angle_limits=None):
    pitch, roll = directional_tilts(rotations).T
    first_apex = np.argmax(height[:touchdown+1])
    second_apex = takeoff + np.argmax(height[takeoff:])
    edges = time[[0, first_apex, touchdown, takeoff, second_apex, -1]]
    left, right = 187, 2470

    def x(t):
        return left + (right-left) * np.asarray(t) / time[-1]

    shade = ("#e8f2fa", "#f1f6fa", "#ebedf0", "#fff0e2", "#fcf5ee")
    for row, (label, color, values) in enumerate((("Pitch (°)", BLUE, pitch), ("Roll (°)", ORANGE, roll))):
        top = 2190 + 268 * row
        bottom = top + 201
        low, high = angle_limits or (
            min(-5, 5*np.floor(values.min()/5)), max(5, 5*np.ceil(values.max()/5))
        )

        def y(v):
            return bottom - (bottom-top)*(np.asarray(v)-low)/(high-low)

        for t0, t1, fill in zip(edges[:-1], edges[1:], shade):
            canvas.draw.rectangle((x(t0), top, x(t1), bottom), fill=fill)
        for tick in np.arange(0, time[-1], 0.25):
            canvas.line([(x(tick),top),(x(tick),bottom)], "#d8dce0", 2)
            if row == 1:
                canvas.text((x(tick),bottom+11), f"{tick:.2f}", 32, anchor="mt")
        tick_step = 10 if high - low > 40 else 5
        for tick in np.arange(np.ceil(low / tick_step) * tick_step, high + 1, tick_step):
            canvas.line([(left,y(tick)),(right,y(tick))], "#949da6" if tick == 0 else "#d8dce0", 2)
            canvas.text((left-13,y(tick)), f"{tick:g}", 27 if tick_step == 10 else 31, anchor="rm")
        for t in edges[1:-1]:
            for dash in range(top,bottom,17):
                canvas.line([(x(t),dash), (x(t),min(dash+9,bottom))], "#727981", 3)
        canvas.line(np.column_stack((x(time),y(values))), color, 8)
        canvas.draw.rectangle((left,top,right,bottom), outline="#252525", width=3)
        canvas.line([(30, (top+bottom)/2-31),(72, (top+bottom)/2-31)], color, 8)
        canvas.text((30,(top+bottom)/2), label, 31, color)

    for t0, t1, label in zip(edges[:-1], edges[1:],
                             ("Ascending", "Descending", "Stance", "Ascending", "Descending")):
        canvas.text((x((t0+t1)/2), 2149), label, 39, anchor="mm")
    canvas.text(((left+right)/2, 2719), "Time from first takeoff (s)", 37, anchor="mt")
    canvas.text(((left+right)/2, 2782), "Directional tilts from logged attitude. Positive pitch: +Y. Positive roll: +X.",
                30, anchor="mt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced_figures/01_turn_jump_roll_pitch.png")
    args = parser.parse_args()
    rows, time, touchdown, takeoff = load_samples()
    model = load_hopper_model_geometry(SHARED / "model")
    body = rows[["fused_x", "fused_y", "fused_z"]].to_numpy(copy=True)
    body[:, :2] -= body[touchdown, :2].copy()
    logged_rpy_deg = np.degrees(rows[["roll", "pitch", "yaw"]].to_numpy())
    rotations = np.stack([rotation_matrix_xyz(angles) for angles in logged_rpy_deg])
    spring = rows.spring_position.to_numpy()
    local_foot = np.stack([model.foot_center_local(value) for value in spring])
    foot = body + np.einsum("nij,nj->ni", rotations, local_foot)

    canvas = Canvas()
    draw_trajectory(canvas, body, foot, rotations, spring, model, touchdown, takeoff)
    draw_angles(canvas, time, body[:, 2], rotations, touchdown, takeoff)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.image.save(args.output, dpi=(300, 300), optimize=True)
    print(f"{args.output} | {len(rows)} samples | CSV lines {rows.index[0]+2}–{rows.index[-1]+2}")
    print(f"Touchdown {time[touchdown]:.6f} s | second takeoff {time[takeoff]:.6f} s")


if __name__ == "__main__":
    main()
