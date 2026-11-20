"""Mesh primitives and pose geometry for the Corner Jump figure."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HopperModelGeometry:
    body_size_m: np.ndarray
    arm_length_m: float
    arm_radius_m: float
    arm_angles_deg: tuple[float, ...]
    motor_offset_m: float
    motor_radius_m: float
    motor_height_m: float
    base_triangles: np.ndarray
    leg_triangles_q0: np.ndarray
    base_bounds_m: np.ndarray
    leg_bounds_q0_m: np.ndarray
    rod_center_xy_m: np.ndarray
    rod_top_q0_m: float
    rod_bottom_q0_m: float
    rod_radius_m: float
    foot_radius_m: float
    spring_centers_xy_m: np.ndarray
    spring_top_m: float
    spring_bottom_m: float
    spring_coil_radius_m: float
    spring_wire_radius_m: float
    spring_turns: int

    def leg_triangles(self, joint_position_m: float) -> np.ndarray:
        return self.leg_triangles_q0 + (0.0, 0.0, joint_position_m)

    def foot_center_local(self, joint_position_m: float) -> np.ndarray:
        return np.array(
            [
                self.rod_center_xy_m[0],
                self.rod_center_xy_m[1],
                self.rod_bottom_q0_m + joint_position_m,
            ]
        )

    def local_mesh_parts(self, joint_position_m: float) -> tuple[tuple[np.ndarray, str], ...]:
        parts: list[tuple[np.ndarray, str]] = [
            (box_triangles(self.body_size_m), "#337fcc"),
        ]
        for angle_deg in self.arm_angles_deg:
            arm = cylinder_triangles(self.arm_radius_m, self.arm_length_m, 16)
            arm_rotation = rotation_matrix_xyz((0.0, 90.0, angle_deg))
            parts.append((arm @ arm_rotation.T, "#1a1a1a"))

        motor_positions = (
            (-self.motor_offset_m, self.motor_offset_m, 0.0),
            (-self.motor_offset_m, -self.motor_offset_m, 0.0),
            (self.motor_offset_m, -self.motor_offset_m, 0.0),
            (self.motor_offset_m, self.motor_offset_m, 0.0),
        )
        for index, motor_position in enumerate(motor_positions):
            motor = cylinder_triangles(self.motor_radius_m, self.motor_height_m, 20)
            parts.append(
                (
                    motor + np.asarray(motor_position),
                    "#cc1a1a" if index in (1, 3) else "#1a1a1a",
                )
            )

        parts.extend(
            [
                (self.base_triangles, "#0d0d0d"),
                (self.leg_triangles(joint_position_m), "#e6bf1a"),
            ]
        )
        rod_center_z = 0.5 * (self.rod_top_q0_m + self.rod_bottom_q0_m) + joint_position_m
        rod = cylinder_triangles(
            self.rod_radius_m,
            self.rod_top_q0_m - self.rod_bottom_q0_m,
            16,
        )
        rod += (
            self.rod_center_xy_m[0],
            self.rod_center_xy_m[1],
            rod_center_z,
        )
        parts.append((rod, "#9e9e9e"))
        foot = sphere_triangles(self.foot_radius_m, 8, 16)
        foot += self.foot_center_local(joint_position_m)
        parts.append((foot, "#ff0000"))

        for spring_center in self.spring_centers_xy_m:
            parts.append(
                (
                    helical_spring_triangles(
                        spring_center,
                        self.spring_top_m,
                        self.spring_bottom_m,
                        self.spring_coil_radius_m,
                        self.spring_wire_radius_m,
                        self.spring_turns,
                    ),
                    "#141414",
                )
            )
        return tuple(parts)


def rotation_matrix_xyz(rotate_deg) -> np.ndarray:
    rx, ry, rz = np.radians(np.asarray(rotate_deg, dtype=float))
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)
    rotate_x = np.array(((1.0, 0.0, 0.0), (0.0, cx, -sx), (0.0, sx, cx)))
    rotate_y = np.array(((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy)))
    rotate_z = np.array(((cz, -sz, 0.0), (sz, cz, 0.0), (0.0, 0.0, 1.0)))
    return rotate_z @ rotate_y @ rotate_x


def box_triangles(size_m: np.ndarray) -> np.ndarray:
    half = 0.5 * np.asarray(size_m)
    vertices = np.array(
        [
            (-half[0], -half[1], -half[2]),
            (half[0], -half[1], -half[2]),
            (half[0], half[1], -half[2]),
            (-half[0], half[1], -half[2]),
            (-half[0], -half[1], half[2]),
            (half[0], -half[1], half[2]),
            (half[0], half[1], half[2]),
            (-half[0], half[1], half[2]),
        ]
    )
    faces = np.array(
        [
            (0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6),
            (0, 5, 1), (0, 4, 5), (1, 6, 2), (1, 5, 6),
            (2, 7, 3), (2, 6, 7), (3, 4, 0), (3, 7, 4),
        ]
    )
    return vertices[faces]


def cylinder_triangles(radius_m: float, height_m: float, segments: int) -> np.ndarray:
    angles = np.linspace(0.0, 2.0 * np.pi, segments, endpoint=False)
    lower = np.column_stack(
        (radius_m * np.cos(angles), radius_m * np.sin(angles), np.full(segments, -0.5 * height_m))
    )
    upper = lower.copy()
    upper[:, 2] = 0.5 * height_m
    triangles = []
    for index in range(segments):
        following = (index + 1) % segments
        triangles.extend(
            [
                (lower[index], lower[following], upper[following]),
                (lower[index], upper[following], upper[index]),
                ((0.0, 0.0, -0.5 * height_m), lower[following], lower[index]),
                ((0.0, 0.0, 0.5 * height_m), upper[index], upper[following]),
            ]
        )
    return np.asarray(triangles, dtype=float)


def sphere_triangles(radius_m: float, latitude_segments: int, longitude_segments: int) -> np.ndarray:
    triangles = []
    for latitude in range(latitude_segments):
        phi0 = -0.5 * np.pi + np.pi * latitude / latitude_segments
        phi1 = -0.5 * np.pi + np.pi * (latitude + 1) / latitude_segments
        for longitude in range(longitude_segments):
            theta0 = 2.0 * np.pi * longitude / longitude_segments
            theta1 = 2.0 * np.pi * (longitude + 1) / longitude_segments
            points = []
            for phi, theta in ((phi0, theta0), (phi0, theta1), (phi1, theta1), (phi1, theta0)):
                points.append(
                    radius_m
                    * np.array((np.cos(phi) * np.cos(theta), np.cos(phi) * np.sin(theta), np.sin(phi)))
                )
            triangles.extend(((points[0], points[1], points[2]), (points[0], points[2], points[3])))
    return np.asarray(triangles)


def helical_spring_triangles(
    center_xy_m: np.ndarray,
    z_top_m: float,
    z_bottom_m: float,
    coil_radius_m: float,
    wire_radius_m: float,
    turns: int,
) -> np.ndarray:
    samples_per_turn = 16
    ring_segments = 8
    total_samples = turns * samples_per_turn + 1
    rings = np.empty((total_samples, ring_segments, 3), dtype=float)
    vertical = np.array((0.0, 0.0, 1.0))
    for sample in range(total_samples):
        phase = sample / (total_samples - 1)
        angle = 2.0 * np.pi * turns * phase
        center = np.array(
            (
                center_xy_m[0] + coil_radius_m * np.cos(angle),
                center_xy_m[1] + coil_radius_m * np.sin(angle),
                z_top_m + phase * (z_bottom_m - z_top_m),
            )
        )
        radial = np.array((np.cos(angle), np.sin(angle), 0.0))
        for ring_index in range(ring_segments):
            ring_angle = 2.0 * np.pi * ring_index / ring_segments
            rings[sample, ring_index] = center + wire_radius_m * (
                np.cos(ring_angle) * radial + np.sin(ring_angle) * vertical
            )
    triangles = []
    for sample in range(total_samples - 1):
        for ring_index in range(ring_segments):
            following = (ring_index + 1) % ring_segments
            triangles.extend(
                (
                    (rings[sample, ring_index], rings[sample, following], rings[sample + 1, following]),
                    (rings[sample, ring_index], rings[sample + 1, following], rings[sample + 1, ring_index]),
                )
            )
    return np.asarray(triangles)
