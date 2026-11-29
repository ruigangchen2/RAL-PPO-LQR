"""Read the visible geometry of the composed Isaac hopper asset."""

from contextlib import nullcontext
from dataclasses import dataclass
from importlib.util import find_spec
import os
from pathlib import Path
import sys
import sysconfig

import numpy as np

from hopper_model_geometry import box_triangles, cylinder_triangles, sphere_triangles


@dataclass(frozen=True)
class UsdHopperGeometry:
    parts: tuple[tuple[np.ndarray, tuple[float, ...], bool], ...]
    foot_at_rest: np.ndarray

    def foot_center_local(self, joint_position_m: float) -> np.ndarray:
        return self.foot_at_rest + (0.0, 0.0, joint_position_m)

    def local_mesh_parts(self, joint_position_m: float):
        displacement = (0.0, 0.0, joint_position_m)
        return tuple((mesh + displacement if on_leg else mesh, color) for mesh, color, on_leg in self.parts)


def load_usd_hopper(path: Path) -> UsdHopperGeometry:
    dll_context = nullcontext()
    if find_spec("pxr") is None:
        cache = Path(sysconfig.get_path("purelib")) / "isaacsim" / "extscache"
        usd_extension = next(cache.glob("omni.usd.libs-*"), None)
        if usd_extension is None:
            raise RuntimeError("OpenUSD or the Isaac Sim USD runtime is required to read --model-usd")
        sys.path.insert(0, str(usd_extension))
        dll_context = os.add_dll_directory(str(usd_extension / "bin"))
    with dll_context:
        return read_usd_hopper(path)


def read_usd_hopper(path: Path) -> UsdHopperGeometry:
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path.resolve()))
    # The appearance layer overrides geometry but leaves unit and axis metadata in its base layer.
    metadata = {}
    for layer in reversed(stage.GetLayerStack(includeSessionLayers=False)):
        for key in ("metersPerUnit", "upAxis"):
            if layer.pseudoRoot.HasInfo(key):
                metadata[key] = layer.pseudoRoot.GetInfo(key)
    if metadata.get("upAxis") != "Z" or "metersPerUnit" not in metadata:
        raise ValueError("Expected a Z-up hopper asset with authored distance units")

    unit = float(metadata["metersPerUnit"])
    root = stage.GetDefaultPrim()
    foot = stage.GetPrimAtPath(root.GetPath().AppendChild("SpringLeg"))
    cache = UsdGeom.XformCache()
    foot_matrix = np.asarray(cache.ComputeRelativeTransform(foot, root)[0])
    parts = []
    for prim in Usd.PrimRange(root):
        gprim = UsdGeom.Gprim(prim)
        if not gprim or gprim.ComputeVisibility() == UsdGeom.Tokens.invisible:
            continue
        color = gprim.GetDisplayColorAttr().Get()
        if not color:
            continue
        triangles = usd_triangles(prim, UsdGeom)
        matrix = np.asarray(cache.ComputeRelativeTransform(prim, root)[0])
        triangles = (triangles @ matrix[:3, :3] + matrix[3, :3]) * unit
        parts.append((triangles, tuple(color[0]), prim.GetPath().HasPrefix(foot.GetPath())))
    return UsdHopperGeometry(tuple(parts), foot_matrix[3, :3] * unit)


def usd_triangles(prim, geom) -> np.ndarray:
    if prim.IsA(geom.Mesh):
        mesh = geom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get())
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        width = int(counts[0])
        if not np.all(counts == width) or width not in (3, 4):
            raise ValueError(f"Expected triangular or quadrilateral faces at {prim.GetPath()}")
        faces = indices.reshape(-1, width)
        if width == 4:
            faces = np.concatenate((faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]))
        return points[faces]
    if prim.IsA(geom.Cube):
        return box_triangles(np.full(3, geom.Cube(prim).GetSizeAttr().Get()))
    if prim.IsA(geom.Cylinder):
        cylinder = geom.Cylinder(prim)
        if cylinder.GetAxisAttr().Get() != "Z":
            raise ValueError(f"Expected local Z axis at {prim.GetPath()}")
        return cylinder_triangles(cylinder.GetRadiusAttr().Get(), cylinder.GetHeightAttr().Get(), 20)
    if prim.IsA(geom.Sphere):
        return sphere_triangles(geom.Sphere(prim).GetRadiusAttr().Get(), 8, 16)
    raise ValueError(f"Unsupported hopper geometry at {prim.GetPath()}")
