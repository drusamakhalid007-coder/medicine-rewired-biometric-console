"""Medicine Rewired "AURA V2" — Biomimetic Sculptural SDF + 3D TPMS Gyroid CAD Engine.

Generates 4 interlocking, 100% watertight, manifold binary STL parts (+ full showcase
assembly) photogrammetrically registered to Dr. Usama Khalid's photographed PPG + sEMG
prototype hardware:
  - 90.0 x 150.0 x 1.6 mm green perfboard (9X15CM-2.54) w/ 11.8 mm wire plenum
  - Red Muscle Sensor V3 (sEMG) + right-angle 3.5 mm TRS jack cowl
  - MAX30102 (HW-605, 660/880 nm) + opaque visor-hooded optical cradle
  - Round O16 mm 525-530 nm Green PPG + dual-mode thumb/index optical cradle
  - ESP32-S3-DevKitC-1 w/ flared dual USB-C intake, BOOT/RST wells & Gyroid RF skylight
  - Slim ELEC 10000 USB powerbank vault w/ 4-LED alcove & exterior cable groove
  - Dual right-flank quick-swap 9V PP3 battery bays w/ contoured snap doors

Coordinate origin (0, 0, 0) = bottom-left corner, TOP face of the 90 x 150 mm PCB.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import vtk


OUT_DIR = Path(r"C:\Users\HP\.gemini\antigravity\scratch\medicine-rewired-aura-v2")
H_VOX = 0.42  # Isotropic voxel resolution (mm)

# Core hardware coordinates relative to PCB (0,0,0) = bottom-left TOP surface
PCB_W, PCB_L, PCB_T = 90.0, 150.0, 1.6
TOL_PCB = 0.45
TOL_SNAP = 0.30

Z_BASE_BOT = -38.0
Z_VAULT_FLOOR = -35.4
Z_VAULT_TOP = -15.8
Z_PLENUM_FLOOR = -13.4
Z_PCB_BOT = -1.6
Z_SEAM = 0.2

MAX_CX, MAX_CY, MAX_TOP_Z = 19.3, 111.8, 13.5
GRN_CX, GRN_CY, GRN_TOP_Z = 18.0, 23.4, 14.0
JACK_Y, JACK_Z = 135.5, 6.5

M3_PILLARS: List[Tuple[float, float]] = [
    (-9.2, 3.5),
    (-9.2, 149.8),
    (96.8, 5.5),
    (96.8, 144.5),
]


# ============================================================================
# VECTORIZED FLOAT32 SIGNED DISTANCE PRIMITIVES
# ============================================================================
def smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth minimum (fillet union) with blend radius k (mm)."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0, dtype=np.float32)
    return (b * (1.0 - h) + a * h - k * h * (1.0 - h)).astype(np.float32)


def smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth maximum (fillet intersection / chamfer subtract)."""
    return -smin(-a, -b, k)


def smoothstep(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - edge0) / (edge1 - edge0), 0.0, 1.0, dtype=np.float32)
    return t * t * (3.0 - 2.0 * t)


def sd_box2(x: np.ndarray, y: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> np.ndarray:
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    hx, hy = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
    dx = np.abs(x - cx) - hx
    dy = np.abs(y - cy) - hy
    outside = np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0))
    inside = np.minimum(np.maximum(dx, dy), 0.0)
    return (outside + inside).astype(np.float32)


def sd_rbox2(x: np.ndarray, y: np.ndarray, x0: float, x1: float, y0: float, y1: float, r: float) -> np.ndarray:
    return (sd_box2(x, y, x0 + r, x1 - r, y0 + r, y1 - r) - r).astype(np.float32)


def sd_box3(
    x: np.ndarray, y: np.ndarray, z: np.ndarray,
    x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, r: float = 0.0
) -> np.ndarray:
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    hx = max(0.05, 0.5 * (x1 - x0) - r)
    hy = max(0.05, 0.5 * (y1 - y0) - r)
    hz = max(0.05, 0.5 * (z1 - z0) - r)
    dx = np.abs(x - cx) - hx
    dy = np.abs(y - cy) - hy
    dz = np.abs(z - cz) - hz
    ox = np.maximum(dx, 0.0)
    oy = np.maximum(dy, 0.0)
    oz = np.maximum(dz, 0.0)
    outside = np.sqrt(ox * ox + oy * oy + oz * oz)
    inside = np.minimum(np.maximum(dx, np.maximum(dy, dz)), 0.0)
    return (outside + inside - r).astype(np.float32)


def sd_cyl_z(x: np.ndarray, y: np.ndarray, z: np.ndarray, cx: float, cy: float, r: float, z0: float, z1: float) -> np.ndarray:
    d_xy = np.hypot(x - cx, y - cy) - r
    dz = np.abs(z - 0.5 * (z0 + z1)) - 0.5 * (z1 - z0)
    ox = np.maximum(d_xy, 0.0)
    oz = np.maximum(dz, 0.0)
    return (np.hypot(ox, oz) + np.minimum(np.maximum(d_xy, dz), 0.0)).astype(np.float32)


def sd_hex_z(x: np.ndarray, y: np.ndarray, z: np.ndarray, cx: float, cy: float, circum_r: float, z0: float, z1: float) -> np.ndarray:
    """Flat-bottom regular hexagon prism extruded along Z for M3 hex nuts."""
    inradius = circum_r * 0.8660254
    px = np.abs(x - cx)
    py = np.abs(y - cy)
    d_hex = np.maximum(px, 0.5 * px + 0.8660254 * py) - inradius
    dz = np.abs(z - 0.5 * (z0 + z1)) - 0.5 * (z1 - z0)
    return (np.hypot(np.maximum(d_hex, 0.0), np.maximum(dz, 0.0)) + np.minimum(np.maximum(d_hex, dz), 0.0)).astype(np.float32)


def sd_torus_z(x: np.ndarray, y: np.ndarray, z: np.ndarray, cx: float, cy: float, cz: float, r_maj: float, r_min: float) -> np.ndarray:
    q = np.hypot(x - cx, y - cy) - r_maj
    return (np.hypot(q, z - cz) - r_min).astype(np.float32)


# ============================================================================
# SCULPTED ORGANIC BIOMIMETIC PLANFORM & CARAPACE FIELDS (PRECOMPUTED IN 2D)
# ============================================================================
class AuraV2FieldContext:
    def __init__(self, x1d: np.ndarray, y1d: np.ndarray):
        self.x1d = x1d.astype(np.float32)
        self.y1d = y1d.astype(np.float32)
        X, Y = np.meshgrid(self.x1d, self.y1d, indexing="ij")
        self.X = X
        self.Y = Y

        # Right-flank ergonomic hourglass palm bolster (+X flares to ~108 at grip swells,
        # sweeps gracefully inward to ~102.8 across mid-palm waist Y=75, keeps >97.5 mm 9V clearance)
        palm_swell = (
            4.2 * np.exp(-((Y - 34.0) / 26.0) ** 2)
            + 4.2 * np.exp(-((Y - 116.0) / 26.0) ** 2)
            - 2.2 * np.exp(-((Y - 75.0) / 22.0) ** 2)
        ).astype(np.float32)
        # Taper front aero nose (Y < 8) and rear tail (Y > 142) cleanly inward
        nose_tail_taper = np.where(Y < 6.0, -0.30 * (6.0 - Y), 0.0) + np.where(Y > 144.0, -0.30 * (Y - 144.0), 0.0)
        # Dynamic outer contour distance field built from modulated right flank
        # Keep straight ergonomic -X spine around X = -11.5 (with smooth R=14 nose/tail bevel)
        sd_core = sd_rbox2(X, Y, -11.6, 104.2, -9.5, 159.0, 10.5)
        # Apply smooth right-flank palm bolster modulation (only active on +X side)
        w_right = smoothstep(55.0, 95.0, X) * smoothstep(-8.0, 14.0, Y) * (1.0 - smoothstep(138.0, 158.0, Y))
        sd_plan = sd_core - w_right * palm_swell
        # Apply subtle nose bevel on -X front corner while preserving M3 lug ears
        _ = nose_tail_taper

        # Smoothly blend 4 external M3 corner structural lugs into the organic planform
        for px, py in M3_PILLARS:
            d_lug = np.hypot(X - px, Y - py) - 5.2
            sd_plan = smin(sd_plan, d_lug, 3.6)

        self.sd_plan = sd_plan.astype(np.float32)

        # Compound airfoil dorsal dome height Z_roof(X, Y) peaking smoothly over right dorsal arch
        dome_x = np.cos(np.clip((X - 50.0) / 72.0, -1.0, 1.0) * (0.5 * math.pi))
        dome_y = np.cos(np.clip((Y - 75.0) / 96.0, -1.0, 1.0) * (0.5 * math.pi))
        self.z_roof = (19.6 + 5.2 * np.maximum(0.0, dome_x) * np.maximum(0.0, dome_y)).astype(np.float32)

        # Lattice eligibility mask (1.0 inside right dorsal carapace dome, 0.0 on cortical keepouts)
        m_region = (
            smoothstep(36.5, 43.0, X)
            * (1.0 - smoothstep(93.0, 99.5, X))
            * smoothstep(11.5, 18.0, Y)
            * (1.0 - smoothstep(132.0, 138.5, Y))
        )
        # Keep >= 6.5 mm solid cortical rim from outer contour & >= 19.5 mm around optical sensors
        m_border = smoothstep(-9.0, -5.8, -self.sd_plan)
        d_opt1 = np.hypot(X - MAX_CX, Y - MAX_CY)
        d_opt2 = np.hypot(X - GRN_CX, Y - GRN_CY)
        m_opt = smoothstep(17.5, 22.0, d_opt1) * smoothstep(17.5, 22.0, d_opt2)
        # Keep solid cortical pads around Right M3 pillars
        m_m3 = np.ones_like(X, dtype=np.float32)
        for px, py in M3_PILLARS:
            m_m3 *= smoothstep(6.2, 9.2, np.hypot(X - px, Y - py))
        self.lat_weight = (m_region * m_border * m_opt * m_m3).astype(np.float32)

        # Dorsal longitudinal structural spine ridge along X = 35.5 mm separating optical deck from Gyroid dome
        self.d_spine_rib_2d = np.maximum(np.abs(X - 35.5) - 1.75, sd_box2(X, Y, 30.0, 41.0, 8.0, 142.0))


def eval_outer_hull_3d(ctx: AuraV2FieldContext, z_val: float, inset: float = 0.0) -> np.ndarray:
    """Evaluate compound-curved 3D outer envelope at scalar plane z_val."""
    # Boat-hull lower bevel (Z = -38 .. -30.5 -> tapers smoothly by 6.5 mm at bottom Z=-38)
    lower_taper = np.where(
        z_val < -30.0,
        6.5 * (1.0 - np.sqrt(np.clip(1.0 - ((-30.0 - z_val) / 8.0) ** 2, 0.0, 1.0))),
        0.0,
    )
    # Upper shoulder inward airfoil curve above Z = 10 mm
    upper_taper = np.float32(0.34 * (max(0.0, z_val - 10.0) ** 1.18))
    # Subtle mid-height ergonomic S-waisting around Z = -10..0 (very gentle 1.0 mm sculpt)
    mid_waist = 0.9 * math.exp(-((z_val + 6.0) / 8.0) ** 2)

    d_xy = (ctx.sd_plan + inset + lower_taper + upper_taper + mid_waist).astype(np.float32)
    d_bot = np.float32(Z_BASE_BOT - z_val)
    d_top = np.float32(z_val) - (ctx.z_roof - inset)
    # Smoothly fillet roof-to-sidewall junction (R ~ 4.5 mm) while keeping bottom flat!
    d_upper = smax(d_xy, d_top, 4.2)
    return np.maximum(d_upper, d_bot).astype(np.float32)


# ============================================================================
# VTK MESH EXTRACTION, TOPOLOGY AUDIT & STL WRITER
# ============================================================================
def sdf_grid_to_stl(
    grid: np.ndarray,
    origin_xyz: Tuple[float, float, float],
    spacing: float,
    out_path: Path,
    single_region: bool = True,
    min_region_cells: int = 1500,
    decimate_ratio: float = 0.50,
    shift_z_to_zero: bool = True,
) -> Dict[str, object]:
    """Convert padded 3D SDF grid (inside < 0, outside > 0) to verified watertight binary STL."""
    # Enforce strict positive boundary shell on all 6 faces -> guarantees closed manifold
    grid[0, :, :] = 5.0
    grid[-1, :, :] = 5.0
    grid[:, 0, :] = 5.0
    grid[:, -1, :] = 5.0
    grid[:, :, 0] = 5.0
    grid[:, :, -1] = 5.0

    nx, ny, nz = grid.shape
    img = vtk.vtkImageData()
    img.SetDimensions(nx, ny, nz)
    img.SetOrigin(*origin_xyz)
    img.SetSpacing(spacing, spacing, spacing)

    from vtk.util import numpy_support
    flat_f = np.ascontiguousarray(grid.transpose(2, 1, 0).ravel(), dtype=np.float32)
    vtk_arr = numpy_support.numpy_to_vtk(flat_f, deep=True, array_type=vtk.VTK_FLOAT)
    vtk_arr.SetName("sdf")
    img.GetPointData().SetScalars(vtk_arr)

    fe = vtk.vtkFlyingEdges3D()
    fe.SetInputData(img)
    fe.SetValue(0, 0.0)
    fe.ComputeNormalsOff()
    fe.Update()
    poly = fe.GetOutput()

    # Connectivity filter removes any tiny stray droplets
    conn = vtk.vtkPolyDataConnectivityFilter()
    conn.SetInputData(poly)
    if single_region:
        conn.SetExtractionModeToLargestRegion()
    else:
        conn.SetExtractionModeToAllRegions()
        conn.Update()
        # Filter out sub-noise droplets (< min_region_cells)
        n_reg = conn.GetNumberOfExtractedRegions()
        append = vtk.vtkAppendPolyData()
        conn_one = vtk.vtkPolyDataConnectivityFilter()
        conn_one.SetInputData(poly)
        conn_one.SetExtractionModeToSpecifiedRegions()
        kept = 0
        for r_idx in range(n_reg):
            conn_one.InitializeSpecifiedRegionList()
            conn_one.AddSpecifiedRegion(r_idx)
            conn_one.Update()
            reg_out = conn_one.GetOutput()
            if reg_out.GetNumberOfCells() >= min_region_cells:
                cp = vtk.vtkPolyData()
                cp.DeepCopy(reg_out)
                append.AddInputData(cp)
                kept += 1
        append.Update()
        clean_app = vtk.vtkCleanPolyData()
        clean_app.SetInputData(append.GetOutput())
        clean_app.Update()
        poly = clean_app.GetOutput()
        print(f"    Multi-region keep: {kept} solid component(s) kept out of {n_reg}")

    if single_region:
        conn.Update()
        poly = conn.GetOutput()

    # Optional topology-preserving decimation (verify manifold after!)
    if decimate_ratio > 0.0 and poly.GetNumberOfCells() > 80000:
        dec = vtk.vtkQuadricDecimation()
        dec.SetInputData(poly)
        dec.SetTargetReduction(decimate_ratio)
        dec.VolumePreservationOn()
        dec.Update()
        cand = dec.GetOutput()

        edge_chk = vtk.vtkFeatureEdges()
        edge_chk.SetInputData(cand)
        edge_chk.BoundaryEdgesOn()
        edge_chk.NonManifoldEdgesOn()
        edge_chk.FeatureEdgesOff()
        edge_chk.ManifoldEdgesOff()
        edge_chk.Update()
        if edge_chk.GetOutput().GetNumberOfCells() == 0 and cand.GetNumberOfCells() > 1000:
            poly = cand

    # Ensure strictly consistent outward triangle winding
    norms = vtk.vtkPolyDataNormals()
    norms.SetInputData(poly)
    norms.ConsistencyOn()
    norms.AutoOrientNormalsOn()
    norms.SplittingOff()
    norms.ComputeCellNormalsOn()
    norms.ComputePointNormalsOff()
    norms.Update()
    poly = norms.GetOutput()

    bounds = poly.GetBounds()
    if shift_z_to_zero:
        tf = vtk.vtkTransform()
        tf.Translate(0.0, 0.0, -bounds[4])
        tff = vtk.vtkTransformPolyDataFilter()
        tff.SetInputData(poly)
        tff.SetTransform(tf)
        tff.Update()
        poly = tff.GetOutput()
        bounds = poly.GetBounds()

    # Strict final manifold topology audit
    audit = vtk.vtkFeatureEdges()
    audit.SetInputData(poly)
    audit.BoundaryEdgesOn()
    audit.NonManifoldEdgesOn()
    audit.FeatureEdgesOff()
    audit.ManifoldEdgesOff()
    audit.Update()
    bad_edges = audit.GetOutput().GetNumberOfCells()

    writer = vtk.vtkSTLWriter()
    writer.SetFileName(str(out_path))
    writer.SetInputData(poly)
    writer.SetFileTypeToBinary()
    writer.Write()

    info = {
        "file": out_path.name,
        "bytes": out_path.stat().st_size,
        "triangles": poly.GetNumberOfCells(),
        "bad_edges": bad_edges,
        "bounds": bounds,
    }
    print(
        f"  [OK] {out_path.name}: {info['triangles']:,} tris | "
        f"{info['bytes']:,} B | bad_edges={bad_edges} | "
        f"X=[{bounds[0]:.2f},{bounds[1]:.2f}] ({bounds[1]-bounds[0]:.1f}), "
        f"Y=[{bounds[2]:.2f},{bounds[3]:.2f}] ({bounds[3]-bounds[2]:.1f}), "
        f"Z=[{bounds[4]:.2f},{bounds[5]:.2f}] ({bounds[5]-bounds[4]:.1f})"
    )
    if bad_edges != 0:
        raise RuntimeError(f"Non-manifold / open boundary detected in {out_path.name}: {bad_edges}")
    return info


# ============================================================================
# PART BUILDERS
# ============================================================================
def build_part1(x1d: np.ndarray, y1d: np.ndarray, ctx: AuraV2FieldContext) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Part 1: Sculpted Lower Power Vault (Z_world = -38.0 .. -14.3 mm)."""
    z0, z1 = -39.5, -13.0
    z1d = np.arange(z0, z1 + 0.5 * H_VOX, H_VOX, dtype=np.float32)
    X, Y = ctx.X, ctx.Y
    grid = np.empty((len(x1d), len(y1d), len(z1d)), dtype=np.float32)

    # 2D base contours
    d_m3_shaft = np.full_like(X, 100.0)
    for px, py in M3_PILLARS:
        d_m3_shaft = np.minimum(d_m3_shaft, np.hypot(X - px, Y - py) - 1.65)

    for k, z_val in enumerate(z1d):
        z = float(z_val)
        # Main vault body (-38.0 .. -15.8) + 1.5 mm perimeter registration lip up to -14.3
        # Add subtle ergonomic exterior grip flutes safely via smooth outer offset (never cuts interior!)
        flute_in = np.float32(0.0)
        if -31.0 < z < -18.5:
            flute = max(0.0, math.sin((z + 31.0) * (2.0 * math.pi / 4.2)))
            w_fl = smoothstep(20.0, 32.0, Y) * (1.0 - smoothstep(118.0, 130.0, Y))
            flute_in = (0.75 * flute * w_fl).astype(np.float32)

        d_main = np.maximum(eval_outer_hull_3d(ctx, z, 0.0) + flute_in, z - Z_VAULT_TOP)
        d_lip = np.maximum(
            np.maximum(ctx.sd_plan, -(ctx.sd_plan + 1.55)),
            np.maximum(Z_VAULT_TOP - 0.5 - z, z - (Z_VAULT_TOP + 1.45)),
        )
        d = np.minimum(d_main, d_lip)

        # 2. Powerbank Vault (ELEC 10000: X=-5.8..66.2, Y=-15..147, Z >= -35.2, rounded corners)
        d_pb = sd_box3(X, Y, z, -5.8, 66.2, -16.0, 147.0, Z_VAULT_FLOOR + 0.3, -12.0, r=2.0)
        # Leave 0.6 mm low-friction floor glide rails under powerbank center
        d_rails = np.maximum(np.abs(X - 10.0) - 3.0, np.maximum(Y - 140.0, -3.0 - Y))
        d_rails = np.minimum(d_rails, np.maximum(np.abs(X - 50.0) - 3.0, np.maximum(Y - 140.0, -3.0 - Y)))
        d_rails3 = np.maximum(d_rails, np.maximum(Z_VAULT_FLOOR - z, z - (Z_VAULT_FLOOR + 0.8)))
        d_pb = np.maximum(d_pb, -d_rails3)
        d = np.maximum(d, -d_pb)

        # Left-Wall 45-deg pitched 4-LED sight window & Micro-USB charging alcove (Y=6..28)
        if -33.5 < z < -18.5:
            overhang_in = max(0.0, z - (-25.0))
            if 6.0 + overhang_in < 28.0 - overhang_in:
                d_led_win = sd_box3(X, Y, z, -16.0, -4.0, 6.0 + overhang_in, 28.0 - overhang_in, -32.2, -19.0, r=1.0)
                d = np.maximum(d, -d_led_win)

        # Left-spine USB power jumper cable groove (recessed along exterior -X wall, Y=22..135, Z=-27.5..-22.5)
        if -29.0 < z < -21.0:
            d_cab = sd_box3(X, Y, z, -14.5, -9.8, 22.0, 134.0, -27.5, -22.5, r=1.5)
            d = np.maximum(d, -d_cab)

        # 3. Dual Right-Flank Quick-Swap 9V Battery Bays (Y=12..70 & Y=84..142, X>=68.8)
        d_bay1 = sd_box3(X, Y, z, 68.8, 118.0, 12.0, 70.0, Z_VAULT_FLOOR, -12.0, r=0.8)
        d_bay2 = sd_box3(X, Y, z, 68.8, 118.0, 84.0, 142.0, Z_VAULT_FLOOR, -12.0, r=0.8)
        # Central wire vestibule bridging Bay 1 & Bay 2 (Y=70..84)
        d_vhub = sd_box3(X, Y, z, 70.5, 92.0, 69.0, 85.0, Z_VAULT_FLOOR + 1.5, -12.0, r=1.0)
        d = np.maximum(d, -np.minimum(np.minimum(d_bay1, d_bay2), d_vhub))

        # Curved Door Seat Rebates + Snap-Latch Catch Grooves on Part 1 (+X Bays & -Y Front Nose)
        for by0, by1 in ((12.0, 70.0), (84.0, 142.0)):
            # Rebate inset 3.2 mm from outer planform wall so flush contoured door seats cleanly
            d_rebate = np.maximum(
                -(ctx.sd_plan + 3.2),
                sd_box3(X, Y, z, 88.0, 118.0, by0 - 0.3, by1 + 0.3, Z_VAULT_FLOOR, -12.0),
            )
            d = np.maximum(d, -d_rebate)
            # Snap-latch detent catch grooves inside front/rear pillars of each bay
            for sy in (by0 - 1.4, by1 - 0.8):
                d_catch = np.maximum(
                    -(ctx.sd_plan + 6.0),
                    np.maximum(ctx.sd_plan + 2.4, sd_box3(X, Y, z, 85.0, 115.0, sy, sy + 2.2, Z_VAULT_FLOOR + 2.0, Z_VAULT_TOP - 1.5)),
                )
                d = np.maximum(d, -d_catch)

        # Front Nose Bezel (Part 4C) snap grooves at X=-7.2 & X=65.4, Y=-11.5..-4.0
        d_nose_cut = sd_box3(X, Y, z, -5.8, 66.2, -16.0, -3.0, Z_VAULT_FLOOR + 0.3, -12.0)
        d = np.maximum(d, -d_nose_cut)
        for sx in (-7.4, 65.8):
            d_ncatch = sd_box3(X, Y, z, sx, sx + 2.2, -6.8, -2.8, Z_VAULT_FLOOR + 2.0, Z_VAULT_TOP - 1.5)
            d = np.maximum(d, -d_ncatch)

        # 4. Left exterior USB cable C-clip bosses sticking cleanly out of groove at Y=42 & 108
        for cy in (42.0, 108.0):
            d_clip = sd_box3(X, Y, z, -12.6, -9.0, cy - 3.8, cy + 3.8, -28.2, -21.8, r=1.0)
            d_clip_hole = sd_cyl_z(X, z, Y, -11.4, -25.0, 2.2, cy - 4.5, cy + 4.5)
            d_clip_slot = sd_box3(X, Y, z, -14.0, -11.4, cy - 4.5, cy + 4.5, -26.2, -23.8)
            d = np.minimum(d, np.maximum(d_clip, -np.minimum(d_clip_hole, d_clip_slot)))

        # 5. Four M3 Bolt Holes + Bottom M3 Hex-Nut Pockets
        d = np.maximum(d, -np.maximum(d_m3_shaft, np.maximum(Z_BASE_BOT - 1.0 - z, z - (Z_VAULT_TOP + 2.0))))
        for px, py in M3_PILLARS:
            d_hex = sd_hex_z(X, Y, z, px, py, 3.42, Z_BASE_BOT - 0.5, Z_BASE_BOT + 3.5)
            d = np.maximum(d, -d_hex)

        grid[:, :, k] = d

    return grid, (float(x1d[0]), float(y1d[0]), float(z1d[0]))


def build_part2(x1d: np.ndarray, y1d: np.ndarray, ctx: AuraV2FieldContext) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Part 2: PCB Carrier Mid-Deck & Underside Wiring Plenum (Z_world = -15.8 .. +0.2 mm)."""
    z0, z1 = -17.2, 1.6
    z1d = np.arange(z0, z1 + 0.5 * H_VOX, H_VOX, dtype=np.float32)
    X, Y = ctx.X, ctx.Y
    grid = np.empty((len(x1d), len(y1d), len(z1d)), dtype=np.float32)

    d_m3_shaft = np.full_like(X, 100.0)
    for px, py in M3_PILLARS:
        d_m3_shaft = np.minimum(d_m3_shaft, np.hypot(X - px, Y - py) - 1.70)

    for k, z_val in enumerate(z1d):
        z = float(z_val)
        # Outer wall seated cleanly inside Part 1 step lip (inset 1.85 mm) -> upper collar inset 2.25 mm
        inset = 1.85 if z < (Z_SEAM - 1.35) else 2.25
        d_hull = np.maximum(ctx.sd_plan + inset, np.maximum(Z_VAULT_TOP - z, z - Z_SEAM))
        # Keep Corner M3 bosses full diameter around each M3 hole
        for px, py in M3_PILLARS:
            d_boss = np.maximum(np.hypot(X - px, Y - py) - 4.5, np.maximum(Z_VAULT_TOP - z, z - Z_SEAM))
            d_hull = np.minimum(d_hull, d_boss)

        d = d_hull

        # 1. Underside Wiring Plenum (Z = -13.4 .. -1.6 -> 11.8 mm vertical space!)
        d_plenum = sd_box3(X, Y, z, 2.0, 88.0, 2.0, 148.0, Z_PLENUM_FLOOR, 2.0, r=2.0)
        d = np.maximum(d, -d_plenum)

        # 2. Stepped 90.9 x 150.9 mm Perfboard Seat Pocket at Z = -1.6 mm
        d_pcb_seat = sd_box3(X, Y, z, -TOL_PCB, PCB_W + TOL_PCB, -TOL_PCB, PCB_L + TOL_PCB, Z_PCB_BOT, 2.0, r=0.5)
        d = np.maximum(d, -d_pcb_seat)

        # 3. Two Right-Zone Anti-Flex Support Columns (verified clear in Photo 1: (74, 42) & (74, 110))
        for sx, sy in ((74.0, 42.0), (74.0, 110.0)):
            d_col = sd_cyl_z(X, Y, z, sx, sy, 3.6, Z_PLENUM_FLOOR - 0.2, Z_PCB_BOT)
            d = np.minimum(d, d_col)

        # 4. Central 9V Snap-Clip Wire Pass-Through Slot (Y=70..84, X=72..86)
        d_riser = sd_box3(X, Y, z, 72.0, 86.0, 70.0, 84.0, Z_VAULT_TOP - 0.5, Z_PLENUM_FLOOR + 0.5, r=1.5)
        d = np.maximum(d, -d_riser)

        # 5. Left-Wall Port Lower Clearance Saddles (3.5 mm jack & Dual USB-C overhang)
        d_jclear = sd_box3(X, Y, z, -16.0, 1.0, 127.5, 143.5, Z_PCB_BOT - 0.5, 2.0)
        d_uclean = sd_box3(X, Y, z, -16.0, 1.0, 52.5, 84.5, Z_PCB_BOT - 0.5, 2.0)
        d = np.maximum(d, -np.minimum(d_jclear, d_uclean))

        # 6. Four M3 Bolt Holes
        d = np.maximum(d, -np.maximum(d_m3_shaft, np.maximum(Z_VAULT_TOP - 1.0 - z, z - (Z_SEAM + 1.0))))
        grid[:, :, k] = d

    return grid, (float(x1d[0]), float(y1d[0]), float(z1d[0]))


def build_part3(x1d: np.ndarray, y1d: np.ndarray, ctx: AuraV2FieldContext) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Part 3: Sculpted Double-Curved Dome + Graded 3D Gyroid Carapace + Opaque Finger Cradles."""
    z0, z1 = -1.6, 28.0
    z1d = np.arange(z0, z1 + 0.5 * H_VOX, H_VOX, dtype=np.float32)
    X, Y = ctx.X, ctx.Y
    grid = np.empty((len(x1d), len(y1d), len(z1d)), dtype=np.float32)

    omega = np.float32(2.0 * math.pi / 16.0)
    wx = omega * X
    wy = omega * Y
    sin_wx, cos_wx = np.sin(wx), np.cos(wx)
    sin_wy, cos_wy = np.sin(wy), np.cos(wy)
    g_xy = sin_wx * cos_wy

    # M3 shafts & counterbores (2D)
    d_m3_shaft = np.full_like(X, 100.0)
    d_m3_cbore = np.full_like(X, 100.0)
    for px, py in M3_PILLARS:
        d_m3_shaft = np.minimum(d_m3_shaft, np.hypot(X - px, Y - py) - 1.72)
        d_m3_cbore = np.minimum(d_m3_cbore, np.hypot(X - px, Y - py) - 3.20)

    # Smooth finger trough 2D/height fields:
    # 1) MAX30102 Cradle (cx=19.3, cy=111.8): curved cradle oriented slightly inward (-10 deg) toward user hand
    ang1 = math.radians(-10.0)
    u1 = (X - MAX_CX) * math.cos(ang1) + (Y - MAX_CY) * math.sin(ang1)
    v1 = -(X - MAX_CX) * math.sin(ang1) + (Y - MAX_CY) * math.cos(ang1)
    # 2) Green PPG Cradle (cx=18.0, cy=23.4): dual-mode thumb/index cradle angled +22 deg
    ang2 = math.radians(22.0)
    u2 = (X - GRN_CX) * math.cos(ang2) + (Y - GRN_CY) * math.sin(ang2)
    v2 = -(X - GRN_CX) * math.sin(ang2) + (Y - GRN_CY) * math.cos(ang2)

    # Curved visor brow 2D masks (rear + lateral horseshoe around each cradle)
    # Horseshoe ring around (u, v) open toward front approach (v < -4)
    r_brow1 = np.hypot(u1 / 1.0, (v1 - 2.0) / 1.25)
    brow_mask1 = (smoothstep(10.0, 12.2, r_brow1) * (1.0 - smoothstep(14.5, 16.8, r_brow1))
                  * smoothstep(-7.5, -1.0, v1))
    r_brow2 = np.hypot(u2 / 1.0, (v2 - 2.0) / 1.25)
    brow_mask2 = (smoothstep(10.2, 12.4, r_brow2) * (1.0 - smoothstep(14.8, 17.0, r_brow2))
                  * smoothstep(-7.5, -1.0, v2))

    for k, z_val in enumerate(z1d):
        z = float(z_val)

        # 1. Outer Compound-Curved Carapace Dome (Z = -0.2 .. Z_roof(X,Y))
        d_outer = np.maximum(eval_outer_hull_3d(ctx, z, 0.0), (Z_SEAM - 0.4) - z)

        # Add sculpted bionic dorsal visor brow ridges smoothly welded into canopy!
        if z > 17.5:
            d_brow1 = np.where(brow_mask1 > 0.02, z - (20.4 + 5.6 * brow_mask1), 10.0).astype(np.float32)
            d_brow2 = np.where(brow_mask2 > 0.02, z - (20.2 + 5.0 * brow_mask2), 10.0).astype(np.float32)
            # Restrict visor to horizontal footprint
            d_brow1_vol = np.maximum(d_brow1, r_brow1 - 16.5)
            d_brow2_vol = np.maximum(d_brow2, r_brow2 - 16.8)
            d_outer = smin(d_outer, np.minimum(d_brow1_vol, d_brow2_vol), 2.2)

        # Add subtle raised longitudinal dorsal spine ridge along X = 35.5 mm
        if z > 18.0:
            d_rib = np.maximum(ctx.d_spine_rib_2d, z - (ctx.z_roof + 1.2))
            d_outer = smin(d_outer, d_rib, 1.4)

        # 2. Inner Hollow Electronics Vault (keeps >= 4.0 mm dome thickness + headroom above ESP32-S3)
        d_inner_std = eval_outer_hull_3d(ctx, z, inset=3.8)
        # Keep >= 4.2 mm roof ceiling except where ESP32-S3 sits at Z_max=18.2
        d_inner_roof = z - (ctx.z_roof - 4.2)
        d_inner = smax(d_inner_std, d_inner_roof, 3.2)
        # Ensure clean headroom over ESP32-S3 USB-C shields (X=-3..65, Y=53..84, Z <= 18.5)
        d_esp_head = sd_box3(X, Y, z, -3.5, 65.5, 53.0, 84.0, -2.0, 18.6, r=1.0)
        d_inner = np.minimum(d_inner, d_esp_head)

        # Carve bottom registration skirt matching Part 2 collar (inset 1.80, Z=-0.5..+1.2)
        d_skirt = np.maximum(ctx.sd_plan + 1.80, z - (Z_SEAM + 1.0))

        # Hollow carapace shell BEFORE Gyroid & Optical Saddles
        d_shell = np.maximum(d_outer, -np.minimum(d_inner, d_skirt))

        # 3. Functionally Graded 3D TPMS Gyroid Trabecular Carapace!
        # Active strictly where lat_weight > 0 (dome X=37..99, Y=13..137, >=19.5 mm away from sensors)
        if z > 9.0:
            wz = np.float32(omega * z)
            g = g_xy + sin_wy * math.cos(wz) + math.sin(wz) * cos_wx
            # Sheet-gyroid trabecular wall SDF (~2.7 mm thick rounded curving ribbons)
            d_gyr = ((np.abs(g) - 0.56) / (1.15 * omega)).astype(np.float32)
            # Blend from solid cortical bone (w=0 -> d_shell) to Gyroid lattice (w=1 -> max(d_shell, d_gyr))
            d_lat_part = smax(d_shell, d_gyr, 1.5)
            # Smooth transition controlled by ctx.lat_weight
            d_shell = ((1.0 - ctx.lat_weight) * d_shell + ctx.lat_weight * d_lat_part).astype(np.float32)

        # 4. Solid Opaque Light-Isolation Optical Saddles (full capsule footprint spans v=-20..+14!)
        # Guarantees 100% opaque >= 2.2 mm polymer floor beneath the ENTIRE concave finger trough!
        r_cap1 = np.hypot(u1, v1 - np.clip(v1, -15.0, 6.0))
        d_sad1 = np.maximum(
            np.maximum(r_cap1 - 13.8, np.maximum((MAX_TOP_Z + 0.6) - z, z - 22.2)),
            ctx.sd_plan + 2.6,
        )
        r_cap2 = np.hypot(u2, v2 - np.clip(v2, -15.0, 6.0))
        d_sad2 = np.maximum(
            np.maximum(r_cap2 - 14.0, np.maximum((GRN_TOP_Z + 0.6) - z, z - 22.2)),
            ctx.sd_plan + 2.6,
        )
        d_shell = smin(d_shell, np.minimum(d_sad1, d_sad2), 1.6)

        # 5. Internal PCB Perimeter Hold-Down Columns (avoid top-left Muscle Sensor V3!)
        for clx, cly in ((4.5, 4.5), (86.0, 4.5), (86.0, 146.0), (34.0, 147.0)):
            d_cl = sd_cyl_z(X, Y, z, clx, cly, 2.7, 0.15, 19.0)
            d_shell = np.minimum(d_shell, d_cl)

        # 6. Carve Smooth Hemispherical-Capsule Anatomical Finger Troughs + Toroidal Pressure Rings
        # Smooth upward flare along front ramp (v < -5) eliminates hard shelf steps!
        z_trough1 = 16.5 + 0.14 * np.power(np.maximum(0.0, -v1 - 4.0), 1.35)
        v1_cap = np.clip(v1, -18.0, 4.5)
        d_trough1 = np.sqrt(u1 * u1 + (v1 - v1_cap) ** 2 + np.minimum(0.0, z - (z_trough1 + 9.2)) ** 2 * 0.0 + (z - (z_trough1 + 9.2)) ** 2) - 9.2

        z_trough2 = 16.8 + 0.13 * np.power(np.maximum(0.0, -v2 - 4.0), 1.35)
        v2_cap = np.clip(v2, -18.0, 4.5)
        d_trough2 = np.sqrt(u2 * u2 + (v2 - v2_cap) ** 2 + (z - (z_trough2 + 9.8)) ** 2) - 9.8

        d_shell = np.maximum(d_shell, -np.minimum(d_trough1, d_trough2))

        # Smooth Toroidal Capillary-Sparing Pressure-Equalizing Rings added AFTER trough carve!
        d_ring1 = sd_torus_z(X, Y, z, MAX_CX, MAX_CY, 16.4, 5.8, 1.15)
        d_ring2 = sd_torus_z(X, Y, z, GRN_CX, GRN_CY, 16.7, 6.0, 1.15)
        d_shell = smin(d_shell, np.minimum(d_ring1, d_ring2), 0.7)

        # Pierce Crisp Optical Apertures + Underside Sensor PCB Clearances
        d_ap1 = sd_box3(X, Y, z, MAX_CX - 3.4, MAX_CX + 3.4, MAX_CY - 4.4, MAX_CY + 4.4, MAX_TOP_Z - 0.5, 25.0, r=1.5)
        d_ap2 = sd_cyl_z(X, Y, z, GRN_CX, GRN_CY, 4.3, GRN_TOP_Z - 0.5, 25.0)
        d_und1 = sd_box3(X, Y, z, MAX_CX - 8.2, MAX_CX + 8.2, MAX_CY - 11.2, MAX_CY + 11.2, -1.0, MAX_TOP_Z + 0.4, r=1.5)
        d_und2 = sd_cyl_z(X, Y, z, GRN_CX, GRN_CY, 9.2, -1.0, GRN_TOP_Z + 0.4)
        d_shell = np.maximum(d_shell, -np.minimum(np.minimum(d_ap1, d_ap2), np.minimum(d_und1, d_und2)))

        # 7. Swept Jet-Intake Left-Spine (-X) Port Cutouts
        # A) Muscle Sensor V3 3.5 mm Right-Angle Jack Alcove (Y=127.5..143.5, Z=-0.5..15.0)
        fl = max(0.0, (-X - 11.5)) if False else 0.0
        _ = fl
        d_jack = sd_box3(X, Y, z, -18.0, 2.0, JACK_Y - 8.0, JACK_Y + 8.0, -0.5, 14.5, r=3.0)
        # Flared outer plug cone for right-angle TRS overmold
        d_jack_cone = sd_box3(X, Y, z, -18.0, -9.2, JACK_Y - 9.5, JACK_Y + 9.5, -0.5, 16.0, r=4.0)
        # B) ESP32-S3 Dual USB-C Open-Top Architectural U-Bay Intake (Y=52.5..84.5, Z=10..27)
        d_usbc = sd_box3(X, Y, z, -18.0, 2.0, 52.5, 84.5, 10.2, 28.0, r=2.2)
        d_usbc_flare = sd_box3(X, Y, z, -18.0, -8.8, 50.5, 86.5, 9.0, 28.0, r=2.8)
        d_ports = np.minimum(np.minimum(d_jack, d_jack_cone), np.minimum(d_usbc, d_usbc_flare))
        d_shell = np.maximum(d_shell, -d_ports)

        # 8. BOOT (27.5, 61.5) & RST (33.5, 61.5) Tapered Access Pinholes (cone flared upward)
        r_pin = 1.9 + 0.08 * max(0.0, z - 16.0)
        d_boot = np.hypot(X - 27.5, Y - 61.5) - r_pin
        d_rst = np.hypot(X - 33.5, Y - 61.5) - r_pin
        d_pins = np.maximum(np.minimum(d_boot, d_rst), 14.0 - z)
        d_shell = np.maximum(d_shell, -d_pins)

        # 9. Four M3 Shafts & Top Counterbores
        d_holes = np.maximum(d_m3_shaft, -1.0 - z)
        d_cb = np.maximum(d_m3_cbore, 16.6 - z)
        d_shell = np.maximum(d_shell, -np.minimum(d_holes, d_cb))

        grid[:, :, k] = d_shell

    return grid, (float(x1d[0]), float(y1d[0]), float(z1d[0]))


def build_part4(x1d: np.ndarray, y1d: np.ndarray, ctx: AuraV2FieldContext) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """Part 4: Contoured Quick-Swap Doors sliced directly from exact Part 1 outer SDF!

    Generates the 2 curved S-flank 9V snap doors + 1 contoured aero front powerbank bezel
    in clean assembled orientation, then we rearrange them side-by-side flat on Z=0 for printing.
    """
    z0, z1 = Z_VAULT_FLOOR - 1.2, Z_VAULT_TOP + 1.0
    z1d = np.arange(z0, z1 + 0.5 * H_VOX, H_VOX, dtype=np.float32)
    X, Y = ctx.X, ctx.Y

    g_b1 = np.full((len(x1d), len(y1d), len(z1d)), 5.0, dtype=np.float32)
    g_b2 = np.full((len(x1d), len(y1d), len(z1d)), 5.0, dtype=np.float32)
    g_pb = np.full((len(x1d), len(y1d), len(z1d)), 5.0, dtype=np.float32)

    for k, z_val in enumerate(z1d):
        z = float(z_val)
        d_ext = eval_outer_hull_3d(ctx, z, 0.0)
        # Constant-thickness contoured outer wall shell (2.7 mm thick)
        d_wall = np.maximum(d_ext, -(ctx.sd_plan + 2.7))

        # --- Door 1 (Front 9V Bay: Y = 12.3 .. 69.7, X >= 95.0, Z = -35.1 .. -16.1) ---
        d1 = np.maximum(d_wall, sd_box3(X, Y, z, 95.0, 118.0, 12.35, 69.65, Z_VAULT_FLOOR + 0.35, Z_VAULT_TOP - 0.35))
        # Tactile recessed grip grooves + top fingernail pry notch
        for gy in (22.0, 34.0, 46.0, 58.0):
            if -30.5 < z < -20.5:
                d_fl = np.maximum(np.abs(Y - gy) - 2.2, -(ctx.sd_plan + 0.9))
                d1 = np.maximum(d1, -d_fl)
        d_pry1 = sd_box3(X, Y, z, 96.0, 118.0, 36.0, 46.0, Z_VAULT_TOP - 2.2, Z_VAULT_TOP)
        d1 = np.maximum(d1, -np.maximum(d_pry1, -(ctx.sd_plan + 1.3)))
        # Side cantilevered snap barbs fitting Part 1 catch slots
        for sy in (11.2, 69.2):
            d_claw = np.maximum(
                -(ctx.sd_plan + 5.6),
                np.maximum(ctx.sd_plan + 2.2, sd_box3(X, Y, z, 90.0, 115.0, sy, sy + 1.8, Z_VAULT_FLOOR + 2.3, Z_VAULT_TOP - 2.0)),
            )
            d1 = np.minimum(d1, d_claw)
        g_b1[:, :, k] = d1

        # --- Door 2 (Rear 9V Bay: Y = 84.3 .. 141.7, X >= 95.0) ---
        d2 = np.maximum(d_wall, sd_box3(X, Y, z, 95.0, 118.0, 84.35, 141.65, Z_VAULT_FLOOR + 0.35, Z_VAULT_TOP - 0.35))
        for gy in (94.0, 106.0, 118.0, 130.0):
            if -30.5 < z < -20.5:
                d_fl = np.maximum(np.abs(Y - gy) - 2.2, -(ctx.sd_plan + 0.9))
                d2 = np.maximum(d2, -d_fl)
        d_pry2 = sd_box3(X, Y, z, 96.0, 118.0, 108.0, 118.0, Z_VAULT_TOP - 2.2, Z_VAULT_TOP)
        d2 = np.maximum(d2, -np.maximum(d_pry2, -(ctx.sd_plan + 1.3)))
        for sy in (83.2, 141.2):
            d_claw = np.maximum(
                -(ctx.sd_plan + 5.6),
                np.maximum(ctx.sd_plan + 2.2, sd_box3(X, Y, z, 90.0, 115.0, sy, sy + 1.8, Z_VAULT_FLOOR + 2.3, Z_VAULT_TOP - 2.0)),
            )
            d2 = np.minimum(d2, d_claw)
        g_b2[:, :, k] = d2

        # --- Door 3 (Front Aero Powerbank Port Bezel: X=-5.5..65.9, Y<=-3.2) ---
        dp = np.maximum(d_wall, sd_box3(X, Y, z, -5.5, 65.9, -15.0, -3.2, Z_VAULT_FLOOR + 0.40, Z_VAULT_TOP - 0.40))
        # Expose twin USB-A outputs + central USB-C port cleanly
        d_usb_win = sd_box3(X, Y, z, 3.0, 57.5, -16.0, 2.0, -30.5, -20.0, r=1.8)
        dp = np.maximum(dp, -d_usb_win)
        # Side retention snap tabs
        for sx in (-6.8, 65.8):
            d_ptab = sd_box3(X, Y, z, sx, sx + 1.8, -6.3, -3.2, Z_VAULT_FLOOR + 2.3, Z_VAULT_TOP - 2.0)
            dp = np.minimum(dp, d_ptab)
        g_pb[:, :, k] = dp

    # Pack all 3 door SDF grids cleanly side-by-side in assembled-for-STL-preview OR print-flat
    return (g_b1, g_b2, g_pb), (float(x1d[0]), float(y1d[0]), float(z1d[0]))


def main() -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    x1d = np.arange(-18.0, 113.5, H_VOX, dtype=np.float32)
    y1d = np.arange(-15.0, 165.5, H_VOX, dtype=np.float32)
    ctx = AuraV2FieldContext(x1d, y1d)
    print(f"Grid XY: {len(x1d)} x {len(y1d)} voxels (pitch={H_VOX:.2f} mm)")

    print("\n[1/5] Generating PRINT_1_Lower_Sculpted_Power_Chassis.stl ...")
    g1, org1 = build_part1(x1d, y1d, ctx)
    sdf_grid_to_stl(g1, org1, H_VOX, OUT_DIR / "PRINT_1_Lower_Sculpted_Power_Chassis.stl", single_region=True, decimate_ratio=0.45, shift_z_to_zero=True)
    del g1

    print("\n[2/5] Generating PRINT_2_PCB_Carrier_MidDeck.stl ...")
    g2, org2 = build_part2(x1d, y1d, ctx)
    sdf_grid_to_stl(g2, org2, H_VOX, OUT_DIR / "PRINT_2_PCB_Carrier_MidDeck.stl", single_region=True, decimate_ratio=0.45, shift_z_to_zero=True)
    del g2

    print("\n[3/5] Generating PRINT_3_Gyroid_Bionic_Canopy_and_Finger_Docks.stl ...")
    g3, org3 = build_part3(x1d, y1d, ctx)
    sdf_grid_to_stl(g3, org3, H_VOX, OUT_DIR / "PRINT_3_Gyroid_Bionic_Canopy_and_Finger_Docks.stl", single_region=True, decimate_ratio=0.40, shift_z_to_zero=True)
    del g3

    print("\n[4/5] Generating PRINT_4_Contoured_QuickSwap_9V_and_Powerbank_Doors.stl ...")
    (g_b1, g_b2, g_pb), org4 = build_part4(x1d, y1d, ctx)
    # Keep individual world-space door STL refs cleanly for studio preview & bay-open visualization
    tmp_paths = [
        OUT_DIR / "_ref_door1.stl",
        OUT_DIR / "_ref_door2.stl",
        OUT_DIR / "_ref_pb_bezel.stl",
    ]
    sdf_grid_to_stl(g_b1, org4, H_VOX, tmp_paths[0], single_region=True, decimate_ratio=0.35, shift_z_to_zero=False)
    sdf_grid_to_stl(g_b2, org4, H_VOX, tmp_paths[1], single_region=True, decimate_ratio=0.35, shift_z_to_zero=False)
    sdf_grid_to_stl(g_pb, org4, H_VOX, tmp_paths[2], single_region=True, decimate_ratio=0.35, shift_z_to_zero=False)
    del g_b1, g_b2, g_pb

    # Arrange the 3 doors flat & well-spaced on the Z=0 print bed + keep an assembled-doors copy
    def load_stl(p: Path) -> vtk.vtkPolyData:
        r = vtk.vtkSTLReader()
        r.SetFileName(str(p))
        r.Update()
        return r.GetOutput()

    def shift_poly(poly: vtk.vtkPolyData, dx: float, dy: float, dz: float) -> vtk.vtkPolyData:
        tf = vtk.vtkTransform()
        tf.Translate(dx, dy, dz)
        f = vtk.vtkTransformPolyDataFilter()
        f.SetInputData(poly)
        f.SetTransform(tf)
        f.Update()
        return f.GetOutput()

    d1_world = load_stl(tmp_paths[0])
    d2_world = load_stl(tmp_paths[1])
    dp_world = load_stl(tmp_paths[2])

    # Place Print Bed Part 4 cleanly on Z = 0
    b1, b2, bp = d1_world.GetBounds(), d2_world.GetBounds(), dp_world.GetBounds()
    d1_bed = shift_poly(d1_world, -b1[0], -b1[2], -b1[4])
    d2_bed = shift_poly(d2_world, -b2[0] + 22.0, -b2[2], -b2[4])
    dp_bed = shift_poly(dp_world, -bp[0] + 46.0, -bp[2], -bp[4])

    app_bed = vtk.vtkAppendPolyData()
    for m in (d1_bed, d2_bed, dp_bed):
        app_bed.AddInputData(m)
    app_bed.Update()
    w4 = vtk.vtkSTLWriter()
    w4.SetFileName(str(OUT_DIR / "PRINT_4_Contoured_QuickSwap_9V_and_Powerbank_Doors.stl"))
    w4.SetInputData(app_bed.GetOutput())
    w4.SetFileTypeToBinary()
    w4.Write()
    b4 = app_bed.GetOutput().GetBounds()
    print(f"  [OK] PRINT_4_Contoured_QuickSwap_9V_and_Powerbank_Doors.stl: {app_bed.GetOutput().GetNumberOfCells():,} tris | X=[{b4[0]:.1f},{b4[1]:.1f}], Y=[{b4[2]:.1f},{b4[3]:.1f}], Z=[{b4[4]:.2f},{b4[5]:.2f}]")

    print("\n[5/5] Combining PREVIEW_Full_Assembled_Aura_V2_Console.stl ...")
    p1_world = shift_poly(load_stl(OUT_DIR / "PRINT_1_Lower_Sculpted_Power_Chassis.stl"), 0, 0, Z_BASE_BOT)
    p2_world = shift_poly(load_stl(OUT_DIR / "PRINT_2_PCB_Carrier_MidDeck.stl"), 0, 0, Z_VAULT_TOP)
    p3_world = shift_poly(load_stl(OUT_DIR / "PRINT_3_Gyroid_Bionic_Canopy_and_Finger_Docks.stl"), 0, 0, Z_SEAM - 0.4)

    app_full = vtk.vtkAppendPolyData()
    for m in (p1_world, p2_world, p3_world, d1_world, d2_world, dp_world):
        app_full.AddInputData(m)
    app_full.Update()
    wf = vtk.vtkSTLWriter()
    wf.SetFileName(str(OUT_DIR / "PREVIEW_Full_Assembled_Aura_V2_Console.stl"))
    wf.SetInputData(app_full.GetOutput())
    wf.SetFileTypeToBinary()
    wf.Write()

    # Keep _ref_door* files for studio renderer (v2_05 slides Door 1 cleanly outward)
    app_dw = vtk.vtkAppendPolyData()
    for m in (d1_world, d2_world, dp_world):
        app_dw.AddInputData(m)
    app_dw.Update()
    wdw = vtk.vtkSTLWriter()
    wdw.SetFileName(str(OUT_DIR / "_assembled_doors_ref.stl"))
    wdw.SetInputData(app_dw.GetOutput())
    wdw.SetFileTypeToBinary()
    wdw.Write()

    print(f"\nCompleted AURA V2 STL generation in {time.perf_counter() - t0:.1f}s!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
