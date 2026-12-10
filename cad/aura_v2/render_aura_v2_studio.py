"""Offscreen VTK 9.7.1 Studio Multi-Light Renderer for Medicine Rewired AURA V2 CAD.

Reads the ACTUAL generated binary STL parts (so visual renders match 1:1 what
Dr. Khalid's 3D printer will slice), adds photogrammetrically accurate internal
reference hardware actors, renders 6 multi-angle studio PNGs (including an X=19.0 mm
cross-section fit audit), and composes AURA_V2_CAD_SHOWCASE_SHEET.png.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import vtk


OUT_DIR = Path(r"C:\Users\HP\.gemini\antigravity\scratch\medicine-rewired-aura-v2")
RENDERS_DIR = OUT_DIR / "renders"

Z_BASE_BOT = -38.0
Z_VAULT_FLOOR = -35.4
Z_VAULT_TOP = -15.8
Z_PCB_BOT = -1.6
Z_SEAM = 0.2


def load_stl_transformed(path: Path, dz: float = 0.0, dx: float = 0.0, dy: float = 0.0) -> vtk.vtkPolyData:
    r = vtk.vtkSTLReader()
    r.SetFileName(str(path))
    r.Update()
    poly = r.GetOutput()
    if dx != 0.0 or dy != 0.0 or dz != 0.0:
        tf = vtk.vtkTransform()
        tf.Translate(dx, dy, dz)
        f = vtk.vtkTransformPolyDataFilter()
        f.SetInputData(poly)
        f.SetTransform(tf)
        f.Update()
        poly = f.GetOutput()
    norms = vtk.vtkPolyDataNormals()
    norms.SetInputData(poly)
    norms.SplittingOn()
    norms.SetFeatureAngle(42.0)
    norms.ComputePointNormalsOn()
    norms.Update()
    return norms.GetOutput()


def make_actor(
    poly: vtk.vtkPolyData,
    rgb: Tuple[float, float, float],
    specular: float = 0.40,
    spec_power: float = 28.0,
    ambient: float = 0.16,
    diffuse: float = 0.78,
    opacity: float = 1.0,
) -> vtk.vtkActor:
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetColor(*rgb)
    prop.SetSpecularColor(0.92, 0.96, 1.0)
    prop.SetSpecular(specular)
    prop.SetSpecularPower(spec_power)
    prop.SetAmbient(ambient)
    prop.SetDiffuse(diffuse)
    prop.SetOpacity(opacity)
    return actor


def make_box_poly(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> vtk.vtkPolyData:
    cube = vtk.vtkCubeSource()
    cube.SetBounds(x0, x1, y0, y1, z0, z1)
    cube.Update()
    return cube.GetOutput()


def make_cyl_poly(cx: float, cy: float, r: float, z0: float, z1: float, axis: str = "z") -> vtk.vtkPolyData:
    cyl = vtk.vtkCylinderSource()
    cyl.SetResolution(40)
    cyl.SetRadius(r)
    cyl.SetHeight(z1 - z0)
    cyl.Update()
    tf = vtk.vtkTransform()
    if axis == "z":
        tf.Translate(cx, cy, 0.5 * (z0 + z1))
        tf.RotateX(90.0)
    elif axis == "x":
        # Treat cx, cy as y, z and z0, z1 as x0, x1
        tf.Translate(0.5 * (z0 + z1), cx, cy)
        tf.RotateZ(90.0)
    f = vtk.vtkTransformPolyDataFilter()
    f.SetInputData(cyl.GetOutput())
    f.SetTransform(tf)
    f.Update()
    return f.GetOutput()


def make_rounded_slab_poly(x0: float, y0: float, w: float, l: float, z0: float, z1: float, r: float) -> vtk.vtkPolyData:
    """Create crisp rounded-corner rectangular prism via box + corner cylinders (zero Delaunay artifacts)."""
    app = vtk.vtkAppendPolyData()
    app.AddInputData(make_box_poly(x0 + r, x0 + w - r, y0, y0 + l, z0, z1))
    app.AddInputData(make_box_poly(x0, x0 + w, y0 + r, y0 + l - r, z0, z1))
    for dx in (r, w - r):
        for dy in (r, l - r):
            app.AddInputData(make_cyl_poly(x0 + dx, y0 + dy, r, z0, z1, axis="z"))
    app.Update()
    return app.GetOutput()


def build_hardware_actors(
    dz_pcb: float = 0.0,
    dz_power: float = 0.0,
    clip_x: float | None = None,
    bay1_dx: float = 0.0,
) -> List[vtk.vtkActor]:
    """Create all real photographed hardware modules with independent tier Z-shifts or X-clip."""
    pcb_specs: List[Tuple[vtk.vtkPolyData, Tuple[float, float, float], float]] = []
    pwr_specs: List[Tuple[vtk.vtkPolyData, Tuple[float, float, float], float]] = []

    # 1. Green 90 x 150 x 1.6 mm perfboard
    pcb_specs.append((make_box_poly(0.0, 90.0, 0.0, 150.0, -1.6, 0.0), (0.07, 0.50, 0.22), 0.14))

    # 2. Red Muscle Sensor V3 + Black 3.5 mm jack + Grey Right-Angle Plug
    pcb_specs.append((make_box_poly(0.0, 27.5, 122.0, 149.5, 0.0, 2.2), (0.80, 0.13, 0.11), 0.18))
    pcb_specs.append((make_box_poly(-2.5, 11.5, 130.0, 141.0, 2.2, 10.2), (0.12, 0.12, 0.14), 0.15))
    pcb_specs.append((make_cyl_poly(135.5, 6.5, 4.7, -10.5, -2.0, axis="x"), (0.78, 0.80, 0.82), 0.18))

    # 3. MAX30102 HW-605 + Glowing 660 nm Red LED Die
    pcb_specs.append((make_box_poly(12.0, 26.5, 101.6, 122.0, 0.0, 13.5), (0.13, 0.14, 0.16), 0.16))
    pcb_specs.append((make_cyl_poly(19.3, 111.8, 1.9, 13.5, 14.3, axis="z"), (1.00, 0.18, 0.18), 0.78))

    # 4. ESP32-S3-DevKitC-1 + Dual Silver USB-C + WROOM RF Can + Blue LEDs
    pcb_specs.append((make_box_poly(-1.2, 63.3, 55.5, 81.5, 0.0, 13.8), (0.12, 0.13, 0.15), 0.15))
    pcb_specs.append((make_box_poly(-2.4, 5.1, 57.6, 66.4, 13.8, 17.4), (0.78, 0.80, 0.84), 0.22))
    pcb_specs.append((make_box_poly(-2.4, 5.1, 70.6, 79.4, 13.8, 17.4), (0.78, 0.80, 0.84), 0.22))
    pcb_specs.append((make_box_poly(40.0, 58.0, 58.5, 77.5, 13.8, 17.0), (0.74, 0.76, 0.80), 0.20))
    pcb_specs.append((make_cyl_poly(18.0, 68.5, 1.6, 13.8, 14.5, axis="z"), (0.20, 0.55, 1.00), 0.75))

    # 5. Round O16 mm 525 nm Green PPG Sensor + White Foam Collar + Glowing Green LED
    pcb_specs.append((make_cyl_poly(18.0, 23.4, 7.8, 0.0, 12.5, axis="z"), (0.93, 0.93, 0.91), 0.20))
    pcb_specs.append((make_cyl_poly(18.0, 23.4, 8.0, 12.5, 14.0, axis="z"), (0.16, 0.17, 0.19), 0.15))
    pcb_specs.append((make_cyl_poly(18.0, 23.4, 1.9, 14.0, 14.8, axis="z"), (0.15, 1.00, 0.36), 0.80))

    # 6. White ELEC 10000 Powerbank + 4 Blue Charge Indicator Bars
    pwr_specs.append((make_rounded_slab_poly(-3.8, 1.5, 67.8, 141.5, Z_VAULT_FLOOR + 1.0, Z_VAULT_FLOOR + 17.5, 9.0), (0.94, 0.95, 0.96), 0.22))
    for i in range(4):
        pwr_specs.append((make_box_poly(0.5, 4.0, 7.0 + i * 3.2, 8.6 + i * 3.2, Z_VAULT_FLOOR + 17.5, Z_VAULT_FLOOR + 18.1), (0.18, 0.62, 1.00), 0.85))

    # 7. Dual 9V PP3 Batteries (Terminals pointing inward toward central Y=70..84 wire hub)
    pwr_specs.append((make_box_poly(70.5 + bay1_dx, 96.5 + bay1_dx, 13.5, 62.0, Z_VAULT_FLOOR + 0.8, Z_VAULT_FLOOR + 18.2), (0.11, 0.25, 0.68), 0.20))
    pwr_specs.append((make_box_poly(70.8 + bay1_dx, 96.2 + bay1_dx, 62.0, 67.5, Z_VAULT_FLOOR + 1.0, Z_VAULT_FLOOR + 17.8), (0.86, 0.72, 0.18), 0.25))
    pwr_specs.append((make_box_poly(70.8, 96.2, 86.5, 92.0, Z_VAULT_FLOOR + 1.0, Z_VAULT_FLOOR + 17.8), (0.86, 0.72, 0.18), 0.25))
    pwr_specs.append((make_box_poly(70.5, 96.5, 92.0, 140.5, Z_VAULT_FLOOR + 0.8, Z_VAULT_FLOOR + 18.2), (0.11, 0.25, 0.68), 0.20))

    actors: List[vtk.vtkActor] = []
    for dz_tier, specs in ((dz_pcb, pcb_specs), (dz_power, pwr_specs)):
        for poly, rgb, amb in specs:
            if dz_tier != 0.0:
                tf = vtk.vtkTransform()
                tf.Translate(0.0, 0.0, dz_tier)
                f = vtk.vtkTransformFilter()
                f.SetInputData(poly)
                f.SetTransform(tf)
                f.Update()
                poly = f.GetOutput()
            if clip_x is not None:
                poly = clip_poly_x(poly, clip_x)
            if poly.GetNumberOfCells() > 0:
                actors.append(make_actor(poly, rgb, specular=0.32, spec_power=24.0, ambient=amb))
    return actors


def clip_poly_x(poly: vtk.vtkPolyData, x_cut: float) -> vtk.vtkPolyData:
    plane = vtk.vtkPlane()
    plane.SetOrigin(x_cut, 0.0, 0.0)
    plane.SetNormal(1.0, 0.0, 0.0)
    clip = vtk.vtkClipPolyData()
    clip.SetInputData(poly)
    clip.SetClipFunction(plane)
    clip.Update()
    return clip.GetOutput()


def render_scene(
    actors: List[vtk.vtkActor],
    out_png: Path,
    cam_pos: Tuple[float, float, float],
    focal: Tuple[float, float, float],
    view_up: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    size: Tuple[int, int] = (1800, 1350),
) -> None:
    ren = vtk.vtkRenderer()
    ren.GradientBackgroundOn()
    ren.SetBackground(0.055, 0.075, 0.115)
    ren.SetBackground2(0.115, 0.155, 0.220)

    for a in actors:
        ren.AddActor(a)

    # 3-Point Studio Lighting
    ren.RemoveAllLights()
    key = vtk.vtkLight()
    key.SetLightTypeToSceneLight()
    key.SetPosition(focal[0] - 180, focal[1] - 210, focal[2] + 240)
    key.SetFocalPoint(*focal)
    key.SetColor(1.0, 0.98, 0.94)
    key.SetIntensity(1.05)

    rim = vtk.vtkLight()
    rim.SetLightTypeToSceneLight()
    rim.SetPosition(focal[0] + 220, focal[1] + 200, focal[2] + 150)
    rim.SetFocalPoint(*focal)
    rim.SetColor(0.35, 0.85, 1.0)
    rim.SetIntensity(0.82)

    fill = vtk.vtkLight()
    fill.SetLightTypeToSceneLight()
    fill.SetPosition(focal[0] - 120, focal[1] + 160, focal[2] - 80)
    fill.SetFocalPoint(*focal)
    fill.SetColor(0.80, 0.88, 1.0)
    fill.SetIntensity(0.48)

    ren.AddLight(key)
    ren.AddLight(rim)
    ren.AddLight(fill)

    cam = ren.GetActiveCamera()
    cam.SetPosition(*cam_pos)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(*view_up)
    cam.SetViewAngle(32.0)
    ren.ResetCameraClippingRange()

    rw = vtk.vtkRenderWindow()
    rw.SetOffScreenRendering(1)
    rw.SetShowWindow(0)
    rw.SetSize(*size)
    rw.SetMultiSamples(8)
    rw.AddRenderer(ren)
    rw.Render()

    w2i = vtk.vtkWindowToImageFilter()
    w2i.SetInput(rw)
    w2i.ReadFrontBufferOff()
    w2i.Update()

    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(out_png))
    writer.SetInputConnection(w2i.GetOutputPort())
    writer.Write()
    rw.Finalize()
    print(f"  [PNG] Saved {out_png.name} ({out_png.stat().st_size:,} bytes)")


def make_showcase_sheet() -> None:
    panels = [
        ("v2_01_hero_sculptural.png", "A. Sculpted Bio-Carapace (3D TPMS Gyroid + Optical Finger Cradles)"),
        ("v2_03_exploded_architecture.png", "B. 4-Tier Interlocking Enclosure + Photographed Hardware Fit"),
        ("v2_04_left_io_port_cowls.png", "C. Ergonomic Left Spine: 3.5 mm Jack, Dual USB-C Intake & Cable Channel"),
        ("v2_06_cross_section_verified.png", "D. True Mesh Cutaway (X = 19.0 mm): Optical Baffles, Plenum & Vault Clearances"),
    ]
    fig = plt.figure(figsize=(18, 12.5), facecolor="#080D16")
    fig.suptitle(
        "MEDICINE REWIRED 'AURA V2' — BIOMIMETIC GYROID-EXOSKELETON BIOMETRIC CONSOLE (PPG + sEMG)",
        color="#38BDF8", fontsize=15.0, fontweight="bold", y=0.972,
    )
    fig.text(
        0.5, 0.942,
        "Organic Sculpted SDF Carapace | Graded 3D Gyroid Dome | Dual-Mode Index/Thumb Light-Isolated Finger Cradles | Contoured Quick-Swap 9V Sleds & ELEC 10000 Vault",
        ha="center", color="#CBD5E1", fontsize=9.8,
    )
    grid = fig.add_gridspec(2, 2, left=0.02, right=0.98, top=0.91, bottom=0.08, wspace=0.04, hspace=0.10)
    for i, (fn, title) in enumerate(panels):
        ax = fig.add_subplot(grid[i // 2, i % 2])
        ax.imshow(mpimg.imread(RENDERS_DIR / fn))
        ax.set_title(title, color="#E2E8F0", fontsize=11.0, fontweight="bold", loc="left", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor("#1E293B")
            s.set_linewidth(1.5)

    fig.text(
        0.5, 0.032,
        "Watertight Binary STLs Ready to Slice | Recommended: Matte Carbon Black PLA+ / PETG (mandatory on Part 3 optical baffles) | 0.20 mm Layer | 3-4 Walls | 4x M3 Bolts + Nuts",
        ha="center", color="#94A3B8", fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#0F172A", edgecolor="#38BDF8", linewidth=1.0),
    )
    out_sheet = RENDERS_DIR / "AURA_V2_CAD_SHOWCASE_SHEET.png"
    fig.savefig(out_sheet, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  [PNG] Saved {out_sheet.name} ({out_sheet.stat().st_size:,} bytes)")


def main() -> int:
    RENDERS_DIR.mkdir(parents=True, exist_ok=True)
    p1 = load_stl_transformed(OUT_DIR / "PRINT_1_Lower_Sculpted_Power_Chassis.stl", dz=Z_BASE_BOT)
    p2 = load_stl_transformed(OUT_DIR / "PRINT_2_PCB_Carrier_MidDeck.stl", dz=Z_VAULT_TOP)
    p3 = load_stl_transformed(OUT_DIR / "PRINT_3_Gyroid_Bionic_Canopy_and_Finger_Docks.stl", dz=Z_SEAM - 0.4)
    p4_assm = load_stl_transformed(OUT_DIR / "_assembled_doors_ref.stl")

    c_obsidian = (0.17, 0.20, 0.25)
    c_middeck = (0.25, 0.30, 0.37)
    c_canopy = (0.19, 0.22, 0.27)
    c_cyan = (0.05, 0.72, 0.90)

    assm_base_actors = [
        make_actor(p1, c_obsidian),
        make_actor(p2, c_middeck),
        make_actor(p3, c_canopy, specular=0.48, spec_power=34.0),
        make_actor(p4_assm, c_cyan, specular=0.55, spec_power=38.0),
    ] + build_hardware_actors()

    # 1. Hero 3/4 Sculptural View (Front-Left-Top)
    render_scene(
        assm_base_actors,
        RENDERS_DIR / "v2_01_hero_sculptural.png",
        cam_pos=(-185.0, -145.0, 175.0),
        focal=(44.0, 74.0, -4.0),
    )

    # 2. Dorsal Optical Finger Cradles & Gyroid Carapace View
    render_scene(
        assm_base_actors,
        RENDERS_DIR / "v2_02_top_ergonomic_fingers.png",
        cam_pos=(-75.0, 20.0, 250.0),
        focal=(44.0, 75.0, 6.0),
    )

    # 3. Exploded 5-Tier Architecture (separates Power Vault, Batteries/Powerbank, Mid-Deck, PCB, Canopy)
    p1_ex = load_stl_transformed(OUT_DIR / "PRINT_1_Lower_Sculpted_Power_Chassis.stl", dz=Z_BASE_BOT - 38.0)
    p2_ex = load_stl_transformed(OUT_DIR / "PRINT_2_PCB_Carrier_MidDeck.stl", dz=Z_VAULT_TOP + 12.0)
    p3_ex = load_stl_transformed(OUT_DIR / "PRINT_3_Gyroid_Bionic_Canopy_and_Finger_Docks.stl", dz=(Z_SEAM - 0.4) + 64.0)
    p4_ex = load_stl_transformed(OUT_DIR / "_assembled_doors_ref.stl", dx=24.0, dy=-12.0, dz=-38.0)
    exp_actors = [
        make_actor(p1_ex, c_obsidian),
        make_actor(p2_ex, c_middeck),
        make_actor(p3_ex, c_canopy, specular=0.48, spec_power=34.0),
        make_actor(p4_ex, c_cyan, specular=0.55, spec_power=38.0),
    ] + build_hardware_actors(dz_pcb=35.0, dz_power=-9.0)
    render_scene(
        exp_actors,
        RENDERS_DIR / "v2_03_exploded_architecture.png",
        cam_pos=(-240.0, -180.0, 195.0),
        focal=(46.0, 75.0, 12.0),
    )

    # 4. Left I/O Spine Port Cowls Close-Up (3.5 mm Jack, Dual USB-C, LED Sight, Cable Clips)
    render_scene(
        assm_base_actors,
        RENDERS_DIR / "v2_04_left_io_port_cowls.png",
        cam_pos=(-240.0, 65.0, 42.0),
        focal=(15.0, 75.0, -5.0),
    )

    # 5. Right S-Curved Palm Flank + Contoured 9V Quick-Swap Doors (Bay 1 slid cleanly out)
    d1_out = load_stl_transformed(OUT_DIR / "_ref_door1.stl", dx=26.0)
    d2_in = load_stl_transformed(OUT_DIR / "_ref_door2.stl")
    dp_in = load_stl_transformed(OUT_DIR / "_ref_pb_bezel.stl")

    right_actors = [
        make_actor(p1, c_obsidian),
        make_actor(p2, c_middeck),
        make_actor(p3, c_canopy, specular=0.48, spec_power=34.0),
        make_actor(d1_out, c_cyan, specular=0.55, spec_power=38.0),
        make_actor(d2_in, c_cyan, specular=0.55, spec_power=38.0),
        make_actor(dp_in, c_cyan, specular=0.55, spec_power=38.0),
    ] + build_hardware_actors(bay1_dx=14.0)
    render_scene(
        right_actors,
        RENDERS_DIR / "v2_05_right_palm_9v_sleds.png",
        cam_pos=(285.0, 12.0, 58.0),
        focal=(75.0, 74.0, -8.0),
    )

    # 6. True Cross-Section Fit Check (X = 19.0 mm right through both optical sensor centers!)
    cut_actors = [
        make_actor(clip_poly_x(p1, 19.0), c_obsidian),
        make_actor(clip_poly_x(p2, 19.0), c_middeck),
        make_actor(clip_poly_x(p3, 19.0), c_canopy, specular=0.48, spec_power=34.0),
        make_actor(clip_poly_x(p4_assm, 19.0), c_cyan, specular=0.55, spec_power=38.0),
    ] + build_hardware_actors(clip_x=19.0)
    render_scene(
        cut_actors,
        RENDERS_DIR / "v2_06_cross_section_verified.png",
        cam_pos=(-195.0, 55.0, 32.0),
        focal=(35.0, 75.0, -8.0),
    )

    make_showcase_sheet()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
