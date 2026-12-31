#!/usr/bin/env python3
"""Generate verified watertight binary STL files + 4-angle shaded preview PNG
for the NAM3 7-inch Angled Console Enclosure (exact 1:1 mirror of nam3_console.scad).

Parts exported to `hardware/enclosure/`:
  1. nam3_console_body.stl         (main 220x155x78 mm sloped console shell)
  2. nam3_console_bottom_plate.stl (service baseplate with RPi4 & analog standoffs)
  3. nam3_screen_clamp_bar.stl     (rear 7" LCD retention bar — print 2x)
  4. nam3_enclosure_preview.png    (4-angle visual verification render)
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import manifold3d as m3d
import numpy as np
from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).resolve().parent

# Exact shared mechanical parameters (mm)
W_OUT = 220.0
D_OUT = 155.0
H_FRONT = 48.0
H_REAR = 78.0
WALL = 3.2
PLATE_T = 3.2
SLOPE_DEG = math.degrees(math.atan2(H_REAR - H_FRONT, D_OUT))  # ~10.95 deg

SCR_CX = 95.0
SCR_CY_S = 79.0
SCR_WIN_W = 155.0
SCR_WIN_H = 87.0
SCR_BOSS_DX = 79.0
SCR_BOSS_DY = 65.5

BOSS_PTS = [
    (8.0, 8.0), (109.6, 8.0), (212.0, 8.0),
    (8.0, 147.0), (109.6, 147.0), (212.0, 147.0),
]


def union_all(items: list[m3d.Manifold]) -> m3d.Manifold:
    return m3d.Manifold.batch_boolean(items, m3d.OpType.Add)


def box(sx: float, sy: float, sz: float, tx: float = 0.0, ty: float = 0.0, tz: float = 0.0) -> m3d.Manifold:
    return m3d.Manifold.cube([sx, sy, sz], center=False).translate([tx, ty, tz])


def cyl(d: float, h: float, tx: float = 0.0, ty: float = 0.0, tz: float = 0.0, segs: int = 48) -> m3d.Manifold:
    return m3d.Manifold.cylinder(h, d * 0.5, d * 0.5, segs, False).translate([tx, ty, tz])


def cyl_y(d: float, h: float, tx: float, ty: float, tz: float, segs: int = 48) -> m3d.Manifold:
    """Cylinder aligned along +Y starting at (tx, ty, tz)."""
    return m3d.Manifold.cylinder(h, d * 0.5, d * 0.5, segs, False).rotate([-90.0, 0.0, 0.0]).translate([tx, ty, tz])


def wedge_prism(w: float, d: float, hf: float, hr: float) -> m3d.Manifold:
    """Exact sloped wedge spanning X:[0..w], Y:[0..d], Z:[0..hf..hr]."""
    # Build 2D right-trapezoid cross-section in YZ plane, extrude along X!
    # CrossSection is in XY -> extrude along Z -> rotate so X becomes width!
    poly = np.array([[0.0, 0.0], [d, 0.0], [d, hr], [0.0, hf]], dtype=np.float64)
    cs = m3d.CrossSection([poly])
    # Extruded along Z: (x_cs=Y, y_cs=Z, z_ext=X) -> map (x', y', z') = (z_ext, x_cs, y_cs)
    # Rotate +90 around Y then +90 around Z? Let's verify via explicit affine matrix (exact & unambiguous!):
    # Matrix columns map [x_cs, y_cs, z_ext] -> [z_ext, x_cs, y_cs]:
    # [0 0 1 0; 1 0 0 0; 0 1 0 0] (det = +1, preserves outward orientation!)
    mat = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ], dtype=np.float64)
    return m3d.Manifold.extrude(cs, w).transform(mat)


def on_top_slope(solid: m3d.Manifold) -> m3d.Manifold:
    """Place local sloped-face solid onto the top sloped face of the console."""
    return solid.rotate([SLOPE_DEG, 0.0, 0.0]).translate([0.0, 0.0, H_FRONT])


def build_console_body() -> m3d.Manifold:
    # 1. Outer sloped shell minus inner cavity (exact uniform WALL thickness everywhere!)
    outer = wedge_prism(W_OUT, D_OUT, H_FRONT, H_REAR)
    inner = outer.translate([0.0, 0.0, -WALL]) ^ box(W_OUT - 2 * WALL, D_OUT - 2 * WALL, H_REAR + 4.0, WALL, WALL, -2.0)
    shell = outer - inner

    # 2. Internal Analog/Digital Copper-Shield Divider Rib (sloped 16mm below top roof -> clears 7" LCD!)
    divider_cap = wedge_prism(W_OUT, D_OUT, H_FRONT - 16.0, H_REAR - 16.0)
    divider = box(WALL, D_OUT - 2 * WALL + 1.0, H_REAR, 108.0, WALL - 0.5, PLATE_T) ^ divider_cap

    # 3. Six M3 corner/edge heat-set insert bosses fused into outer walls (zero floating islands!)
    bosses = []
    for bx, by in BOSS_PTS:
        bosses.append(cyl(10.6, 14.0, bx, by, PLATE_T))
    # 3b. Two front-wall M3 docking bosses for bolt-on Livtra Nexfoot cradle
    for dx in (50.0, 170.0):
        bosses.append(cyl_y(10.0, 9.0, dx, WALL - 0.5, 16.0))

    # 4. Four internal M3 clamp-bar bosses around the 7" LCD perimeter (fused cleanly into roof!)
    scr_bosses = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            b = on_top_slope(cyl(8.5, 12.5 - WALL + 1.5, SCR_CX + sx * SCR_BOSS_DX, SCR_CY_S + sy * SCR_BOSS_DY, -12.5))
            scr_bosses.append(b ^ outer)

    body = union_all([shell, divider, *bosses, *scr_bosses])

    # --- CUTOUTS ---
    cuts = []

    # A. Clean flat bottom seat at Z = PLATE_T (bottom plate fills Z = 0..PLATE_T)
    cuts.append(box(W_OUT + 2.0, D_OUT + 2.0, PLATE_T + 0.1, -1.0, -1.0, -0.1))

    # B. Six M3 heat-set brass insert holes (4.2 mm x 10 mm)
    for bx, by in BOSS_PTS:
        cuts.append(cyl(4.2, 10.5, bx, by, PLATE_T - 0.5))

    # C. Top sloped face: 7" LCD viewing window + clamp insert holes + 3 right-hand controls
    top_cuts = [
        box(SCR_WIN_W, SCR_WIN_H, WALL + 4.0, SCR_CX - SCR_WIN_W / 2.0, SCR_CY_S - SCR_WIN_H / 2.0, -WALL - 2.0),
        # INPUT Z 1P6T rotary switch (9.6 mm shaft + 3.2 mm anti-rotation pin)
        cyl(9.6, WALL + 4.0, 198.0, 120.0, -WALL - 2.0),
        cyl(3.2, WALL + 4.0, 198.0, 110.0, -WALL - 2.0),
        # IN GAIN pot (7.5 mm)
        cyl(7.5, WALL + 4.0, 198.0, 80.0, -WALL - 2.0),
        # PHONES VOL pot (7.5 mm)
        cyl(7.5, WALL + 4.0, 198.0, 40.0, -WALL - 2.0),
    ]
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            top_cuts.append(cyl(4.2, 9.0, SCR_CX + sx * SCR_BOSS_DX, SCR_CY_S + sy * SCR_BOSS_DY, -13.0))
    cuts.append(on_top_slope(union_all(top_cuts)))

    # D. Rear vertical I/O panel (Y = D_OUT)
    # Analog Left Half: 4x isolated 1/4" jacks (IN, OUT L, OUT R, PHONES) + 2x GND LIFT toggles
    for x in (22.0, 44.0, 66.0, 90.0):
        cuts.append(cyl_y(11.4, WALL + 4.0, x, D_OUT - WALL - 2.0, 34.0))
    for x in (44.0, 66.0):
        cuts.append(cyl_y(6.4, WALL + 4.0, x, D_OUT - WALL - 2.0, 54.0))

    # Digital Right Half: TRS MIDI IN (3.5mm), USB-A (Nexfoot), USB-C (5V Power), 40mm Fan Exhaust
    cuts.append(cyl_y(6.4, WALL + 4.0, 124.0, D_OUT - WALL - 2.0, 34.0))
    # USB-A panel-mount + 2x M3 flange holes
    cuts.append(box(15.0, WALL + 4.0, 9.0, 142.0 - 7.5, D_OUT - WALL - 2.0, 34.0 - 4.5))
    for dz in (-11.0, 11.0):
        cuts.append(cyl_y(3.4, WALL + 4.0, 142.0, D_OUT - WALL - 2.0, 34.0 + dz))
    # USB-C 5V Power panel-mount + 2x M3 flange holes
    cuts.append(box(12.0, WALL + 4.0, 7.0, 164.0 - 6.0, D_OUT - WALL - 2.0, 34.0 - 3.5))
    for dz in (-11.0, 11.0):
        cuts.append(cyl_y(3.4, WALL + 4.0, 164.0, D_OUT - WALL - 2.0, 34.0 + dz))

    # 40x40 mm Cooling Fan Exhaust Grill (4x M3 holes at 32x32 mm + barred circular airflow hole)
    for sx in (-16.0, 16.0):
        for sz in (-16.0, 16.0):
            cuts.append(cyl_y(3.4, WALL + 4.0, 194.0 + sx, D_OUT - WALL - 2.0, 42.0 + sz))
    fan_hole = cyl_y(35.0, WALL + 4.0, 194.0, D_OUT - WALL - 2.0, 42.0)
    fan_bars = union_all([box(2.4, WALL + 6.0, 40.0, 194.0 + dx - 1.2, D_OUT - WALL - 3.0, 22.0) for dx in (-10.0, 0.0, 10.0)])
    cuts.append(fan_hole - fan_bars)

    # E. Right-side intake cooling louvers
    for i in range(5):
        cuts.append(box(WALL + 4.0, 48.0, 3.2, W_OUT - WALL - 2.0, 32.0, 16.0 + i * 6.5))

    # F. Front wall (Y = 0): Nexfoot bolt-on M3 insert holes + recessed USB-MIDI link port
    for dx in (50.0, 170.0):
        cuts.append(cyl_y(4.2, 9.5, dx, -1.0, 16.0))
    cuts.append(box(15.0, WALL + 3.0, 9.0, 135.0 - 7.5, -1.0, 18.0 - 4.5))
    for dx in (-12.0, 12.0):
        cuts.append(cyl_y(3.4, WALL + 3.0, 135.0 + dx, -1.0, 18.0))

    return body - union_all(cuts)


def build_bottom_plate() -> m3d.Manifold:
    parts = [box(W_OUT, D_OUT, PLATE_T)]
    # 4x Raspberry Pi 4B M2.5 standoffs (exact 58 x 49 mm spacing)
    for px in (135.0, 193.0):
        for py in (82.0, 131.0):
            parts.append(cyl(6.5, 6.0, px, py, PLATE_T))
    # 4x Analog 70x50 mm Perfboard M3 standoffs (64 x 44 mm pitch)
    for px in (20.0, 84.0):
        for py in (82.0, 126.0):
            parts.append(cyl(7.5, 6.0, px, py, PLATE_T))

    plate = union_all(parts)

    cuts = []
    # 6x Countersunk M3 baseplate screw holes
    for bx, by in BOSS_PTS:
        cuts.append(cyl(3.5, PLATE_T + 1.0, bx, by, -0.5))
        cuts.append(cyl(6.6, 1.8, bx, by, -0.1))
    # RPi 4 M2.5 pilot holes
    for px in (135.0, 193.0):
        for py in (82.0, 131.0):
            cuts.append(cyl(2.2, 7.0, px, py, PLATE_T - 0.5))
    # Analog perfboard M3 pilot holes
    for px in (20.0, 84.0):
        for py in (82.0, 126.0):
            cuts.append(cyl(2.8, 7.0, px, py, PLATE_T - 0.5))
    # 4x Recessed rubber foot pockets
    for fx in (26.0, 194.0):
        for fy in (24.0, 131.0):
            cuts.append(cyl(13.2, 1.1, fx, fy, -0.1))

    return plate - union_all(cuts)


def build_screen_clamp_bar() -> m3d.Manifold:
    span = 2.0 * SCR_BOSS_DY
    bar = box(12.0, span + 14.0, 4.0, -6.0, -span / 2.0 - 7.0, 0.0)
    holes = union_all([cyl(3.5, 5.0, 0.0, sy * SCR_BOSS_DY, -0.5) for sy in (-1.0, 1.0)])
    return bar - holes


def build_nexfoot_dock() -> m3d.Manifold:
    """Bolt-on front cradle for LIVTRA NEXFOOT (220 x 52 x 36.4 mm) + 24 mm concealed cable channel."""
    tray_d = 53.0
    chan_d = 24.0
    lip_h = 11.0
    base_t = 3.2
    tot_d = tray_d + chan_d + 3.2  # 80.2 mm
    parts = [
        box(W_OUT, tot_d, base_t, 0.0, -tot_d, 0.0),
        box(W_OUT, 3.2, lip_h, 0.0, -tot_d, base_t),
        box(3.2, chan_d + 3.2, 20.8, 0.0, -chan_d - 3.2, base_t),
        box(3.2, chan_d + 3.2, 20.8, W_OUT - 3.2, -chan_d - 3.2, base_t),
        box(W_OUT, 3.2, 24.0, 0.0, -3.2, 0.0),
        box(W_OUT - 32.0, 3.2, 9.0, 16.0, -chan_d - 3.2, base_t),
    ]
    dock = union_all(parts)
    cuts = [
        cyl_y(3.5, 6.0, 50.0, -4.5, 16.0),
        cyl_y(3.5, 6.0, 170.0, -4.5, 16.0),
        box(40.0, 6.0, 18.0, 115.0, -4.5, 8.0),
        box(6.0, 18.0, 14.0, -1.0, -chan_d + 2.0, base_t),
        box(6.0, 18.0, 14.0, W_OUT - 5.0, -chan_d + 2.0, base_t),
        cyl(13.2, 1.1, 26.0, -tot_d + 18.0, -0.1),
        cyl(13.2, 1.1, 194.0, -tot_d + 18.0, -0.1),
    ]
    return dock - union_all(cuts)


def write_binary_stl(solid: m3d.Manifold, path: Path) -> tuple[int, float, tuple[float, float, float]]:
    mesh = solid.to_mesh()
    verts = np.asarray(mesh.vert_properties[:, :3], dtype=np.float32)
    tris = np.asarray(mesh.tri_verts, dtype=np.int32)
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    nlen = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(nlen, 1e-12)

    with path.open("wb") as f:
        hdr = f"NAM3 7-inch Console STL ({path.name})".encode("ascii")[:80].ljust(80, b"\x00")
        f.write(hdr)
        f.write(struct.pack("<I", len(tris)))
        rec = np.zeros(len(tris), dtype=[
            ("n", "<f4", 3), ("v0", "<f4", 3), ("v1", "<f4", 3), ("v2", "<f4", 3), ("attr", "<u2")
        ])
        rec["n"] = normals
        rec["v0"] = v0
        rec["v1"] = v1
        rec["v2"] = v2
        rec.tofile(f)

    bb = solid.bounding_box()
    dims = (bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2])
    vol_cm3 = solid.volume() / 1000.0
    status = solid.status()
    assert status == m3d.Error.NoError, f"Manifold error in {path.name}: {status}"
    n_comp = len(solid.decompose())
    assert n_comp == 1, f"Expected 1 connected solid in {path.name}, got {n_comp} (floating parts!)"
    assert solid.genus() >= 0
    return len(tris), vol_cm3, dims


def render_shaded_view(solid: m3d.Manifold, azim_deg: float, elev_deg: float,
                       size: tuple[int, int] = (540, 400), base_rgb=(68, 78, 92)) -> Image.Image:
    """Fast pure-NumPy orthographic z-buffered Lambertian renderer for visual CAD inspection."""
    mesh = solid.to_mesh()
    verts = np.asarray(mesh.vert_properties[:, :3], dtype=np.float64)
    tris = np.asarray(mesh.tri_verts, dtype=np.int32)
    center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    vc = verts - center

    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    # World Z up -> camera basis (right, up, forward)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(world_up, fwd)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right /= np.linalg.norm(right)
    up = np.cross(fwd, right)

    x_cam = vc @ right
    y_cam = vc @ up
    z_cam = vc @ fwd

    W, H = size
    span = max(x_cam.max() - x_cam.min(), y_cam.max() - y_cam.min()) * 1.16
    scale = min(W, H) / max(span, 1e-6)
    cx = 0.5 * (x_cam.min() + x_cam.max())
    cy = 0.5 * (y_cam.min() + y_cam.max())

    sx = (x_cam - cx) * scale + W * 0.5
    sy = H * 0.5 - (y_cam - cy) * scale

    # Back-face culling + flat shading
    p0, p1, p2 = vc[tris[:, 0]], vc[tris[:, 1]], vc[tris[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    fn_len = np.linalg.norm(fn, axis=1, keepdims=True)
    fn /= np.maximum(fn_len, 1e-12)
    vis = (fn @ fwd) > -0.05

    light1 = fwd * 0.65 + up * 0.55 + right * 0.45
    light1 /= np.linalg.norm(light1)
    light2 = -right * 0.6 + up * 0.4 + fwd * 0.3
    light2 /= np.linalg.norm(light2)
    ndotl = np.clip(fn @ light1, 0.0, 1.0) * 0.72 + np.clip(fn @ light2, 0.0, 1.0) * 0.22 + 0.16

    img = np.full((H, W, 3), 24, dtype=np.uint8)
    zbuf = np.full((H, W), -1e18, dtype=np.float64)

    idx_vis = np.nonzero(vis)[0]
    for ti in idx_vis:
        i0, i1, i2 = tris[ti]
        x0, y0, z0 = sx[i0], sy[i0], z_cam[i0]
        x1, y1, z1 = sx[i1], sy[i1], z_cam[i1]
        x2, y2, z2 = sx[i2], sy[i2], z_cam[i2]
        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(W - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(H - 1, int(math.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        if abs(area) < 1e-6:
            continue
        inv_a = 1.0 / area
        xs = np.arange(min_x, max_x + 1, dtype=np.float64)[None, :] + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float64)[:, None] + 0.5
        w0 = ((x1 - xs) * (y2 - ys) - (x2 - xs) * (y1 - ys)) * inv_a
        w1 = ((x2 - xs) * (y0 - ys) - (x0 - xs) * (y2 - ys)) * inv_a
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(mask):
            continue
        zz = w0 * z0 + w1 * z1 + w2 * z2
        sub_z = zbuf[min_y : max_y + 1, min_x : max_x + 1]
        upd = mask & (zz > sub_z)
        if np.any(upd):
            sub_z[upd] = zz[upd]
            shade = min(1.0, float(ndotl[ti]))
            col = np.array([int(c * shade) for c in base_rgb], dtype=np.uint8)
            img[min_y : max_y + 1, min_x : max_x + 1][upd] = col

    return Image.fromarray(img)


def main() -> None:
    body = build_console_body()
    bottom = build_bottom_plate()
    clamp = build_screen_clamp_bar()
    dock = build_nexfoot_dock()

    for name, solid in [
        ("nam3_console_body.stl", body),
        ("nam3_console_bottom_plate.stl", bottom),
        ("nam3_screen_clamp_bar.stl", clamp),
        ("nam3_nexfoot_dock.stl", dock),
    ]:
        p = OUT_DIR / name
        ntri, vol, dims = write_binary_stl(solid, p)
        print(f"Exported {name:32s} | tris={ntri:6d} | vol={vol:6.1f} cm3 | dims={dims[0]:.1f} x {dims[1]:.1f} x {dims[2]:.1f} mm | WATERTIGHT OK")

    # Render 4-panel CAD verification preview (Panel 1 shows full coupled Console + Nexfoot Dock!)
    coupled = union_all([body, bottom, dock])
    v1 = render_shaded_view(coupled, azim_deg=-55, elev_deg=30, base_rgb=(95, 118, 145))
    v2 = render_shaded_view(body, azim_deg=118, elev_deg=22, base_rgb=(95, 118, 145))
    v3 = render_shaded_view(body, azim_deg=-45, elev_deg=-38, base_rgb=(85, 110, 125))
    v4 = render_shaded_view(bottom, azim_deg=-55, elev_deg=38, base_rgb=(110, 125, 108))

    canvas = Image.new("RGB", (1080, 820), (16, 20, 26))
    canvas.paste(v1, (0, 20))
    canvas.paste(v2, (540, 20))
    canvas.paste(v3, (0, 420))
    canvas.paste(v4, (540, 420))
    draw = ImageDraw.Draw(canvas)
    labels = [
        (14, 4, "1. COUPLED RIG (220mm): Console + Bolt-On Nexfoot Dock + Concealed Cable Channel"),
        (554, 4, "2. REAR I/O PANEL: Analog L (IN/OUT L/R/GND/PHONES) | Digital R (MIDI/USB/40mm Fan)"),
        (14, 404, "3. INTERIOR UNDERSIDE: Faraday Divider + Front USB-MIDI + 4x LCD Bosses + 6x M3"),
        (554, 404, "4. BOTTOM SERVICE PLATE: RPi4B (58x49mm) + Analog Perfboard (64x44mm) Standoffs"),
    ]
    for x, y, txt in labels:
        draw.text((x, y), txt, fill=(210, 228, 248))
    prev_path = OUT_DIR / "nam3_enclosure_preview.png"
    canvas.save(prev_path)
    print(f"Rendered 4-view inspection image -> {prev_path}")


if __name__ == "__main__":
    main()
