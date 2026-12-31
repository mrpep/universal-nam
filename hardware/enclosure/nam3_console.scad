// NAM3 Universal Guitar Rig Console — Parametric 3D-Printable Enclosure (OpenSCAD)
// Target hardware:
//   - Waveshare 7inch HDMI LCD (C) 1024x600 IPS Capacitive (164.9 x 124.27 mm, active 154.21 x 85.92 mm)
//   - Raspberry Pi 4B (58 x 49 mm M2.5 mount) + HiFiBerry DAC+ ADC Pro
//   - 70 x 50 mm Analog Perfboard (Variable-Z OPA2134 + Dual Neutrik NTE1 Transformers + NJM4556 + Isolated ±9V)
//   - 40 x 40 mm 5V Exhaust Fan + Side Intake Louvers + Internal Analog/Digital Copper-Shield Divider
//
// Print recommendation: PETG (4 walls, 25% gyroid) or JLCPCB MJF PA12 Nylon (dyed black).
// Post-processing: Line entire interior + divider rib with conductive-adhesive copper foil tape tied to star-ground!

$fn = 48;

// Select which part to render: "body", "bottom", "clamp", "dock", or "assembly"
PART = "body";

// Outer envelope (fits every standard 220x220 mm print bed!)
W_OUT   = 220.0;
D_OUT   = 155.0;
H_FRONT = 48.0;
H_REAR  = 78.0;
WALL    = 3.2;
PLATE_T = 3.2;
SLOPE_ANG = atan2(H_REAR - H_FRONT, D_OUT); // ~10.95 deg

// 7" Waveshare LCD (C) viewing window & clamp bosses on sloped top face
SCR_CX = 95.0;
SCR_CY_S = 79.0;  // along sloped top surface from front edge
SCR_WIN_W = 155.0;
SCR_WIN_H = 87.0;
SCR_BOSS_DX = 79.0;
SCR_BOSS_DY = 65.5;

// Baseplate mounting screws (6x M3 — fused directly into outer walls + divider rib!)
BOSS_PTS = [
    [8.0, 8.0], [109.6, 8.0], [212.0, 8.0],
    [8.0, 147.0], [109.6, 147.0], [212.0, 147.0]
];

module wedge_prism(w, d, hf, hr) {
    // Polyhedron wedge spanning X:[0..w], Y:[0..d], Z:[0..hf..hr]
    polyhedron(
        points = [
            [0, 0, 0], [w, 0, 0], [w, d, 0], [0, d, 0],
            [0, 0, hf], [w, 0, hf], [w, d, hr], [0, d, hr]
        ],
        faces = [
            [0, 1, 2, 3], // bottom
            [4, 7, 6, 5], // sloped top
            [0, 4, 5, 1], // front
            [2, 6, 7, 3], // rear
            [0, 3, 7, 4], // left
            [1, 5, 6, 2]  // right
        ]
    );
}

// Transform into sloped top face local coords:
// Origin at (0, 0, H_FRONT), +X right, +Y up the slope toward rear, +Z outward normal
module on_top_slope() {
    translate([0, 0, H_FRONT])
        rotate([SLOPE_ANG, 0, 0])
            children();
}

module console_body() {
    difference() {
        union() {
            // 1. Hollow outer sloped shell (exact uniform WALL thickness everywhere!)
            difference() {
                wedge_prism(W_OUT, D_OUT, H_FRONT, H_REAR);
                intersection() {
                    translate([0, 0, -WALL])
                        wedge_prism(W_OUT, D_OUT, H_FRONT, H_REAR);
                    translate([WALL, WALL, -2])
                        cube([W_OUT - 2*WALL, D_OUT - 2*WALL, H_REAR + 4]);
                }
            }

            // 2. Internal Analog/Digital Faraday Divider Rib (sloped 16mm below top roof -> clears 7" LCD!)
            intersection() {
                translate([108.0, WALL - 0.5, PLATE_T])
                    cube([WALL, D_OUT - 2*WALL + 1.0, H_REAR]);
                wedge_prism(W_OUT, D_OUT, H_FRONT - 16.0, H_REAR - 16.0);
            }

            // 3. Six M3 corner/edge heat-set insert bosses fused into outer walls
            for (p = BOSS_PTS) {
                translate([p[0], p[1], PLATE_T])
                    cylinder(d = 10.6, h = 14.0);
            }

            // 3b. Two front-wall M3 docking bosses (for bolt-on Livtra Nexfoot cradle!)
            for (dx = [50.0, 170.0]) {
                translate([dx, WALL - 0.5, 16.0])
                    rotate([-90, 0, 0]) cylinder(d = 10.0, h = 9.0);
            }

            // 4. Four internal M3 clamp-bar bosses around the 7" Waveshare LCD perimeter
            intersection() {
                on_top_slope() {
                    for (sx = [-1, 1], sy = [-1, 1]) {
                        translate([SCR_CX + sx * SCR_BOSS_DX, SCR_CY_S + sy * SCR_BOSS_DY, -12.5])
                            cylinder(d = 8.5, h = 12.5 - WALL + 1.5);
                    }
                }
                wedge_prism(W_OUT, D_OUT, H_FRONT, H_REAR);
            }
        }

        // --- CUTOUTS ---
        // A. Bottom plate recess seat (clean flush fit Z=0..PLATE_T)
        translate([-1, -1, -0.1])
            cube([W_OUT + 2, D_OUT + 2, PLATE_T + 0.1]);

        // B. Six M3 brass heat-set insert pilot holes (4.2 mm x 10 mm deep)
        for (p = BOSS_PTS) {
            translate([p[0], p[1], PLATE_T - 0.5])
                cylinder(d = 4.2, h = 10.5);
        }

        // C. Top sloped face: 7" LCD active viewing window + 3 right-hand control holes
        on_top_slope() {
            // 7" LCD Viewing Window (155 x 87 mm)
            translate([SCR_CX - SCR_WIN_W/2, SCR_CY_S - SCR_WIN_H/2, -WALL - 2])
                cube([SCR_WIN_W, SCR_WIN_H, WALL + 4]);

            // 4x M3 insert holes in screen clamp bosses
            for (sx = [-1, 1], sy = [-1, 1]) {
                translate([SCR_CX + sx * SCR_BOSS_DX, SCR_CY_S + sy * SCR_BOSS_DY, -13.0])
                    cylinder(d = 4.2, h = 9.0);
            }

            // Right-hand tactile controls (X = 198 mm):
            // 1. INPUT Z 1P6T Rotary Switch (9.6 mm shaft + 3.2 mm anti-rotation notch)
            translate([198.0, 120.0, -WALL - 2]) cylinder(d = 9.6, h = WALL + 4);
            translate([198.0, 110.0, -WALL - 2]) cylinder(d = 3.2, h = WALL + 4);
            // 2. INPUT GAIN Pot (7.5 mm)
            translate([198.0, 80.0, -WALL - 2])  cylinder(d = 7.5, h = WALL + 4);
            // 3. PHONES VOL Pot (7.5 mm)
            translate([198.0, 40.0, -WALL - 2])  cylinder(d = 7.5, h = WALL + 4);
        }

        // D. Rear vertical I/O panel (Y = D_OUT)
        // Analog Half (Left: X = 12..102 mm)
        for (x = [22, 44, 66, 90]) { // IN, OUT L, OUT R, PHONES (1/4" isolated Neutrik/Rean)
            translate([x, D_OUT - WALL - 2, 34])
                rotate([-90, 0, 0]) cylinder(d = 11.4, h = WALL + 4);
        }
        for (x = [44, 66]) { // GND LIFT L & R mini SPDT toggles
            translate([x, D_OUT - WALL - 2, 54])
                rotate([-90, 0, 0]) cylinder(d = 6.4, h = WALL + 4);
        }

        // Digital Half (Right: X = 118..208 mm)
        // Optional 3.5 mm TRS MIDI IN
        translate([124, D_OUT - WALL - 2, 34])
            rotate([-90, 0, 0]) cylinder(d = 6.4, h = WALL + 4);
        // Panel-mount USB-A (Livtra Nexfoot MIDI) + 2x M3 flange holes
        translate([142 - 7.5, D_OUT - WALL - 2, 34 - 4.5])
            cube([15.0, WALL + 4, 9.0]);
        for (dz = [-11, 11]) {
            translate([142, D_OUT - WALL - 2, 34 + dz])
                rotate([-90, 0, 0]) cylinder(d = 3.4, h = WALL + 4);
        }
        // Panel-mount USB-C (5V Power In) + 2x M3 flange holes
        translate([164 - 6.0, D_OUT - WALL - 2, 34 - 3.5])
            cube([12.0, WALL + 4, 7.0]);
        for (dz = [-11, 11]) {
            translate([164, D_OUT - WALL - 2, 34 + dz])
                rotate([-90, 0, 0]) cylinder(d = 3.4, h = WALL + 4);
        }

        // 40x40 mm Cooling Fan Exhaust Grill (X=194, Z=42)
        for (sx = [-16, 16], sz = [-16, 16]) {
            translate([194 + sx, D_OUT - WALL - 2, 42 + sz])
                rotate([-90, 0, 0]) cylinder(d = 3.4, h = WALL + 4);
        }
        // Slotted circular airflow cutout (leaves protective ribs!)
        difference() {
            translate([194, D_OUT - WALL - 2, 42])
                rotate([-90, 0, 0]) cylinder(d = 35.0, h = WALL + 4);
            for (dx = [-10, 0, 10]) {
                translate([194 + dx - 1.2, D_OUT - WALL - 3, 22])
                    cube([2.4, WALL + 6, 40]);
            }
        }

        // E. Right-side intake cooling louvers (pull fresh air across RPi4 heatsink!)
        for (i = [0:4]) {
            translate([W_OUT - WALL - 2, 32, 16 + i * 6.5])
                cube([WALL + 4, 48.0, 3.2]);
        }

        // F. Front wall (Y = 0): Nexfoot bolt-on M3 insert holes + recessed USB-MIDI port
        for (dx = [50.0, 170.0]) {
            translate([dx, -1.0, 16.0])
                rotate([-90, 0, 0]) cylinder(d = 4.2, h = 9.5);
        }
        // Front USB-A MIDI link port (X = 135, Z = 18) for invisible 10 cm Nexfoot connection
        translate([135.0 - 7.5, -1.0, 18.0 - 4.5])
            cube([15.0, WALL + 3.0, 9.0]);
        for (dx = [-12.0, 12.0]) {
            translate([135.0 + dx, -1.0, 18.0])
                rotate([-90, 0, 0]) cylinder(d = 3.4, h = WALL + 3.0);
        }
    }
}

module bottom_plate() {
    difference() {
        union() {
            // Flat baseplate (sits flush at Z=0..PLATE_T)
            cube([W_OUT, D_OUT, PLATE_T]);

            // 4x Raspberry Pi 4B M2.5 standoffs (exact 58 x 49 mm spacing, digital right half)
            for (px = [135, 193], py = [82, 131]) {
                translate([px, py, PLATE_T])
                    cylinder(d = 6.5, h = 6.0);
            }

            // 4x Analog 70x50 mm Perfboard M3 standoffs (64 x 44 mm hole pitch, analog left half)
            for (px = [20, 84], py = [82, 126]) {
                translate([px, py, PLATE_T])
                    cylinder(d = 7.5, h = 6.0);
            }
        }

        // 6x Countersunk M3 screw holes for attaching to console body
        for (p = BOSS_PTS) {
            translate([p[0], p[1], -0.5]) cylinder(d = 3.5, h = PLATE_T + 1.0);
            translate([p[0], p[1], -0.1]) cylinder(d = 6.6, h = 1.8);
        }

        // Pilot holes in RPi 4 M2.5 standoffs (2.2 mm for M2.5 screw)
        for (px = [135, 193], py = [82, 131]) {
            translate([px, py, PLATE_T - 0.5]) cylinder(d = 2.2, h = 7.0);
        }

        // Pilot holes in Analog perfboard M3 standoffs (2.8 mm for M3 screw)
        for (px = [20, 84], py = [82, 126]) {
            translate([px, py, PLATE_T - 0.5]) cylinder(d = 2.8, h = 7.0);
        }

        // 4x Recessed rubber foot pockets (13 mm dia x 1.0 mm deep)
        for (fx = [26, 194], fy = [24, 131]) {
            translate([fx, fy, -0.1]) cylinder(d = 13.2, h = 1.1);
        }
    }
}

module screen_clamp_bar() {
    // Print 2x: spans vertically across back of Waveshare 7" LCD (spacing = 2*SCR_BOSS_DY = 131 mm)
    span = 2 * SCR_BOSS_DY;
    difference() {
        translate([-6, -span/2 - 7, 0])
            cube([12.0, span + 14.0, 4.0]);
        for (sy = [-1, 1]) {
            translate([0, sy * SCR_BOSS_DY, -0.5])
                cylinder(d = 3.5, h = 5.0);
        }
    }
}

module nexfoot_dock() {
    // Bolt-on front cradle for LIVTRA NEXFOOT (220 x 52 x 36.4 mm) + 24 mm concealed cable channel!
    // Spans Y:[-80 .. 0], bolts directly into the 2x front M3 inserts of console_body at Y=0, Z=16.
    tray_d = 53.0;     // 52 mm Nexfoot + 1.0 mm clearance
    chan_d = 24.0;     // concealed rear cable channel for USB-C + TRS MIDI + right-angle 1/4" EXP!
    lip_h  = 11.0;
    base_t = 3.2;
    tot_d  = tray_d + chan_d + 3.2; // 80.2 mm
    difference() {
        union() {
            // Flat base tray (flush 220 mm width — fits Nexfoot +/-5mm tolerance with zero side pinch!)
            translate([0, -tot_d, 0]) cube([W_OUT, tot_d, base_t]);
            // Front retaining lip + short rear cable-channel side walls (conceals USB-C/TRS behind Nexfoot!)
            translate([0, -tot_d, base_t]) cube([W_OUT, 3.2, lip_h]);
            translate([0, -chan_d - 3.2, base_t]) cube([3.2, chan_d + 3.2, 20.8]);
            translate([W_OUT - 3.2, -chan_d - 3.2, base_t]) cube([3.2, chan_d + 3.2, 20.8]);
            // Rear vertical bolt-on flange (mates flush against console_body front wall at Y=0)
            translate([0, -3.2, 0]) cube([W_OUT, 3.2, 24.0]);
            // Internal stop rail separating Nexfoot from the 24 mm rear cable channel
            translate([16.0, -chan_d - 3.2, base_t]) cube([W_OUT - 32.0, 3.2, 9.0]);
        }
        // 2x M3 through-holes to bolt onto console_body front wall (X = 50, 170, Z = 16)
        for (dx = [50.0, 170.0]) {
            translate([dx, -4.5, 16.0]) rotate([-90, 0, 0]) cylinder(d = 3.5, h = 6.0);
        }
        // Pass-through window in rear flange for invisible front USB-MIDI cable (X = 115..155)
        translate([115.0, -4.5, 8.0]) cube([40.0, 6.0, 18.0]);
        // Side cable exit notch on left & right walls in the 24 mm channel (for 1/4" EXP pedal!)
        translate([-1.0, -chan_d + 2.0, base_t]) cube([6.0, 18.0, 14.0]);
        translate([W_OUT - 5.0, -chan_d + 2.0, base_t]) cube([6.0, 18.0, 14.0]);
        // 2x Recessed front rubber foot pockets
        for (fx = [26.0, 194.0]) {
            translate([fx, -tot_d + 18.0, -0.1]) cylinder(d = 13.2, h = 1.1);
        }
    }
}

if (PART == "body") console_body();
else if (PART == "bottom") bottom_plate();
else if (PART == "clamp") screen_clamp_bar();
else if (PART == "dock") nexfoot_dock();
else {
    console_body();
    color([0.3, 0.3, 0.35]) bottom_plate();
    color([0.22, 0.28, 0.36]) nexfoot_dock();
}
