# NAM3 Hardware Build Guide: BOM, Analog Front-End & Dual-Transformer Output Stage

Target build: **Bare-Metal Raspberry Pi 4B (`rsta2/circle`) UniversalNAM Guitar Rig Console**
- **Display:** Fixed **7" Capacitive IPS HDMI+USB** touchscreen (Quad-Cortex-sized console) + wireless **Phone XY Kaoss Controller** on the guitar (zero extra guitar cables!).
- **Audio Engine:** **HiFiBerry DAC+ ADC Pro** (`PCM5122` 112 dB DAC + `PCM1863` 110 dB ADC, full-duplex I2S @ 48 kHz).
- **Analog I/O:** Selectable **6-position Input Impedance (`10 kΩ – 2.2 MΩ`)** Hi-Z buffer + **Dual Independent / Stereo L/R Outputs** with **1:1 Audio Isolation Transformers** & independent Ground-Lift switches + dedicated **NJM4556AD Headphone Amp**.
- **Power:** Single **5V USB-C** PSU + galvanically isolated **`5V → ±9V`** DC-DC rail for clean `18 Vpp` analog headroom (zero digital/fan noise).
- **Floor Control:** **Livtra Nexfoot** (4 rotary-push footswitches + expression pedal via USB-MIDI or 3.5 mm TRS UART MIDI).

---

## 1. Complete Bill of Materials (BOM)

### A. Compute, Audio HAT, Display & Floor Control
| Qty | Component | Recommended Exact Part | Est. USD | Notes |
|---:|---|---|---:|---|
| 1 | SBC | **Raspberry Pi 4 Model B** (already owned!) | $0 | Tested at **54.8% CPU**, `50–53°C`, `0` overruns @ 1.80 GHz |
| 1 | Audio HAT | **HiFiBerry DAC+ ADC Pro** | ~$65 | `PCM5122` DAC + `PCM1863` ADC; `rsta2/circle` full-duplex I2S |
| 1 | 7" Touchscreen | **Waveshare 7inch HDMI LCD (C)** (`1024×600` IPS Capacitive) | ~$55 | Check listing says **IPS + Capacitive + HDMI + USB Touch** |
| 1 | HDMI Jumper | **15–20 cm Flat-Ribbon Micro-HDMI → Full HDMI** (90° plugs) | ~$6 | Keeps internal wiring tight inside console |
| 1 | USB Touch Jumper | **15–20 cm Micro-USB / USB-C → USB-A** (90° plug) | ~$4 | Connects screen touch + 5V backlight to Pi 4 USB port |
| 1 | Power Supply | **Official Raspberry Pi 5V 3A** (or **5V 5A 27W**) USB-C PSU | ~$12 | 5V/5A recommended for Pi 4 + 7" IPS + fan headroom |
| 1 | Cooling Fan | **40×40×10 mm 5V Low-Noise Fan** (e.g., *Noctua NF-A4x10 5V*) | ~$15 | Or reuse existing Pi 4 fan; powered ONLY from Digital 5V |
| 1 | Floor MIDI *(opt)* | **Livtra Nexfoot** | ~$90–120 | Class-compliant USB-MIDI (`CUSBMIDIDevice`) or TRS UART |

### B. Analog Input / Dual-Output / Headphone Board (~$45–$55)
| Qty | Ref | Component | Recommended Part / Spec | Est. USD |
|---:|---|---|---|---|
| 2 | `U1, U2` | Dual Low-Noise FET Op-Amp | **TI OPA2134PA** (DIP-8) *(alt: TL072CP)* + 2× DIP-8 sockets | ~$8 |
| 1 | `U3` | Dual High-Current Headphone Op-Amp | **NJM4556AD** (DIP-8, 70 mA out) + 1× DIP-8 socket | ~$2 |
| 1 | `PS1` | Isolated `5V → ±9V` DC-DC Module | **Mornsun B0509S-2WR3** or **B0509D-1WR3** / **Recom RME-0509D** | ~$6 |
| 2 | `T1, T2` | 1:1 Audio Isolation Transformer (`600Ω:600Ω`) | **Neutrik NTE1** or **Hammond 107N** *(budget: Bourns LM-NP-1001-B1)* | ~$24 |
| 1 | `D1` | Dual Schottky Clamp Diode (ADC protect) | **BAT54S** (SOT-23 on adapter) or `2×` **1N5819 / BAT85** | ~$1 |
| 2 | `L1, L2` | Power LC Filter Chokes | **100 µH** axial/radial inductor (≥200 mA, DCR < 1 Ω) | ~$1 |
| 4 | `C_p1..4` | Analog Rail Filter Electrolytics | **220 µF / 25V** low-ESR electrolytic (Nichicon/Panasonic) | ~$2 |
| 6 | `C_dec` | Op-Amp Local Bypass Caps | **100 nF / 50V** ceramic X7R/C0G (close to IC pins 4 & 8) | ~$1 |
| 1 | `C1` | Input AC Coupling Cap | **100 nF / 63V** Polypropylene/Polyester film (*WIMA MKS2*) | ~$0.50 |
| 1 | `C2` | RF Rejection Cap | **220 pF / 50V** NP0/C0G ceramic | ~$0.20 |
| 4 | `C3..6` | Inter-Stage / Output Coupling Caps | **10 µF / 25V** non-polar/bipolar electrolytic (*Nichicon ES*) | ~$2 |
| 1 | `SW_Z` | 6-Position Input-Z Rotary Switch | **Alpha SR2511F 1P6T** (break-before-make) + knob | ~$4 |
| 1 | `VR_IN` | Input Calibration Gain Pot | **10 kΩ Linear** (`9mm`/`16mm` pot or Bourns trimpot) + knob | ~$2 |
| 1 | `VR_HP` | Headphone Volume Pot | **10 kΩ Dual-Gang Logarithmic (A10K)** pot + knob | ~$3 |
| 1 | — | Metal Film Resistors (1%, 1/4W) | `10k, 22k, 90.9k, 232k, 1M, 2.2M (×2), 1k, 4.7k, 100k (×3), 100Ω (×2), 47Ω (×2), 22Ω (×2)` | ~$3 |
| 1 | — | Prototyping Board | **70×50 mm** double-sided perfboard (M3 mounting holes) | ~$2 |

### C. Panel Jacks, Switches, Shielding & Hardware (~$30)
| Qty | Component | Exact Recommendation | Est. USD |
|---:|---|---|---:|
| 3 | **Isolated 1/4" Mono TS Jacks** (IN, OUT L, OUT R) | **Neutrik NRJ4HF** or **Rean NYS212** / **Cliff S2** *(plastic body!)* | ~$6 |
| 1 | **Isolated 1/4" Stereo TRS Jack** (Headphones) | **Neutrik NRJ6HF** or **Rean NYS215** *(plastic body!)* | ~$2.50 |
| 2 | **Mini SPDT Toggle Switches** (GND Lift L & R) | **MTS-102** (`6.3 mm` panel hole) | ~$2 |
| 1 | **Panel-Mount USB-C Extension** (5V Power In) | Short 20 cm round/D-type USB-C female → male pigtail | ~$5 |
| 1 | **Panel-Mount USB-A Extension** (Nexfoot / MIDI) | Short 20 cm panel-mount USB-A female → male pigtail | ~$5 |
| 1 | **3.5 mm TRS Jack** *(optional UART MIDI IN)* | **PJ-320A / Cliff 3.5mm** (`6.3 mm` hole) + 6N138 optocoupler | ~$2 |
| 1 roll | **Conductive-Adhesive Copper Foil Tape** (`25–50 mm` wide) | **CRITICAL** — lines inside of 3D-printed case as Faraday cage! | ~$8 |
| 1 kit | **M2.5 & M3 Screws + Brass Heat-Set Inserts + Rubber Feet** | M2.5×6 (Pi 4), M3×8 (case/screen/fan), 4× 12mm adhesive feet | ~$6 |

---

## 2. Analog Stage Schematic

### A. Isolated `±9V` Analog Power Supply (Zero Digital/Fan Hum!)

```text
  [Digital 5V from USB-C Bus]
        │
        ├───► Raspberry Pi 4B + 7" IPS Screen + 40mm Fan (Digital GND)
        │
        └───► ┌───────────────────────────┐
              │  Mornsun B0509S-2WR3      │  (1500 VDC Galvanic Isolation!)
              │  5V IN ──► +9V / 0V / -9V │
              └─┬───────────┬───────────┬─┘
                │ +9V       │ 0V (AGND) │ -9V
                ▼           │           ▼
             [L1: 100uH]    │        [L2: 100uH]
                ├──[220uF]──┼──[220uF]──┤
                ├──[100nF]──┼──[100nF]──┤
                ▼           ▼           ▼
              +9VA        AGND        -9VA   ──► Powers U1, U2 (OPA2134) & U3 (NJM4556)
                            │
                            └─── (Single Star-Ground wire to HiFiBerry AGND + Copper Foil Shield!)
```

> [!IMPORTANT]
> **Star Ground Rule:** Never daisy-chain the fan or Pi USB ground through the analog board! Connect `AGND` to the HiFiBerry's analog ground pad at **exactly one point**, and bolt the enclosure's copper foil tape to that same star-ground point.

---

### B. Variable Input Impedance (`Z`) + Hi-Z Guitar Input Buffer (`U1a`)

```text
  GUITAR IN (1/4" Switched TS — shorts Tip to AGND when unplugged!)
       │
       ├───[R_bleed: 2.2M]───► AGND   (anti-pop permanent bleed)
       │
       ├───[SW_Z: 1P6T Rotary Switch]
       │      Pos 1: 10k  ──► AGND    (Classic Wah / Ge Fuzz load)
       │      Pos 2: 22k  ──► AGND    (1966 Fuzz Face pickup interaction!)
       │      Pos 3: 90.9k──► AGND    (Vintage amp Low input)
       │      Pos 4: 232k ──► AGND    (Warm vintage buffer)
       │      Pos 5: 1M   ──► AGND    (Modern tube amp Hi-Z standard)
       │      Pos 6: OPEN ──► (2.2M)  (Acoustic / Piezo / Ultra-bright)
       │
       ├───[C1: 100nF WIMA]──[R_rf: 1k]──┬──► U1a (+) Pin 3  (OPA2134, ±9VA)
       │                                 │
       │                           [C2: 220pF]   (RF hash filter)
       │                                 │
       │                               AGND
       │
       │      U1a (-) Pin 2 ◄──┬──[R_fb: 4.7k]──[VR_IN: 10k trim/pot]──► U1a OUT Pin 1
       │                       │                                               │
       │                  [R_g: 4.7k]                                    [C3: 10uF NP]
       │                       │                                               │
       │                     AGND                                         [R_out: 100Ω]
       │                (Gain = 1.0x .. 3.1x; calibrate                        │
       │                 hot palm-mutes to ~-6 dBFS!)                 ┌────────┴────────┐
       │                                                           [BAT54S]             ├──► HiFiBerry
       │                                                        (+3.3V / GND)           │    ADC IN L
       │                                                         ADC clamp!             ▼
```

*(Optional: Use `U1b` — the unused 2nd half of `U1` — as a unity buffer for HiFiBerry `ADC IN R` if you later want a Stereo Aux In or FX Loop Return!)*

---

### C. Dual Independent / Stereo Transformer-Isolated Outputs (`U2` + `T1, T2`)

```text
  HiFiBerry DAC OUT L ──[C4: 10uF]──┬──► U2a (+) Pin 3 (OPA2134 Unity Driver)
                                    │      U2a (-) Pin 2 ◄── U2a OUT Pin 1
                                [100k]                           │
                                    │                       [R_s: 47Ω]
                                  AGND                           │
                                                          ┌──────┴──────┐
                                                          │  T1 (1:1)   │  Neutrik NTE1 /
                                                          │  600Ω:600Ω  │  Hammond 107N
                                                          └──────┬──────┘
                                                      Sec (+) ───┤─────────► OUT L Tip (1/4" Isolated)
                                                      Sec (-) ───┼─┬───────► OUT L Sleeve
                                                                   │
                                                            [SW_L: GND LIFT]
                                                                   │
                                                                 AGND

  HiFiBerry DAC OUT R ──► Exact mirror circuit via U2b + T2 + SW_R ────────► OUT R (1/4" Isolated)
```

**Software Output Modes (all supported natively on the stereo HiFiBerry DAC):**
1. **Stereo L/R:** Full rig with true stereo Delay / Reverb / Chorus across L & R.
2. **Dual Independent (FOH + Stage Amp):** `OUT L` = Full rig **with Cab IR** (to mixer / audio interface); `OUT R` = Pre-Cab **Amp-only** (to guitar power amp / FX return) — each with its own isolation transformer & ground lift!
3. **Wet / Dry DI:** `OUT L` = Full Wet Rig; `OUT R` = Clean buffered DI (for simultaneous studio re-amping!).

---

### D. Dedicated Headphone Amp (`U3: NJM4556AD`)

```text
  HiFiBerry DAC L ──► VR_HP (A10K Dual, Deck A) ──► U3a Unity Buffer ──[22Ω]──► PHONES Tip (L)
  HiFiBerry DAC R ──► VR_HP (A10K Dual, Deck B) ──► U3b Unity Buffer ──[22Ω]──► PHONES Ring (R)
                                                                       AGND ──► PHONES Sleeve
```

---

## 3. Bare-Metal `rsta2/circle` Wiring Notes

- **HiFiBerry DAC+ ADC Pro** plugs directly onto the 40-pin GPIO header (uses I2S pins `GPIO 18/19/20/21` + I2C1 `GPIO 2/3` for `PCM5122` @ `0x4D` & `PCM1863` @ `0x4A`).
- **7" Waveshare HDMI LCD (C):**
  - Video: Micro-HDMI0 (`HDMI0`, closest to USB-C power) → 15 cm flat ribbon → LCD HDMI port.
  - Touch + Backlight Power: Pi 4 USB-A port → 15 cm short USB cable → LCD Touch/USB port (`CUSBTouchScreenDevice` in Circle).
  - `config.txt`: `hdmi_group=2`, `hdmi_mode=87`, `hdmi_cvt=1024 600 60 6 0 0 0` (or `800 480 60 6 0 0 0` for 1:1 native pixels!).
- **Livtra Nexfoot:** Plug into the rear panel-mount USB-A port (`CUSBMIDIDevice` in Circle), or optional `3.5 mm` TRS MIDI IN → `6N138` optocoupler → Pi 4 `GPIO 15 (RXD0)` at `31,250 baud`.
- **Cooling Fan:** Connect 5V fan directly to the **Digital 5V** rail (before `PS1`!), NOT to the analog `±9V` rail.

---

## 4. 3D-Printed Enclosure Ordering Guide

The parametric enclosure files live in [hardware/enclosure/](file:///home/lpepino/nam3/hardware/enclosure/):
- `nam3_console_body.stl` — Main `220 × 155 × 74.8 mm` angled (`11°`) console shell with 7" screen bezel, right-hand rotary/pot control strip, rear I/O panel, front USB-MIDI dock port + 2× M3 coupling inserts, 40 mm fan exhaust, side intake louvers, and sloped internal analog/digital shielding divider rib.
- `nam3_console_bottom_plate.stl` — Flat `220 × 155 × 3.2 mm` service baseplate with exact RPi 4B M2.5 standoffs (`58 × 49 mm`), analog perfboard M3 standoffs (`64 × 44 mm`), and recessed rubber-foot pockets.
- `nam3_screen_clamp_bar.stl` — Rear retention brackets (`2×`) that clamp any revision of the Waveshare 7" LCD firmly against the front bezel lip using M3 screws.
- `nam3_nexfoot_dock.stl` — Bolt-on `220 × 80.2 × 24 mm` front cradle for the **Livtra Nexfoot** (`220 × 52 × 36.4 mm`) with a `24 mm` concealed rear cable channel, invisible front USB-MIDI pass-through, and side exit notches for a 1/4" Expression pedal!
- `nam3_console.scad` — Clean editable OpenSCAD source if you ever want to tweak hole sizes or switch to a 5" screen.

**Recommended 3D-Print Service Settings (JLCPCB 3D Printing / PCBWay / Local FDM):**
- **Material:** **PETG** (black/matte gray, FDM) or **MJF PA12 Nylon** (dyed black — looks like a factory injection-molded Quad Cortex for ~$25–$35 at JLCPCB!).
- **Infill / Walls (FDM):** `25%` gyroid infill, `4` perimeters (`~1.6–2.0 mm` shell), `0.20 mm` layer height.
- **Orientation:** Print `nam3_console_body.stl` **upside-down (top sloped face on a light support, OR flat rear face down on build plate with minimal supports under the front overhang)** — with MJF PA12 Nylon, zero supports are needed and every hole is dead-accurate!
- **Post-processing:** Line the entire inside of `nam3_console_body` + `nam3_console_bottom_plate` + the central divider rib with **conductive-adhesive copper foil tape** before bolting in the boards.
