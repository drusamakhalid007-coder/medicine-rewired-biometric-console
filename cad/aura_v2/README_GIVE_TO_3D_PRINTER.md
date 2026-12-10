# Medicine Rewired "AURA V2" — Ready-to-Print 3D CAD Files (PPG + sEMG)

Photogrammetrically registered to your exact photographed prototype (`90 × 150 mm` green perfboard `9X15CM-2.54`, Muscle Sensor V3, `MAX30102`, round `Ø16 mm` 525 nm Green PPG, `ESP32-S3-N16R8`, white slim `ELEC 10000` powerbank, and dual `9V` PP3 batteries).

---

## 1. Which Files to Give Your 3D Printer
Give these **4 binary `.stl` files** directly to your slicer (Bambu Studio, PrusaSlicer, OrcaSlicer, or Cura). Every part is already oriented **flat at `Z = 0.00 mm`** and fits any compact **`180 × 180 mm`** or larger build plate:

1. `PRINT_1_Lower_Sculpted_Power_Chassis.stl` — Boat-hull ergonomic lower chassis housing the slim `ELEC 10000` powerbank (with side `45°` 4-LED + Micro-USB window and exterior left-spine USB jumper cable groove + clips) and dual quick-swap right-flank `9V` bays. (**No supports needed**; Matte Black / Obsidian PETG or PLA+)
2. `PRINT_2_PCB_Carrier_MidDeck.stl` — Electrical/structural vault separator (`2.4 mm`), **`11.8 mm` underside wiring plenum**, stepped `90.9 × 150.9 mm` perfboard cradle, `14 × 14 mm` central `9V` wire riser, and 2 right-zone anti-flex support columns. (**No supports needed**; PETG or PLA+)
3. `PRINT_3_Gyroid_Bionic_Canopy_and_Finger_Docks.stl` — Compound-curved double-domed airfoil carapace featuring a **functionally graded 3D TPMS Gyroid trabecular lattice** over the ESP32-S3 RF/cooling dome, swept `3.5 mm` sEMG jack cowl & dual USB-C intake, `BOOT`/`RST` pinholes, and **two opaque visor-hooded ergonomic optical finger cradles** with smooth toroidal capillary-sparing rings. (**Print strictly in opaque matte carbon black PLA+ / PETG** so 660/880 nm light does not pipe laterally around the optical windows; enable **build-plate-only tree supports** inside the lid interior.)
4. `PRINT_4_Contoured_QuickSwap_9V_and_Powerbank_Doors.stl` — Two compound-curved right-flank `9V` snap doors + one sculpted front aero `ELEC 10000` bezel laid upright on their flat edges at `Z = 0`. (**No supports needed**; print in Cyan or Obsidian PETG/PLA+.)

*(Do **not** print `PREVIEW_Full_Assembled_Aura_V2_Console.stl` — it is only a combined full-enclosure preview mesh.)*

---

## 2. Recommended Slicer Settings
- **Layer Height:** `0.20 mm` (`0.16 mm` optional on `PRINT_3` for ultra-smooth organic dome & finger cradles)
- **Wall Loops:** `3–4 walls` (`1.2–1.6 mm` shell stiffness)
- **Infill:** `20–25%` Gyroid

---

## 3. Fasteners & Ergonomic Dual-Mode Operation
- **Fasteners:** `4 × M3 × 18–20 mm` socket-head cap screws + `4 × M3` hex nuts (press-fit into underside hexagonal pockets of `PRINT_1`).
- **One-Handed Grip Mode:** Index finger rests naturally in the upper **`MAX30102` (660/880 nm)** visor-hooded cradle (`-10°` ergonomic slope) while your thumb rests simultaneously in the lower **`525 nm` Green PPG** flared cradle (`+22°` cant), your palm wrapping smoothly around the S-curved Gyroid bolster.
- **Two-Finger Tabletop Mode:** Set flat on its anti-tip base pad and place index + middle/ring fingers cleanly onto the two light-isolated optical rings while the sEMG cable plugs into the upper-left `3.5 mm` right-angle jack alcove.
- **Tool-Free Power Swaps:**
  - Press either right-side `9V` snap door off via its top fingernail recess (`terminals face inward toward the center Y = 70..84 mm riser slot`).
  - Pop the front cyan aero bezel off to slide the `ELEC 10000` powerbank in/out, clipping the short white USB jumper cleanly along the left-spine cable groove.
