# Series Resistance Extractor (2.5D FEM) for KLayout

A fast, technology-agnostic **2.5D Conforming Triangular Finite Element (FEM)** series-resistance extractor packaged as a native **KLayout Salt plugin** (`Tools → Series Resistance Extractor (2.5D FEM)...`, `Ctrl+Shift+R`) and CLI tool.

Built entirely on KLayout's native C++ Constrained Delaunay Triangulation (`Region.delaunay`) and its bundled `numpy`, `scipy`, and `matplotlib` — **zero external dependencies to install**.

---

## Key Features
- **Zero staircasing on arbitrary geometries** (triangles, tapered power-FET wedges, 45°/curved routing) and exact gate length $L$.
- **Zero-GDS-modification probing & auto-refresh** right inside KLayout GUI with **live Start/End layer inspection & selection**:
  1. **Pin Labels** — auto-detects `VDD`, `VSS`, `OUT`, `IN`, etc. from `Metal*_Label` layers.
  2. **KLayout Ruler (`R` tool)** — draw a ruler from Start (A) to End (B) like multimeter probes (with `Swap Start <-> End`).
  3. **Selected Shapes (`Shift+Click` 2)** — probe any two selected shapes/pins on their exact layers.
  4. **Marker Layers (`1000/0`, `1001/0`)** — classic box workflow for batch/CLI runs, with automatic net-short warnings if a box touches multiple disconnected polygons.
  - Auto-refreshes live when you draw/move rulers or change selections, shows **all conducting layers physically underneath Start (A) and End (B)**, and prevents invalid extractions upfront with inline guidance.
- **Scannable KPI Cards, Pin Baseline (A/B Deltas) & EM Checks** — highlights **`Total R`**, **`Parasitic R (excl. channel)`**, **`Peak Metal J`**, and **`Worst Via / Cut`** at the top; supports **Pin as Baseline** for layout iteration deltas (`%`); and flags **`OK` / `WARN` / `FAIL`** against `em_limit_ma_per_um` and `em_limit_ma_per_cut` in `tech/*.json`.
- **Context-Aware Engineering Tips** — detects accidental same-polygon metal-only probes and simultaneous NMOS+PMOS shoot-through paths.
- **CMOS Channel Modes & Quality Presets** — `Both`, `NMOS Only`, `PMOS Only`, `Off (Passive Only)` plus `Fast` / `Balanced` / `High Precision` / `Custom` mesh presets (settings remembered across sessions).
- **Technology-Agnostic & PDK Auto-Extract** — auto-matches KLayout's active technology to `tech/*.json`, plus a **"Generate from View..."** button that extracts layer numbers and label layers straight from KLayout's Layer Panel for any new PDK.
- **Direct On-Canvas Heatmap Overlay (`Overlay Heatmap on Layout`)** — renders exact 1:1 micron-registered Voltage $V(x,y)$ + current-flow arrows or Current Density heatmaps directly onto KLayout's canvas via `pya.Image` (zero DRC interference; toggles cleanly on/off and updates live as you switch layers or metrics).
- **On-Canvas KLayout Marker Browser (`Marker Browser (RDB)`)** — optional clickable list of top current-density peaks, overloaded vias/contacts, and probe boxes in KLayout's Marker Browser (also via CLI `--rdb`).
- **Kron-Reduced SPICE Netlist Exporter (`Export SPICE...`)** — computes exact Schur-complement multi-port `.subckt` resistor networks across all pin labels or active Start/End probes (**Option A** default), with an optional toggle (**Option B**) to auto-extract NMOS/PMOS fingers (`W`/`L`, `nrs=0 nrd=0`) wired to the FEM interconnect (also via CLI `--spice` / `--spice-mosfets`).
- **Voltage & Current-Density Map** — 1-click 2D visualization of potential $V(x,y)$ with current-flow arrows and sheet/volume current density or Joule hotspot maps per layer, plus CSV/JSON export.

---

## Installation (10 Seconds for Teammates)

### Windows
```powershell
git clone https://github.com/ahmethatip/k_layout_tool.git
cd k_layout_tool
.\install.bat
```
*(Or double-click `install.bat` in File Explorer.)*

### Linux / macOS
```bash
git clone https://github.com/ahmethatip/k_layout_tool.git
cd k_layout_tool
./install.sh
```

Then **restart KLayout** and launch from:
> **`Tools → Series Resistance Extractor (2.5D FEM)...`** *(or press `Ctrl+Shift+R`)*

*(You can also install directly from a Git URL via KLayout's **Tools → Manage Packages → Install from Git** thanks to `grain.xml`.)*

---

## Using in KLayout GUI
1. Open any layout (`inverter.gds`, `transistor.gds`, etc.).
2. Press **`Ctrl+Shift+R`** (or **`Tools → Series Resistance Extractor (2.5D FEM)...`**).
3. Choose how to probe **Terminal A (1 V)** and **Terminal B (0 V)**:
   - **Has Pin Labels** (`VDD`, `VSS`, `OUT`, `IN`): pick them directly from the dropdowns.
   - **No Pin Labels** (e.g., tapered transistor): press **`R`** in KLayout, draw a ruler from A to B, click **Refresh View**, and click **Extract Resistance**.
   - **Two specific shapes**: `Shift+Click` Shape A and Shape B, click **Refresh View**, and click **Extract Resistance**.
4. Check the live **`Layers under Start (A) / End (B)`** banner and optionally pick a specific **`Start Layer (A)`** or **`End Layer (B)`** (for example, to probe `Metal1` instead of `Metal2` underneath a ruler tip).
5. Pick **Channels** (`NMOS Only`, `PMOS Only`, `Both`, or `Off`) and **Quality** (`Fast` / `Balanced` / `High Precision`), then click **Extract Resistance**.
6. Inspect the 4 KPI cards (`Total R`, `Parasitic R`, `Peak Metal J`, `Worst Via / Cut`), adjust **Drive Stimulus** (`dV` or `I`), click **Pin as Baseline** before editing your layout to track `%` deltas, click **Show Hotspots on Layout** to jump straight to EM/current hotspots in KLayout's Marker Browser, click **Export SPICE...** to extract a Kron-reduced `.subckt` netlist (Passive Option A or With MOSFETs Option B), or open **Voltage & Current Density Map...** / **Export CSV / JSON...**.

---

## Command-Line / Batch Usage

### Using KLayout's bundled Python (no `pip install` needed)
```powershell
klayout_app.exe -b -r series_r_extract.py -rd gds=inverter.gds -rd pin_a=VDD -rd pin_b=OUT -rd channel=pmos
klayout_app.exe -b -r series_r_extract.py -rd gds=transistor.gds -rd mesh=0.15 -rd current_ma=10 -rd json_out=report.json -rd rdb_out=hotspots.lyrdb
klayout_app.exe -b -r series_r_extract.py -rd gds=inverter.gds -rd spice_out=inverter_pex.spice -rd spice_mosfets=1
```

### Using standalone Python (`pip install klayout numpy scipy`)
```bash
python series_r_extract.py inverter.gds --tech tech/tech_gf180mcu.json --pin-a VDD --pin-b OUT --channel pmos --csv report.csv
python series_r_extract.py inverter.gds --spice inverter_pex.spice --spice-mosfets --spice-ports pins
```

---

## Adding Any New Technology / PDK
1. Open a layout in KLayout with your PDK's `.lyp` layer properties loaded.
2. Open the tool (`Ctrl+Shift+R`) and click **`Generate from View...`**.
3. Save `tech_<your_pdk>.json` into the `tech/` folder and update the `rsh` ($\Omega/\square$) and `r_via` ($\Omega$) values from your PDK's DRM.

See [tech/tech_gf180mcu.json](tech/tech_gf180mcu.json) and [tech/tech_sky130.json](tech/tech_sky130.json) for complete examples.

---

## Repository Structure
```text
├── README.md                      # Installation & usage guide
├── ARCHITECTURE.md                # FEM math, KLayout conventions & extension notes
├── grain.xml                      # KLayout Salt package manifest
├── install.ps1 / install.sh       # 1-click installers for Windows / Linux / macOS
├── series_r_extract.py            # Direct CLI & Macro IDE entry point
├── pymacros/series_r_menu.lym     # KLayout Tools menu plugin (Ctrl+Shift+R)
├── tech/                          # Technology stack JSON configs (GF180MCU, SKY130, ...)
├── python/series_r_fem/
│   ├── solver.py                  # Core 2.5D Conforming Triangular FEM engine
│   ├── klayout_io.py              # Pin labels, rulers, selection & KLayout tech extractor
│   ├── gui.py                     # Unified 3-tab workstation Qt UI & Voltage/Hotspot viewer
│   ├── canvas_overlay.py          # Direct pya.Image Voltage & Current heatmap canvas overlay
│   ├── rdb_export.py              # Optional KLayout Marker Database (.lyrdb) hotspots
│   ├── spice_export.py            # Kron-reduced multi-port SPICE .subckt & MOSFET exporter
│   └── cli.py                     # Batch CLI interface
└── tests/test_suite.py            # Automated accuracy & feature verification suite
```

## Running Tests (Inside KLayout)
```powershell
klayout_app.exe -b -r tests/test_suite.py
```
