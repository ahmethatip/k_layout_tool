# Architecture & Engineering Notes (`series_r_fem`)

This document captures the numerical formulation, KLayout integration design, and extension guidelines so teammates (or coding assistants on remote machines) can safely edit and extend the tool.

---

## 1. End-to-End Pipeline

```text
KLayout View / GDS  ──►  1. Technology Stack & Derived Layers (C++ Region booleans)
                    ──►  2. Terminal Extraction (Pin Labels | Ruler | Selection | Markers)
                    ──►  3. C++ Polygon-Level Connectivity Pruning (skips dummy fill / other nets)
                    ──►  4. Per-Layer Conforming Delaunay Triangulation (Region.delaunay)
                    ──►  5. Vectorized NumPy P1 FEM Stiffness + Mortar/Via Quadrature Assembly
                    ──►  6. Sparse Direct Solve (SuperLU COLAMD, V_A = 1 V, V_B = 0 V)
                    ──►  7. Exact Tellegen Joule Power Breakdown & Voltage/Hotspot Map
```

---

## 2. Numerical Formulation (`python/series_r_fem/solver.py`)

### Intra-Layer P1 Finite Elements
Each active conducting layer $k$ with sheet resistance $R_{\square,k}$ is triangulated via KLayout's native C++ Constrained Delaunay Triangulator (`Region.delaunay(max_area, min_b=1.0)`). For every triangle $T$ with vertices $(x_0, y_0), (x_1, y_1), (x_2, y_2)$ and signed $2A_T = \det$:

$$K_{ij}^{(T)} = \frac{b_i b_j + c_i c_j}{2 (2 A_T) R_{\square,k}}$$

where $b_i = y_j - y_k$ and $c_i = x_k - x_j$ (cyclic).
- Outer polygon edges (including diagonal/tapered cuts) automatically satisfy natural zero-flux Neumann boundary conditions ($\partial V/\partial n = 0$) with **zero staircasing**.
- Assembly is vectorized in NumPy.

### Exact Terminal Boundary Imprinting & Ideal-Probe Virtual Nodes
For any conductor attached to Terminal A ($1\text{ V}$) or Terminal B ($0\text{ V}$):
- The terminal overlap `ov = reg & term` is subtracted prior to triangulation (`free_reg = reg - ov`) so mesh edges align **exactly** with the probe edge.
- Vertices on `free_reg`'s boundary touching `ov` are eliminated as Dirichlet nodes ($V = 1$ or $V = 0$).
- Two global virtual fixed nodes (`node_v1`, `node_v0`) represent the ideal probe interior, so vias/contacts located directly underneath a terminal pad couple cleanly to $1\text{ V}$ or $0\text{ V}$ without adding free DOFs.

### Co-Planar Material Interfaces (e.g., Diffusion $\leftrightarrow$ Channel, Salicided $\leftrightarrow$ Unsalicided)
Conductors sharing the same `"plane"` string in the tech JSON are coupled along their exact shared geometric boundary `reg1.edges() & reg2.edges()` using 2-point Gauss-Legendre 1D mortar quadrature with stiff continuity conductance $G \propto 10^4 / (R_{\min} h)$. Because each material is meshed with its exact polygon, channel length $L$ has **zero grid quantization**.

### Area-Scaled Via & Contact Coupling (Independent Layer Meshes)
Each via/contact overlap polygon $P$ between `bottom` and `top` conductors is assigned total conductance:

$$G_{\text{total}}(P) = \frac{A(P)}{A_{\text{nom}} \cdot R_{\text{via}}}$$

This handles single cuts, duplicate cuts, and multi-cut bar/slotted vias uniformly. Over $P$, exact degree-2 triangle quadrature (unrefined Delaunay + 3-edge-midpoint rule) evaluates barycentric weights $\boldsymbol{\lambda}$ on `bottom` and $\boldsymbol{\mu}$ on `top`, stamping symmetric rank-1 terms $G_q \mathbf{u}\mathbf{u}^\top$ with $\mathbf{u} = [\boldsymbol{\lambda}, -\boldsymbol{\mu}]$. Adjacent layers do not need matching meshes.

### Linear Solver, Power Breakdown & Current Density
- The SPD system $K_{ff} V_f = -K_{fD} V_D$ is solved with `scipy.sparse.linalg.spsolve(..., permc_spec="COLAMD")`. *(Note: `MMD_AT_PLUS_A` suffers severe pivot fill-in when channel resistances $10^4\ \Omega/\square$ mix with stiff metal/interface entries $10^{-1}\ \Omega/\square$; keep `COLAMD`.)*
- By Tellegen's theorem, with $\Delta V = 1\text{ V}$, $P_{\text{total}} = I_{\text{total}} = 1 / R_{\text{total}}$, and each layer/via category's exact series resistance contribution is:
  $$R_c = \frac{P_c}{I_{\text{total}}^2} = \frac{P_c}{P_{\text{total}}^2}$$
- On each triangle $T$, the sheet current density is $\mathbf{K}_T = -\frac{\Delta V_{\text{drive}}}{R_{\square,k}} \nabla V_T$ ($\text{mA}/\mu\text{m}$), and volume current density is $|\mathbf{J}_T| = |\mathbf{K}_T| / t_k$ ($\text{mA}/\mu\text{m}^2$) when `thickness_um` is provided. Each via/contact polygon reports current per nominal cut $I_{\text{poly}} / (A / A_{\text{nom}})$ ($\text{mA}/\text{cut}$).
- `ExtractionResult` also computes `parasitic_r()` (excluding active transistor channels), `em_utilization(cat, scale)` (`OK` < 70%, `WARN` 70–100%, `FAIL` > 100% against `em_limit_ma_per_um` / `em_limit_ma_per_cut`), and context-aware `tips` (same-polygon probes and simultaneous NMOS+PMOS shoot-through).
- `python/series_r_fem/canvas_overlay.py` renders borderless, transparent-background Voltage $V(x,y)$, Sheet/Volume Current Density, and Power Density heatmaps aligned 1:1 in micron coordinates and inserts them directly into `LayoutView` via `pya.Image` (`z_position = -1`), completely independent of DRC / RDB.
- `python/series_r_fem/rdb_export.py` extracts spatially suppressed top-$k$ metal triangles (`DPolygon`) and via cuts (`DBox`) into a `pya.ReportDatabase` (`EM_FAIL`, `EM_WARN`, `Metal_Hotspots`, `Via_Hotspots`, `Probes`) loaded non-destructively into KLayout's Marker Browser (`view.add_rdb` + `view.show_rdb`) or saved as `.lyrdb`.
- `python/series_r_fem/spice_export.py` performs connected-component **Schur-complement (Kron) reduction** $Y_P = K_{BB} - K_{IB}^\top K_{II}^{-1} K_{IB}$ over passive interconnect conductors to emit exact multi-port SPICE `.subckt` resistor networks (Option A), or optional full post-layout `.subckt` netlists with auto-extracted NMOS/PMOS fingers (`W`/`L`, `nrs=0 nrd=0`, configurable `spice` models/bulks) wired to each finger's `D`, `G`, `S` ports (Option B).
- A built-in self-check warns if nodal input current $I_{\text{in}} = \sum_{i \in A} (KV)_i$ differs from $P_{\text{total}}$ by $> 0.1\%$, or if a terminal overlaps $>1$ disconnected polygon on its attached layer.

---

## 3. KLayout-Specific Conventions & Gotchas (`gui.py`, `klayout_io.py`)

When editing KLayout GUI code, keep these `pya` (KLayout Qt5 binding) specifics in mind:
1. **Properties vs. methods:** Several Qt getters are **properties** in `pya`, e.g., `table.horizontalHeader` (not `horizontalHeader()`), `combo.currentIndex`, `combo.currentText`, `spin.value`.
2. **Reserved `QDialog` attributes:** Do not assign `self.result = ...` on a `pya.QDialog` subclass (`QDialog.result` is a C++ integer property). Use `self._res` or `self.last_result`.
3. **Region interactions:** `Region.interacting(...)` requires a `pya.Region` (wrap single boxes as `pya.Region(pya.Box(...))`).
4. **Matplotlib inside KLayout:** Always use `matplotlib.use("Agg")` and display rendered PNGs via `pya.QPixmap` inside a native `pya.QDialog` to avoid Qt5 backend conflicts.

---

## 4. Adding or Editing Technology Stacks (`tech/*.json`)

Each JSON file under `tech/` defines:
- `tech_match`: Substrings matched against KLayout's `cv.technology()` for automatic selection.
- `layers`: Map of symbolic layer names to `[gds_layer, gds_datatype]`.
- `label_layers`: List of `{"layer": [l, d], "conductor": "<name>"}` scanned for pin labels (`VDD`, `VSS`, `OUT`, `IN`, ...).
- `conductors`: Derived regions (`&`, `|`, `-`, `^`, parentheses), `plane` (co-planar coupling group), `rsh` ($\Omega/\square$), optional `thickness_um` ($\mu\text{m}$ for volume current density $\text{mA}/\mu\text{m}^2$), optional `em_limit_ma_per_um`, `mesh_scale`, and optional `is_channel` + `channel_type` (`"nmos"` / `"pmos"`).
- `vias`: `layer`, `bottom` list, `top` list (connected to the first higher metal present), `r_via` ($\Omega$), `nominal_area` ($\mu\text{m}^2$; `null` auto-uses median cut area), and optional `em_limit_ma_per_cut`.
- `terminal_priority`: Default probing order when a terminal overlaps multiple conductors.

---

## 5. Verification

Run the automated test suite inside KLayout before committing changes:
```powershell
& "$env:APPDATA\KLayout\klayout_app.exe" -b -r tests/test_suite.py
```
On Linux/macOS:
```bash
klayout -b -r tests/test_suite.py
```
