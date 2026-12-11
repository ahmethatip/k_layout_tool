"""
Interactive KLayout GUI (native pya.QDialog) + Matplotlib Voltage / Current-Density viewer.

Features:
  - Modeless floating window so you can draw/move KLayout rulers or change
    selections in the layout canvas and click Refresh -> Extract immediately.
  - 4 terminal modes: Pin Labels, KLayout Ruler (R), Selected Shapes, Marker Layers.
  - Live Start/End layer detection under probes with explicit Start/End Layer pickers
    and Swap Start <-> End for rulers.
  - Channel Mode selector: Both / NMOS only / PMOS only / Off (Passive).
  - Live Drive Stimulus (Voltage dV or Current I) for Power & Current Density (mA/um, mA/um^2, mA/cut).
  - Auto-matches active KLayout PDK technology + 1-click "Generate Tech JSON from View".
  - Copy summary, Export CSV/JSON, and Voltage + Current-Density / Hotspot Map.
"""

import json
import os
import tempfile

import numpy as np

try:
    import pya
except ImportError:
    import klayout.db as pya

from .klayout_io import (
    RulerProbe,
    build_conductor_regions,
    detect_conductors_at_region,
    discover_tech_files,
    extract_pin_labels,
    extract_rulers,
    extract_selected_shapes,
    has_marker_terminals,
    load_tech_file,
    make_point_probe_region,
    match_tech_for_cellview,
    scaffold_tech_from_view,
)
from .solver import DEFAULT_MESH_SIZE, DEFAULT_TECH, extract, get_region


# Keep module-level references so modeless dialogs are not garbage-collected.
_ACTIVE_DIALOG = None
_ACTIVE_PLOT_DIALOG = None


def _qprop(val):
    """Handle KLayout pya properties that may be exposed either as attributes or callables."""
    return val() if callable(val) else val


def _combo_select_data(combo, target):
    """Select first combo item whose itemData matches `target`."""
    n = _qprop(combo.count)
    for i in range(n):
        if combo.itemData(i) == target:
            combo.setCurrentIndex(i)
            return True
    return False


def _binned_current_arrows(mesh, kx, ky, k_mag, n_bins=18):
    """Bin triangle-centroid current vectors onto a clean grid for quiver arrows."""
    if mesh.n_tris == 0:
        return None
    k_max = float(np.max(k_mag))
    if k_max <= 0.0:
        return None

    cx = (mesh.p0[:, 0] + mesh.p1[:, 0] + mesh.p2[:, 0]) / 3.0
    cy = (mesh.p0[:, 1] + mesh.p1[:, 1] + mesh.p2[:, 1]) / 3.0
    area = 0.5 * mesh.det

    xmin, xmax = float(np.min(cx)), float(np.max(cx))
    ymin, ymax = float(np.min(cy)), float(np.max(cy))
    span_x = max(xmax - xmin, 1e-6)
    span_y = max(ymax - ymin, 1e-6)
    step = max(span_x, span_y) / float(n_bins)

    ix = np.floor((cx - xmin) / step).astype(np.int32)
    iy = np.floor((cy - ymin) / step).astype(np.int32)

    bins_sum = {}
    for t in range(mesh.n_tris):
        key = (int(ix[t]), int(iy[t]))
        a = float(area[t])
        rec = bins_sum.get(key)
        if rec is None:
            bins_sum[key] = [cx[t] * a, cy[t] * a, kx[t] * a, ky[t] * a, a]
        else:
            rec[0] += cx[t] * a
            rec[1] += cy[t] * a
            rec[2] += kx[t] * a
            rec[3] += ky[t] * a
            rec[4] += a

    ax_pts, ay_pts, u_vec, v_vec = [], [], [], []
    thresh = 0.02 * k_max
    for x_s, y_s, kx_s, ky_s, a_s in bins_sum.values():
        if a_s <= 0.0:
            continue
        ukx, uky = kx_s / a_s, ky_s / a_s
        mag = float(np.hypot(ukx, uky))
        if mag >= thresh:
            ax_pts.append(x_s / a_s)
            ay_pts.append(y_s / a_s)
            u_vec.append(ukx / mag)
            v_vec.append(uky / mag)

    if not ax_pts:
        return None
    return np.asarray(ax_pts), np.asarray(ay_pts), np.asarray(u_vec), np.asarray(v_vec)


def render_hotspot_png(res, layer_name, png_path, metric="sheet_j",
                       drive_voltage_v=1.0, drive_current_ma=None, show_arrows=True):
    """
    Render a 2-panel Voltage + Current-Density / Hotspot map for `layer_name`
    using matplotlib's Agg backend (100% safe inside KLayout's Qt loop).

    `metric`: "sheet_j" (mA/um), "vol_j" (mA/um^2), or "power" (log10 mW/um^2).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    mesh = res.meshes[layer_name]
    if mesh.n_tris == 0:
        raise RuntimeError("Layer %r has no meshed triangles (fully covered by terminal)." % layer_name)

    v_drop, i_tot_ma, scale = res.drive_scale(drive_voltage_v, drive_current_ma)

    V_layer = res.voltages[mesh.node_offset:mesh.node_offset + mesh.n_verts] * scale
    triang = mtri.Triangulation(mesh.coords[:, 0], mesh.coords[:, 1], mesh.tris)
    kx, ky, k_mag = mesh.triangle_current_density(res.voltages, voltage_scale=scale)

    t_um = mesh.thickness_um
    eff_metric = metric
    if eff_metric == "vol_j" and not t_um:
        eff_metric = "sheet_j"

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.0), dpi=130)
    fig.suptitle(
        "%s  |  R_total = %.4g ohm  |  dV = %.3g V, I = %.3g mA  |  %s = %.4g ohm (%.1f%%)"
        % (
            layer_name,
            res.r_total,
            v_drop,
            i_tot_ma,
            layer_name,
            res.breakdown.get(layer_name, 0.0),
            100.0 * res.breakdown.get(layer_name, 0.0) / res.r_total,
        ),
        fontsize=10.5,
        fontweight="bold",
    )

    # Panel 1: Potential V(x, y) + optional normalized current flow arrows
    ax0 = axes[0]
    tpc0 = ax0.tripcolor(triang, V_layer, shading="gouraud", cmap="viridis",
                         vmin=0.0, vmax=max(v_drop, 1e-12))
    if show_arrows:
        arrows = _binned_current_arrows(mesh, kx, ky, k_mag, n_bins=16)
        if arrows is not None:
            ax_x, ax_y, u, v = arrows
            ax0.quiver(ax_x, ax_y, u, v, color="white", alpha=0.85,
                       pivot="mid", scale=22, width=0.004, headwidth=3.5)
    ax0.set_title("Potential V(x, y)  [%.3g V -> 0 V]%s" % (v_drop, " + Flow" if show_arrows else ""))
    ax0.set_xlabel("x (um)")
    ax0.set_ylabel("y (um)")
    ax0.set_aspect("equal", adjustable="box")
    fig.colorbar(tpc0, ax=ax0, fraction=0.046, pad=0.04, label="Voltage (V)")

    # Panel 2: Current Density or Joule Power Density
    ax1 = axes[1]
    if eff_metric == "sheet_j":
        k_peak = float(np.max(k_mag))
        vmax = max(float(np.percentile(k_mag, 99.5)), 1e-12)
        tpc1 = ax1.tripcolor(triang, facecolors=k_mag, cmap="plasma", vmin=0.0, vmax=vmax)
        ax1.set_title("Sheet Current Density |K|  (peak = %.3g mA/um)" % k_peak)
        cbar_lbl = "|K| (mA / um)"
    elif eff_metric == "vol_j":
        j_vol = k_mag / t_um
        j_peak = float(np.max(j_vol))
        vmax = max(float(np.percentile(j_vol, 99.5)), 1e-12)
        tpc1 = ax1.tripcolor(triang, facecolors=j_vol, cmap="plasma", vmin=0.0, vmax=vmax)
        ax1.set_title("Volume Current Density |J|  (peak = %.3g mA/um^2, t=%.2f um)" % (j_peak, t_um))
        cbar_lbl = "|J| (mA / um^2)"
    else:
        pdens_mw = mesh.triangle_power_density(res.voltages) * (scale * scale) * 1000.0
        log_p = np.log10(np.maximum(pdens_mw, 1e-18))
        vmax = float(np.percentile(log_p, 99.5))
        vmin = max(vmax - 5.0, float(np.min(log_p)))
        tpc1 = ax1.tripcolor(triang, facecolors=log_p, cmap="inferno", vmin=vmin, vmax=vmax)
        ax1.set_title("Joule Power Density  log10(p)  [Hotspots]")
        cbar_lbl = "log10(mW / um^2)"

    ax1.set_xlabel("x (um)")
    ax1.set_ylabel("y (um)")
    ax1.set_aspect("equal", adjustable="box")
    fig.colorbar(tpc1, ax=ax1, fraction=0.046, pad=0.04, label=cbar_lbl)

    fig.tight_layout()
    fig.savefig(png_path, dpi=130)
    plt.close(fig)


class HotspotDialog(pya.QDialog):
    """Displays the rendered Voltage & Current-Density / Hotspot map with layer & metric controls."""

    def __init__(self, res, parent=None, drive_voltage_v=1.0, drive_current_ma=None):
        super().__init__(parent)
        self._res = res
        self._drive_v = drive_voltage_v
        self._drive_i_ma = drive_current_ma
        self._tmp_png = os.path.join(tempfile.gettempdir(), "klayout_series_r_hotspot.png")

        self.setWindowTitle("Voltage & Current Density Map — 2.5D FEM")
        self.resize(1020, 580)

        root = pya.QVBoxLayout(self)

        top_bar = pya.QHBoxLayout()
        top_bar.addWidget(pya.QLabel("Layer:"))
        self.layer_combo = pya.QComboBox()
        plot_layers = [name for name, m in res.meshes.items() if m.n_tris > 0]
        plot_layers.sort(key=lambda n: -res.breakdown.get(n, 0.0))
        for lname in plot_layers:
            r_l = res.breakdown.get(lname, 0.0)
            self.layer_combo.addItem("%s  (%.4g ohm, %.1f%%)" % (lname, r_l, 100.0 * r_l / res.r_total), lname)
        self.layer_combo.currentIndexChanged.connect(self._update_plot)
        top_bar.addWidget(self.layer_combo, 1)

        top_bar.addWidget(pya.QLabel("Metric:"))
        self.metric_combo = pya.QComboBox()
        self.metric_combo.addItem("Sheet Current Density (mA/um)", "sheet_j")
        self.metric_combo.addItem("Volume Current Density (mA/um^2)", "vol_j")
        self.metric_combo.addItem("Joule Power Density (log10)", "power")
        self.metric_combo.currentIndexChanged.connect(self._update_plot)
        top_bar.addWidget(self.metric_combo)

        self.arrows_chk = pya.QCheckBox("Current Flow Arrows")
        self.arrows_chk.setChecked(True)
        self.arrows_chk.toggled.connect(self._update_plot)
        top_bar.addWidget(self.arrows_chk)

        save_btn = pya.QPushButton("Save PNG...")
        save_btn.clicked.connect(self._save_png)
        top_bar.addWidget(save_btn)
        root.addLayout(top_bar)

        self.img_label = pya.QLabel("Rendering...")
        self.img_label.setAlignment(pya.Qt.AlignCenter)
        root.addWidget(self.img_label, 1)

        if plot_layers:
            self._update_plot()
        else:
            self.img_label.setText("No meshed conductor layers available to plot.")

    def set_drive(self, drive_voltage_v=1.0, drive_current_ma=None):
        self._drive_v = drive_voltage_v
        self._drive_i_ma = drive_current_ma
        self._update_plot()

    def _update_plot(self):
        idx = _qprop(self.layer_combo.currentIndex)
        if idx < 0:
            return
        lname = self.layer_combo.itemData(idx)
        metric = self.metric_combo.itemData(_qprop(self.metric_combo.currentIndex)) or "sheet_j"
        arrows = bool(_qprop(self.arrows_chk.isChecked))
        try:
            render_hotspot_png(
                self._res, lname, self._tmp_png,
                metric=metric,
                drive_voltage_v=self._drive_v,
                drive_current_ma=self._drive_i_ma,
                show_arrows=arrows,
            )
            pix = pya.QPixmap(self._tmp_png)
            self.img_label.setPixmap(pix.scaled(980, 500, pya.Qt.KeepAspectRatio, pya.Qt.SmoothTransformation))
        except Exception as e:
            self.img_label.setText("Plot error: %s" % e)

    def _save_png(self):
        dest = pya.QFileDialog.getSaveFileName(self, "Save Map", "series_r_current_density.png", "PNG Images (*.png)")
        if isinstance(dest, tuple):
            dest = dest[0]
        if dest and os.path.isfile(self._tmp_png):
            with open(self._tmp_png, "rb") as src, open(dest, "wb") as dst:
                dst.write(src.read())


class SeriesRDialog(pya.QDialog):
    """Main interactive KLayout dialog for 2.5D FEM series-resistance & current-density extraction."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Series Resistance & Current Density Extractor (2.5D FEM)")
        self.resize(700, 740)

        self.tech_entries = []  # [(label, path, dict)]
        self.pins = []
        self.rulers = []
        self.selected = []
        self.has_markers = False
        self.last_result = None
        self._cached_cond_regs = {}
        self._cached_priority = []

        self._build_ui()
        self._load_tech_list()
        self._refresh_from_view(auto_pick_mode=True)

    # ---------------- UI Construction ------------------------------------
    def _build_ui(self):
        main = pya.QVBoxLayout(self)

        # --- Section 1: Technology Stack ---
        tech_box = pya.QGroupBox("1. Technology Stack")
        tech_lay = pya.QHBoxLayout(tech_box)
        self.tech_combo = pya.QComboBox()
        self.tech_combo.currentIndexChanged.connect(self._on_tech_changed)
        tech_lay.addWidget(self.tech_combo, 1)

        btn_browse = pya.QPushButton("Load JSON...")
        btn_browse.clicked.connect(self._browse_tech)
        tech_lay.addWidget(btn_browse)

        btn_gen = pya.QPushButton("Generate from View...")
        btn_gen.setToolTip("Extract layer numbers & label layers from KLayout's active Layer Panel into a new tech JSON.")
        btn_gen.clicked.connect(self._generate_tech_from_view)
        tech_lay.addWidget(btn_gen)
        main.addWidget(tech_box)

        # --- Section 2: Terminal Selection ---
        term_box = pya.QGroupBox("2. Terminals (Start A = High V, End B = 0 V)")
        term_lay = pya.QVBoxLayout(term_box)

        mode_row = pya.QHBoxLayout()
        self.rb_labels = pya.QRadioButton("Pin Labels")
        self.rb_ruler = pya.QRadioButton("KLayout Ruler (R)")
        self.rb_select = pya.QRadioButton("Selected Shapes (2)")
        self.rb_markers = pya.QRadioButton("Marker Layers (1000/1001)")
        for rb in (self.rb_labels, self.rb_ruler, self.rb_select, self.rb_markers):
            rb.toggled.connect(self._on_mode_toggled)
            mode_row.addWidget(rb)

        btn_refresh = pya.QPushButton("Refresh View")
        btn_refresh.setToolTip("Re-scan active layout for labels, rulers, selected shapes, and layers under probes.")
        btn_refresh.clicked.connect(lambda: self._refresh_from_view(auto_pick_mode=False))
        mode_row.addWidget(btn_refresh)
        term_lay.addLayout(mode_row)

        # Pin labels picker
        self.pin_widget = pya.QWidget()
        pin_grid = pya.QGridLayout(self.pin_widget)
        pin_grid.setContentsMargins(0, 4, 0, 0)
        pin_grid.addWidget(pya.QLabel("Start Pin (A):"), 0, 0)
        self.pin_a_combo = pya.QComboBox()
        self.pin_a_combo.currentIndexChanged.connect(self._update_detected_terminal_layers)
        pin_grid.addWidget(self.pin_a_combo, 0, 1)
        pin_grid.addWidget(pya.QLabel("End Pin (B):"), 1, 0)
        self.pin_b_combo = pya.QComboBox()
        self.pin_b_combo.currentIndexChanged.connect(self._update_detected_terminal_layers)
        pin_grid.addWidget(self.pin_b_combo, 1, 1)
        btn_swap_pins = pya.QPushButton("Swap A <-> B")
        btn_swap_pins.clicked.connect(self._swap_pins)
        pin_grid.addWidget(btn_swap_pins, 0, 2, 2, 1)
        term_lay.addWidget(self.pin_widget)

        # Ruler picker
        self.ruler_widget = pya.QWidget()
        ruler_row = pya.QHBoxLayout(self.ruler_widget)
        ruler_row.setContentsMargins(0, 4, 0, 0)
        ruler_row.addWidget(pya.QLabel("Active Ruler:"))
        self.ruler_combo = pya.QComboBox()
        self.ruler_combo.currentIndexChanged.connect(self._update_detected_terminal_layers)
        ruler_row.addWidget(self.ruler_combo, 1)
        btn_swap_ruler = pya.QPushButton("Swap Start <-> End")
        btn_swap_ruler.setToolTip("Reverse the active ruler's Start (A) and End (B) probe points.")
        btn_swap_ruler.clicked.connect(self._swap_ruler_endpoints)
        ruler_row.addWidget(btn_swap_ruler)
        term_lay.addWidget(self.ruler_widget)

        # Selection summary
        self.sel_label = pya.QLabel("")
        self.sel_label.setWordWrap(True)
        term_lay.addWidget(self.sel_label)

        # Live detected layers banner
        self.probe_layers_label = pya.QLabel("")
        self.probe_layers_label.setWordWrap(True)
        self.probe_layers_label.setStyleSheet("color: #1f4e79; background: #eef4fa; padding: 4px 6px; border-radius: 3px;")
        term_lay.addWidget(self.probe_layers_label)

        # Probe pad size & Start / End layer selectors
        opt_grid = pya.QGridLayout()
        opt_grid.addWidget(pya.QLabel("Point Probe Size (um):"), 0, 0)
        self.probe_spin = pya.QDoubleSpinBox()
        self.probe_spin.setRange(0.05, 10.0)
        self.probe_spin.setSingleStep(0.05)
        self.probe_spin.setDecimals(2)
        self.probe_spin.setValue(0.30)
        self.probe_spin.setToolTip("Virtual contact pad size placed at Pin Label origins or Ruler endpoints.")
        self.probe_spin.valueChanged.connect(self._update_detected_terminal_layers)
        opt_grid.addWidget(self.probe_spin, 0, 1)

        opt_grid.addWidget(pya.QLabel("Start Layer (A):"), 0, 2)
        self.layer_a_combo = pya.QComboBox()
        opt_grid.addWidget(self.layer_a_combo, 0, 3)

        opt_grid.addWidget(pya.QLabel("End Layer (B):"), 1, 2)
        self.layer_b_combo = pya.QComboBox()
        opt_grid.addWidget(self.layer_b_combo, 1, 3)
        opt_grid.setColumnStretch(3, 1)
        term_lay.addLayout(opt_grid)

        main.addWidget(term_box)

        # --- Section 3: Solver Settings ---
        sol_box = pya.QGroupBox("3. 2.5D FEM Solver Options")
        sol_row = pya.QHBoxLayout(sol_box)

        sol_row.addWidget(pya.QLabel("Transistor Channels:"))
        self.chan_combo = pya.QComboBox()
        self.chan_combo.addItem("Both (NMOS + PMOS)", "both")
        self.chan_combo.addItem("NMOS Only (Pull-Down)", "nmos")
        self.chan_combo.addItem("PMOS Only (Pull-Up)", "pmos")
        self.chan_combo.addItem("Off (Interconnect / Passive Only)", "off")
        sol_row.addWidget(self.chan_combo, 1)

        sol_row.addWidget(pya.QLabel("Mesh Size (um):"))
        self.mesh_spin = pya.QDoubleSpinBox()
        self.mesh_spin.setRange(0.05, 5.0)
        self.mesh_spin.setSingleStep(0.05)
        self.mesh_spin.setDecimals(2)
        self.mesh_spin.setValue(DEFAULT_MESH_SIZE)
        sol_row.addWidget(self.mesh_spin)

        self.run_btn = pya.QPushButton("Extract Resistance")
        self.run_btn.setStyleSheet("font-weight: bold; padding: 6px 14px;")
        self.run_btn.clicked.connect(self._run_extraction)
        sol_row.addWidget(self.run_btn)
        main.addWidget(sol_box)

        # --- Section 4: Results & Current Density ---
        res_box = pya.QGroupBox("4. Results & Current Density")
        res_lay = pya.QVBoxLayout(res_box)

        drive_row = pya.QHBoxLayout()
        drive_row.addWidget(pya.QLabel("Drive Stimulus (for Current Density & Power):"))
        self.drive_mode_combo = pya.QComboBox()
        self.drive_mode_combo.addItem("Applied Voltage dV (V)", "voltage")
        self.drive_mode_combo.addItem("Applied Current I (mA)", "current")
        self.drive_mode_combo.currentIndexChanged.connect(self._refresh_result_display)
        drive_row.addWidget(self.drive_mode_combo)

        self.drive_val_spin = pya.QDoubleSpinBox()
        self.drive_val_spin.setRange(0.001, 100000.0)
        self.drive_val_spin.setSingleStep(0.1)
        self.drive_val_spin.setDecimals(3)
        self.drive_val_spin.setValue(1.000)
        self.drive_val_spin.valueChanged.connect(self._refresh_result_display)
        drive_row.addWidget(self.drive_val_spin)
        res_lay.addLayout(drive_row)

        self.summary_label = pya.QLabel("Select terminals and click 'Extract Resistance'.")
        self.summary_label.setStyleSheet("font-size: 13px; font-weight: bold;")
        res_lay.addWidget(self.summary_label)

        self.meta_label = pya.QLabel("")
        self.meta_label.setStyleSheet("color: #555;")
        res_lay.addWidget(self.meta_label)

        self.table = pya.QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels([
            "Layer / Element", "Resistance (ohm)", "Share (%)", "Power (mW)", "Peak Current Density"
        ])
        hdr = _qprop(self.table.horizontalHeader)
        hdr.setStretchLastSection(True)
        self.table.setColumnWidth(0, 140)
        self.table.setColumnWidth(1, 105)
        self.table.setColumnWidth(2, 75)
        self.table.setColumnWidth(3, 90)
        res_lay.addWidget(self.table, 1)

        self.notes_label = pya.QLabel("")
        self.notes_label.setWordWrap(True)
        self.notes_label.setStyleSheet("color: #8a4b00;")
        res_lay.addWidget(self.notes_label)

        btn_row = pya.QHBoxLayout()
        self.btn_plot = pya.QPushButton("Voltage && Current Density Map...")
        self.btn_plot.setEnabled(False)
        self.btn_plot.clicked.connect(self._show_hotspot_map)
        btn_row.addWidget(self.btn_plot)

        self.btn_copy = pya.QPushButton("Copy Report")
        self.btn_copy.setEnabled(False)
        self.btn_copy.clicked.connect(self._copy_report)
        btn_row.addWidget(self.btn_copy)

        self.btn_csv = pya.QPushButton("Export CSV / JSON...")
        self.btn_csv.setEnabled(False)
        self.btn_csv.clicked.connect(self._export_report)
        btn_row.addWidget(self.btn_csv)
        res_lay.addLayout(btn_row)

        main.addWidget(res_box, 1)

    # ---------------- Helpers & Data Refresh -----------------------------
    def _active_view_cv(self):
        view = pya.LayoutView.current()
        if view is None:
            raise RuntimeError("No active KLayout view.")
        cv = view.active_cellview()
        if cv is None or not cv.is_valid():
            raise RuntimeError("No active layout cell open.")
        return view, cv

    def _current_tech(self):
        idx = _qprop(self.tech_combo.currentIndex)
        if 0 <= idx < len(self.tech_entries):
            return self.tech_entries[idx][2]
        return DEFAULT_TECH

    def _current_drive_kwargs(self):
        mode = self.drive_mode_combo.itemData(_qprop(self.drive_mode_combo.currentIndex))
        val = float(_qprop(self.drive_val_spin.value))
        if mode == "current":
            return {"drive_voltage_v": None, "drive_current_ma": val}
        return {"drive_voltage_v": val, "drive_current_ma": None}

    def _load_tech_list(self):
        layout_path = None
        cv = None
        try:
            _, cv = self._active_view_cv()
            layout_path = cv.filename() if hasattr(cv, "filename") else None
        except Exception:
            pass

        self.tech_entries = discover_tech_files(layout_path)
        self.tech_combo.blockSignals(True)
        self.tech_combo.clear()
        for label, _, _ in self.tech_entries:
            self.tech_combo.addItem(label)
        if cv is not None:
            matched_idx = match_tech_for_cellview(cv, self.tech_entries)
            self.tech_combo.setCurrentIndex(matched_idx)
        self.tech_combo.blockSignals(False)

    def _on_tech_changed(self):
        self._refresh_from_view(auto_pick_mode=False)

    def _browse_tech(self):
        path = pya.QFileDialog.getOpenFileName(self, "Select Technology JSON", "", "JSON Files (*.json)")
        if isinstance(path, tuple):
            path = path[0]
        if not path:
            return
        try:
            data = load_tech_file(path)
            label = "%s (%s)" % (data.get("name", os.path.basename(path)), os.path.basename(path))
            self.tech_entries.append((label, path, data))
            self.tech_combo.addItem(label)
            self.tech_combo.setCurrentIndex(len(self.tech_entries) - 1)
        except Exception as e:
            pya.MessageBox.warning("Invalid Tech JSON", str(e), pya.MessageBox.Ok)

    def _generate_tech_from_view(self):
        try:
            view, _ = self._active_view_cv()
            data = scaffold_tech_from_view(view)
            default_fn = "tech_%s.json" % data["name"].lower().replace(".", "_").replace(" ", "_")
            dest = pya.QFileDialog.getSaveFileName(self, "Save Generated Tech JSON", default_fn, "JSON Files (*.json)")
            if isinstance(dest, tuple):
                dest = dest[0]
            if not dest:
                return
            with open(dest, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            label = "%s (%s)" % (data["name"], os.path.basename(dest))
            self.tech_entries.append((label, dest, data))
            self.tech_combo.addItem(label)
            self.tech_combo.setCurrentIndex(len(self.tech_entries) - 1)
            pya.MessageBox.info(
                "Tech JSON Generated",
                "Saved %s with %d layers and %d label layers extracted from KLayout.\n\n"
                "Open the file to fill in exact sheet resistances (rsh), via resistances (r_via), "
                "and optional thickness_um from your PDK DRM."
                % (os.path.basename(dest), len(data["layers"]), len(data["label_layers"])),
                pya.MessageBox.Ok,
            )
        except Exception as e:
            pya.MessageBox.warning("Generate Tech Failed", str(e), pya.MessageBox.Ok)

    def _refresh_from_view(self, auto_pick_mode=False):
        try:
            view, cv = self._active_view_cv()
            layout, top = cv.layout(), cv.cell
        except Exception as e:
            self._cached_cond_regs = {}
            self._cached_priority = []
            self.probe_layers_label.setText(str(e))
            self._populate_layer_combos([], [], None, None)
            return

        tech = self._current_tech()
        self._cached_cond_regs, self._cached_priority = build_conductor_regions(layout, top, tech, include_channels=False)
        self.pins = extract_pin_labels(layout, top, tech)
        self.rulers = extract_rulers(view)
        self.selected = extract_selected_shapes(view, tech, float(_qprop(self.probe_spin.value)))
        self.has_markers = has_marker_terminals(layout, top, tech)

        # Populate Pin dropdowns
        prev_a = _qprop(self.pin_a_combo.currentText)
        prev_b = _qprop(self.pin_b_combo.currentText)
        self.pin_a_combo.blockSignals(True)
        self.pin_b_combo.blockSignals(True)
        self.pin_a_combo.clear()
        self.pin_b_combo.clear()
        for p in self.pins:
            self.pin_a_combo.addItem(p.display_name())
            self.pin_b_combo.addItem(p.display_name())
        if len(self.pins) >= 2:
            if prev_a and self.pin_a_combo.findText(prev_a) >= 0:
                self.pin_a_combo.setCurrentIndex(self.pin_a_combo.findText(prev_a))
            else:
                self.pin_a_combo.setCurrentIndex(0)
            if prev_b and self.pin_b_combo.findText(prev_b) >= 0:
                self.pin_b_combo.setCurrentIndex(self.pin_b_combo.findText(prev_b))
            else:
                self.pin_b_combo.setCurrentIndex(1)
        self.pin_a_combo.blockSignals(False)
        self.pin_b_combo.blockSignals(False)

        # Populate Ruler dropdown
        self.ruler_combo.blockSignals(True)
        self.ruler_combo.clear()
        for r in self.rulers:
            self.ruler_combo.addItem(r.display_name())
        self.ruler_combo.blockSignals(False)

        # Selection status
        if len(self.selected) == 2:
            self.sel_label.setText("A: %s\nB: %s" % (self.selected[0].description, self.selected[1].description))
        else:
            self.sel_label.setText(
                "Currently selected: %d shape(s). Shift-click exactly 2 shapes or labels in KLayout, then click Refresh View."
                % len(self.selected)
            )

        # Update radio labels with live counts
        self.rb_labels.setText("Pin Labels (%d)" % len(self.pins))
        self.rb_ruler.setText("Ruler (%d)" % len(self.rulers))
        self.rb_select.setText("Selected (%d)" % len(self.selected))
        self.rb_markers.setText("Markers (1000/1001)")

        if auto_pick_mode:
            if len(self.selected) == 2:
                self.rb_select.setChecked(True)
            elif len(self.rulers) >= 1:
                self.rb_ruler.setChecked(True)
            elif len(self.pins) >= 2:
                self.rb_labels.setChecked(True)
            elif self.has_markers:
                self.rb_markers.setChecked(True)
            else:
                self.rb_ruler.setChecked(True)

        self._update_mode_controls()
        self._update_detected_terminal_layers()

    def _on_mode_toggled(self):
        self._update_mode_controls()
        self._update_detected_terminal_layers()

    def _update_mode_controls(self):
        is_labels = bool(_qprop(self.rb_labels.isChecked))
        is_ruler = bool(_qprop(self.rb_ruler.isChecked))
        is_select = bool(_qprop(self.rb_select.isChecked))

        self.pin_widget.setVisible(is_labels)
        self.ruler_widget.setVisible(is_ruler)
        self.sel_label.setVisible(is_select)
        self.probe_spin.setEnabled(is_labels or is_ruler or is_select)

    def _swap_pins(self):
        ia = _qprop(self.pin_a_combo.currentIndex)
        ib = _qprop(self.pin_b_combo.currentIndex)
        self.pin_a_combo.setCurrentIndex(ib)
        self.pin_b_combo.setCurrentIndex(ia)
        self._update_detected_terminal_layers()

    def _swap_ruler_endpoints(self):
        if not self.rulers:
            return
        idx = min(max(_qprop(self.ruler_combo.currentIndex), 0), len(self.rulers) - 1)
        r = self.rulers[idx]
        swapped = RulerProbe(r.index, r.x2_um, r.y2_um, r.x1_um, r.y1_um)
        self.rulers[idx] = swapped
        self.ruler_combo.setItemText(idx, swapped.display_name())
        self._update_detected_terminal_layers()

    def _current_probe_regions(self):
        """Return (term_a_reg, term_b_reg, default_a_cond, default_b_cond) for the active mode."""
        try:
            _, cv = self._active_view_cv()
            layout, top = cv.layout(), cv.cell
            dbu = layout.dbu
        except Exception:
            return None, None, None, None

        probe_um = float(_qprop(self.probe_spin.value))
        tech = self._current_tech()

        if _qprop(self.rb_labels.isChecked):
            if len(self.pins) < 2:
                return None, None, None, None
            ia = _qprop(self.pin_a_combo.currentIndex)
            ib = _qprop(self.pin_b_combo.currentIndex)
            if ia < 0 or ib < 0 or ia >= len(self.pins) or ib >= len(self.pins):
                return None, None, None, None
            pa, pb = self.pins[ia], self.pins[ib]
            return (
                make_point_probe_region(pa.x_um, pa.y_um, probe_um, dbu),
                make_point_probe_region(pb.x_um, pb.y_um, probe_um, dbu),
                pa.conductor,
                pb.conductor,
            )

        if _qprop(self.rb_ruler.isChecked):
            if not self.rulers:
                return None, None, None, None
            idx = min(max(_qprop(self.ruler_combo.currentIndex), 0), len(self.rulers) - 1)
            r = self.rulers[idx]
            return (
                make_point_probe_region(r.x1_um, r.y1_um, probe_um, dbu),
                make_point_probe_region(r.x2_um, r.y2_um, probe_um, dbu),
                None,
                None,
            )

        if _qprop(self.rb_select.isChecked):
            if len(self.selected) != 2:
                return None, None, None, None
            return (
                self.selected[0].region,
                self.selected[1].region,
                self.selected[0].conductor,
                self.selected[1].conductor,
            )

        # Marker layers 1000/0 & 1001/0
        tcfg = tech.get("terminals", {})
        ra = get_region(layout, top, tcfg.get("term_a", [1000, 0]), merged=True)
        rb = get_region(layout, top, tcfg.get("term_b", [1001, 0]), merged=True)
        return (ra if not ra.is_empty() else None), (rb if not rb.is_empty() else None), None, None

    def _populate_layer_combos(self, hits_a, hits_b, default_a_cond, default_b_cond):
        tech = self._current_tech()
        all_conds = [c["name"] for c in tech.get("conductors", []) if not c.get("is_channel", False)]

        for combo, hits, def_cond, tag in (
            (self.layer_a_combo, hits_a, default_a_cond, "A"),
            (self.layer_b_combo, hits_b, default_b_cond, "B"),
        ):
            prev_idx = _qprop(combo.currentIndex)
            prev_data = combo.itemData(prev_idx) if prev_idx >= 0 else None

            combo.blockSignals(True)
            combo.clear()

            if def_cond and def_cond in hits:
                auto_lbl = "Pin/Shape Layer -> %s" % def_cond
            elif hits:
                auto_lbl = "Auto -> %s (highest at %s)" % (hits[0], tag)
            else:
                auto_lbl = "Auto (no conductor under %s)" % tag
            combo.addItem(auto_lbl, None)

            seen = set()
            for cn in hits:
                combo.addItem("%s  [present at %s]" % (cn, tag), cn)
                seen.add(cn)
            for cn in all_conds:
                if cn not in seen:
                    combo.addItem("%s  (not under %s)" % (cn, tag), cn)

            if prev_data is not None:
                _combo_select_data(combo, prev_data)
            else:
                combo.setCurrentIndex(0)
            combo.blockSignals(False)

    def _update_detected_terminal_layers(self):
        ta_reg, tb_reg, def_a, def_b = self._current_probe_regions()
        if ta_reg is None or tb_reg is None or not self._cached_cond_regs:
            self._populate_layer_combos([], [], def_a, def_b)
            if not self._cached_cond_regs:
                self.probe_layers_label.setText("No conducting layers found for active technology.")
            else:
                self.probe_layers_label.setText("Draw or select Terminal A (Start) and Terminal B (End) to see layers underneath.")
            self.probe_layers_label.setStyleSheet("color: #666; background: #f4f4f4; padding: 4px 6px; border-radius: 3px;")
            return

        hits_a = detect_conductors_at_region(ta_reg, self._cached_cond_regs, self._cached_priority)
        hits_b = detect_conductors_at_region(tb_reg, self._cached_cond_regs, self._cached_priority)
        self._populate_layer_combos(hits_a, hits_b, def_a, def_b)

        a_txt = ", ".join(hits_a) if hits_a else "NONE!"
        b_txt = ", ".join(hits_b) if hits_b else "NONE!"
        self.probe_layers_label.setText(
            "Layers under Start (A): %s   |   Under End (B): %s" % (a_txt, b_txt)
        )
        if not hits_a or not hits_b:
            self.probe_layers_label.setStyleSheet("color: #9b1c1c; background: #fde8e8; padding: 4px 6px; border-radius: 3px;")
        else:
            self.probe_layers_label.setStyleSheet("color: #1f4e79; background: #eef4fa; padding: 4px 6px; border-radius: 3px;")

    # ---------------- Run Extraction -------------------------------------
    def _run_extraction(self):
        try:
            view, cv = self._active_view_cv()
            layout, top = cv.layout(), cv.cell
            dbu = layout.dbu
            tech = self._current_tech()
            probe_um = float(_qprop(self.probe_spin.value))

            explicit_a = self.layer_a_combo.itemData(_qprop(self.layer_a_combo.currentIndex))
            explicit_b = self.layer_b_combo.itemData(_qprop(self.layer_b_combo.currentIndex))
            attach_a = explicit_a
            attach_b = explicit_b
            term_a_reg = None
            term_b_reg = None

            if _qprop(self.rb_labels.isChecked):
                if len(self.pins) < 2:
                    raise RuntimeError("Need at least 2 pin labels in the layout (or switch to Ruler / Selected / Markers).")
                pa = self.pins[_qprop(self.pin_a_combo.currentIndex)]
                pb = self.pins[_qprop(self.pin_b_combo.currentIndex)]
                if pa == pb:
                    raise RuntimeError("Start Pin (A) and End Pin (B) are the same pin.")
                term_a_reg = make_point_probe_region(pa.x_um, pa.y_um, probe_um, dbu)
                term_b_reg = make_point_probe_region(pb.x_um, pb.y_um, probe_um, dbu)
                attach_a = explicit_a or pa.conductor
                attach_b = explicit_b or pb.conductor

            elif _qprop(self.rb_ruler.isChecked):
                if not self.rulers:
                    self.rulers = extract_rulers(view)
                if not self.rulers:
                    raise RuntimeError("No KLayout ruler found. Press 'R' in KLayout, draw a ruler from A to B, and click Refresh View.")
                idx = min(max(_qprop(self.ruler_combo.currentIndex), 0), len(self.rulers) - 1)
                r = self.rulers[idx]
                term_a_reg = make_point_probe_region(r.x1_um, r.y1_um, probe_um, dbu)
                term_b_reg = make_point_probe_region(r.x2_um, r.y2_um, probe_um, dbu)

            elif _qprop(self.rb_select.isChecked):
                self.selected = extract_selected_shapes(view, tech, probe_um)
                if len(self.selected) != 2:
                    raise RuntimeError("Please Shift-click exactly 2 shapes or labels in KLayout (currently %d selected)." % len(self.selected))
                term_a_reg = self.selected[0].region
                term_b_reg = self.selected[1].region
                attach_a = explicit_a or self.selected[0].conductor
                attach_b = explicit_b or self.selected[1].conductor

            else:
                # Marker layers 1000/0 & 1001/0 (default in solver when None)
                pass

            chan_mode = self.chan_combo.itemData(_qprop(self.chan_combo.currentIndex))
            mesh_sz = float(_qprop(self.mesh_spin.value))

            self.summary_label.setText("Solving 2.5D FEM...")
            pya.QApplication.processEvents()

            res = extract(
                layout, top,
                tech=tech,
                mesh_size=mesh_sz,
                channel_mode=chan_mode,
                term_a_region=term_a_reg,
                term_b_region=term_b_reg,
                attach_a=attach_a,
                attach_b=attach_b,
                log=print,
            )
            self.last_result = res
            self._display_result(res)

        except Exception as e:
            self.summary_label.setText("Error: %s" % e)
            self.meta_label.setText("")
            self.notes_label.setText("")
            print("SeriesR Error:", e)

    def _refresh_result_display(self):
        if self.last_result is not None:
            self._display_result(self.last_result, print_console=False)
            if _ACTIVE_PLOT_DIALOG is not None:
                try:
                    if _qprop(_ACTIVE_PLOT_DIALOG.isVisible):
                        _ACTIVE_PLOT_DIALOG.set_drive(**self._current_drive_kwargs())
                except Exception:
                    pass

    def _display_result(self, res, print_console=True):
        drv = self._current_drive_kwargs()
        v_drop, i_tot_ma, scale = res.drive_scale(**drv)
        p_tot_mw = v_drop * i_tot_ma
        i_a = i_tot_ma * 1e-3

        self.summary_label.setText(
            "Series Resistance A -> B:  %.4g ohm   [%s -> %s]"
            % (res.r_total, res.term_a_layer, res.term_b_layer)
        )
        self.meta_label.setText(
            "Drive: %.3g V, %.3g mA, %.3g mW  |  Tech: %s  |  %d nodes, %d tris  |  %.3fs"
            % (v_drop, i_tot_ma, p_tot_mw, res.tech_name, res.n_nodes, res.n_tris, res.elapsed_s)
        )

        items = sorted(res.breakdown.items(), key=lambda t: -t[1])
        self.table.setRowCount(len(items))
        for row, (cat, r_val) in enumerate(items):
            p_mw = (i_a * i_a * r_val) * 1000.0
            j_str = "-"
            if cat in res.peak_sheet_j_1v_ma_um:
                k_peak = res.peak_sheet_j_1v_ma_um[cat] * scale
                t_um = res.layer_thickness_um.get(cat)
                if t_um:
                    j_str = "%.3g mA/um (%.3g mA/um^2)" % (k_peak, k_peak / t_um)
                else:
                    j_str = "%.3g mA/um" % k_peak
            elif cat in res.peak_via_i_1v_ma_cut:
                j_str = "%.3g mA/cut" % (res.peak_via_i_1v_ma_cut[cat] * scale)

            self.table.setItem(row, 0, pya.QTableWidgetItem(cat))
            self.table.setItem(row, 1, pya.QTableWidgetItem("%.4g" % r_val))
            self.table.setItem(row, 2, pya.QTableWidgetItem("%.1f %%" % (100.0 * r_val / res.r_total)))
            self.table.setItem(row, 3, pya.QTableWidgetItem("%.4g" % p_mw))
            self.table.setItem(row, 4, pya.QTableWidgetItem(j_str))

        notes = list(res.warnings)
        for lg in res.logs:
            if lg.startswith("Note:"):
                notes.append(lg)
        self.notes_label.setText("\n".join(notes))

        self.btn_plot.setEnabled(True)
        self.btn_copy.setEnabled(True)
        self.btn_csv.setEnabled(True)
        if print_console:
            print(res.format_report(**drv))

    def _show_hotspot_map(self):
        global _ACTIVE_PLOT_DIALOG
        if self.last_result is None:
            return
        drv = self._current_drive_kwargs()
        _ACTIVE_PLOT_DIALOG = HotspotDialog(
            self.last_result, self,
            drive_voltage_v=drv["drive_voltage_v"],
            drive_current_ma=drv["drive_current_ma"],
        )
        _ACTIVE_PLOT_DIALOG.show()

    def _copy_report(self):
        if self.last_result is None:
            return
        text = self.last_result.format_report(**self._current_drive_kwargs())
        try:
            pya.QApplication.clipboard().setText(text)
            self.notes_label.setText("Copied report to clipboard.")
        except Exception as e:
            self.notes_label.setText("Clipboard error: %s" % e)

    def _export_report(self):
        if self.last_result is None:
            return
        dest = pya.QFileDialog.getSaveFileName(
            self, "Export Resistance & Current Density Report", "series_r_report.csv",
            "CSV Files (*.csv);;JSON Files (*.json)"
        )
        if isinstance(dest, tuple):
            dest = dest[0]
        if not dest:
            return
        drv = self._current_drive_kwargs()
        if dest.lower().endswith(".json"):
            with open(dest, "w", encoding="utf-8") as f:
                json.dump(self.last_result.to_dict(**drv), f, indent=2)
        else:
            with open(dest, "w", encoding="utf-8") as f:
                f.write(self.last_result.to_csv(**drv) + "\n")
        self.notes_label.setText("Exported report to %s" % dest)


def show_dialog():
    """Launch (or bring to front) the modeless Series Resistance Extractor window."""
    global _ACTIVE_DIALOG
    parent = None
    try:
        parent = pya.Application.instance().main_window()
    except Exception:
        pass
    _ACTIVE_DIALOG = SeriesRDialog(parent)
    _ACTIVE_DIALOG.show()
    _ACTIVE_DIALOG.raise_()
    return _ACTIVE_DIALOG
