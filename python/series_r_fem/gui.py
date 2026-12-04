"""
Interactive KLayout GUI (native pya.QDialog) + Matplotlib Voltage/Hotspot viewer.

Features:
  - Modeless floating window so you can draw/move KLayout rulers or change
    selections in the layout canvas and click Refresh -> Extract immediately.
  - 4 terminal modes: Pin Labels, KLayout Ruler (R), Selected Shapes, Marker Layers.
  - Channel Mode selector: Both / NMOS only / PMOS only / Off (Passive).
  - Auto-matches active KLayout PDK technology + 1-click "Generate Tech JSON from View".
  - Copy summary, Export CSV/JSON, and Voltage & Power-Density Hotspot Map.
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
from .solver import DEFAULT_MESH_SIZE, DEFAULT_TECH, extract


# Keep a module-level reference so the modeless dialog is not garbage-collected.
_ACTIVE_DIALOG = None
_ACTIVE_PLOT_DIALOG = None


def render_hotspot_png(result, layer_name, png_path):
    """
    Render a 2-panel Voltage + Power-Density hotspot map for `layer_name`
    using matplotlib's Agg backend (100% safe inside KLayout's Qt loop).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    mesh = result.meshes[layer_name]
    if mesh.n_tris == 0:
        raise RuntimeError("Layer %r has no meshed triangles (fully covered by terminal)." % layer_name)

    V_layer = result.voltages[mesh.node_offset:mesh.node_offset + mesh.n_verts]
    triang = mtri.Triangulation(mesh.coords[:, 0], mesh.coords[:, 1], mesh.tris)
    pdens = mesh.triangle_power_density(result.voltages)
    # Normalize power density relative to total power (1/R_total) -> fractional R density (1/um^2)
    p_pos = np.maximum(pdens, 1e-18)
    log_p = np.log10(p_pos)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=130)
    fig.suptitle(
        "%s  |  R_total = %.4g ohm  |  %s contribution = %.4g ohm (%.1f%%)"
        % (
            layer_name,
            result.r_total,
            layer_name,
            result.breakdown.get(layer_name, 0.0),
            100.0 * result.breakdown.get(layer_name, 0.0) / result.r_total,
        ),
        fontsize=11,
        fontweight="bold",
    )

    # Panel 1: Voltage distribution V(x, y)
    ax0 = axes[0]
    tpc0 = ax0.tripcolor(triang, V_layer, shading="gouraud", cmap="viridis", vmin=0.0, vmax=1.0)
    ax0.set_title("Potential V(x, y)  [1 V -> 0 V]")
    ax0.set_xlabel("x (um)")
    ax0.set_ylabel("y (um)")
    ax0.set_aspect("equal", adjustable="box")
    fig.colorbar(tpc0, ax=ax0, fraction=0.046, pad=0.04, label="Voltage (V)")

    # Panel 2: Log10 Joule power density (hotspots)
    ax1 = axes[1]
    vmax = float(np.percentile(log_p, 99.5))
    vmin = max(vmax - 5.0, float(np.min(log_p)))
    tpc1 = ax1.tripcolor(triang, facecolors=log_p, cmap="inferno", vmin=vmin, vmax=vmax)
    ax1.set_title("Joule Power Density  log10(p)  [Hotspots]")
    ax1.set_xlabel("x (um)")
    ax1.set_ylabel("y (um)")
    ax1.set_aspect("equal", adjustable="box")
    fig.colorbar(tpc1, ax=ax1, fraction=0.046, pad=0.04, label="log10(W / um^2 at 1V)")

    fig.tight_layout()
    fig.savefig(png_path, dpi=130)
    plt.close(fig)


class HotspotDialog(pya.QDialog):
    """Displays the rendered Voltage & Power-Density map with a layer switcher."""

    def __init__(self, res, parent=None):
        super().__init__(parent)
        self._res = res
        self._tmp_png = os.path.join(tempfile.gettempdir(), "klayout_series_r_hotspot.png")

        self.setWindowTitle("Voltage & Hotspot Map — 2.5D FEM")
        self.resize(980, 560)

        root = pya.QVBoxLayout(self)

        top_bar = pya.QHBoxLayout()
        top_bar.addWidget(pya.QLabel("Conductor Layer:"))
        self.layer_combo = pya.QComboBox()
        plot_layers = [name for name, m in res.meshes.items() if m.n_tris > 0]
        # Order highest-contribution metal/layer first
        plot_layers.sort(key=lambda n: -res.breakdown.get(n, 0.0))
        for lname in plot_layers:
            r_l = res.breakdown.get(lname, 0.0)
            self.layer_combo.addItem("%s  (%.4g ohm, %.1f%%)" % (lname, r_l, 100.0 * r_l / res.r_total), lname)
        self.layer_combo.currentIndexChanged.connect(self._update_plot)
        top_bar.addWidget(self.layer_combo, 1)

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

    def _update_plot(self):
        idx = self.layer_combo.currentIndex
        if idx < 0:
            return
        lname = self.layer_combo.itemData(idx)
        try:
            render_hotspot_png(self._res, lname, self._tmp_png)
            pix = pya.QPixmap(self._tmp_png)
            self.img_label.setPixmap(pix.scaled(940, 480, pya.Qt.KeepAspectRatio, pya.Qt.SmoothTransformation))
        except Exception as e:
            self.img_label.setText("Plot error: %s" % e)

    def _save_png(self):
        dest = pya.QFileDialog.getSaveFileName(self, "Save Hotspot Map", "series_r_hotspot.png", "PNG Images (*.png)")
        if isinstance(dest, tuple):
            dest = dest[0]
        if dest and os.path.isfile(self._tmp_png):
            with open(self._tmp_png, "rb") as src, open(dest, "wb") as dst:
                dst.write(src.read())


class SeriesRDialog(pya.QDialog):
    """Main interactive KLayout dialog for 2.5D FEM series-resistance extraction."""

    MODE_LABELS = 0
    MODE_RULER = 1
    MODE_SELECTION = 2
    MODE_MARKERS = 3

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Series Resistance Extractor (2.5D FEM)")
        self.resize(620, 680)

        self.tech_entries = []  # [(label, path, dict)]
        self.pins = []
        self.rulers = []
        self.selected = []
        self.has_markers = False
        self.last_result = None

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
        term_box = pya.QGroupBox("2. Terminals (A = 1 V, B = 0 V)")
        term_lay = pya.QVBoxLayout(term_box)

        mode_row = pya.QHBoxLayout()
        self.rb_labels = pya.QRadioButton("Pin Labels")
        self.rb_ruler = pya.QRadioButton("KLayout Ruler (R)")
        self.rb_select = pya.QRadioButton("Selected Shapes (2)")
        self.rb_markers = pya.QRadioButton("Marker Layers (1000/1001)")
        for rb in (self.rb_labels, self.rb_ruler, self.rb_select, self.rb_markers):
            rb.toggled.connect(self._update_mode_controls)
            mode_row.addWidget(rb)

        btn_refresh = pya.QPushButton("Refresh View")
        btn_refresh.setToolTip("Re-scan active layout for labels, rulers, and selected shapes.")
        btn_refresh.clicked.connect(lambda: self._refresh_from_view(auto_pick_mode=False))
        mode_row.addWidget(btn_refresh)
        term_lay.addLayout(mode_row)

        # Pin labels picker
        self.pin_widget = pya.QWidget()
        pin_grid = pya.QGridLayout(self.pin_widget)
        pin_grid.setContentsMargins(0, 4, 0, 0)
        pin_grid.addWidget(pya.QLabel("Terminal A Pin:"), 0, 0)
        self.pin_a_combo = pya.QComboBox()
        pin_grid.addWidget(self.pin_a_combo, 0, 1)
        pin_grid.addWidget(pya.QLabel("Terminal B Pin:"), 1, 0)
        self.pin_b_combo = pya.QComboBox()
        pin_grid.addWidget(self.pin_b_combo, 1, 1)
        btn_swap = pya.QPushButton("Swap A <-> B")
        btn_swap.clicked.connect(self._swap_pins)
        pin_grid.addWidget(btn_swap, 0, 2, 2, 1)
        term_lay.addWidget(self.pin_widget)

        # Ruler picker
        self.ruler_widget = pya.QWidget()
        ruler_row = pya.QHBoxLayout(self.ruler_widget)
        ruler_row.setContentsMargins(0, 4, 0, 0)
        ruler_row.addWidget(pya.QLabel("Active Ruler:"))
        self.ruler_combo = pya.QComboBox()
        ruler_row.addWidget(self.ruler_combo, 1)
        term_lay.addWidget(self.ruler_widget)

        # Selection summary
        self.sel_label = pya.QLabel("")
        self.sel_label.setWordWrap(True)
        term_lay.addWidget(self.sel_label)

        # Probe pad size & optional layer overrides
        opt_grid = pya.QGridLayout()
        opt_grid.addWidget(pya.QLabel("Point Probe Size (um):"), 0, 0)
        self.probe_spin = pya.QDoubleSpinBox()
        self.probe_spin.setRange(0.05, 10.0)
        self.probe_spin.setSingleStep(0.05)
        self.probe_spin.setDecimals(2)
        self.probe_spin.setValue(0.30)
        self.probe_spin.setToolTip("Virtual contact pad size placed at Pin Label origins or Ruler endpoints.")
        opt_grid.addWidget(self.probe_spin, 0, 1)

        opt_grid.addWidget(pya.QLabel("Layer A Override:"), 0, 2)
        self.layer_a_combo = pya.QComboBox()
        opt_grid.addWidget(self.layer_a_combo, 0, 3)

        opt_grid.addWidget(pya.QLabel("Layer B Override:"), 1, 2)
        self.layer_b_combo = pya.QComboBox()
        opt_grid.addWidget(self.layer_b_combo, 1, 3)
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

        # --- Section 4: Results ---
        res_box = pya.QGroupBox("4. Results")
        res_lay = pya.QVBoxLayout(res_box)

        self.summary_label = pya.QLabel("Select terminals and click 'Extract Resistance'.")
        self.summary_label.setStyleSheet("font-size: 13px; font-weight: bold;")
        res_lay.addWidget(self.summary_label)

        self.meta_label = pya.QLabel("")
        self.meta_label.setStyleSheet("color: #555;")
        res_lay.addWidget(self.meta_label)

        self.table = pya.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Layer / Element", "Resistance (ohm)", "Share (%)"])
        hdr = self.table.horizontalHeader
        if callable(hdr):
            hdr = hdr()
        hdr.setStretchLastSection(True)
        self.table.setColumnWidth(0, 220)
        self.table.setColumnWidth(1, 150)
        res_lay.addWidget(self.table, 1)

        self.notes_label = pya.QLabel("")
        self.notes_label.setWordWrap(True)
        self.notes_label.setStyleSheet("color: #8a4b00;")
        res_lay.addWidget(self.notes_label)

        btn_row = pya.QHBoxLayout()
        self.btn_plot = pya.QPushButton("Voltage && Hotspot Map...")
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
        idx = self.tech_combo.currentIndex
        if 0 <= idx < len(self.tech_entries):
            return self.tech_entries[idx][2]
        return DEFAULT_TECH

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
        self._populate_layer_overrides()

    def _populate_layer_overrides(self):
        tech = self._current_tech()
        cond_names = [c["name"] for c in tech.get("conductors", []) if not c.get("is_channel", False)]
        for combo in (self.layer_a_combo, self.layer_b_combo):
            prev = combo.currentText
            combo.clear()
            combo.addItem("Auto (highest)", None)
            for cn in cond_names:
                combo.addItem(cn, cn)
            if prev:
                idx = combo.findText(prev)
                if idx >= 0:
                    combo.setCurrentIndex(idx)

    def _on_tech_changed(self):
        self._populate_layer_overrides()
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
                "Open the file to fill in exact sheet resistances (rsh) and via resistances (r_via) from your PDK DRM."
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
            self.notes_label.setText(str(e))
            return

        tech = self._current_tech()
        self.pins = extract_pin_labels(layout, top, tech)
        self.rulers = extract_rulers(view)
        self.selected = extract_selected_shapes(view, tech, self.probe_spin.value)
        self.has_markers = has_marker_terminals(layout, top, tech)

        # Populate Pin dropdowns
        prev_a = self.pin_a_combo.currentText
        prev_b = self.pin_b_combo.currentText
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

        # Populate Ruler dropdown
        self.ruler_combo.clear()
        for r in self.rulers:
            self.ruler_combo.addItem(r.display_name())

        # Selection status
        if len(self.selected) == 2:
            self.sel_label.setText("A: %s\nB: %s" % (self.selected[0].description, self.selected[1].description))
        else:
            self.sel_label.setText("Currently selected: %d shape(s). Shift-click exactly 2 shapes or labels in KLayout, then click Refresh View." % len(self.selected))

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

    def _update_mode_controls(self):
        is_labels = self.rb_labels.isChecked()
        is_ruler = self.rb_ruler.isChecked()
        is_select = self.rb_select.isChecked()

        self.pin_widget.setVisible(is_labels)
        self.ruler_widget.setVisible(is_ruler)
        self.sel_label.setVisible(is_select)
        self.probe_spin.setEnabled(is_labels or is_ruler or is_select)

    def _swap_pins(self):
        ia = self.pin_a_combo.currentIndex
        ib = self.pin_b_combo.currentIndex
        self.pin_a_combo.setCurrentIndex(ib)
        self.pin_b_combo.setCurrentIndex(ia)

    # ---------------- Run Extraction -------------------------------------
    def _run_extraction(self):
        try:
            view, cv = self._active_view_cv()
            layout, top = cv.layout(), cv.cell
            dbu = layout.dbu
            tech = self._current_tech()
            probe_um = float(self.probe_spin.value)

            attach_a = self.layer_a_combo.itemData(self.layer_a_combo.currentIndex)
            attach_b = self.layer_b_combo.itemData(self.layer_b_combo.currentIndex)
            term_a_reg = None
            term_b_reg = None

            if self.rb_labels.isChecked():
                if len(self.pins) < 2:
                    raise RuntimeError("Need at least 2 pin labels in the layout (or switch to Ruler / Selected / Markers).")
                pa = self.pins[self.pin_a_combo.currentIndex]
                pb = self.pins[self.pin_b_combo.currentIndex]
                if pa == pb:
                    raise RuntimeError("Terminal A and Terminal B are the same pin.")
                term_a_reg = make_point_probe_region(pa.x_um, pa.y_um, probe_um, dbu)
                term_b_reg = make_point_probe_region(pb.x_um, pb.y_um, probe_um, dbu)
                attach_a = attach_a or pa.conductor
                attach_b = attach_b or pb.conductor

            elif self.rb_ruler.isChecked():
                self.rulers = extract_rulers(view)
                if not self.rulers:
                    raise RuntimeError("No KLayout ruler found. Press 'R' in KLayout, draw a ruler from Point A to Point B, and click Extract.")
                idx = min(max(self.ruler_combo.currentIndex, 0), len(self.rulers) - 1)
                r = self.rulers[idx]
                term_a_reg = make_point_probe_region(r.x1_um, r.y1_um, probe_um, dbu)
                term_b_reg = make_point_probe_region(r.x2_um, r.y2_um, probe_um, dbu)

            elif self.rb_select.isChecked():
                self.selected = extract_selected_shapes(view, tech, probe_um)
                if len(self.selected) != 2:
                    raise RuntimeError("Please Shift-click exactly 2 shapes or labels in KLayout (currently %d selected)." % len(self.selected))
                term_a_reg = self.selected[0].region
                term_b_reg = self.selected[1].region
                attach_a = attach_a or self.selected[0].conductor
                attach_b = attach_b or self.selected[1].conductor

            else:
                # Marker layers 1000/0 & 1001/0 (default in solver when None)
                pass

            chan_mode = self.chan_combo.itemData(self.chan_combo.currentIndex)
            mesh_sz = float(self.mesh_spin.value)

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

    def _display_result(self, res):
        self.summary_label.setText(
            "Series Resistance A -> B:  %.4g ohm   [%s -> %s]"
            % (res.r_total, res.term_a_layer, res.term_b_layer)
        )
        self.meta_label.setText(
            "Tech: %s  |  Channel: %s  |  %d nodes, %d triangles  |  Solved in %.3fs"
            % (res.tech_name, res.channel_mode, res.n_nodes, res.n_tris, res.elapsed_s)
        )

        items = sorted(res.breakdown.items(), key=lambda t: -t[1])
        self.table.setRowCount(len(items))
        for row, (cat, r_val) in enumerate(items):
            self.table.setItem(row, 0, pya.QTableWidgetItem(cat))
            self.table.setItem(row, 1, pya.QTableWidgetItem("%.4g" % r_val))
            self.table.setItem(row, 2, pya.QTableWidgetItem("%.1f %%" % (100.0 * r_val / res.r_total)))

        notes = list(res.warnings)
        for lg in res.logs:
            if lg.startswith("Note:"):
                notes.append(lg)
        self.notes_label.setText("\n".join(notes))

        self.btn_plot.setEnabled(True)
        self.btn_copy.setEnabled(True)
        self.btn_csv.setEnabled(True)
        print(res.format_report())

    def _show_hotspot_map(self):
        global _ACTIVE_PLOT_DIALOG
        if self.last_result is None:
            return
        _ACTIVE_PLOT_DIALOG = HotspotDialog(self.last_result, self)
        _ACTIVE_PLOT_DIALOG.show()

    def _copy_report(self):
        if self.last_result is None:
            return
        text = self.last_result.format_report()
        try:
            pya.QApplication.clipboard().setText(text)
            self.notes_label.setText("Copied report to clipboard.")
        except Exception as e:
            self.notes_label.setText("Clipboard error: %s" % e)

    def _export_report(self):
        if self.last_result is None:
            return
        dest = pya.QFileDialog.getSaveFileName(
            self, "Export Resistance Report", "series_r_report.csv",
            "CSV Files (*.csv);;JSON Files (*.json)"
        )
        if isinstance(dest, tuple):
            dest = dest[0]
        if not dest:
            return
        if dest.lower().endswith(".json"):
            with open(dest, "w", encoding="utf-8") as f:
                json.dump(self.last_result.to_dict(), f, indent=2)
        else:
            with open(dest, "w", encoding="utf-8") as f:
                f.write(self.last_result.to_csv() + "\n")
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
