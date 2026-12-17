"""
Interactive KLayout GUI (native pya.QDialog) + Matplotlib Voltage / Current-Density viewer
and integrated SPICE Netlist exporter.

Features:
  - Modeless floating workstation window that auto-refreshes live on KLayout
    ruler, selection, and active cellview events.
  - Progressive disclosure: collapsible Settings drawer for Tech JSON, Mesh
    Quality, and Point Probe size; calm 2-step primary workflow on the left.
  - Plain-English Current Limit (DC) check with EM tooltip and realistic 1.0 mA
    default stimulus.
  - 3 unified right-pane tabs:
      1. Resistance Breakdown (KPI cards, Pin Baseline A/B deltas, hotspots/CSV)
      2. Voltage & Current Map (interactive 2D embedded map + pop-out viewer)
      3. SPICE Netlist (Option A Passive Interconnect or Option B Full MOSFETs)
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
from .canvas_overlay import clear_canvas_overlay, show_canvas_overlay
from .rdb_export import show_hotspots_in_view
from .solver import DEFAULT_MESH_SIZE, DEFAULT_TECH, extract, get_region
from .spice_export import SpicePort, extract_spice


# Keep module-level references so modeless dialogs are not garbage-collected.
_ACTIVE_DIALOG = None
_ACTIVE_PLOT_DIALOG = None

_PREFS_PATH = os.path.expanduser("~/.klayout_series_r_prefs.json")
_PREFS_VERSION = 2

_MESH_PRESETS = [
    ("Fast (0.35 um)", 0.35),
    ("Balanced (0.25 um)", 0.25),
    ("High Precision (0.12 um)", 0.12),
    ("Custom", None),
]

_EM_TOOLTIP = (
    "Electromigration (EM) check: compares peak DC current against the max safe "
    "current limit in your tech JSON (mA/um for metal, mA/cut for vias)."
)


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


def _load_prefs():
    try:
        if os.path.isfile(_PREFS_PATH):
            with open(_PREFS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if not isinstance(data, dict):
                    return {}
                if data.get("version", 1) < _PREFS_VERSION:
                    # Migrate old 1.0 V default stimulus cleanly to realistic 1.0 mA
                    data["drive_mode"] = "current"
                    data["drive_value"] = 1.0
                    data["version"] = _PREFS_VERSION
                return data
    except Exception:
        pass
    return {}


def _save_prefs(data):
    try:
        with open(_PREFS_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception:
        pass


def _ordered_plot_layers(res):
    """Order meshed layers with non-channel conductors first (highest EM/R first), then channels."""
    ch = set(getattr(res, "channel_layers", []) or [])
    plot_layers = [name for name, m in res.meshes.items() if m.n_tris > 0]

    def _key(n):
        is_ch = 1 if n in ch else 0
        _, pct, _ = res.em_utilization(n, 1.0)
        return (is_ch, -(pct or 0.0), -res.breakdown.get(n, 0.0))

    plot_layers.sort(key=_key)
    return plot_layers


def _make_kpi_card(title, default_val="--"):
    """Build a compact scannable KPI card widget returning (frame, val_label, sub_label)."""
    frame = pya.QFrame()
    frame.setStyleSheet(
        "QFrame { background: #f8fafc; border: 1px solid #d0d7de; border-radius: 5px; }"
    )
    lay = pya.QVBoxLayout(frame)
    lay.setContentsMargins(10, 7, 10, 7)
    lay.setSpacing(2)

    t_lbl = pya.QLabel(title)
    t_lbl.setStyleSheet("border: none; color: #57606a; font-size: 10px; font-weight: bold;")
    v_lbl = pya.QLabel(default_val)
    v_lbl.setStyleSheet("border: none; color: #1f2328; font-size: 14px; font-weight: bold;")
    s_lbl = pya.QLabel(" ")
    s_lbl.setStyleSheet("border: none; color: #57606a; font-size: 10px;")

    lay.addWidget(t_lbl)
    lay.addWidget(v_lbl)
    lay.addWidget(s_lbl)
    return frame, v_lbl, s_lbl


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

    ax1 = axes[1]
    if eff_metric in ("sheet_j", "voltage"):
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
    """Pop-out window for the Voltage & Current-Density / Hotspot map."""

    def __init__(self, res, parent=None, drive_voltage_v=1.0, drive_current_ma=None):
        super().__init__(parent)
        self._res = res
        self._drive_v = drive_voltage_v
        self._drive_i_ma = drive_current_ma
        self._tmp_png = os.path.join(tempfile.gettempdir(), "klayout_series_r_hotspot.png")

        self.setWindowTitle("Voltage & Current Density Map — 2.5D FEM")
        self.resize(1020, 600)

        root = pya.QVBoxLayout(self)

        top_bar = pya.QHBoxLayout()
        top_bar.addWidget(pya.QLabel("Layer:"))
        self.layer_combo = pya.QComboBox()
        plot_layers = _ordered_plot_layers(res)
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

        self._save_btn = pya.QPushButton("Save PNG...")
        self._save_btn.clicked.connect(self._save_png)
        top_bar.addWidget(self._save_btn)

        self._close_btn = pya.QPushButton("Close")
        self._close_btn.clicked.connect(self._close_dialog)
        top_bar.addWidget(self._close_btn)
        root.addLayout(top_bar)

        self.img_label = pya.QLabel("Rendering...")
        self.img_label.setAlignment(pya.Qt.AlignCenter)
        root.addWidget(self.img_label, 1)

        if plot_layers:
            self._update_plot()
        else:
            self.img_label.setText("No meshed conductor layers available to plot.")

    def _close_dialog(self):
        self.close()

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
    """Main interactive KLayout workstation for 2.5D FEM resistance, current & SPICE extraction."""

    _VIEW_EVENTS = (
        "on_annotations_changed",
        "on_annotation_changed",
        "on_selection_changed",
        "on_active_cellview_changed",
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Series Resistance & SPICE Extractor (2.5D FEM)")
        self.resize(1160, 740)

        self.tech_entries = []  # [(label, path, dict)]
        self.pins = []
        self.rulers = []
        self.selected = []
        self.has_markers = False
        self.last_result = None
        self.baseline_result = None
        self._spice_res = None
        self._last_cell_name = None
        self._cached_cond_regs = {}
        self._cached_priority = []
        self._refreshing = False
        self._hooked_view = None
        self._rdb_index = None
        self._canvas_img_id = None
        self._canvas_overlay_active = False
        self._embedded_map_png = os.path.join(tempfile.gettempdir(), "klayout_series_r_embedded_map.png")

        self._build_ui()
        self._load_tech_list()
        self._apply_saved_prefs()
        self._sync_spice_tech_defaults()
        self._update_settings_summary()
        self._refresh_from_view(auto_pick_mode=True)

        try:
            view = pya.LayoutView.current()
            if view is not None:
                self._hook_view_events(view)
        except Exception:
            pass

    # ---------------- UI Construction ------------------------------------
    def _build_ui(self):
        root = pya.QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        left_pane = pya.QWidget(self)
        left_pane.setMinimumWidth(370)
        left_lay = pya.QVBoxLayout(left_pane)
        left_lay.setContentsMargins(0, 0, 6, 0)
        left_lay.setSpacing(8)

        right_pane = pya.QWidget(self)
        right_pane.setMinimumWidth(640)
        right_lay = pya.QVBoxLayout(right_pane)
        right_lay.setContentsMargins(6, 0, 0, 0)
        right_lay.setSpacing(8)

        self._left_pane = left_pane
        self._right_pane = right_pane

        if hasattr(pya, "QSplitter"):
            splitter = pya.QSplitter(pya.Qt.Horizontal, self)
            splitter.addWidget(left_pane)
            splitter.addWidget(right_pane)
            splitter.setSizes([400, 740])
            self._splitter = splitter
            root.addWidget(splitter, 1)
        else:
            hbox = pya.QHBoxLayout()
            hbox.addWidget(left_pane, 4)
            hbox.addWidget(right_pane, 7)
            root.addLayout(hbox, 1)

        # ==================== LEFT PANE: PROGRESSIVE DISCLOSURE ============
        # --- Compact Tech & Mesh Summary Strip + Collapsible Settings ---
        strip = pya.QFrame(left_pane)
        strip.setStyleSheet("QFrame { background: #f6f8fa; border: 1px solid #d0d7de; border-radius: 4px; }")
        self._status_strip = strip
        strip_lay = pya.QHBoxLayout(strip)
        strip_lay.setContentsMargins(8, 5, 8, 5)
        strip_lay.setSpacing(6)

        self.settings_summary_lbl = pya.QLabel("Tech: GF180MCU  |  Mesh: Balanced (0.25 um)", strip)
        self.settings_summary_lbl.setStyleSheet("border: none; color: #24292f; font-size: 11px;")
        strip_lay.addWidget(self.settings_summary_lbl, 1)

        self.btn_toggle_settings = pya.QPushButton("Settings ▾", strip)
        self.btn_toggle_settings.setCheckable(True)
        self.btn_toggle_settings.setChecked(False)
        self.btn_toggle_settings.setToolTip("Show or hide Technology JSON, Mesh Quality, and Probe Pad Size controls.")
        self.btn_toggle_settings.toggled.connect(self._toggle_advanced_settings)
        strip_lay.addWidget(self.btn_toggle_settings)
        left_lay.addWidget(strip)

        # Collapsible Advanced Settings Box (hidden by default)
        adv_box = pya.QGroupBox("Technology && Mesh Settings", left_pane)
        self._adv_box = adv_box
        adv_lay = pya.QGridLayout(adv_box)
        adv_lay.setSpacing(6)

        adv_lay.addWidget(pya.QLabel("Technology:"), 0, 0)
        self.tech_combo = pya.QComboBox()
        self.tech_combo.currentIndexChanged.connect(self._on_tech_changed)
        adv_lay.addWidget(self.tech_combo, 0, 1, 1, 2)

        btn_browse = pya.QPushButton("Load JSON...")
        btn_browse.clicked.connect(self._browse_tech)
        self._btn_browse_tech = btn_browse
        adv_lay.addWidget(btn_browse, 1, 1)

        btn_gen = pya.QPushButton("Generate from View...")
        btn_gen.setToolTip("Extract layer numbers & label layers from KLayout's active Layer Panel into a new tech JSON.")
        btn_gen.clicked.connect(self._generate_tech_from_view)
        self._btn_gen_tech = btn_gen
        adv_lay.addWidget(btn_gen, 1, 2)

        adv_lay.addWidget(pya.QLabel("Mesh Quality:"), 2, 0)
        self.mesh_preset_combo = pya.QComboBox()
        for lbl, val in _MESH_PRESETS:
            self.mesh_preset_combo.addItem(lbl, val)
        self.mesh_preset_combo.setCurrentIndex(1)  # Balanced (0.25 um)
        self.mesh_preset_combo.currentIndexChanged.connect(self._on_mesh_preset_changed)
        adv_lay.addWidget(self.mesh_preset_combo, 2, 1, 1, 2)

        adv_lay.addWidget(pya.QLabel("Mesh Step (um):"), 3, 0)
        self.mesh_spin = pya.QDoubleSpinBox()
        self.mesh_spin.setRange(0.05, 5.0)
        self.mesh_spin.setSingleStep(0.05)
        self.mesh_spin.setDecimals(2)
        self.mesh_spin.setValue(DEFAULT_MESH_SIZE)
        self.mesh_spin.valueChanged.connect(self._on_mesh_spin_changed)
        adv_lay.addWidget(self.mesh_spin, 3, 1, 1, 2)

        adv_lay.addWidget(pya.QLabel("Probe Pad Size (um):"), 4, 0)
        self.probe_spin = pya.QDoubleSpinBox()
        self.probe_spin.setRange(0.05, 10.0)
        self.probe_spin.setSingleStep(0.05)
        self.probe_spin.setDecimals(2)
        self.probe_spin.setValue(0.30)
        self.probe_spin.setToolTip("Virtual contact pad width placed at Pin Label origins or Ruler endpoints.")
        self.probe_spin.valueChanged.connect(self._update_detected_terminal_layers)
        adv_lay.addWidget(self.probe_spin, 4, 1, 1, 2)
        adv_lay.setColumnStretch(1, 1)
        adv_lay.setColumnStretch(2, 1)

        adv_box.setVisible(False)
        left_lay.addWidget(adv_box)

        # --- Step 1: Probe Points (Start A -> End B) ---
        term_box = pya.QGroupBox("1. Probe Points (Start A -> End B)", left_pane)
        self._term_box = term_box
        term_lay = pya.QVBoxLayout(term_box)

        mode_grid = pya.QGridLayout()
        self.rb_labels = pya.QRadioButton("Pin Labels")
        self.rb_ruler = pya.QRadioButton("Ruler (R)")
        self.rb_select = pya.QRadioButton("Selected (2)")
        self.rb_markers = pya.QRadioButton("Markers (1000/1001)")
        for rb in (self.rb_labels, self.rb_ruler, self.rb_select, self.rb_markers):
            rb.toggled.connect(self._on_mode_toggled)
        mode_grid.addWidget(self.rb_labels, 0, 0)
        mode_grid.addWidget(self.rb_ruler, 0, 1)
        mode_grid.addWidget(self.rb_select, 1, 0)
        mode_grid.addWidget(self.rb_markers, 1, 1)

        btn_refresh = pya.QPushButton("Refresh")
        btn_refresh.setToolTip("Auto-refreshes when you draw/move rulers or change selection; click to force refresh.")
        btn_refresh.clicked.connect(self._force_refresh_view)
        self._btn_refresh = btn_refresh
        mode_grid.addWidget(btn_refresh, 0, 2, 2, 1)
        mode_grid.setColumnStretch(0, 1)
        mode_grid.setColumnStretch(1, 1)
        term_lay.addLayout(mode_grid)

        # Pin labels picker
        self.pin_widget = pya.QWidget(term_box)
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
        btn_swap_pins = pya.QPushButton("Swap")
        btn_swap_pins.clicked.connect(self._swap_pins)
        self._btn_swap_pins = btn_swap_pins
        pin_grid.addWidget(btn_swap_pins, 0, 2, 2, 1)
        pin_grid.setColumnStretch(1, 1)
        term_lay.addWidget(self.pin_widget)

        # Ruler picker
        self.ruler_widget = pya.QWidget(term_box)
        ruler_row = pya.QHBoxLayout(self.ruler_widget)
        ruler_row.setContentsMargins(0, 4, 0, 0)
        ruler_row.addWidget(pya.QLabel("Ruler:"))
        self.ruler_combo = pya.QComboBox()
        self.ruler_combo.currentIndexChanged.connect(self._update_detected_terminal_layers)
        ruler_row.addWidget(self.ruler_combo, 1)
        btn_swap_ruler = pya.QPushButton("Swap A<->B")
        btn_swap_ruler.setToolTip("Reverse the active ruler's Start (A) and End (B) probe points.")
        btn_swap_ruler.clicked.connect(self._swap_ruler_endpoints)
        self._btn_swap_ruler = btn_swap_ruler
        ruler_row.addWidget(btn_swap_ruler)
        term_lay.addWidget(self.ruler_widget)

        # Selection summary
        self.sel_label = pya.QLabel("")
        self.sel_label.setWordWrap(True)
        term_lay.addWidget(self.sel_label)

        # Live detected layers banner
        self.probe_layers_label = pya.QLabel("")
        self.probe_layers_label.setWordWrap(True)
        self.probe_layers_label.setStyleSheet("color: #1f4e79; background: #eef4fa; padding: 6px 8px; border-radius: 4px;")
        term_lay.addWidget(self.probe_layers_label)

        # Start / End layer selectors
        lay_grid = pya.QGridLayout()
        lay_grid.addWidget(pya.QLabel("Start Layer (A):"), 0, 0)
        self.layer_a_combo = pya.QComboBox()
        self.layer_a_combo.currentIndexChanged.connect(self._sync_run_ready)
        lay_grid.addWidget(self.layer_a_combo, 0, 1)

        lay_grid.addWidget(pya.QLabel("End Layer (B):"), 1, 0)
        self.layer_b_combo = pya.QComboBox()
        self.layer_b_combo.currentIndexChanged.connect(self._sync_run_ready)
        lay_grid.addWidget(self.layer_b_combo, 1, 1)
        lay_grid.setColumnStretch(1, 1)
        term_lay.addLayout(lay_grid)

        left_lay.addWidget(term_box)

        # --- Step 2: Transistor Channels ---
        chan_box = pya.QGroupBox("2. Transistor Channels", left_pane)
        self._chan_box = chan_box
        chan_lay = pya.QVBoxLayout(chan_box)
        self.chan_combo = pya.QComboBox()
        self.chan_combo.addItem("NMOS + PMOS On (Both)", "both")
        self.chan_combo.addItem("NMOS On Only (Pull-Down)", "nmos")
        self.chan_combo.addItem("PMOS On Only (Pull-Up)", "pmos")
        self.chan_combo.addItem("Transistors Off (Metal & Vias Only)", "off")
        chan_lay.addWidget(self.chan_combo)
        left_lay.addWidget(chan_box)

        # Primary Extract Button
        self.run_btn = pya.QPushButton("Extract Resistance", left_pane)
        self.run_btn.setStyleSheet(
            "QPushButton { background: #0969da; color: white; font-size: 13px; font-weight: bold; padding: 10px 16px; border-radius: 5px; }"
            "QPushButton:hover { background: #0858b9; }"
            "QPushButton:disabled { background: #94a3b8; color: #f1f5f9; }"
        )
        self.run_btn.clicked.connect(self._run_extraction)
        left_lay.addWidget(self.run_btn)
        left_lay.addStretch(1)

        # ==================== RIGHT PANE: UNIFIED 3-TAB WORKSPACE =========
        res_box = pya.QGroupBox("Results, Current Check && SPICE Export", right_pane)
        self._res_box = res_box
        res_lay = pya.QVBoxLayout(res_box)

        # Drive Stimulus + Pin Baseline Bar
        drive_row = pya.QHBoxLayout()
        drive_row.addWidget(pya.QLabel("Test Stimulus:"))
        self.drive_mode_combo = pya.QComboBox()
        self.drive_mode_combo.addItem("Test Current (mA)", "current")
        self.drive_mode_combo.addItem("Test Voltage dV (V)", "voltage")
        self.drive_mode_combo.setToolTip("Sets current/voltage scale for power, current density, and DC current limit checks.")
        self.drive_mode_combo.currentIndexChanged.connect(self._refresh_result_display)
        drive_row.addWidget(self.drive_mode_combo)

        self.drive_val_spin = pya.QDoubleSpinBox()
        self.drive_val_spin.setRange(0.001, 100000.0)
        self.drive_val_spin.setSingleStep(0.5)
        self.drive_val_spin.setDecimals(3)
        self.drive_val_spin.setValue(1.000)
        self.drive_val_spin.valueChanged.connect(self._refresh_result_display)
        drive_row.addWidget(self.drive_val_spin)

        drive_row.addStretch(1)
        self.btn_pin_base = pya.QPushButton("Pin as Baseline")
        self.btn_pin_base.setEnabled(False)
        self.btn_pin_base.setToolTip("Save current extraction as Baseline to see % change after layout edits.")
        self.btn_pin_base.clicked.connect(self._pin_baseline)
        drive_row.addWidget(self.btn_pin_base)

        self.btn_clr_base = pya.QPushButton("Clear Baseline")
        self.btn_clr_base.setEnabled(False)
        self.btn_clr_base.clicked.connect(self._clear_baseline)
        drive_row.addWidget(self.btn_clr_base)
        res_lay.addLayout(drive_row)

        # 4 Scannable KPI Cards
        kpi_row = pya.QHBoxLayout()
        self.card_total, self.kpi_total_v, self.kpi_total_s = _make_kpi_card("TOTAL RESISTANCE")
        self.card_para, self.kpi_para_v, self.kpi_para_s = _make_kpi_card("PARASITIC R (METAL & VIAS)")
        self.card_peakj, self.kpi_peakj_v, self.kpi_peakj_s = _make_kpi_card("PEAK METAL CURRENT")
        self.card_via, self.kpi_via_v, self.kpi_via_s = _make_kpi_card("PEAK VIA CURRENT")
        self.card_peakj.setToolTip(_EM_TOOLTIP)
        self.card_via.setToolTip(_EM_TOOLTIP)
        for c in (self.card_total, self.card_para, self.card_peakj, self.card_via):
            kpi_row.addWidget(c, 1)
        res_lay.addLayout(kpi_row)

        self.meta_label = pya.QLabel("Pick Start & End probes on the left and click 'Extract Resistance', or open the SPICE tab.")
        self.meta_label.setStyleSheet("color: #555;")
        res_lay.addWidget(self.meta_label)

        # 3-Tab Analysis & Export Area
        self.results_tabs = pya.QTabWidget(self)

        # ---- Tab 0: 1. Resistance Breakdown ----
        tab_break = pya.QWidget(self.results_tabs)
        self._tab_break = tab_break
        tb_lay = pya.QVBoxLayout(tab_break)
        tb_lay.setContentsMargins(6, 6, 6, 6)

        self.table = pya.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels([
            "Layer / Element", "Resistance (ohm)", "Share (%)", "Power (mW)", "Peak Current", "Current Limit (DC)"
        ])
        try:
            self.table.setEditTriggers(pya.QAbstractItemView.NoEditTriggers)
            self.table.setAlternatingRowColors(True)
            h_item = self.table.horizontalHeaderItem(5)
            if h_item is not None:
                h_item.setToolTip(_EM_TOOLTIP)
        except Exception:
            pass
        hdr = _qprop(self.table.horizontalHeader)
        hdr.setStretchLastSection(True)
        self.table.setColumnWidth(0, 125)
        self.table.setColumnWidth(1, 110)
        self.table.setColumnWidth(2, 62)
        self.table.setColumnWidth(3, 74)
        self.table.setColumnWidth(4, 140)
        tb_lay.addWidget(self.table, 1)

        self.notes_label = pya.QLabel("")
        self.notes_label.setWordWrap(True)
        self.notes_label.setStyleSheet("color: #8a4b00; background: #fffbeb; padding: 5px 8px; border-radius: 3px;")
        self.notes_label.setVisible(False)
        tb_lay.addWidget(self.notes_label)

        tb_btns = pya.QHBoxLayout()
        self.btn_overlay = pya.QPushButton("Overlay Heatmap on Layout", tab_break)
        self.btn_overlay.setCheckable(True)
        self.btn_overlay.setEnabled(False)
        self.btn_overlay.setToolTip("Paint current-density or voltage heatmap directly onto KLayout's GDS canvas (no DRC needed).")
        self.btn_overlay.toggled.connect(self._on_overlay_toggled)
        tb_btns.addWidget(self.btn_overlay)

        self.btn_rdb = pya.QPushButton("Marker Browser (RDB)", tab_break)
        self.btn_rdb.setEnabled(False)
        self.btn_rdb.setToolTip("Optional: open clickable hotspot list in KLayout's Marker Browser (shares window with DRC).")
        self.btn_rdb.clicked.connect(self._show_hotspots_on_layout)
        tb_btns.addWidget(self.btn_rdb)

        tb_btns.addStretch(1)
        self.btn_copy = pya.QPushButton("Copy Report")
        self.btn_copy.setEnabled(False)
        self.btn_copy.clicked.connect(self._copy_report)
        tb_btns.addWidget(self.btn_copy)

        self.btn_csv = pya.QPushButton("Export CSV / JSON...")
        self.btn_csv.setEnabled(False)
        self.btn_csv.clicked.connect(self._export_report)
        tb_btns.addWidget(self.btn_csv)
        tb_lay.addLayout(tb_btns)

        self.results_tabs.addTab(tab_break, "1. Resistance Breakdown")

        # ---- Tab 1: 2. Voltage & Current Map ----
        tab_map = pya.QWidget(self.results_tabs)
        self._tab_map = tab_map
        tm_lay = pya.QVBoxLayout(tab_map)
        tm_lay.setContentsMargins(6, 6, 6, 6)

        map_bar = pya.QHBoxLayout()
        map_bar.addWidget(pya.QLabel("Layer:"))
        self.map_layer_combo = pya.QComboBox()
        self.map_layer_combo.currentIndexChanged.connect(self._on_map_controls_changed)
        map_bar.addWidget(self.map_layer_combo, 1)

        map_bar.addWidget(pya.QLabel("Metric:"))
        self.map_metric_combo = pya.QComboBox()
        self.map_metric_combo.addItem("Sheet Current Density (mA/um)", "sheet_j")
        self.map_metric_combo.addItem("Volume Current Density (mA/um^2)", "vol_j")
        self.map_metric_combo.addItem("Voltage V(x, y)", "voltage")
        self.map_metric_combo.addItem("Joule Power Density (log10)", "power")
        self.map_metric_combo.currentIndexChanged.connect(self._on_map_controls_changed)
        map_bar.addWidget(self.map_metric_combo)

        self.map_arrows_chk = pya.QCheckBox("Flow Arrows")
        self.map_arrows_chk.setChecked(True)
        self.map_arrows_chk.toggled.connect(self._on_map_controls_changed)
        map_bar.addWidget(self.map_arrows_chk)

        self.chk_canvas_overlay = pya.QCheckBox("Overlay on Canvas", tab_map)
        self.chk_canvas_overlay.setEnabled(False)
        self.chk_canvas_overlay.setToolTip("Show selected Layer & Metric heatmap directly on top of the GDS layout in KLayout.")
        self.chk_canvas_overlay.toggled.connect(self._on_overlay_toggled)
        map_bar.addWidget(self.chk_canvas_overlay)

        self.btn_save_map = pya.QPushButton("Save PNG...")
        self.btn_save_map.setEnabled(False)
        self.btn_save_map.clicked.connect(self._save_embedded_map)
        map_bar.addWidget(self.btn_save_map)

        self.btn_plot = pya.QPushButton("Pop Out Window...")
        self.btn_plot.setEnabled(False)
        self.btn_plot.clicked.connect(self._show_hotspot_map)
        map_bar.addWidget(self.btn_plot)
        tm_lay.addLayout(map_bar)

        self.map_img_label = pya.QLabel("Run an extraction to view the 2D Voltage && Current map.")
        self.map_img_label.setAlignment(pya.Qt.AlignCenter)
        self.map_img_label.setMinimumHeight(320)
        tm_lay.addWidget(self.map_img_label, 1)
        self.results_tabs.addTab(tab_map, "2. Voltage && Current Map")

        # ---- Tab 2: 3. SPICE Netlist ----
        tab_spice = pya.QWidget(self.results_tabs)
        self._tab_spice = tab_spice
        sp_lay = pya.QVBoxLayout(tab_spice)
        sp_lay.setContentsMargins(6, 6, 6, 6)
        sp_lay.setSpacing(6)

        sp_top = pya.QHBoxLayout()
        sp_top.addWidget(pya.QLabel("Subcircuit:"))
        self.sp_subckt_edit = pya.QLineEdit("extracted_cell", tab_spice)
        sp_top.addWidget(self.sp_subckt_edit, 1)

        sp_top.addWidget(pya.QLabel("Ports:"))
        self.sp_port_src_combo = pya.QComboBox(tab_spice)
        self.sp_port_src_combo.addItem("All Pin Labels (0)", "pins")
        self.sp_port_src_combo.addItem("Current Start (A) && End (B) Probes", "probes")
        sp_top.addWidget(self.sp_port_src_combo, 1)

        sp_top.addWidget(pya.QLabel("Pruning:"))
        self.sp_prune_combo = pya.QComboBox(tab_spice)
        self.sp_prune_combo.addItem("Standard (1e-6)", 1e-6)
        self.sp_prune_combo.addItem("Exact (1e-7)", 1e-7)
        self.sp_prune_combo.addItem("Compact (1e-4)", 1e-4)
        sp_top.addWidget(self.sp_prune_combo)
        sp_lay.addLayout(sp_top)

        sp_mode_box = pya.QWidget(tab_spice)
        self._sp_mode_box = sp_mode_box
        sp_mode_row = pya.QHBoxLayout(sp_mode_box)
        sp_mode_row.setContentsMargins(0, 2, 0, 2)
        self.rb_sp_passive = pya.QRadioButton("Passive Interconnect Only (Resistors)", sp_mode_box)
        self.rb_sp_mosfets = pya.QRadioButton("Full Circuit with MOSFETs (W/L + Resistors)", sp_mode_box)
        self.rb_sp_passive.setChecked(True)
        self.rb_sp_passive.toggled.connect(self._on_spice_mode_toggled)
        self.rb_sp_mosfets.toggled.connect(self._on_spice_mode_toggled)
        sp_mode_row.addWidget(self.rb_sp_passive)
        sp_mode_row.addWidget(self.rb_sp_mosfets)
        sp_mode_row.addStretch(1)
        sp_lay.addWidget(sp_mode_box)

        sp_mos_box = pya.QGroupBox("MOSFET Options (Full Circuit)", tab_spice)
        self._sp_mos_box = sp_mos_box
        sm_grid = pya.QGridLayout(sp_mos_box)
        sm_grid.setSpacing(5)
        sm_grid.addWidget(pya.QLabel("NMOS Model:"), 0, 0)
        self.sp_nmos_model = pya.QLineEdit("nfet_03v3", sp_mos_box)
        sm_grid.addWidget(self.sp_nmos_model, 0, 1)
        sm_grid.addWidget(pya.QLabel("NMOS Bulk:"), 0, 2)
        self.sp_nmos_bulk = pya.QLineEdit("VSS", sp_mos_box)
        sm_grid.addWidget(self.sp_nmos_bulk, 0, 3)

        sm_grid.addWidget(pya.QLabel("PMOS Model:"), 1, 0)
        self.sp_pmos_model = pya.QLineEdit("pfet_03v3", sp_mos_box)
        sm_grid.addWidget(self.sp_pmos_model, 1, 1)
        sm_grid.addWidget(pya.QLabel("PMOS Bulk:"), 1, 2)
        self.sp_pmos_bulk = pya.QLineEdit("VDD", sp_mos_box)
        sm_grid.addWidget(self.sp_pmos_bulk, 1, 3)

        self.sp_chk_nrs_zero = pya.QCheckBox("Force nrs=0 nrd=0 (prevent double-counting diffusion resistance)", sp_mos_box)
        self.sp_chk_nrs_zero.setChecked(True)
        sm_grid.addWidget(self.sp_chk_nrs_zero, 2, 0, 1, 4)
        sp_mos_box.setVisible(False)
        sp_lay.addWidget(sp_mos_box)

        sp_btn_row = pya.QHBoxLayout()
        self.btn_sp_gen = pya.QPushButton("Generate SPICE Netlist", tab_spice)
        self.btn_sp_gen.setStyleSheet(
            "QPushButton { background: #0969da; color: white; font-weight: bold; padding: 6px 12px; border-radius: 4px; }"
            "QPushButton:hover { background: #0858b9; }"
            "QPushButton:disabled { background: #94a3b8; color: #f1f5f9; }"
        )
        self.btn_sp_gen.clicked.connect(self._generate_spice)
        sp_btn_row.addWidget(self.btn_sp_gen)

        self.btn_sp_copy = pya.QPushButton("Copy SPICE", tab_spice)
        self.btn_sp_copy.setEnabled(False)
        self.btn_sp_copy.clicked.connect(self._copy_spice)
        sp_btn_row.addWidget(self.btn_sp_copy)

        self.btn_sp_save = pya.QPushButton("Save .spice...", tab_spice)
        self.btn_sp_save.setEnabled(False)
        self.btn_sp_save.clicked.connect(self._save_spice)
        sp_btn_row.addWidget(self.btn_sp_save)
        sp_btn_row.addStretch(1)
        sp_lay.addLayout(sp_btn_row)

        self.sp_status_label = pya.QLabel("Choose Passive or Full Circuit with MOSFETs and click 'Generate SPICE Netlist'.", tab_spice)
        self.sp_status_label.setWordWrap(True)
        self.sp_status_label.setStyleSheet("color: #1f4e79; background: #eef4fa; padding: 5px 8px; border-radius: 3px;")
        sp_lay.addWidget(self.sp_status_label)

        self.sp_preview_edit = pya.QTextEdit(tab_spice)
        self.sp_preview_edit.setReadOnly(True)
        try:
            self.sp_preview_edit.setFontFamily("Consolas")
        except Exception:
            pass
        sp_lay.addWidget(self.sp_preview_edit, 1)

        self.results_tabs.addTab(tab_spice, "3. SPICE Netlist")
        self.results_tabs.currentChanged.connect(self._on_tab_changed)
        res_lay.addWidget(self.results_tabs, 1)

        right_lay.addWidget(res_box, 1)

        # ---- Window Footer Bar (Guaranteed Working Close Button) ----
        footer = pya.QHBoxLayout()
        footer.addStretch(1)
        self.btn_close = pya.QPushButton("Close", self)
        self.btn_close.clicked.connect(self._close_dialog)
        footer.addWidget(self.btn_close)
        root.addLayout(footer)

    # ---------------- Collapsible Settings & Prefs -----------------------
    def _close_dialog(self):
        self.close()

    def _toggle_advanced_settings(self, checked):
        is_open = bool(checked)
        self._adv_box.setVisible(is_open)
        self.btn_toggle_settings.setText("Settings ▴" if is_open else "Settings ▾")

    def _update_settings_summary(self):
        tname = self._current_tech().get("name", "GF180MCU")
        preset = _qprop(self.mesh_preset_combo.currentText)
        self.settings_summary_lbl.setText("Tech: %s  |  Mesh: %s" % (tname, preset))

    def _collect_prefs(self):
        return {
            "version": _PREFS_VERSION,
            "tech_name": self._current_tech().get("name"),
            "channel_mode": self.chan_combo.itemData(_qprop(self.chan_combo.currentIndex)),
            "mesh_size": float(_qprop(self.mesh_spin.value)),
            "probe_size": float(_qprop(self.probe_spin.value)),
            "drive_mode": self.drive_mode_combo.itemData(_qprop(self.drive_mode_combo.currentIndex)),
            "drive_value": float(_qprop(self.drive_val_spin.value)),
        }

    def _apply_saved_prefs(self):
        prefs = _load_prefs()
        if not prefs:
            return
        try:
            tname = prefs.get("tech_name")
            if tname:
                for idx, (_, _, data) in enumerate(self.tech_entries):
                    if data.get("name") == tname:
                        self.tech_combo.blockSignals(True)
                        self.tech_combo.setCurrentIndex(idx)
                        self.tech_combo.blockSignals(False)
                        break
            if prefs.get("channel_mode"):
                _combo_select_data(self.chan_combo, prefs["channel_mode"])
            if prefs.get("mesh_size"):
                self.mesh_spin.setValue(float(prefs["mesh_size"]))
            if prefs.get("probe_size"):
                self.probe_spin.setValue(float(prefs["probe_size"]))
            if prefs.get("drive_mode"):
                _combo_select_data(self.drive_mode_combo, prefs["drive_mode"])
            if prefs.get("drive_value"):
                self.drive_val_spin.setValue(float(prefs["drive_value"]))
        except Exception:
            pass

    def _sync_spice_tech_defaults(self):
        spice_cfg = self._current_tech().get("spice", {})
        self.sp_nmos_model.setText(str(spice_cfg.get("nmos_model", "nfet_03v3")))
        self.sp_pmos_model.setText(str(spice_cfg.get("pmos_model", "pfet_03v3")))
        self.sp_nmos_bulk.setText(str(spice_cfg.get("nmos_bulk", "VSS")))
        self.sp_pmos_bulk.setText(str(spice_cfg.get("pmos_bulk", "VDD")))
        self.sp_chk_nrs_zero.setChecked(bool(spice_cfg.get("nrs_nrd_zero", True)))

    def _hook_view_events(self, view):
        self._unhook_view_events()
        if view is None:
            return
        for attr in self._VIEW_EVENTS:
            try:
                sig = getattr(view, attr, None)
                if sig is not None and hasattr(sig, "connect"):
                    sig.connect(self._on_view_changed)
            except Exception:
                pass
        self._hooked_view = view

    def _unhook_view_events(self):
        view = self._hooked_view
        if view is None:
            return
        for attr in self._VIEW_EVENTS:
            try:
                sig = getattr(view, attr, None)
                if sig is not None and hasattr(sig, "disconnect"):
                    sig.disconnect(self._on_view_changed)
            except Exception:
                pass
        self._hooked_view = None

    def _force_refresh_view(self):
        self._refresh_from_view(auto_pick_mode=False)

    def _on_view_changed(self, *args):
        if self._refreshing:
            return
        try:
            view = pya.LayoutView.current()
            if view is None:
                return
            cv = view.active_cellview()
            if cv is None or not cv.is_valid():
                return
            self._refresh_from_view(auto_pick_mode=False)
        except Exception:
            pass

    def closeEvent(self, event):
        try:
            view = pya.LayoutView.current()
            clear_canvas_overlay(view, self._canvas_img_id)
            self._canvas_img_id = None
        except Exception:
            pass
        _save_prefs(self._collect_prefs())
        self._unhook_view_events()
        try:
            super().closeEvent(event)
        except Exception:
            pass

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

    def _on_mesh_preset_changed(self):
        val = self.mesh_preset_combo.itemData(_qprop(self.mesh_preset_combo.currentIndex))
        if val is not None:
            self.mesh_spin.blockSignals(True)
            self.mesh_spin.setValue(float(val))
            self.mesh_spin.blockSignals(False)
        self._update_settings_summary()

    def _on_mesh_spin_changed(self):
        cur = float(_qprop(self.mesh_spin.value))
        self.mesh_preset_combo.blockSignals(True)
        matched = False
        for i, (_, pval) in enumerate(_MESH_PRESETS):
            if pval is not None and abs(cur - pval) < 1e-4:
                self.mesh_preset_combo.setCurrentIndex(i)
                matched = True
                break
        if not matched:
            self.mesh_preset_combo.setCurrentIndex(len(_MESH_PRESETS) - 1)
        self.mesh_preset_combo.blockSignals(False)
        self._update_settings_summary()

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
        self._sync_spice_tech_defaults()
        self._update_settings_summary()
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
                "and optional thickness_um / em_limit_ma_per_um from your PDK DRM."
                % (os.path.basename(dest), len(data["layers"]), len(data["label_layers"])),
                pya.MessageBox.Ok,
            )
        except Exception as e:
            pya.MessageBox.warning("Generate Tech Failed", str(e), pya.MessageBox.Ok)

    def _refresh_from_view(self, auto_pick_mode=False):
        if self._refreshing:
            return
        self._refreshing = True
        try:
            try:
                view, cv = self._active_view_cv()
                layout, top = cv.layout(), cv.cell
                if view != self._hooked_view:
                    self._hook_view_events(view)
            except Exception as e:
                self._cached_cond_regs = {}
                self._cached_priority = []
                self.probe_layers_label.setText(str(e))
                self._populate_layer_combos([], [], None, None)
                self.run_btn.setEnabled(False)
                self.btn_sp_gen.setEnabled(False)
                return

            self.btn_sp_gen.setEnabled(True)
            cname = top.name or "extracted_cell"
            if cname != self._last_cell_name:
                self.sp_subckt_edit.setText(cname)
                self._last_cell_name = cname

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

            # Sync SPICE port source dropdown pin count
            self.sp_port_src_combo.setItemText(0, "All Pin Labels (%d)" % len(self.pins))
            if auto_pick_mode:
                self.sp_port_src_combo.setCurrentIndex(0 if len(self.pins) >= 2 else 1)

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
                    "Selected: %d shape(s). Shift-click 2 shapes or labels in KLayout."
                    % len(self.selected)
                )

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
        finally:
            self._refreshing = False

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
        """Return (term_a_reg, term_b_reg, default_a_cond, default_b_cond, hint_if_unready)."""
        try:
            _, cv = self._active_view_cv()
            layout, top = cv.layout(), cv.cell
            dbu = layout.dbu
        except Exception as e:
            return None, None, None, None, str(e)

        probe_um = float(_qprop(self.probe_spin.value))
        tech = self._current_tech()

        if _qprop(self.rb_labels.isChecked):
            if len(self.pins) < 2:
                return None, None, None, None, "No pin labels found on label layers — switch to Ruler or Selected."
            ia = _qprop(self.pin_a_combo.currentIndex)
            ib = _qprop(self.pin_b_combo.currentIndex)
            if ia < 0 or ib < 0 or ia >= len(self.pins) or ib >= len(self.pins):
                return None, None, None, None, "Pick Start Pin (A) and End Pin (B)."
            if ia == ib:
                return None, None, None, None, "Start Pin (A) and End Pin (B) are identical — pick two different pins."
            pa, pb = self.pins[ia], self.pins[ib]
            return (
                make_point_probe_region(pa.x_um, pa.y_um, probe_um, dbu),
                make_point_probe_region(pb.x_um, pb.y_um, probe_um, dbu),
                pa.conductor,
                pb.conductor,
                "",
            )

        if _qprop(self.rb_ruler.isChecked):
            if not self.rulers:
                return None, None, None, None, "Press 'R' in KLayout and drag a ruler from Start (A) to End (B)."
            idx = min(max(_qprop(self.ruler_combo.currentIndex), 0), len(self.rulers) - 1)
            r = self.rulers[idx]
            return (
                make_point_probe_region(r.x1_um, r.y1_um, probe_um, dbu),
                make_point_probe_region(r.x2_um, r.y2_um, probe_um, dbu),
                None,
                None,
                "",
            )

        if _qprop(self.rb_select.isChecked):
            if len(self.selected) != 2:
                return None, None, None, None, "Shift-click 2 shapes or labels in KLayout (%d selected)." % len(self.selected)
            return (
                self.selected[0].region,
                self.selected[1].region,
                self.selected[0].conductor,
                self.selected[1].conductor,
                "",
            )

        tcfg = tech.get("terminals", {})
        ra = get_region(layout, top, tcfg.get("term_a", [1000, 0]), merged=True)
        rb = get_region(layout, top, tcfg.get("term_b", [1001, 0]), merged=True)
        if ra.is_empty() or rb.is_empty():
            ld_a = tcfg.get("term_a", [1000, 0])
            ld_b = tcfg.get("term_b", [1001, 0])
            return None, None, None, None, "Draw boxes on %d/%d (A) and %d/%d (B), or switch to Ruler." % (
                ld_a[0], ld_a[1], ld_b[0], ld_b[1]
            )
        return ra, rb, None, None, ""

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

    def _sync_run_ready(self):
        ta_reg, tb_reg, _, _, _ = self._current_probe_regions()
        if ta_reg is None or tb_reg is None or not self._cached_cond_regs:
            self.run_btn.setEnabled(False)
            return
        hits_a = detect_conductors_at_region(ta_reg, self._cached_cond_regs, self._cached_priority)
        hits_b = detect_conductors_at_region(tb_reg, self._cached_cond_regs, self._cached_priority)
        exp_a = self.layer_a_combo.itemData(_qprop(self.layer_a_combo.currentIndex))
        exp_b = self.layer_b_combo.itemData(_qprop(self.layer_b_combo.currentIndex))
        ok_a = (exp_a in hits_a) if exp_a else bool(hits_a)
        ok_b = (exp_b in hits_b) if exp_b else bool(hits_b)
        self.run_btn.setEnabled(ok_a and ok_b)

    def _update_detected_terminal_layers(self):
        ta_reg, tb_reg, def_a, def_b, unready_hint = self._current_probe_regions()
        if ta_reg is None or tb_reg is None or not self._cached_cond_regs:
            self._populate_layer_combos([], [], def_a, def_b)
            msg = unready_hint or "No conducting layers found for active technology."
            self.probe_layers_label.setText(msg)
            self.probe_layers_label.setStyleSheet("color: #666; background: #f4f4f4; padding: 5px 7px; border-radius: 3px;")
            self.run_btn.setEnabled(False)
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
            self.probe_layers_label.setStyleSheet("color: #9b1c1c; background: #fde8e8; padding: 5px 7px; border-radius: 3px;")
        else:
            self.probe_layers_label.setStyleSheet("color: #1f4e79; background: #eef4fa; padding: 5px 7px; border-radius: 3px;")
        self._sync_run_ready()

    # ---------------- Baseline & Run Extraction --------------------------
    def _pin_baseline(self):
        if self.last_result is None:
            return
        self.baseline_result = self.last_result
        self.btn_clr_base.setEnabled(True)
        self._refresh_result_display()

    def _clear_baseline(self):
        self.baseline_result = None
        self.btn_clr_base.setEnabled(False)
        self._refresh_result_display()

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
                    raise RuntimeError("No KLayout ruler found. Press 'R' in KLayout, draw a ruler from A to B, and click Refresh.")
                idx = min(max(_qprop(self.ruler_combo.currentIndex), 0), len(self.rulers) - 1)
                r = self.rulers[idx]
                term_a_reg = make_point_probe_region(r.x1_um, r.y1_um, probe_um, dbu)
                term_b_reg = make_point_probe_region(r.x2_um, r.y2_um, probe_um, dbu)

            elif _qprop(self.rb_select.isChecked):
                self.selected = extract_selected_shapes(view, tech, probe_um)
                if len(self.selected) != 2:
                    raise RuntimeError("Please Shift-click 2 shapes or labels in KLayout (%d selected)." % len(self.selected))
                term_a_reg = self.selected[0].region
                term_b_reg = self.selected[1].region
                attach_a = explicit_a or self.selected[0].conductor
                attach_b = explicit_b or self.selected[1].conductor

            chan_mode = self.chan_combo.itemData(_qprop(self.chan_combo.currentIndex))
            mesh_sz = float(_qprop(self.mesh_spin.value))

            _save_prefs(self._collect_prefs())
            self.meta_label.setText("Solving 2.5D FEM...")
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
            if _qprop(self.results_tabs.currentIndex) == 2:
                self.results_tabs.setCurrentIndex(0)

        except Exception as e:
            self.kpi_total_v.setText("Error")
            self.kpi_total_s.setText(" ")
            self.meta_label.setText("Error: %s" % e)
            self.notes_label.setText("")
            self.notes_label.setVisible(False)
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

    def _populate_map_layers(self, res):
        prev_layer = self.map_layer_combo.itemData(_qprop(self.map_layer_combo.currentIndex))
        plot_layers = _ordered_plot_layers(res)
        self.map_layer_combo.blockSignals(True)
        self.map_layer_combo.clear()
        for lname in plot_layers:
            r_l = res.breakdown.get(lname, 0.0)
            self.map_layer_combo.addItem(
                "%s  (%.4g ohm, %.1f%%)" % (lname, r_l, 100.0 * r_l / res.r_total),
                lname,
            )
        if prev_layer and _combo_select_data(self.map_layer_combo, prev_layer):
            pass
        elif plot_layers:
            self.map_layer_combo.setCurrentIndex(0)
        self.map_layer_combo.blockSignals(False)

    def _on_tab_changed(self, idx):
        if idx == 1 and self.last_result is not None:
            self._update_embedded_map()

    def _on_map_controls_changed(self):
        self._update_embedded_map()
        if self._canvas_overlay_active:
            self._sync_canvas_overlay()

    def _on_overlay_toggled(self, checked):
        active = bool(checked)
        self._canvas_overlay_active = active
        for w in (self.btn_overlay, self.chk_canvas_overlay):
            w.blockSignals(True)
            w.setChecked(active)
            w.blockSignals(False)
        self.btn_overlay.setText("Hide Canvas Heatmap" if active else "Overlay Heatmap on Layout")
        self._sync_canvas_overlay()

    def _sync_canvas_overlay(self):
        try:
            view, _ = self._active_view_cv()
        except Exception:
            return
        if not self._canvas_overlay_active or self.last_result is None:
            clear_canvas_overlay(view, self._canvas_img_id)
            self._canvas_img_id = None
            return
        idx = _qprop(self.map_layer_combo.currentIndex)
        if idx < 0:
            return
        lname = self.map_layer_combo.itemData(idx)
        metric = self.map_metric_combo.itemData(_qprop(self.map_metric_combo.currentIndex)) or "sheet_j"
        arrows = bool(_qprop(self.map_arrows_chk.isChecked))
        drv = self._current_drive_kwargs()
        try:
            self._canvas_img_id = show_canvas_overlay(
                view,
                self.last_result,
                lname,
                prev_img_id=self._canvas_img_id,
                metric=metric,
                drive_voltage_v=drv["drive_voltage_v"],
                drive_current_ma=drv["drive_current_ma"],
                show_arrows=arrows,
            )
            self.notes_label.setText(
                "Showing '%s' (%s) heatmap directly on KLayout canvas (zoom/pan freely; click 'Hide Canvas Heatmap' to clear)."
                % (lname, metric)
            )
            self.notes_label.setVisible(True)
        except Exception as e:
            self.notes_label.setText("Canvas overlay error: %s" % e)
            self.notes_label.setVisible(True)

    def _update_embedded_map(self):
        if self.last_result is None:
            return
        if _qprop(self.results_tabs.currentIndex) != 1:
            return
        idx = _qprop(self.map_layer_combo.currentIndex)
        if idx < 0:
            self.map_img_label.setText("No meshed conductor layers available to plot.")
            return
        lname = self.map_layer_combo.itemData(idx)
        metric = self.map_metric_combo.itemData(_qprop(self.map_metric_combo.currentIndex)) or "sheet_j"
        arrows = bool(_qprop(self.map_arrows_chk.isChecked))
        drv = self._current_drive_kwargs()
        try:
            render_hotspot_png(
                self.last_result, lname, self._embedded_map_png,
                metric=metric,
                drive_voltage_v=drv["drive_voltage_v"],
                drive_current_ma=drv["drive_current_ma"],
                show_arrows=arrows,
            )
            pix = pya.QPixmap(self._embedded_map_png)
            w = max(620, _qprop(self.map_img_label.width) - 12)
            h = max(320, _qprop(self.map_img_label.height) - 12)
            self.map_img_label.setPixmap(pix.scaled(w, h, pya.Qt.KeepAspectRatio, pya.Qt.SmoothTransformation))
        except Exception as e:
            self.map_img_label.setText("Plot error: %s" % e)

    def _save_embedded_map(self):
        if not os.path.isfile(self._embedded_map_png):
            return
        dest = pya.QFileDialog.getSaveFileName(self, "Save Map", "series_r_current_density.png", "PNG Images (*.png)")
        if isinstance(dest, tuple):
            dest = dest[0]
        if dest:
            with open(self._embedded_map_png, "rb") as src, open(dest, "wb") as dst:
                dst.write(src.read())

    @staticmethod
    def _delta_str(cur, base):
        if base is None or base <= 0.0:
            return ""
        pct = 100.0 * (cur - base) / base
        if abs(pct) < 0.05:
            return " (0.0%)"
        return " (%+.1f%%)" % pct

    @staticmethod
    def _style_limit_cell(item, status, pct, limit_val, unit_str):
        if status == "OK":
            item.setText("Safe (%.0f%% of %.3g %s)" % (pct, limit_val, unit_str))
            item.setBackground(pya.QBrush(pya.QColor("#e8f5e9")))
            item.setForeground(pya.QBrush(pya.QColor("#1b5e20")))
            item.setToolTip(_EM_TOOLTIP)
        elif status == "WARN":
            item.setText("Near limit (%.0f%% of %.3g %s)" % (pct, limit_val, unit_str))
            item.setBackground(pya.QBrush(pya.QColor("#fff8e1")))
            item.setForeground(pya.QBrush(pya.QColor("#8a4b00")))
            item.setToolTip(_EM_TOOLTIP)
        elif status == "FAIL":
            item.setText("Over limit (%.0f%% of %.3g %s)" % (pct, limit_val, unit_str))
            item.setBackground(pya.QBrush(pya.QColor("#fde8e8")))
            item.setForeground(pya.QBrush(pya.QColor("#9b1c1c")))
            item.setToolTip(_EM_TOOLTIP)
        else:
            item.setText("—")

    def _display_result(self, res, print_console=True):
        drv = self._current_drive_kwargs()
        v_drop, i_tot_ma, scale = res.drive_scale(**drv)
        p_tot_mw = v_drop * i_tot_ma
        i_a = i_tot_ma * 1e-3
        base = self.baseline_result

        # KPI 1: Total Resistance
        d_tot = self._delta_str(res.r_total, base.r_total if base else None)
        self.kpi_total_v.setText("%.4g ohm%s" % (res.r_total, d_tot))
        self.kpi_total_s.setText("%s -> %s" % (res.term_a_layer, res.term_b_layer))

        # KPI 2: Parasitic R (Metal & Vias)
        r_para = res.parasitic_r()
        if res.channel_layers:
            d_para = self._delta_str(r_para, base.parasitic_r() if base else None)
            self.kpi_para_v.setText("%.4g ohm%s" % (r_para, d_para))
            self.kpi_para_s.setText("%.1f%% of total" % (100.0 * r_para / res.r_total))
        else:
            self.kpi_para_v.setText("%.4g ohm" % r_para)
            self.kpi_para_s.setText("Transistors off")

        # KPI 3: Peak Metal Current
        wc = res.worst_conductor_j(scale)
        if wc:
            cname, k_val, j_val, c_stat, c_pct = wc
            self.kpi_peakj_v.setText("%.3g mA/um" % k_val)
            lim_entry = res.em_limits.get(cname)
            if lim_entry and c_pct is not None:
                sub = "%s · %.0f%% of %.3g limit" % (cname, c_pct, lim_entry[0])
            elif j_val is not None:
                sub = "%s (%.3g mA/um^2)" % (cname, j_val)
            else:
                sub = "%s" % cname
            self.kpi_peakj_s.setText(sub)
        else:
            self.kpi_peakj_v.setText("—")
            self.kpi_peakj_s.setText(" ")

        # KPI 4: Peak Via Current
        wv = res.worst_via_i(scale)
        if wv:
            vname, i_cut, v_stat, v_pct = wv
            self.kpi_via_v.setText("%.3g mA/cut" % i_cut)
            lim_entry = res.em_limits.get(vname)
            if lim_entry and v_pct is not None:
                sub = "%s · %.0f%% of %.3g limit" % (vname, v_pct, lim_entry[0])
            else:
                sub = "%s" % vname
            self.kpi_via_s.setText(sub)
        else:
            self.kpi_via_v.setText("None")
            self.kpi_via_s.setText("No vias on path")

        self.meta_label.setText(
            "Stimulus: %.3g mA, %.3g V, %.3g mW  |  Tech: %s  |  %d nodes, %d tris  |  %.3fs"
            % (i_tot_ma, v_drop, p_tot_mw, res.tech_name, res.n_nodes, res.n_tris, res.elapsed_s)
        )

        # 6-Column Read-Only Results Table
        items = sorted(res.breakdown.items(), key=lambda t: -t[1])
        self.table.setRowCount(len(items))
        for row, (cat, r_val) in enumerate(items):
            p_mw = (i_a * i_a * r_val) * 1000.0
            r_delta = self._delta_str(r_val, base.breakdown.get(cat) if base else None)
            j_str = "—"
            if cat in res.peak_sheet_j_1v_ma_um:
                k_peak = res.peak_sheet_j_1v_ma_um[cat] * scale
                t_um = res.layer_thickness_um.get(cat)
                if t_um:
                    j_str = "%.3g mA/um (%.3g/um^2)" % (k_peak, k_peak / t_um)
                else:
                    j_str = "%.3g mA/um" % k_peak
            elif cat in res.peak_via_i_1v_ma_cut:
                j_str = "%.3g mA/cut" % (res.peak_via_i_1v_ma_cut[cat] * scale)

            lim_val, em_pct, em_stat = res.em_utilization(cat, scale)
            unit_str = res.em_limits[cat][1] if cat in res.em_limits else ""

            self.table.setItem(row, 0, pya.QTableWidgetItem(cat))
            self.table.setItem(row, 1, pya.QTableWidgetItem("%.4g%s" % (r_val, r_delta)))
            self.table.setItem(row, 2, pya.QTableWidgetItem("%.1f %%" % (100.0 * r_val / res.r_total)))
            self.table.setItem(row, 3, pya.QTableWidgetItem("%.4g" % p_mw))
            self.table.setItem(row, 4, pya.QTableWidgetItem(j_str))
            em_item = pya.QTableWidgetItem("")
            self._style_limit_cell(em_item, em_stat, em_pct, lim_val, unit_str)
            self.table.setItem(row, 5, em_item)

        notes = list(res.warnings) + list(res.tips)
        for lg in res.logs:
            if lg.startswith("Note:"):
                notes.append(lg)
        notes_txt = "\n".join(notes)
        self.notes_label.setText(notes_txt)
        self.notes_label.setVisible(bool(notes_txt))

        self._populate_map_layers(res)
        has_layers = bool(_qprop(self.map_layer_combo.count))
        self.btn_save_map.setEnabled(has_layers)
        self.btn_overlay.setEnabled(has_layers)
        self.chk_canvas_overlay.setEnabled(has_layers)
        if _qprop(self.results_tabs.currentIndex) == 1:
            self._update_embedded_map()
        if self._canvas_overlay_active and has_layers:
            self._sync_canvas_overlay()

        self.btn_pin_base.setEnabled(True)
        self.btn_plot.setEnabled(True)
        self.btn_rdb.setEnabled(True)
        self.btn_copy.setEnabled(True)
        self.btn_csv.setEnabled(True)
        if print_console:
            print(res.format_report(**drv))

    def _show_hotspots_on_layout(self):
        if self.last_result is None:
            return
        try:
            view, cv = self._active_view_cv()
            self._rdb_index, counts = show_hotspots_in_view(
                view, cv, self.last_result,
                prev_rdb_idx=self._rdb_index,
                **self._current_drive_kwargs()
            )
            self.notes_label.setText(
                "Loaded %d hotspot markers into KLayout Marker Browser (%d over limit, %d near limit). Click any item to zoom."
                % (counts["total_items"], counts["em_fails"], counts["em_warns"])
            )
            self.notes_label.setVisible(True)
        except Exception as e:
            self.notes_label.setText("Marker Browser error: %s" % e)
            self.notes_label.setVisible(True)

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
            self.notes_label.setVisible(True)
        except Exception as e:
            self.notes_label.setText("Clipboard error: %s" % e)
            self.notes_label.setVisible(True)

    def _export_report(self):
        if self.last_result is None:
            return
        dest = pya.QFileDialog.getSaveFileName(
            self, "Export Resistance & Current Report", "series_r_report.csv",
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
        self.notes_label.setVisible(True)

    # ---------------- Integrated Tab 2: SPICE Netlist Export -------------
    def _on_spice_mode_toggled(self):
        self._sp_mos_box.setVisible(bool(_qprop(self.rb_sp_mosfets.isChecked)))

    def _generate_spice(self):
        try:
            _, cv = self._active_view_cv()
            layout, top = cv.layout(), cv.cell
            tech = self._current_tech()
            src = self.sp_port_src_combo.itemData(_qprop(self.sp_port_src_combo.currentIndex))
            probe_um = float(_qprop(self.probe_spin.value))

            ports = None
            if src == "probes":
                ta_reg, tb_reg, def_a, def_b, hint = self._current_probe_regions()
                if ta_reg is None or tb_reg is None:
                    raise RuntimeError(hint or "Start (A) / End (B) probes are not ready.")
                exp_a = self.layer_a_combo.itemData(_qprop(self.layer_a_combo.currentIndex))
                exp_b = self.layer_b_combo.itemData(_qprop(self.layer_b_combo.currentIndex))
                ports = [
                    SpicePort("PORT_A", ta_reg, exp_a or def_a),
                    SpicePort("PORT_B", tb_reg, exp_b or def_b),
                ]

            self.sp_status_label.setText("Running multi-port 2.5D FEM & Kron reduction...")
            self.sp_status_label.setStyleSheet("color: #1f4e79; background: #eef4fa; padding: 5px 8px; border-radius: 3px;")
            pya.QApplication.processEvents()

            res = extract_spice(
                layout,
                top,
                tech=tech,
                ports=ports,
                mesh_size=float(_qprop(self.mesh_spin.value)),
                include_mosfets=bool(_qprop(self.rb_sp_mosfets.isChecked)),
                nmos_model=str(_qprop(self.sp_nmos_model.text)).strip() or None,
                pmos_model=str(_qprop(self.sp_pmos_model.text)).strip() or None,
                nmos_bulk=str(_qprop(self.sp_nmos_bulk.text)).strip() or None,
                pmos_bulk=str(_qprop(self.sp_pmos_bulk.text)).strip() or None,
                nrs_nrd_zero=bool(_qprop(self.sp_chk_nrs_zero.isChecked)),
                prune_tol=float(self.sp_prune_combo.itemData(_qprop(self.sp_prune_combo.currentIndex))),
                subckt_name=str(_qprop(self.sp_subckt_edit.text)).strip() or top.name,
                probe_um=probe_um,
                log=print,
            )
            self._spice_res = res
            self.sp_preview_edit.setPlainText(res.netlist_text)
            self.btn_sp_copy.setEnabled(True)
            self.btn_sp_save.setEnabled(True)

            msg = ".subckt %s (%d ports): %d resistors, %d MOSFETs | %d tris | %.3fs" % (
                res.subckt_name, len(res.ports), len(res.resistors),
                len(res.mosfets), res.n_fem_tris, res.elapsed_s,
            )
            if res.warnings:
                msg += "\n" + "\n".join(res.warnings)
            self.sp_status_label.setText(msg)
            self.sp_status_label.setStyleSheet("color: #1b5e20; background: #e8f5e9; padding: 5px 8px; border-radius: 3px;")
        except Exception as e:
            self.sp_status_label.setText("Error: %s" % e)
            self.sp_status_label.setStyleSheet("color: #9b1c1c; background: #fde8e8; padding: 5px 8px; border-radius: 3px;")

    def _copy_spice(self):
        if self._spice_res is None:
            return
        try:
            pya.QApplication.clipboard().setText(self._spice_res.netlist_text)
            self.sp_status_label.setText(
                "Copied .subckt %s (%d lines) to clipboard."
                % (self._spice_res.subckt_name, len(self._spice_res.netlist_text.splitlines()))
            )
        except Exception as e:
            self.sp_status_label.setText("Clipboard error: %s" % e)

    def _save_spice(self):
        if self._spice_res is None:
            return
        default_name = "%s.spice" % self._spice_res.subckt_name
        dest = pya.QFileDialog.getSaveFileName(
            self, "Save SPICE Netlist", default_name,
            "SPICE Netlist (*.spice *.sp *.cir *.net);;All Files (*)"
        )
        if isinstance(dest, tuple):
            dest = dest[0]
        if dest:
            with open(dest, "w", encoding="utf-8") as f:
                f.write(self._spice_res.netlist_text)
            self.sp_status_label.setText("Saved SPICE netlist to %s" % dest)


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
