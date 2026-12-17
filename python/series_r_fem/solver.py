"""
Core 2.5D Conforming Triangular FEM series-resistance solver.

Works identically inside KLayout GUI, KLayout batch mode (`-b -r`),
and standalone Python (`pip install klayout numpy scipy`).
"""

from collections import defaultdict
from dataclasses import dataclass, field
import math
import re
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    import pya
except ImportError:
    import klayout.db as pya


DEFAULT_MESH_SIZE = 0.25
DEFAULT_MIN_B = 1.0


DEFAULT_TECH = {
    "name": "GF180MCU (built-in)",
    "tech_match": ["gf180", "GF180", "C4M.GF180MCU"],
    "terminals": {
        "term_a": [1000, 0],
        "term_b": [1001, 0],
        "attach_layer_a": None,
        "attach_layer_b": None,
    },
    "layers": {
        "COMP":     [22, 0],
        "POLY":     [30, 0],
        "PPLUS":    [31, 0],
        "NPLUS":    [32, 0],
        "SAB":      [49, 0],
        "CONTACT":  [33, 0],
        "Metal1":   [34, 0],
        "Via1":     [35, 0],
        "Metal2":   [36, 0],
        "Via2":     [38, 0],
        "Metal3":   [42, 0],
        "Via3":     [40, 0],
        "Metal4":   [46, 0],
        "Via4":     [41, 0],
        "Metal5":   [81, 0],
        "Via5":     [82, 0],
        "MetalTop": [53, 0],
    },
    "label_layers": [
        {"layer": [30, 10], "conductor": "Poly2"},
        {"layer": [34, 10], "conductor": "Metal1"},
        {"layer": [36, 10], "conductor": "Metal2"},
        {"layer": [42, 10], "conductor": "Metal3"},
        {"layer": [46, 10], "conductor": "Metal4"},
        {"layer": [81, 10], "conductor": "Metal5"},
        {"layer": [53, 10], "conductor": "MetalTop"},
    ],
    "conductors": [
        {"name": "N+ diffusion",    "plane": "SI",   "expr": "(COMP & NPLUS) - POLY - SAB", "rsh": 6.3,     "mesh_scale": 0.65},
        {"name": "P+ diffusion",    "plane": "SI",   "expr": "(COMP & PPLUS) - POLY - SAB", "rsh": 7.0,     "mesh_scale": 0.65},
        {"name": "N+ diff (unsal)", "plane": "SI",   "expr": "(COMP & NPLUS & SAB) - POLY", "rsh": 60.0,    "mesh_scale": 0.65},
        {"name": "P+ diff (unsal)", "plane": "SI",   "expr": "(COMP & PPLUS & SAB) - POLY", "rsh": 185.0,   "mesh_scale": 0.65},
        {"name": "NMOS channel",    "plane": "SI",   "expr": "COMP & POLY & NPLUS",         "rsh": 17331.9, "mesh_scale": 0.5, "is_channel": True, "channel_type": "nmos"},
        {"name": "PMOS channel",    "plane": "SI",   "expr": "COMP & POLY & PPLUS",         "rsh": 35357.1, "mesh_scale": 0.5, "is_channel": True, "channel_type": "pmos"},
        {"name": "Poly2",           "plane": "POLY", "expr": "POLY - SAB",                  "rsh": 6.8,     "thickness_um": 0.20, "em_limit_ma_per_um": 0.4, "mesh_scale": 1.0},
        {"name": "Poly2 (unsal)",   "plane": "POLY", "expr": "POLY & SAB",                  "rsh": 310.0,   "thickness_um": 0.20, "em_limit_ma_per_um": 0.4, "mesh_scale": 1.0},
        {"name": "Metal1",          "plane": "M1",   "expr": "Metal1",                      "rsh": 0.090,   "thickness_um": 0.55, "em_limit_ma_per_um": 1.0, "mesh_scale": 1.2},
        {"name": "Metal2",          "plane": "M2",   "expr": "Metal2",                      "rsh": 0.090,   "thickness_um": 0.55, "em_limit_ma_per_um": 1.0, "mesh_scale": 1.8},
        {"name": "Metal3",          "plane": "M3",   "expr": "Metal3",                      "rsh": 0.090,   "thickness_um": 0.55, "em_limit_ma_per_um": 1.0, "mesh_scale": 2.5},
        {"name": "Metal4",          "plane": "M4",   "expr": "Metal4",                      "rsh": 0.090,   "thickness_um": 0.55, "em_limit_ma_per_um": 1.0, "mesh_scale": 3.0},
        {"name": "Metal5",          "plane": "M5",   "expr": "Metal5",                      "rsh": 0.090,   "thickness_um": 0.55, "em_limit_ma_per_um": 1.0, "mesh_scale": 3.5},
        {"name": "MetalTop",        "plane": "MTOP", "expr": "MetalTop",                    "rsh": 0.040,   "thickness_um": 0.90, "em_limit_ma_per_um": 2.0, "mesh_scale": 4.0},
    ],
    "vias": [
        {"name": "Contacts (N+)",   "layer": "CONTACT", "bottom": ["N+ diffusion", "N+ diff (unsal)"], "top": ["Metal1"], "r_via": 6.3, "nominal_area": 0.0484, "em_limit_ma_per_cut": 0.15},
        {"name": "Contacts (P+)",   "layer": "CONTACT", "bottom": ["P+ diffusion", "P+ diff (unsal)"], "top": ["Metal1"], "r_via": 5.2, "nominal_area": 0.0484, "em_limit_ma_per_cut": 0.15},
        {"name": "Contacts (Poly)", "layer": "CONTACT", "bottom": ["Poly2", "Poly2 (unsal)"],         "top": ["Metal1"], "r_via": 5.9, "nominal_area": 0.0484, "em_limit_ma_per_cut": 0.15},
        {"name": "Via1",            "layer": "Via1",    "bottom": ["Metal1"], "top": ["Metal2", "Metal3", "Metal4", "Metal5", "MetalTop"], "r_via": 4.5, "nominal_area": 0.0676, "em_limit_ma_per_cut": 0.25},
        {"name": "Via2",            "layer": "Via2",    "bottom": ["Metal2"], "top": ["Metal3", "Metal4", "Metal5", "MetalTop"],           "r_via": 4.5, "nominal_area": 0.0676, "em_limit_ma_per_cut": 0.25},
        {"name": "Via3",            "layer": "Via3",    "bottom": ["Metal3"], "top": ["Metal4", "Metal5", "MetalTop"],                     "r_via": 4.5, "nominal_area": 0.0676, "em_limit_ma_per_cut": 0.25},
        {"name": "Via4",            "layer": "Via4",    "bottom": ["Metal4"], "top": ["Metal5", "MetalTop"],                               "r_via": 4.5, "nominal_area": 0.0676, "em_limit_ma_per_cut": 0.25},
        {"name": "Via5",            "layer": "Via5",    "bottom": ["Metal5"], "top": ["MetalTop"],                                         "r_via": 4.5, "nominal_area": 0.0676, "em_limit_ma_per_cut": 0.25},
    ],
    "terminal_priority": [
        "MetalTop", "Metal5", "Metal4", "Metal3", "Metal2", "Metal1",
        "Poly2", "Poly2 (unsal)", "N+ diffusion", "P+ diffusion",
        "N+ diff (unsal)", "P+ diff (unsal)",
    ],
    "spice": {
        "nmos_model": "nfet_03v3",
        "pmos_model": "pfet_03v3",
        "nmos_bulk": "VSS",
        "pmos_bulk": "VDD",
        "nrs_nrd_zero": True,
    },
}


@dataclass
class ExtractionResult:
    r_total: float
    breakdown: dict
    tech_name: str
    channel_mode: str
    mesh_size: float
    term_a_layer: str
    term_b_layer: str
    n_nodes: int
    n_tris: int
    active_layers: list
    elapsed_s: float
    timing: dict = field(default_factory=dict)
    logs: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    meshes: dict = field(default_factory=dict)
    voltages: object = None  # np.ndarray (n_nodes + 2,)
    peak_sheet_j_1v_ma_um: dict = field(default_factory=dict)
    layer_thickness_um: dict = field(default_factory=dict)
    peak_via_i_1v_ma_cut: dict = field(default_factory=dict)
    channel_layers: list = field(default_factory=list)
    em_limits: dict = field(default_factory=dict)
    tips: list = field(default_factory=list)
    via_hotspots_1v: list = field(default_factory=list)
    term_a_bbox_um: object = None
    term_b_bbox_um: object = None

    def parasitic_r(self):
        """Return total series resistance excluding transistor channel layers."""
        ch = set(self.channel_layers)
        return float(sum(r for cat, r in self.breakdown.items() if cat not in ch))

    def em_utilization(self, cat, scale):
        """Return (limit, pct, status) for `cat` at voltage `scale`, or (None, None, '')."""
        lim_entry = self.em_limits.get(cat)
        if not lim_entry:
            return None, None, ""
        limit, _ = lim_entry
        if limit <= 0.0:
            return None, None, ""
        if cat in self.peak_sheet_j_1v_ma_um:
            val = self.peak_sheet_j_1v_ma_um[cat] * scale
        elif cat in self.peak_via_i_1v_ma_cut:
            val = self.peak_via_i_1v_ma_cut[cat] * scale
        else:
            return None, None, ""
        pct = 100.0 * val / limit
        status = "FAIL" if pct > 100.0 else ("WARN" if pct >= 70.0 else "OK")
        return float(limit), float(pct), status

    def worst_conductor_j(self, scale):
        """
        Return (layer_name, k_ma_um, j_ma_um2_or_None, em_status, em_pct) for the
        non-channel conductor with highest EM utilization (or highest k_ma_um).
        """
        ch = set(self.channel_layers)
        cands = [c for c in self.peak_sheet_j_1v_ma_um if c not in ch]
        if not cands:
            return None
        def rank_key(c):
            _, pct, _ = self.em_utilization(c, scale)
            return (1 if pct is not None else 0, pct or 0.0, self.peak_sheet_j_1v_ma_um[c] * scale)
        best = max(cands, key=rank_key)
        k_val = self.peak_sheet_j_1v_ma_um[best] * scale
        t_um = self.layer_thickness_um.get(best)
        j_val = (k_val / t_um) if t_um else None
        _, pct, status = self.em_utilization(best, scale)
        return best, k_val, j_val, status, pct

    def worst_via_i(self, scale):
        """Return (via_name, i_ma_cut, em_status, em_pct) for the worst via/contact."""
        cands = list(self.peak_via_i_1v_ma_cut.keys())
        if not cands:
            return None
        def rank_key(v):
            _, pct, _ = self.em_utilization(v, scale)
            return (1 if pct is not None else 0, pct or 0.0, self.peak_via_i_1v_ma_cut[v] * scale)
        best = max(cands, key=rank_key)
        i_val = self.peak_via_i_1v_ma_cut[best] * scale
        _, pct, status = self.em_utilization(best, scale)
        return best, i_val, status, pct

    def drive_scale(self, drive_voltage_v=None, drive_current_ma=None):
        """Return (v_drop_v, i_total_ma, scale) for a given voltage or current stimulus."""
        if drive_current_ma is not None:
            i_total_ma = float(drive_current_ma)
            v_drop_v = (i_total_ma * 1e-3) * self.r_total
        else:
            v_drop_v = 1.0 if drive_voltage_v is None else float(drive_voltage_v)
            i_total_ma = (v_drop_v / self.r_total) * 1000.0
        return v_drop_v, i_total_ma, v_drop_v

    def format_report(self, drive_voltage_v=1.0, drive_current_ma=None):
        v_drop, i_tot_ma, scale = self.drive_scale(drive_voltage_v, drive_current_ma)
        p_tot_mw = v_drop * i_tot_ma
        lines = [
            "Series resistance A -> B:  %.4g ohm" % self.r_total,
        ]
        if self.channel_layers:
            r_para = self.parasitic_r()
            lines.append("Parasitic R (excl. channel):  %.4g ohm  (%.1f %%)" % (r_para, 100.0 * r_para / self.r_total))
        lines.extend([
            "Drive: dV = %.4g V, I = %.4g mA, P = %.4g mW" % (v_drop, i_tot_ma, p_tot_mw),
            "",
            "Where it sits:",
        ])
        for cat, r in sorted(self.breakdown.items(), key=lambda t: -t[1]):
            extra = ""
            if cat in self.peak_sheet_j_1v_ma_um:
                k_peak = self.peak_sheet_j_1v_ma_um[cat] * scale
                t_um = self.layer_thickness_um.get(cat)
                if t_um:
                    extra = "   |  peak %.3g mA/um (%.3g mA/um^2)" % (k_peak, k_peak / t_um)
                else:
                    extra = "   |  peak %.3g mA/um" % k_peak
            elif cat in self.peak_via_i_1v_ma_cut:
                i_cut = self.peak_via_i_1v_ma_cut[cat] * scale
                extra = "   |  peak %.3g mA/cut" % i_cut
            _, pct, status = self.em_utilization(cat, scale)
            if status:
                extra += "  [EM: %s %.0f%%]" % (status, pct)
            lines.append("  %-18s %10.4g ohm   (%5.1f %%)%s" % (cat, r, 100.0 * r / self.r_total, extra))
        if self.tips:
            lines.append("")
            lines.extend(self.tips)
        return "\n".join(lines)

    def to_csv(self, drive_voltage_v=1.0, drive_current_ma=None):
        v_drop, i_tot_ma, scale = self.drive_scale(drive_voltage_v, drive_current_ma)
        i_a = i_tot_ma * 1e-3
        p_tot_mw = v_drop * i_tot_ma
        lines = ["Layer,Resistance_ohm,Share_pct,Power_mW,Peak_Sheet_J_mA_per_um,Peak_Vol_J_mA_per_um2,Peak_Via_I_mA_per_cut,EM_Limit,EM_Util_pct,EM_Status"]
        for cat, r in sorted(self.breakdown.items(), key=lambda t: -t[1]):
            p_mw = (i_a * i_a * r) * 1000.0
            k_str, j_str, via_str = "", "", ""
            if cat in self.peak_sheet_j_1v_ma_um:
                k_peak = self.peak_sheet_j_1v_ma_um[cat] * scale
                k_str = "%.6g" % k_peak
                t_um = self.layer_thickness_um.get(cat)
                if t_um:
                    j_str = "%.6g" % (k_peak / t_um)
            elif cat in self.peak_via_i_1v_ma_cut:
                via_str = "%.6g" % (self.peak_via_i_1v_ma_cut[cat] * scale)
            lim, pct, status = self.em_utilization(cat, scale)
            lim_str = ("%.6g" % lim) if lim is not None else ""
            pct_str = ("%.2f" % pct) if pct is not None else ""
            lines.append("%s,%.6g,%.3f,%.6g,%s,%s,%s,%s,%s,%s" % (
                cat, r, 100.0 * r / self.r_total, p_mw, k_str, j_str, via_str, lim_str, pct_str, status
            ))
        lines.append("TOTAL,%.6g,100.000,%.6g,,,,,," % (self.r_total, p_tot_mw))
        return "\n".join(lines)

    def to_dict(self, drive_voltage_v=1.0, drive_current_ma=None):
        v_drop, i_tot_ma, scale = self.drive_scale(drive_voltage_v, drive_current_ma)
        peak_sheet = {k: v * scale for k, v in self.peak_sheet_j_1v_ma_um.items()}
        peak_vol = {
            k: (v * scale) / self.layer_thickness_um[k]
            for k, v in self.peak_sheet_j_1v_ma_um.items()
            if k in self.layer_thickness_um
        }
        peak_via = {k: v * scale for k, v in self.peak_via_i_1v_ma_cut.items()}
        em_status = {}
        for cat in self.breakdown:
            lim, pct, status = self.em_utilization(cat, scale)
            if status:
                em_status[cat] = {"limit": lim, "util_pct": pct, "status": status}
        return {
            "tech": self.tech_name,
            "channel_mode": self.channel_mode,
            "mesh_size_um": self.mesh_size,
            "term_a_layer": self.term_a_layer,
            "term_b_layer": self.term_b_layer,
            "r_total_ohm": self.r_total,
            "parasitic_r_ohm": self.parasitic_r(),
            "channel_layers": list(self.channel_layers),
            "drive_voltage_v": v_drop,
            "drive_current_ma": i_tot_ma,
            "power_total_mw": v_drop * i_tot_ma,
            "breakdown_ohm": dict(sorted(self.breakdown.items(), key=lambda t: -t[1])),
            "peak_sheet_j_ma_per_um": peak_sheet,
            "peak_vol_j_ma_per_um2": peak_vol,
            "peak_via_i_ma_per_cut": peak_via,
            "em_status": em_status,
            "n_nodes": self.n_nodes,
            "n_tris": self.n_tris,
            "elapsed_s": self.elapsed_s,
            "warnings": list(self.warnings),
            "tips": list(self.tips),
        }


# ---------------- Safe Boolean Expression Evaluator for Regions ----------
_TOKEN_RE = re.compile(r"\s*([A-Za-z_][A-Za-z0-9_]*|[&|\-^()])\s*")


def eval_region_expr(expr, env):
    """Evaluate a layer boolean expression like '(COMP & NPLUS) - POLY - SAB'."""
    tokens = []
    pos = 0
    while pos < len(expr):
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            raise ValueError("Invalid token in layer expression %r at %d" % (expr, pos))
        tokens.append(m.group(1))
        pos = m.end()
    idx = [0]

    def peek():
        return tokens[idx[0]] if idx[0] < len(tokens) else None

    def consume():
        tok = tokens[idx[0]]
        idx[0] += 1
        return tok

    def parse_or():
        left = parse_and()
        while peek() in ("|", "-", "^"):
            op = consume()
            right = parse_and()
            if op == "|":
                left = left | right
            elif op == "-":
                left = left - right
            else:
                left = left ^ right
        return left

    def parse_and():
        left = parse_atom()
        while peek() == "&":
            consume()
            right = parse_atom()
            left = left & right
        return left

    def parse_atom():
        tok = peek()
        if tok == "(":
            consume()
            val = parse_or()
            if peek() != ")":
                raise ValueError("Missing ')' in expression %r" % expr)
            consume()
            return val
        if tok is None or tok in "&|-^)":
            raise ValueError("Unexpected token %r in expression %r" % (tok, expr))
        consume()
        if tok not in env:
            raise KeyError("Unknown layer %r in expression %r" % (tok, expr))
        return env[tok]

    result = parse_or()
    if idx[0] != len(tokens):
        raise ValueError("Trailing tokens in expression %r" % expr)
    return result.merged()


def get_region(layout, top, ld, merged=True):
    li = layout.find_layer(pya.LayerInfo(int(ld[0]), int(ld[1])))
    if li is None:
        return pya.Region()
    reg = pya.Region(top.begin_shapes_rec(li))
    return reg.merged() if merged else reg


# ---------------- Conforming 2D Triangular Mesh & Locator ----------------
class LayerMesh:
    """
    Conforming 2D P1 triangular mesh on a single conductor region.
    Terminal overlaps `term_a_ov` / `term_b_ov` are subtracted before
    triangulation so probe boundaries align exactly with mesh edges, while
    `locate()` maps any point inside a pad to ideal-probe virtual nodes.
    """

    def __init__(self, name, region, rsh, dbu, max_area_um2, min_b, node_offset,
                 term_a_ov=None, term_b_ov=None, thickness_um=None):
        self.name = name
        self.full_region = region
        self.rsh = float(rsh)
        self.thickness_um = float(thickness_um) if thickness_um else None
        self.dbu = float(dbu)
        self.node_offset = int(node_offset)

        self.term_a_ov = term_a_ov if (term_a_ov is not None and not term_a_ov.is_empty()) else None
        self.term_b_ov = term_b_ov if (term_b_ov is not None and not term_b_ov.is_empty()) else None
        self._ta_exp = self.term_a_ov.sized(1) if self.term_a_ov is not None else None
        self._tb_exp = self.term_b_ov.sized(1) if self.term_b_ov is not None else None
        self._ta_bb = self._bbox_um(self._ta_exp) if self._ta_exp is not None else None
        self._tb_bb = self._bbox_um(self._tb_exp) if self._tb_exp is not None else None

        free_reg = region
        if self.term_a_ov is not None:
            free_reg = free_reg - self.term_a_ov
        if self.term_b_ov is not None:
            free_reg = free_reg - self.term_b_ov
        self.free_region = free_reg.merged()

        if self.free_region.is_empty():
            self._init_empty()
            return

        max_area_dbu2 = max(4.0, max_area_um2 / (dbu * dbu))
        tri_reg = self.free_region.delaunay(max_area_dbu2, min_b)

        vert_map = {}
        coords_dbu = []
        tri_list = []
        for poly in tri_reg.each():
            pts = [(pt.x, pt.y) for pt in poly.each_point_hull()]
            if len(pts) != 3:
                continue
            ids = []
            for pt in pts:
                vid = vert_map.get(pt)
                if vid is None:
                    vid = len(coords_dbu)
                    vert_map[pt] = vid
                    coords_dbu.append(pt)
                ids.append(vid)
            tri_list.append(ids)

        if not tri_list:
            self._init_empty()
            return

        self.coords = np.asarray(coords_dbu, dtype=np.float64) * dbu
        tris = np.asarray(tri_list, dtype=np.int32)

        p0 = self.coords[tris[:, 0]]
        p1 = self.coords[tris[:, 1]]
        p2 = self.coords[tris[:, 2]]
        det = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
        valid = np.abs(det) > 1e-18
        tris = tris[valid]
        det = det[valid]

        neg = det < 0.0
        if np.any(neg):
            tris[neg, 1], tris[neg, 2] = tris[neg, 2].copy(), tris[neg, 1].copy()
            det[neg] = -det[neg]

        self.tris = tris
        self.det = det  # 2 * Area in um^2
        self.n_verts = len(self.coords)
        self.n_tris = len(self.tris)

        p0 = self.coords[tris[:, 0]]
        p1 = self.coords[tris[:, 1]]
        p2 = self.coords[tris[:, 2]]
        self.p0, self.p1, self.p2 = p0, p1, p2
        self.b = np.stack([p1[:, 1] - p2[:, 1], p2[:, 1] - p0[:, 1], p0[:, 1] - p1[:, 1]], axis=1)
        self.c = np.stack([p2[:, 0] - p1[:, 0], p0[:, 0] - p2[:, 0], p1[:, 0] - p0[:, 0]], axis=1)
        self.inv_det = 1.0 / det

        self._build_locator()

    def _bbox_um(self, reg):
        b = reg.bbox()
        return (b.left * self.dbu, b.bottom * self.dbu, b.right * self.dbu, b.top * self.dbu)

    def _init_empty(self):
        self.n_verts = 0
        self.n_tris = 0
        self.coords = np.zeros((0, 2), dtype=np.float64)
        self.tris = np.zeros((0, 3), dtype=np.int32)
        self.det = np.zeros(0, dtype=np.float64)
        self._buckets = {}
        self._bx0 = 0.0
        self._by0 = 0.0
        self._bstep = 1.0

    def _build_locator(self):
        xmin = np.minimum(np.minimum(self.p0[:, 0], self.p1[:, 0]), self.p2[:, 0])
        xmax = np.maximum(np.maximum(self.p0[:, 0], self.p1[:, 0]), self.p2[:, 0])
        ymin = np.minimum(np.minimum(self.p0[:, 1], self.p1[:, 1]), self.p2[:, 1])
        ymax = np.maximum(np.maximum(self.p0[:, 1], self.p1[:, 1]), self.p2[:, 1])

        self._xmin_l = xmin.tolist()
        self._xmax_l = xmax.tolist()
        self._ymin_l = ymin.tolist()
        self._ymax_l = ymax.tolist()
        self._p0x = self.p0[:, 0].tolist()
        self._p0y = self.p0[:, 1].tolist()
        self._dx10 = (self.p1[:, 0] - self.p0[:, 0]).tolist()
        self._dy10 = (self.p1[:, 1] - self.p0[:, 1]).tolist()
        self._dx20 = (self.p2[:, 0] - self.p0[:, 0]).tolist()
        self._dy20 = (self.p2[:, 1] - self.p0[:, 1]).tolist()
        self._inv_d = self.inv_det.tolist()
        off = self.node_offset
        self._t0 = (self.tris[:, 0] + off).tolist()
        self._t1 = (self.tris[:, 1] + off).tolist()
        self._t2 = (self.tris[:, 2] + off).tolist()

        med_h = math.sqrt(float(np.median(self.det)))
        step = max(med_h * 1.5, 1e-4)
        bx0 = float(xmin.min()) - step
        by0 = float(ymin.min()) - step
        self._bx0, self._by0, self._bstep = bx0, by0, step

        ix0 = np.floor((xmin - bx0) / step).astype(np.int64)
        ix1 = np.floor((xmax - bx0) / step).astype(np.int64)
        iy0 = np.floor((ymin - by0) / step).astype(np.int64)
        iy1 = np.floor((ymax - by0) / step).astype(np.int64)

        buckets = defaultdict(list)
        for t in range(self.n_tris):
            for gx in range(int(ix0[t]), int(ix1[t]) + 1):
                for gy in range(int(iy0[t]), int(iy1[t]) + 1):
                    buckets[(gx, gy)].append(t)
        self._buckets = buckets

    def _point_in_region(self, x, y, reg_exp, bb):
        if reg_exp is None:
            return False
        if x < bb[0] or x > bb[2] or y < bb[1] or y > bb[3]:
            return False
        ix = int(round(x / self.dbu))
        iy = int(round(y / self.dbu))
        return not reg_exp.interacting(pya.Region(pya.Box(ix, iy, ix + 1, iy + 1))).is_empty()

    def locate(self, x, y, node_v1, node_v0, tol=1e-6):
        if self._point_in_region(x, y, self._ta_exp, self._ta_bb):
            return (node_v1,), (1.0,)
        if self._point_in_region(x, y, self._tb_exp, self._tb_bb):
            return (node_v0,), (1.0,)

        if self.n_tris == 0:
            return None
        gx = int(math.floor((x - self._bx0) / self._bstep))
        gy = int(math.floor((y - self._by0) / self._bstep))

        buckets = self._buckets
        xmin_l, xmax_l = self._xmin_l, self._xmax_l
        ymin_l, ymax_l = self._ymin_l, self._ymax_l
        p0x_l, p0y_l = self._p0x, self._p0y
        dx10_l, dy10_l = self._dx10, self._dy10
        dx20_l, dy20_l = self._dx20, self._dy20
        inv_d_l = self._inv_d
        t0_l, t1_l, t2_l = self._t0, self._t1, self._t2

        best = None
        best_min_l = -1e9

        for ring in (0, 1):
            if ring == 0:
                keys = ((gx, gy),)
            else:
                keys = [(gx + dx, gy + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy)]
            for key in keys:
                cands = buckets.get(key)
                if not cands:
                    continue
                for t in cands:
                    if ring == 0 and (x < xmin_l[t] - 1e-7 or x > xmax_l[t] + 1e-7
                                      or y < ymin_l[t] - 1e-7 or y > ymax_l[t] + 1e-7):
                        continue
                    inv_d = inv_d_l[t]
                    dx0 = x - p0x_l[t]
                    dy0 = y - p0y_l[t]
                    l1 = (dx0 * dy20_l[t] - dx20_l[t] * dy0) * inv_d
                    l2 = (dx10_l[t] * dy0 - dx0 * dy10_l[t]) * inv_d
                    l0 = 1.0 - l1 - l2
                    mn = l0 if l0 < l1 else l1
                    if l2 < mn:
                        mn = l2
                    if mn >= -tol:
                        w0 = l0 if l0 > 0.0 else 0.0
                        w1 = l1 if l1 > 0.0 else 0.0
                        w2 = l2 if l2 > 0.0 else 0.0
                        s = w0 + w1 + w2
                        return (t0_l[t], t1_l[t], t2_l[t]), (w0 / s, w1 / s, w2 / s)
                    if mn > best_min_l:
                        best_min_l = mn
                        best = (t, l0, l1, l2)
            if best_min_l >= -1e-3:
                t, l0, l1, l2 = best
                w0 = l0 if l0 > 0.0 else 0.0
                w1 = l1 if l1 > 0.0 else 0.0
                w2 = l2 if l2 > 0.0 else 0.0
                s = w0 + w1 + w2
                if s > 0.0:
                    return (t0_l[t], t1_l[t], t2_l[t]), (w0 / s, w1 / s, w2 / s)
        return None

    def assemble_stiffness(self):
        if self.n_tris == 0:
            return (np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.int32),
                    np.zeros(0, dtype=np.float64))

        scale = 1.0 / (2.0 * self.det * self.rsh)
        K_local = (
            self.b[:, :, None] * self.b[:, None, :]
            + self.c[:, :, None] * self.c[:, None, :]
        ) * scale[:, None, None]

        g_tris = self.tris + self.node_offset
        rows = np.repeat(g_tris, 3, axis=1).ravel()
        cols = np.tile(g_tris, (1, 3)).ravel()
        vals = K_local.ravel()
        return rows, cols, vals

    def triangle_current_density(self, V, voltage_scale=1.0):
        """Return per-triangle sheet current density (kx, ky, k_mag) in mA / um."""
        if self.n_tris == 0:
            empty = np.zeros(0, dtype=np.float64)
            return empty, empty, empty
        v_tri = V[self.tris + self.node_offset]
        gx = np.sum(self.b * v_tri, axis=1)
        gy = np.sum(self.c * v_tri, axis=1)
        factor = -1000.0 * float(voltage_scale) / (self.det * self.rsh)
        kx = gx * factor
        ky = gy * factor
        k_mag = np.hypot(kx, ky)
        return kx, ky, k_mag

    def triangle_power_density(self, V):
        """Return per-triangle Joule power density (W / um^2 at 1V drive) array."""
        if self.n_tris == 0:
            return np.zeros(0, dtype=np.float64)
        v_tri = V[self.tris + self.node_offset]
        gx = np.sum(self.b * v_tri, axis=1)
        gy = np.sum(self.c * v_tri, axis=1)
        # |grad V|^2 / rsh = (gx^2 + gy^2) / (det^2 * rsh)
        return (gx * gx + gy * gy) / (self.det * self.det * self.rsh)

    def power_dissipated(self, V):
        if self.n_tris == 0:
            return 0.0
        v_tri = V[self.tris + self.node_offset]
        gx = np.sum(self.b * v_tri, axis=1)
        gy = np.sum(self.c * v_tri, axis=1)
        return float(np.sum((gx * gx + gy * gy) / (2.0 * self.det * self.rsh)))

    def terminal_boundary_vertices(self, which):
        reg_exp = self._ta_exp if which == "A" else self._tb_exp
        bb = self._ta_bb if which == "A" else self._tb_bb
        if self.n_verts == 0 or reg_exp is None:
            return []
        cand = np.where(
            (self.coords[:, 0] >= bb[0] - 1e-9) & (self.coords[:, 0] <= bb[2] + 1e-9) &
            (self.coords[:, 1] >= bb[1] - 1e-9) & (self.coords[:, 1] <= bb[3] + 1e-9)
        )[0]
        if len(cand) == 0:
            return []
        inv_dbu = 1.0 / self.dbu
        inside = []
        for vid in cand:
            ix = int(round(self.coords[vid, 0] * inv_dbu))
            iy = int(round(self.coords[vid, 1] * inv_dbu))
            if not reg_exp.interacting(pya.Region(pya.Box(ix, iy, ix + 1, iy + 1))).is_empty():
                inside.append(self.node_offset + int(vid))
        return inside


# ---------------- Quadrature Helpers -------------------------------------
def region_quadrature_points(region, dbu):
    if region.is_empty():
        return []
    total_area = float(region.area())
    if total_area <= 0.0:
        b = region.bbox()
        return [(b.center().x * dbu, b.center().y * dbu, 1.0)]

    tris = region.delaunay(0.0, 0.0)
    pts = []
    acc_area = 0.0
    for poly in tris.each():
        verts = [(p.x * dbu, p.y * dbu) for p in poly.each_point_hull()]
        if len(verts) != 3:
            continue
        a = float(poly.area())
        if a <= 0.0:
            continue
        acc_area += a
        w = (a / total_area) / 3.0
        (x0, y0), (x1, y1), (x2, y2) = verts
        pts.append((0.5 * (x0 + x1), 0.5 * (y0 + y1), w))
        pts.append((0.5 * (x1 + x2), 0.5 * (y1 + y2), w))
        pts.append((0.5 * (x2 + x0), 0.5 * (y2 + y0), w))

    if not pts or acc_area <= 0.0:
        b = region.bbox()
        return [(b.center().x * dbu, b.center().y * dbu, 1.0)]

    s = sum(w for _, _, w in pts)
    return [(x, y, w / s) for x, y, w in pts]


def stamp_rank1(couplings_rows, couplings_cols, couplings_vals, nodes, weights, g):
    k = len(nodes)
    for a in range(k):
        na = nodes[a]
        wa = weights[a]
        if wa == 0.0:
            continue
        gwa = g * wa
        for b in range(k):
            wb = weights[b]
            if wb == 0.0:
                continue
            couplings_rows.append(na)
            couplings_cols.append(nodes[b])
            couplings_vals.append(gwa * wb)


# ---------------- Stage 1: Terminal Resolution & Connectivity ------------
def _channel_enabled(cdef, channel_mode):
    if not cdef.get("is_channel", False):
        return True
    mode = (channel_mode or "both").lower()
    if mode in ("off", "none", "false", "0"):
        return False
    if mode in ("both", "all", "true", "1"):
        return True
    ctype = cdef.get("channel_type", "").lower()
    if not ctype:
        cname = cdef["name"].lower()
        if "nmos" in cname or "nch" in cname:
            ctype = "nmos"
        elif "pmos" in cname or "pch" in cname:
            ctype = "pmos"
    return ctype == mode


def resolve_terminal_conductor(term_reg, cond_regions, priority, explicit_layer, label, emit_log, emit_warn):
    if explicit_layer:
        if explicit_layer not in cond_regions or (cond_regions[explicit_layer] & term_reg).is_empty():
            raise Exception("Terminal %s specifies layer %r, which has no conducting shape at that location."
                            % (label, explicit_layer))
        chosen = explicit_layer
    else:
        overlapping = [name for name in priority if name in cond_regions and not (cond_regions[name] & term_reg).is_empty()]
        if not overlapping:
            overlapping = [name for name, reg in cond_regions.items() if not (reg & term_reg).is_empty()]
        if not overlapping:
            raise Exception("Terminal %s covers no conducting shape." % label)
        chosen = overlapping[0]
        if len(overlapping) > 1:
            emit_log("Note: Terminal %s overlaps %s -> attached to %s."
                     % (label, ", ".join(overlapping), chosen))

    # Sanity check: warn if one terminal touches >1 disconnected polygon on its layer (accidental net short!)
    touched = cond_regions[chosen].interacting(term_reg)
    if touched.count() > 1:
        emit_warn("Warning: Terminal %s touches %d separate %s polygons (check for accidental net short!)."
                  % (label, touched.count(), chosen))
    return chosen


def prune_connected_component(cond_regions, cond_meta, via_defs, raw_layers,
                              term_a, term_a_layer, term_b, term_b_layer):
    active = {name: pya.Region() for name in cond_regions}
    seed = cond_regions[term_a_layer].interacting(term_a)
    if seed.is_empty():
        raise Exception("Terminal A does not intersect %s." % term_a_layer)
    active[term_a_layer] = seed
    frontier = {term_a_layer: seed}

    by_plane = defaultdict(list)
    for cname, meta in cond_meta.items():
        if cname in cond_regions:
            by_plane[meta["plane"]].append(cname)

    via_regs = []
    for vdef in via_defs:
        vreg = raw_layers.get(vdef["layer"], pya.Region())
        if not vreg.is_empty():
            bots = [b for b in vdef["bottom"] if b in cond_regions]
            tops = [t for t in vdef["top"] if t in cond_regions]
            if bots and tops:
                via_regs.append((vdef, vreg, bots, tops))

    while frontier:
        next_frontier = {}

        def add_shapes(target_name, shapes):
            if shapes.is_empty():
                return
            new = shapes - active[target_name]
            if not new.is_empty():
                active[target_name] = (active[target_name] | new).merged()
                if target_name in next_frontier:
                    next_frontier[target_name] = (next_frontier[target_name] | new).merged()
                else:
                    next_frontier[target_name] = new

        for cname, freg in frontier.items():
            plane = cond_meta[cname]["plane"]
            for peer in by_plane[plane]:
                if peer != cname:
                    add_shapes(peer, cond_regions[peer].interacting(freg))

            for vdef, vreg, bots, tops in via_regs:
                if cname in bots:
                    v_hit = vreg.interacting(freg)
                    if not v_hit.is_empty():
                        for tname in tops:
                            add_shapes(tname, cond_regions[tname].interacting(v_hit))
                if cname in tops:
                    v_hit = vreg.interacting(freg)
                    if not v_hit.is_empty():
                        for bname in bots:
                            add_shapes(bname, cond_regions[bname].interacting(v_hit))

        frontier = next_frontier

    if (active[term_b_layer] & term_b).is_empty():
        raise Exception("No conducting path between Terminal A (%s) and Terminal B (%s)."
                        % (term_a_layer, term_b_layer))

    return {name: reg for name, reg in active.items() if not reg.is_empty()}


# ---------------- Main 2.5D FEM Extraction Engine ------------------------
def extract(layout, top, tech=None, mesh_size=DEFAULT_MESH_SIZE, min_b=DEFAULT_MIN_B,
            channel_mode="both", include_channel=None,
            term_a_region=None, term_b_region=None,
            attach_a=None, attach_b=None, log=None):
    """
    Extract exact 2.5D series resistance between Terminal A and Terminal B.

    Terminals may be supplied directly as `pya.Region` objects (`term_a_region`,
    `term_b_region`)—e.g. from pin labels, rulers, or selected shapes—or left
    as None to read the marker layers configured in `tech["terminals"]`.

    `channel_mode`: "both" | "nmos" | "pmos" | "off"
    """
    t_start = time.perf_counter()
    dbu = layout.dbu
    tech = tech or DEFAULT_TECH
    mesh_size = float(mesh_size)
    if include_channel is not None:
        channel_mode = "both" if include_channel else "off"

    logs = []
    warnings = []

    def emit_log(msg):
        logs.append(msg)
        if log is not None:
            log(msg)

    def emit_warn(msg):
        warnings.append(msg)
        emit_log(msg)

    term_cfg = tech.get("terminals", {})
    if term_a_region is None or term_b_region is None:
        term_a_ld = term_cfg.get("term_a", [1000, 0])
        term_b_ld = term_cfg.get("term_b", [1001, 0])
        if term_a_region is None:
            term_a_region = get_region(layout, top, term_a_ld, merged=True)
        if term_b_region is None:
            term_b_region = get_region(layout, top, term_b_ld, merged=True)
        if term_a_region.is_empty() or term_b_region.is_empty():
            raise Exception("No terminals found. Pick pin labels, draw a ruler, select 2 shapes, "
                            "or draw boxes on layers %d/%d (A) and %d/%d (B)."
                            % (term_a_ld[0], term_a_ld[1], term_b_ld[0], term_b_ld[1]))

    term_a = term_a_region.merged()
    term_b = term_b_region.merged()
    if term_a.is_empty() or term_b.is_empty():
        raise Exception("Terminal A or Terminal B geometry is empty.")

    attach_a = attach_a if attach_a is not None else term_cfg.get("attach_layer_a")
    attach_b = attach_b if attach_b is not None else term_cfg.get("attach_layer_b")

    # 1. Read raw layers
    raw_layers = {name: get_region(layout, top, ld, merged=True)
                  for name, ld in tech["layers"].items()}

    # 2. Evaluate derived conductor regions
    cond_regions = {}
    cond_meta = {}
    for cdef in tech["conductors"]:
        if not _channel_enabled(cdef, channel_mode):
            continue
        reg = eval_region_expr(cdef["expr"], raw_layers)
        if not reg.is_empty():
            cond_regions[cdef["name"]] = reg
            cond_meta[cdef["name"]] = cdef

    priority = tech.get("terminal_priority", list(cond_regions.keys()))
    term_a_layer = resolve_terminal_conductor(term_a, cond_regions, priority, attach_a, "A", emit_log, emit_warn)
    term_b_layer = resolve_terminal_conductor(term_b, cond_regions, priority, attach_b, "B", emit_log, emit_warn)

    if term_a_layer == term_b_layer and not (term_a & term_b).is_empty():
        raise Exception("Terminal A and Terminal B overlap on %s." % term_a_layer)

    # 3. Geometry-first connectivity pruning (C++)
    pruned_conds = prune_connected_component(
        cond_regions, cond_meta, tech["vias"], raw_layers,
        term_a, term_a_layer, term_b, term_b_layer,
    )
    t_prune = time.perf_counter()

    # 4. Build conforming 2D triangular meshes per active conductor
    meshes = {}
    node_offset = 0
    total_tris = 0

    for cname, reg in pruned_conds.items():
        meta = cond_meta[cname]
        h_layer = mesh_size * float(meta.get("mesh_scale", 1.0))
        max_area_um2 = 0.433 * h_layer * h_layer

        ta_ov = (reg & term_a) if cname == term_a_layer else None
        tb_ov = (reg & term_b) if cname == term_b_layer else None

        mesh = LayerMesh(
            cname, reg, meta["rsh"], dbu, max_area_um2, min_b, node_offset,
            term_a_ov=ta_ov, term_b_ov=tb_ov,
            thickness_um=meta.get("thickness_um"),
        )
        meshes[cname] = mesh
        node_offset += mesh.n_verts
        total_tris += mesh.n_tris

    node_v1 = node_offset
    node_v0 = node_offset + 1
    n_nodes = node_offset + 2

    t_mesh = time.perf_counter()
    emit_log("Tech: %s | Channel: %s | FEM mesh: %d nodes, %d triangles across %d layers (prune %.3fs, mesh %.3fs)"
             % (tech.get("name", "custom"), channel_mode, node_offset, total_tris, len(meshes),
                t_prune - t_start, t_mesh - t_prune))

    # 5. Intra-layer P1 FEM stiffness matrices
    coo_rows, coo_cols, coo_vals = [], [], []
    for mesh in meshes.values():
        r, c, v = mesh.assemble_stiffness()
        if len(r):
            coo_rows.append(r)
            coo_cols.append(c)
            coo_vals.append(v)

    coup_rows, coup_cols, coup_vals = [], [], []
    via_power_records = []
    via_poly_records = []
    interface_power_records = []

    # 6. Co-planar lateral interface coupling
    by_plane = defaultdict(list)
    for cname in meshes:
        by_plane[cond_meta[cname]["plane"]].append(cname)

    for plane, cnames in by_plane.items():
        if len(cnames) < 2:
            continue
        for i in range(len(cnames)):
            for j in range(i + 1, len(cnames)):
                c1, c2 = cnames[i], cnames[j]
                shared = pruned_conds[c1].edges() & pruned_conds[c2].edges()
                if shared.is_empty():
                    continue
                m1, m2 = meshes[c1], meshes[c2]
                r_min = min(m1.rsh, m2.rsh)
                h_sample = max(mesh_size * 0.6, 0.08)
                g_per_um = 1.0e4 / (r_min * h_sample)

                for edge in shared.each():
                    x0, y0 = edge.p1.x * dbu, edge.p1.y * dbu
                    x1, y1 = edge.p2.x * dbu, edge.p2.y * dbu
                    L = math.hypot(x1 - x0, y1 - y0)
                    if L <= 1e-9:
                        continue
                    n_seg = max(2, int(math.ceil(L / h_sample)))
                    ds = L / n_seg
                    gp = (0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0))
                    g_pt = 0.5 * g_per_um * ds
                    for s_idx in range(n_seg):
                        for xi in gp:
                            t_param = (s_idx + xi) / n_seg
                            xq = x0 + t_param * (x1 - x0)
                            yq = y0 + t_param * (y1 - y0)
                            loc1 = m1.locate(xq, yq, node_v1, node_v0)
                            loc2 = m2.locate(xq, yq, node_v1, node_v0)
                            if loc1 is None or loc2 is None:
                                continue
                            nodes = loc1[0] + loc2[0]
                            weights = loc1[1] + tuple(-w for w in loc2[1])
                            stamp_rank1(coup_rows, coup_cols, coup_vals, nodes, weights, g_pt)
                            interface_power_records.append((g_pt, nodes, weights))

    # 7. Inter-layer via & contact coupling
    missed_vias = 0
    for vdef in tech["vias"]:
        vreg_full = raw_layers.get(vdef["layer"], pya.Region())
        if vreg_full.is_empty():
            continue
        bots = [b for b in vdef["bottom"] if b in meshes]
        tops = [t for t in vdef["top"] if t in meshes]
        if not bots or not tops:
            continue

        active_bot_union = pya.Region()
        for b in bots:
            active_bot_union |= pruned_conds[b]
        vreg = vreg_full.interacting(active_bot_union)
        if vreg.is_empty():
            continue

        r_via = float(vdef["r_via"])
        nom_area = vdef.get("nominal_area")
        if not nom_area:
            areas = [p.area() * dbu * dbu for p in vreg.each() if p.area() > 0]
            nom_area = float(np.median(areas)) if areas else 1.0

        vname = vdef["name"]
        for bname in bots:
            m_bot = meshes[bname]
            ov_bot = vreg & pruned_conds[bname]
            if ov_bot.is_empty():
                continue
            remaining = ov_bot
            for tname in tops:
                if remaining.is_empty():
                    break
                ov = remaining & pruned_conds[tname]
                if ov.is_empty():
                    continue
                remaining = remaining - ov
                m_top = meshes[tname]

                for poly in ov.each():
                    a_um2 = poly.area() * dbu * dbu
                    if a_um2 <= 0.0:
                        continue
                    g_total = (a_um2 / nom_area) / r_via
                    n_cuts = max(a_um2 / nom_area, 1e-6)
                    qpts = region_quadrature_points(pya.Region(poly), dbu)
                    linked_any = False
                    poly_q_records = []
                    for xq, yq, wq in qpts:
                        loc_b = m_bot.locate(xq, yq, node_v1, node_v0)
                        loc_t = m_top.locate(xq, yq, node_v1, node_v0)
                        if loc_b is None or loc_t is None:
                            continue
                        g_q = g_total * wq
                        nodes = loc_b[0] + loc_t[0]
                        weights = loc_b[1] + tuple(-w for w in loc_t[1])
                        stamp_rank1(coup_rows, coup_cols, coup_vals, nodes, weights, g_q)
                        via_power_records.append((vname, g_q, nodes, weights))
                        poly_q_records.append((g_q, nodes, weights))
                        linked_any = True
                    if linked_any:
                        pb = poly.bbox()
                        bbox_um = (pb.left * dbu, pb.bottom * dbu, pb.right * dbu, pb.top * dbu)
                        via_poly_records.append((vname, n_cuts, bbox_um, poly_q_records))
                    else:
                        missed_vias += 1

    if missed_vias:
        emit_warn("Warning: %d via/contact regions could not be coupled." % missed_vias)

    # 8. Exact Dirichlet boundary conditions along subtracted terminal edges
    fixed = {node_v1: 1.0, node_v0: 0.0}
    if term_a_layer in meshes:
        for vid in meshes[term_a_layer].terminal_boundary_vertices("A"):
            fixed[vid] = 1.0
    if term_b_layer in meshes:
        for vid in meshes[term_b_layer].terminal_boundary_vertices("B"):
            fixed[vid] = 0.0

    if coup_rows:
        coo_rows.append(np.asarray(coup_rows, dtype=np.int32))
        coo_cols.append(np.asarray(coup_cols, dtype=np.int32))
        coo_vals.append(np.asarray(coup_vals, dtype=np.float64))

    if not coo_rows:
        raise Exception("Empty FEM system.")

    all_rows = np.concatenate(coo_rows)
    all_cols = np.concatenate(coo_cols)
    all_vals = np.concatenate(coo_vals)
    K_full = sp.coo_matrix((all_vals, (all_rows, all_cols)), shape=(n_nodes, n_nodes)).tocsc()

    # 9. Restrict to connected FEM components linking Terminal A (1 V) and B (0 V)
    is_fixed = np.zeros(n_nodes, dtype=bool)
    V_fixed = np.zeros(n_nodes, dtype=np.float64)
    for nid, val in fixed.items():
        is_fixed[nid] = True
        V_fixed[nid] = val

    _, comp_labels = sp.csgraph.connected_components(K_full, directed=False)
    a_comps = set(int(comp_labels[n]) for n, v in fixed.items() if v == 1.0)
    b_comps = set(int(comp_labels[n]) for n, v in fixed.items() if v == 0.0)
    active_comps = a_comps & b_comps
    if not active_comps:
        raise Exception("No electrical FEM path between Terminal A and Terminal B.")

    in_active = np.isin(comp_labels, list(active_comps))
    free_idx = np.where(in_active & (~is_fixed))[0]
    fixed_idx = np.where(in_active & is_fixed)[0]

    # 10. Solve K_ff V_f = -K_fD V_D (SuperLU COLAMD)
    t_asm = time.perf_counter()
    V = np.zeros(n_nodes, dtype=np.float64)
    V[fixed_idx] = V_fixed[fixed_idx]

    if len(free_idx) > 0:
        K_ff = K_full[free_idx, :][:, free_idx].tocsc()
        rhs = -(K_full[free_idx, :][:, fixed_idx] @ V_fixed[fixed_idx])
        V[free_idx] = spla.spsolve(K_ff, rhs, permc_spec="COLAMD")
    t_solve = time.perf_counter()

    # 11. Exact total power & per-layer Joule resistance breakdown
    parts_power = {}
    for cname, mesh in meshes.items():
        p_layer = mesh.power_dissipated(V)
        if p_layer > 0.0:
            parts_power[cname] = parts_power.get(cname, 0.0) + p_layer

    for vname, g_q, nodes, weights in via_power_records:
        dv = sum(w * V[n] for n, w in zip(nodes, weights))
        p_v = g_q * dv * dv
        if p_v > 0.0:
            parts_power[vname] = parts_power.get(vname, 0.0) + p_v

    p_interface = 0.0
    for g_q, nodes, weights in interface_power_records:
        dv = sum(w * V[n] for n, w in zip(nodes, weights))
        p_interface += g_q * dv * dv

    p_total = sum(parts_power.values()) + p_interface
    if p_total <= 0.0:
        raise Exception("Zero current extracted (shorted or disconnected terminals).")

    I_nodal = K_full @ V
    a_fixed = [nid for nid in fixed_idx if V_fixed[nid] == 1.0]
    i_in = float(np.sum(I_nodal[a_fixed])) if a_fixed else 0.0

    r_total = 1.0 / p_total
    breakdown = {
        cat: p / (p_total * p_total)
        for cat, p in parts_power.items()
        if p / p_total > 1e-6
    }

    # Peak sheet current density (mA/um at 1V) and per-cut via current (mA/cut at 1V)
    peak_sheet_j_1v = {}
    layer_thickness_um = {}
    for cname, mesh in meshes.items():
        if mesh.n_tris > 0:
            _, _, kmag = mesh.triangle_current_density(V, 1.0)
            peak_sheet_j_1v[cname] = float(np.max(kmag))
        if mesh.thickness_um:
            layer_thickness_um[cname] = mesh.thickness_um

    peak_via_i_1v = {}
    via_hotspots_1v = []
    for vname, n_cuts, bbox_um, qlist in via_poly_records:
        i_poly_ma = 1000.0 * sum(
            g_q * abs(sum(w * V[n] for n, w in zip(nodes, weights)))
            for g_q, nodes, weights in qlist
        )
        i_per_cut_ma = i_poly_ma / n_cuts
        via_hotspots_1v.append((vname, float(i_per_cut_ma), float(n_cuts), bbox_um))
        if i_per_cut_ma > peak_via_i_1v.get(vname, 0.0):
            peak_via_i_1v[vname] = float(i_per_cut_ma)
    via_hotspots_1v.sort(key=lambda t: -t[1])

    ta_b = term_a.bbox()
    tb_b = term_b.bbox()
    term_a_bbox_um = (ta_b.left * dbu, ta_b.bottom * dbu, ta_b.right * dbu, ta_b.top * dbu)
    term_b_bbox_um = (tb_b.left * dbu, tb_b.bottom * dbu, tb_b.right * dbu, tb_b.top * dbu)

    if p_interface / p_total > 1e-3:
        emit_warn("Warning: co-planar interface penalty loss is %.2f%% (consider smaller mesh size)."
                  % (100.0 * p_interface / p_total))
    if i_in > 0.0 and abs(i_in - p_total) / p_total > 1e-3:
        emit_warn("Warning: energy/current mismatch %.2f%% (I_in=%.4g A, P=%.4g W)."
                  % (100.0 * abs(i_in - p_total) / p_total, i_in, p_total))

    # Build EM limits lookup & channel classification + engineering tips
    em_limits = {}
    for cdef in tech.get("conductors", []):
        if cdef.get("em_limit_ma_per_um"):
            em_limits[cdef["name"]] = (float(cdef["em_limit_ma_per_um"]), "mA/um")
    for vdef in tech.get("vias", []):
        if vdef.get("em_limit_ma_per_cut"):
            em_limits[vdef["name"]] = (float(vdef["em_limit_ma_per_cut"]), "mA/cut")

    channel_layers = [c for c in breakdown if cond_meta.get(c, {}).get("is_channel", False)]

    tips = []
    if channel_mode.lower() not in ("off", "none", "false", "0") and term_a_layer == term_b_layer:
        seed_a = cond_regions[term_a_layer].interacting(term_a)
        ch_r = sum(breakdown.get(c, 0.0) for c in channel_layers)
        if seed_a.count() == 1 and not (seed_a & term_b).is_empty() and ch_r < 0.01 * r_total:
            tips.append(
                "Tip: Both probes sit on the same %s polygon (metal-only path). "
                "To measure across a transistor, place Start (A) and End (B) on opposite sides of the cut/gate."
                % term_a_layer
            )

    if channel_mode.lower() in ("both", "all", "true", "1"):
        has_n = any(
            (cond_meta.get(c, {}).get("channel_type", "").lower() == "nmos" or "nmos" in c.lower())
            and breakdown.get(c, 0.0) > 0.01 * r_total
            for c in channel_layers
        )
        has_p = any(
            (cond_meta.get(c, {}).get("channel_type", "").lower() == "pmos" or "pmos" in c.lower())
            and breakdown.get(c, 0.0) > 0.01 * r_total
            for c in channel_layers
        )
        if has_n and has_p:
            tips.append(
                "Tip: Both NMOS and PMOS channels conducted simultaneously. "
                "Switch Transistor Channels to 'NMOS Only' (pull-down) or 'PMOS Only' (pull-up) to isolate one path."
            )

    t_end = time.perf_counter()
    timing = {
        "total": t_end - t_start,
        "prune": t_prune - t_start,
        "mesh": t_mesh - t_prune,
        "assemble": t_asm - t_mesh,
        "solve": t_solve - t_asm,
        "post": t_end - t_solve,
    }
    emit_log("Solved in %.3fs total (assemble %.3fs, solve %.3fs, post %.3fs)"
             % (timing["total"], timing["assemble"], timing["solve"], timing["post"]))

    return ExtractionResult(
        r_total=r_total,
        breakdown=breakdown,
        tech_name=tech.get("name", "custom"),
        channel_mode=channel_mode,
        mesh_size=mesh_size,
        term_a_layer=term_a_layer,
        term_b_layer=term_b_layer,
        n_nodes=node_offset,
        n_tris=total_tris,
        active_layers=list(meshes.keys()),
        elapsed_s=timing["total"],
        timing=timing,
        logs=logs,
        warnings=warnings,
        meshes=meshes,
        voltages=V,
        peak_sheet_j_1v_ma_um=peak_sheet_j_1v,
        layer_thickness_um=layer_thickness_um,
        peak_via_i_1v_ma_cut=peak_via_i_1v,
        channel_layers=channel_layers,
        em_limits=em_limits,
        tips=tips,
        via_hotspots_1v=via_hotspots_1v,
        term_a_bbox_um=term_a_bbox_um,
        term_b_bbox_um=term_b_bbox_um,
    )


def format_report(r_total, breakdown):
    lines = ["Series resistance A -> B:  %.4g ohm" % r_total, "", "Where it sits:"]
    for cat, r in sorted(breakdown.items(), key=lambda t: -t[1]):
        lines.append("  %-18s %10.4g ohm   (%5.1f %%)" % (cat, r, 100.0 * r / r_total))
    return "\n".join(lines)
