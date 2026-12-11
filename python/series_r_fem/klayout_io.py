"""
KLayout data extraction helpers:
  - Auto-discover and match technology JSON files against the active KLayout PDK
  - Extract pin/port Text labels from label & conductor layers (recursive)
  - Extract KLayout Rulers (Annotations) as point-to-point multimeter probes
  - Extract Selected Shapes/Labels (Shift+Click) with full hierarchy transforms
  - Generate a starter technology JSON directly from KLayout's Layer Properties
"""

from dataclasses import dataclass
import json
import os
import re

try:
    import pya
except ImportError:
    import klayout.db as pya

from .solver import DEFAULT_TECH, eval_region_expr, get_region


@dataclass
class PinLabel:
    text: str
    x_um: float
    y_um: float
    conductor: str
    gds_layer: tuple  # (layer, datatype)

    def display_name(self):
        return "%s  [%s]  (%.2f, %.2f)" % (self.text, self.conductor, self.x_um, self.y_um)


@dataclass
class RulerProbe:
    index: int
    x1_um: float
    y1_um: float
    x2_um: float
    y2_um: float

    def display_name(self):
        return "Ruler #%d: (%.2f, %.2f) -> (%.2f, %.2f)" % (
            self.index + 1, self.x1_um, self.y1_um, self.x2_um, self.y2_um
        )


@dataclass
class SelectedProbe:
    index: int
    region: object          # pya.Region in top-cell DBU
    conductor: object       # str or None
    gds_layer: tuple
    description: str


# ---------------- Technology File Discovery & Loading --------------------
def package_root():
    """Return root directory of the repository / Salt package."""
    here = os.path.dirname(os.path.abspath(__file__))
    # .../python/series_r_fem -> two levels up
    root = os.path.abspath(os.path.join(here, "..", ".."))
    return root


def discover_tech_files(layout_path=None):
    """
    Find available tech JSON files in:
      1. Layout's directory (`tech*.json`)
      2. Package's `tech/` directory
      3. Package root (`tech*.json`)
    Returns list of (display_name, file_path, tech_dict).
    """
    search_dirs = []
    if layout_path:
        ldir = os.path.dirname(os.path.abspath(layout_path))
        if os.path.isdir(ldir):
            search_dirs.append(ldir)

    root = package_root()
    for d in (os.path.join(root, "tech"), root):
        if os.path.isdir(d) and d not in search_dirs:
            search_dirs.append(d)

    seen_paths = set()
    found = []
    for d in search_dirs:
        try:
            entries = sorted(os.listdir(d))
        except OSError:
            continue
        for fn in entries:
            if not fn.lower().endswith(".json"):
                continue
            if not (fn.lower().startswith("tech") or d.endswith("tech")):
                continue
            full = os.path.abspath(os.path.join(d, fn))
            if full in seen_paths:
                continue
            try:
                with open(full, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict) and "layers" in data and "conductors" in data:
                    seen_paths.add(full)
                    label = "%s (%s)" % (data.get("name", fn), fn)
                    found.append((label, full, data))
            except Exception:
                continue

    if not found:
        found.append((DEFAULT_TECH["name"], None, DEFAULT_TECH))
    return found


def load_tech_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def match_tech_for_cellview(cv, tech_entries):
    """Return index into `tech_entries` matching KLayout's active technology name."""
    active_tech = ""
    try:
        active_tech = str(cv.technology() or "")
    except Exception:
        pass
    if not active_tech:
        return 0
    low = active_tech.lower()
    for idx, (_, _, data) in enumerate(tech_entries):
        patterns = data.get("tech_match", []) + [data.get("name", "")]
        for pat in patterns:
            if pat and pat.lower() in low or (low and low in pat.lower()):
                return idx
    return 0


# ---------------- Probe Geometry Helpers ---------------------------------
def make_point_probe_region(x_um, y_um, probe_size_um, dbu):
    """Build a square pya.Region centered at (x_um, y_um) of width `probe_size_um`."""
    half = max(2, int(round(0.5 * probe_size_um / dbu)))
    cx = int(round(x_um / dbu))
    cy = int(round(y_um / dbu))
    return pya.Region(pya.Box(cx - half, cy - half, cx + half, cy + half))


def _gds_to_conductor_map(tech):
    """Map raw GDS (layer, datatype) -> conductor name (for direct & label layers)."""
    raw_name_to_ld = {k: (int(v[0]), int(v[1])) for k, v in tech.get("layers", {}).items()}
    ld_to_cond = {}
    for cdef in tech.get("conductors", []):
        expr = cdef.get("expr", "").strip()
        if expr in raw_name_to_ld:
            ld_to_cond[raw_name_to_ld[expr]] = cdef["name"]
    for ldef in tech.get("label_layers", []):
        ld = (int(ldef["layer"][0]), int(ldef["layer"][1]))
        ld_to_cond[ld] = ldef["conductor"]
    return ld_to_cond


# ---------------- 1. Extract Pin Labels from Layout ----------------------
def extract_pin_labels(layout, top, tech):
    """
    Recursively collect all Text labels on configured `label_layers` AND on
    direct conductor layers. Returns deduplicated list of PinLabel sorted by name.
    """
    dbu = layout.dbu
    scan_specs = []
    seen_lds = set()

    for ldef in tech.get("label_layers", []):
        ld = (int(ldef["layer"][0]), int(ldef["layer"][1]))
        if ld not in seen_lds:
            seen_lds.add(ld)
            scan_specs.append((ld, ldef["conductor"]))

    raw_layers = tech.get("layers", {})
    for cdef in tech.get("conductors", []):
        expr = cdef.get("expr", "").strip()
        if expr in raw_layers:
            ld = (int(raw_layers[expr][0]), int(raw_layers[expr][1]))
            if ld not in seen_lds:
                seen_lds.add(ld)
                scan_specs.append((ld, cdef["name"]))

    pins = []
    seen_keys = set()
    for ld, cond_name in scan_specs:
        li = layout.find_layer(pya.LayerInfo(ld[0], ld[1]))
        if li is None:
            continue
        it = top.begin_shapes_rec(li)
        while not it.at_end():
            sh = it.shape()
            if sh.is_text():
                txt = sh.text
                pt = it.trans() * pya.Point(txt.x, txt.y)
                x_um = pt.x * dbu
                y_um = pt.y * dbu
                name = str(txt.string).strip()
                if name:
                    key = (name, cond_name, round(x_um, 3), round(y_um, 3))
                    if key not in seen_keys:
                        seen_keys.add(key)
                        pins.append(PinLabel(name, x_um, y_um, cond_name, ld))
            it.next()

    pins.sort(key=lambda p: (p.text.lower(), p.conductor, p.x_um, p.y_um))
    return pins


# ---------------- 2. Extract Rulers from KLayout View --------------------
def extract_rulers(view):
    """Read all KLayout Rulers (Annotations) from the active LayoutView."""
    rulers = []
    if view is None:
        return rulers
    try:
        for idx, ann in enumerate(view.each_annotation()):
            p1, p2 = ann.p1, ann.p2
            rulers.append(RulerProbe(idx, float(p1.x), float(p1.y), float(p2.x), float(p2.y)))
    except Exception:
        pass
    return rulers


# ---------------- 3. Extract Selected Shapes from KLayout View -----------
def extract_selected_shapes(view, tech, point_probe_um=0.30):
    """
    Extract selected shapes/texts from KLayout's active selection with full
    hierarchical transformation into top-cell coordinates.
    """
    probes = []
    if view is None:
        return probes
    cv = view.active_cellview()
    layout = cv.layout()
    dbu = layout.dbu
    ld_to_cond = _gds_to_conductor_map(tech)

    try:
        for idx, sel in enumerate(view.each_object_selected()):
            if sel.is_cell_inst():
                continue
            sh = sel.shape
            li = layout.get_info(sel.layer)
            ld = (int(li.layer), int(li.datatype))
            cond = ld_to_cond.get(ld)
            tr = sel.trans()

            if sh.is_text():
                pt = tr * pya.Point(sh.text.x, sh.text.y)
                reg = make_point_probe_region(pt.x * dbu, pt.y * dbu, point_probe_um, dbu)
                desc = "Text '%s' on %d/%d (%s)" % (sh.text.string, ld[0], ld[1], cond or "auto")
            elif sh.is_box() or sh.is_polygon() or sh.is_path():
                poly = sh.polygon.transformed(tr)
                reg = pya.Region(poly)
                b = poly.bbox()
                desc = "Shape on %d/%d (%s) at (%.2f, %.2f)" % (
                    ld[0], ld[1], cond or "auto", b.center().x * dbu, b.center().y * dbu
                )
            else:
                continue
            probes.append(SelectedProbe(idx, reg, cond, ld, desc))
    except Exception:
        pass
    return probes


# ---------------- 4. Check Marker Layers Presence ------------------------
def has_marker_terminals(layout, top, tech):
    tcfg = tech.get("terminals", {})
    ra = get_region(layout, top, tcfg.get("term_a", [1000, 0]), merged=False)
    rb = get_region(layout, top, tcfg.get("term_b", [1001, 0]), merged=False)
    return (not ra.is_empty()) and (not rb.is_empty())


def build_conductor_regions(layout, top, tech, include_channels=False):
    """
    Evaluate conductor regions for fast probe-layer detection.
    Returns (cond_regions_dict, ordered_priority_list).
    """
    raw_layers = {
        name: get_region(layout, top, ld, merged=True)
        for name, ld in tech.get("layers", {}).items()
    }
    cond_regions = {}
    for cdef in tech.get("conductors", []):
        if cdef.get("is_channel", False) and not include_channels:
            continue
        reg = eval_region_expr(cdef["expr"], raw_layers)
        if not reg.is_empty():
            cond_regions[cdef["name"]] = reg

    priority = []
    seen = set()
    for name in tech.get("terminal_priority", []):
        if name in cond_regions and name not in seen:
            priority.append(name)
            seen.add(name)
    for name in cond_regions:
        if name not in seen:
            priority.append(name)
            seen.add(name)
    return cond_regions, priority


def detect_conductors_at_region(probe_region, cond_regions, priority_order):
    """Return ordered list of conductor names physically present under `probe_region`."""
    if probe_region is None or probe_region.is_empty() or not cond_regions:
        return []
    return [
        cname
        for cname in priority_order
        if cname in cond_regions and not (cond_regions[cname] & probe_region).is_empty()
    ]


# ---------------- 5. Auto-Generate Tech JSON from KLayout View -----------
def scaffold_tech_from_view(view):
    """
    Extract layer names & GDS (layer, datatype) directly from KLayout's active
    Layer Properties panel and synthesize a ready-to-edit tech JSON template
    for ANY PDK / technology.
    """
    cv = view.active_cellview()
    tech_name = ""
    try:
        tech_name = str(cv.technology() or "")
    except Exception:
        pass
    if not tech_name:
        tech_name = "CustomPDK"

    raw_entries = []  # (clean_name, layer, datatype, orig_name)
    seen_ld = set()

    it = view.begin_layers()
    while not it.at_end():
        lp = it.current()
        if lp.source_layer >= 0 and lp.source_datatype >= 0:
            ld = (int(lp.source_layer), int(lp.source_datatype))
            if ld not in seen_ld:
                seen_ld.add(ld)
                orig = str(lp.name or ("L%d_%d" % ld)).strip()
                # Strip trailing " 34/0" suffix that KLayout often appends to names
                base = re.sub(r"\s*\d+/\d+\s*$", "", orig).strip()
                clean = re.sub(r"[^A-Za-z0-9_]", "_", base) or ("L%d_%d" % ld)
                if clean[0].isdigit():
                    clean = "L_" + clean
                raw_entries.append((clean, ld[0], ld[1], orig))
        it.next()

    layers = {}
    metals = []      # (rank, name, ld)
    vias = []        # (rank, name, ld)
    labels = []      # (clean_name, ld)
    contacts = []
    poly_name = None
    comp_name = None
    nplus_name = None
    pplus_name = None
    sab_name = None

    def unique_key(name):
        k = name
        n = 2
        while k in layers:
            k = "%s_%d" % (name, n)
            n += 1
        return k

    for clean, lnum, dnum, orig in raw_entries:
        low = clean.lower()
        # Classify label/pin layers separately
        if any(tok in low for tok in ("label", "pin", "text", "txt", "port")):
            labels.append((clean, [lnum, dnum]))
            continue

        # Heuristic matching for standard CMOS/PDK layer names
        m_met = re.match(r"^(?:metal|met|m)(\d+|top)$", low)
        m_via = re.match(r"^(?:via|v)(\d*)$", low)

        if m_met:
            k = unique_key(clean)
            layers[k] = [lnum, dnum]
            tag = m_met.group(1)
            rank = 99 if tag == "top" else int(tag)
            metals.append((rank, k, [lnum, dnum]))
        elif m_via:
            k = unique_key(clean)
            layers[k] = [lnum, dnum]
            tag = m_via.group(1)
            rank = int(tag) if tag else 1
            vias.append((rank, k, [lnum, dnum]))
        elif any(tok in low for tok in ("cont", "licon", "mcon", "co_")) or low == "co":
            k = unique_key(clean)
            layers[k] = [lnum, dnum]
            contacts.append(k)
        elif poly_name is None and ("poly" in low or low in ("po", "gat", "gate")):
            poly_name = unique_key(clean)
            layers[poly_name] = [lnum, dnum]
        elif comp_name is None and any(tok in low for tok in ("comp", "diff", "activ", "od", "rx", "aa")):
            comp_name = unique_key(clean)
            layers[comp_name] = [lnum, dnum]
        elif nplus_name is None and any(tok in low for tok in ("nplus", "nsdm", "nimp", "nact", "np")):
            nplus_name = unique_key(clean)
            layers[nplus_name] = [lnum, dnum]
        elif pplus_name is None and any(tok in low for tok in ("pplus", "psdm", "pimp", "pact", "pp")):
            pplus_name = unique_key(clean)
            layers[pplus_name] = [lnum, dnum]
        elif sab_name is None and any(tok in low for tok in ("sab", "rpo", "salblock", "silblock")):
            sab_name = unique_key(clean)
            layers[sab_name] = [lnum, dnum]

    metals.sort(key=lambda t: t[0])
    vias.sort(key=lambda t: t[0])

    conductors = []
    if comp_name and nplus_name and poly_name:
        sab_sub = (" - %s" % sab_name) if sab_name else ""
        conductors.append({
            "name": "N+ diffusion", "plane": "SI",
            "expr": "(%s & %s) - %s%s" % (comp_name, nplus_name, poly_name, sab_sub),
            "rsh": 10.0, "mesh_scale": 0.65,
        })
        conductors.append({
            "name": "NMOS channel", "plane": "SI",
            "expr": "%s & %s & %s" % (comp_name, poly_name, nplus_name),
            "rsh": 15000.0, "is_channel": True, "channel_type": "nmos", "mesh_scale": 0.5,
        })
    if comp_name and pplus_name and poly_name:
        sab_sub = (" - %s" % sab_name) if sab_name else ""
        conductors.append({
            "name": "P+ diffusion", "plane": "SI",
            "expr": "(%s & %s) - %s%s" % (comp_name, pplus_name, poly_name, sab_sub),
            "rsh": 10.0, "mesh_scale": 0.65,
        })
        conductors.append({
            "name": "PMOS channel", "plane": "SI",
            "expr": "%s & %s & %s" % (comp_name, poly_name, pplus_name),
            "rsh": 30000.0, "is_channel": True, "channel_type": "pmos", "mesh_scale": 0.5,
        })
    if poly_name:
        conductors.append({
            "name": poly_name, "plane": "POLY", "expr": poly_name,
            "rsh": 10.0, "mesh_scale": 1.0,
        })

    metal_names = []
    for idx, (_, mname, _) in enumerate(metals):
        metal_names.append(mname)
        conductors.append({
            "name": mname, "plane": "M%d" % (idx + 1), "expr": mname,
            "rsh": 0.10 if idx < len(metals) - 1 else 0.05,
            "mesh_scale": round(1.2 + 0.5 * idx, 2),
        })

    via_defs = []
    if contacts and metal_names:
        c0 = contacts[0]
        m0 = metal_names[0]
        for cname in [c["name"] for c in conductors if not c.get("is_channel") and c["name"] not in metal_names]:
            via_defs.append({
                "name": "Contact (%s)" % cname, "layer": c0,
                "bottom": [cname], "top": [m0],
                "r_via": 10.0, "nominal_area": None,
            })

    for idx, (_, vname, _) in enumerate(vias):
        if idx < len(metal_names) - 1:
            via_defs.append({
                "name": vname, "layer": vname,
                "bottom": [metal_names[idx]],
                "top": metal_names[idx + 1:],
                "r_via": 5.0, "nominal_area": None,
            })

    # Pair discovered label layers to their matching conductor
    label_layers = []
    cond_names = [c["name"] for c in conductors if not c.get("is_channel")]
    for lname, ld in labels:
        base = re.sub(r"(_?(label|pin|text|txt|port))$", "", lname, flags=re.IGNORECASE).lower()
        matched = next((cn for cn in cond_names if cn.lower() == base), None)
        if matched is None:
            matched = next((cn for cn in cond_names if base and (base in cn.lower() or cn.lower() in base)), None)
        if matched:
            label_layers.append({"layer": ld, "conductor": matched})

    priority = list(reversed(metal_names)) + [c for c in cond_names if c not in metal_names]

    return {
        "name": tech_name,
        "description": "Auto-generated from KLayout Layer Properties for %s. Update rsh (ohm/sq) and r_via (ohm) from your PDK DRM." % tech_name,
        "tech_match": [tech_name],
        "terminals": {
            "term_a": [1000, 0],
            "term_b": [1001, 0],
            "attach_layer_a": None,
            "attach_layer_b": None,
        },
        "layers": layers,
        "label_layers": label_layers,
        "conductors": conductors,
        "vias": via_defs,
        "terminal_priority": priority,
    }
