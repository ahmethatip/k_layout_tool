"""
Phase 3: Multi-port Kron (Schur-complement) SPICE netlist exporter &
optional auto-extracted MOSFET fingers (Option A + Option B).

Supports:
  - Option A (default, include_mosfets=False):
      Exact Schur-complement reduced passive resistor network (.subckt) across
      layout pin labels or active Start/End probes. Works for passive buses,
      inductors, ESD rails, and schematic-driven back-annotation flows.
  - Option B (include_mosfets=True):
      Auto-extracts every NMOS and PMOS channel polygon into a SPICE MOSFET
      with exact drawn W and L, forces nrs=0 nrd=0 to prevent double-counting
      intrinsic diffusion resistance, wires each finger's D/G/S ports into the
      Kron-reduced FEM interconnect mesh, and emits one unified .subckt.
"""

from collections import defaultdict, deque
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

from .klayout_io import extract_pin_labels, make_point_probe_region
from .solver import (
    DEFAULT_MESH_SIZE,
    DEFAULT_MIN_B,
    DEFAULT_TECH,
    LayerMesh,
    eval_region_expr,
    get_region,
    region_quadrature_points,
    resolve_terminal_conductor,
    stamp_rank1,
)


@dataclass
class SpicePort:
    name: str
    region: object          # pya.Region in DBU
    layer: object = None    # conductor name or None (auto-resolve)
    is_external: bool = True


@dataclass
class ExtractedMosfet:
    name: str
    dev_type: str           # "nmos" or "pmos"
    model: str
    w_um: float
    l_um: float
    d_node: str
    g_node: str
    s_node: str
    b_node: str
    bbox_um: tuple


@dataclass
class SpiceExtractionResult:
    subckt_name: str
    ports: list
    resistors: list         # [(rname, n1, n2, r_ohm)]
    mosfets: list           # [ExtractedMosfet]
    tech_name: str
    include_mosfets: bool
    mesh_size: float
    n_fem_nodes: int
    n_fem_tris: int
    elapsed_s: float
    warnings: list = field(default_factory=list)
    logs: list = field(default_factory=list)
    netlist_text: str = ""


def _sanitize_spice_name(raw, allow_leading_digit=True):
    s = re.sub(r"[^A-Za-z0-9_]", "_", str(raw).strip())
    s = re.sub(r"_+", "_", s).strip("_")
    if not s:
        s = "net"
    if not allow_leading_digit and s[0].isdigit():
        s = "_" + s
    return s


def _edge_pts(edge):
    return (edge.p1.x, edge.p1.y), (edge.p2.x, edge.p2.y)


def _cluster_connected_edges(edge_records):
    """
    Partition a list of `(edge, dname)` into connected edge chains/sides
    using integer endpoint connectivity (exact in DBU).
    Returns list of lists of `(edge, dname)` sorted by descending total edge length.
    """
    n = len(edge_records)
    if n == 0:
        return []
    pt_to_indices = defaultdict(list)
    lengths = []
    for idx, (e, _) in enumerate(edge_records):
        p1, p2 = _edge_pts(e)
        pt_to_indices[p1].append(idx)
        pt_to_indices[p2].append(idx)
        lengths.append(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))

    visited = [False] * n
    groups = []
    for start in range(n):
        if visited[start]:
            continue
        q = deque([start])
        visited[start] = True
        grp = []
        tot_len = 0.0
        while q:
            cur = q.popleft()
            grp.append(edge_records[cur])
            tot_len += lengths[cur]
            p1, p2 = _edge_pts(edge_records[cur][0])
            for pt in (p1, p2):
                for nxt in pt_to_indices[pt]:
                    if not visited[nxt]:
                        visited[nxt] = True
                        q.append(nxt)
        groups.append((tot_len, grp))

    groups.sort(key=lambda t: -t[0])
    return [g for _, g in groups]


class _MultiPortLayerMesh(LayerMesh):
    """
    Extends LayerMesh with per-port terminal localization so vias/contacts
    located directly underneath an external port map to that specific port node.
    """

    def __init__(self, name, region, rsh, dbu, max_area_um2, min_b, node_offset,
                 ext_port_overlaps=None, thickness_um=None):
        union_ov = pya.Region()
        self._ext_ports = []
        if ext_port_overlaps:
            for pname, ov in ext_port_overlaps:
                if ov is not None and not ov.is_empty():
                    union_ov |= ov
                    ov_exp = ov.sized(1)
                    self._ext_ports.append((pname, ov_exp, self._raw_bbox_um(ov_exp, dbu)))
        super().__init__(
            name, region, rsh, dbu, max_area_um2, min_b, node_offset,
            term_a_ov=union_ov if not union_ov.is_empty() else None,
            term_b_ov=None,
            thickness_um=thickness_um,
        )

    @staticmethod
    def _raw_bbox_um(reg, dbu):
        b = reg.bbox()
        return (b.left * dbu, b.bottom * dbu, b.right * dbu, b.top * dbu)

    def locate_mp(self, x, y, port_name_to_id, tol=1e-6):
        """Return (node_tuple, weight_tuple) with external port overrides."""
        for pname, ov_exp, bb in self._ext_ports:
            if self._point_in_region(x, y, ov_exp, bb):
                return (port_name_to_id[pname],), (1.0,)
        # Fallback to interior/boundary mesh vertices (-1/-1 bypasses A/B checks since ports handled above)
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
            keys = ((gx, gy),) if ring == 0 else [
                (gx + dx, gy + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy)
            ]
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
                    mn = min(l0, l1, l2)
                    if mn >= -tol:
                        w0 = max(l0, 0.0)
                        w1 = max(l1, 0.0)
                        w2 = max(l2, 0.0)
                        s = w0 + w1 + w2
                        return (t0_l[t], t1_l[t], t2_l[t]), (w0 / s, w1 / s, w2 / s)
                    if mn > best_min_l:
                        best_min_l = mn
                        best = (t, l0, l1, l2)
            if best_min_l >= -1e-3:
                t, l0, l1, l2 = best
                w0, w1, w2 = max(l0, 0.0), max(l1, 0.0), max(l2, 0.0)
                s = w0 + w1 + w2
                if s > 0.0:
                    return (t0_l[t], t1_l[t], t2_l[t]), (w0 / s, w1 / s, w2 / s)
        return None

    def vertices_in_region(self, reg_exp):
        """Return global vertex indices of this mesh lying inside `reg_exp`."""
        if self.n_verts == 0 or reg_exp is None or reg_exp.is_empty():
            return []
        bb = self._raw_bbox_um(reg_exp, self.dbu)
        cand = np.where(
            (self.coords[:, 0] >= bb[0] - 1e-9) & (self.coords[:, 0] <= bb[2] + 1e-9) &
            (self.coords[:, 1] >= bb[1] - 1e-9) & (self.coords[:, 1] <= bb[3] + 1e-9)
        )[0]
        if len(cand) == 0:
            return []
        inv_dbu = 1.0 / self.dbu
        hits = []
        for vid in cand:
            ix = int(round(self.coords[vid, 0] * inv_dbu))
            iy = int(round(self.coords[vid, 1] * inv_dbu))
            if not reg_exp.interacting(pya.Region(pya.Box(ix, iy, ix + 1, iy + 1))).is_empty():
                hits.append(self.node_offset + int(vid))
        return hits


def _prune_multiport(cond_regions, cond_meta, via_defs, raw_layers, seed_attachments):
    """Multi-seed C++ polygon BFS keeping conductors reachable from >= 1 port attachment."""
    active = {name: pya.Region() for name in cond_regions}
    frontier = {}

    def add_shapes(target_name, shapes):
        if shapes.is_empty():
            return
        new = shapes - active[target_name]
        if not new.is_empty():
            active[target_name] = (active[target_name] | new).merged()
            if target_name in frontier:
                frontier[target_name] = (frontier[target_name] | new).merged()
            else:
                frontier[target_name] = new

    for cname, reg in seed_attachments:
        if cname in cond_regions:
            add_shapes(cname, cond_regions[cname].interacting(reg))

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
        cur_frontier = frontier
        frontier = {}
        for cname, freg in cur_frontier.items():
            plane = cond_meta[cname]["plane"]
            for peer in by_plane[plane]:
                if peer != cname:
                    add_shapes(peer, cond_regions[peer].interacting(freg))

            for _, vreg, bots, tops in via_regs:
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

    return {name: reg for name, reg in active.items() if not reg.is_empty()}


def _strip_from_edges(edge_records, dbu, cond_regions):
    """Build thin 2-dbu strips inside matching diffusion conductors along S/D edges."""
    by_cond = defaultdict(pya.Region)
    for e, dname in edge_records:
        x0 = min(e.p1.x, e.p2.x) - 2
        y0 = min(e.p1.y, e.p2.y) - 2
        x1 = max(e.p1.x, e.p2.x) + 2
        y1 = max(e.p1.y, e.p2.y) + 2
        by_cond[dname].insert(pya.Box(x0, y0, x1, y1))

    out = []
    for dname, raw_box_reg in by_cond.items():
        ov = (raw_box_reg.merged() & cond_regions[dname]).merged()
        if not ov.is_empty():
            out.append((dname, ov))
    return out


def _extract_mosfet_fingers(tech, raw_layers, cond_regions, cond_meta,
                            nmos_model, pmos_model, nmos_bulk, pmos_bulk,
                            dbu, emit_warn):
    """
    Identify all NMOS/PMOS channel polygons, measure exact W and L, and build
    internal D/S/G port attachments on adjacent diffusion & poly layers.
    """
    mosfets = []
    # list of (port_name, cond_name, pya.Region)
    internal_attachments = []
    gate_ports = set()

    n_idx = 0
    p_idx = 0

    for cdef in tech.get("conductors", []):
        if not cdef.get("is_channel", False):
            continue
        ch_reg = eval_region_expr(cdef["expr"], raw_layers)
        if ch_reg.is_empty():
            continue

        ctype = str(cdef.get("channel_type", "")).lower()
        if not ctype:
            cname_l = cdef["name"].lower()
            if "nmos" in cname_l or "nch" in cname_l or "nfet" in cname_l:
                ctype = "nmos"
            elif "pmos" in cname_l or "pch" in cname_l or "pfet" in cname_l:
                ctype = "pmos"
            else:
                ctype = "nmos"

        ch_plane = cdef["plane"]
        diff_cands = [cn for cn, m in cond_meta.items() if m["plane"] == ch_plane and cn in cond_regions]
        # Prefer POLY plane conductors for gate attachment
        poly_cands = [cn for cn, m in cond_meta.items()
                      if m["plane"].upper() == "POLY" and cn in cond_regions]
        if not poly_cands:
            poly_cands = [cn for cn, m in cond_meta.items() if m["plane"] != ch_plane and cn in cond_regions]

        for ch_poly in ch_reg.each():
            area_um2 = ch_poly.area() * dbu * dbu
            if area_um2 <= 1e-6:
                continue
            ch_r = pya.Region(ch_poly)
            ch_edges = ch_r.edges()

            edge_records = []
            for dname in diff_cands:
                shared = ch_edges & cond_regions[dname].edges()
                if not shared.is_empty():
                    for e in shared.each():
                        edge_records.append((e, dname))

            sides = _cluster_connected_edges(edge_records)
            if len(sides) < 2:
                emit_warn("Skipped channel polygon at (%.2f, %.2f): found %d S/D edge side(s)."
                          % (ch_poly.bbox().center().x * dbu, ch_poly.bbox().center().y * dbu, len(sides)))
                continue

            side_a = sides[0]
            side_b = sides[1]
            len_a = sum(math.hypot(e.p2.x - e.p1.x, e.p2.y - e.p1.y) for e, _ in side_a) * dbu
            len_b = sum(math.hypot(e.p2.x - e.p1.x, e.p2.y - e.p1.y) for e, _ in side_b) * dbu
            w_um = 0.5 * (len_a + len_b)
            if w_um <= 1e-6:
                continue
            l_um = area_um2 / w_um

            # Deterministic node ordering: S = first side, D = second side (flipped if x/y later swapped by external net)
            if ctype == "nmos":
                n_idx += 1
                mname = "M_n%d" % n_idx
                model = nmos_model
                bulk = nmos_bulk
                prefix = "m_n%d" % n_idx
            else:
                p_idx += 1
                mname = "M_p%d" % p_idx
                model = pmos_model
                bulk = pmos_bulk
                prefix = "m_p%d" % p_idx

            s_node = "%s_s" % prefix
            d_node = "%s_d" % prefix
            g_node = "%s_g" % prefix

            strips_a = _strip_from_edges(side_a, dbu, cond_regions)
            strips_b = _strip_from_edges(side_b, dbu, cond_regions)
            if not strips_a or not strips_b:
                emit_warn("Skipped %s: could not anchor S/D edges onto diffusion." % mname)
                continue

            for dname, reg in strips_a:
                internal_attachments.append((s_node, dname, reg))
            for dname, reg in strips_b:
                internal_attachments.append((d_node, dname, reg))

            attached_gate = False
            for pname in poly_cands:
                g_ov = (ch_r & cond_regions[pname]).merged()
                if not g_ov.is_empty():
                    internal_attachments.append((g_node, pname, g_ov))
                    attached_gate = True
                    break
            if not attached_gate:
                emit_warn("Warning: %s gate has no active Poly conductor underneath." % mname)

            gate_ports.add(g_node)
            b = ch_poly.bbox()
            bbox_um = (b.left * dbu, b.bottom * dbu, b.right * dbu, b.top * dbu)
            mosfets.append(ExtractedMosfet(
                name=mname,
                dev_type=ctype,
                model=model,
                w_um=w_um,
                l_um=l_um,
                d_node=d_node,
                g_node=g_node,
                s_node=s_node,
                b_node=bulk,
                bbox_um=bbox_um,
            ))

    return mosfets, internal_attachments, gate_ports


def extract_spice(
    layout,
    top,
    tech=None,
    ports=None,
    mesh_size=DEFAULT_MESH_SIZE,
    min_b=DEFAULT_MIN_B,
    include_mosfets=False,
    nmos_model=None,
    pmos_model=None,
    nmos_bulk=None,
    pmos_bulk=None,
    nrs_nrd_zero=None,
    prune_tol=1e-6,
    subckt_name=None,
    probe_um=0.30,
    log=None,
):
    """
    Extract an exact Kron-reduced SPICE `.subckt` from `layout`/`top`.

    - `ports`: optional list of `SpicePort` or `(name, pya.Region, layer_or_None)`
      tuples. When `None`, all layout pin labels from `tech["label_layers"]`
      and conductor layers are used.
    - `include_mosfets=False` (Option A): exports only the Kron-reduced passive
      resistor network between `ports`.
    - `include_mosfets=True` (Option B): also extracts every NMOS/PMOS channel
      polygon as a SPICE MOSFET with drawn `W`/`L` and wires parasitic
      resistors to every finger's `D`, `G`, and `S` ports.
    """
    t_start = time.perf_counter()
    dbu = layout.dbu
    tech = tech or DEFAULT_TECH
    mesh_size = float(mesh_size)
    prune_tol = float(prune_tol)
    subckt = _sanitize_spice_name(subckt_name or top.name or "extracted_cell", allow_leading_digit=False)

    spice_cfg = tech.get("spice", {})
    nmos_model = nmos_model or spice_cfg.get("nmos_model", "nmos")
    pmos_model = pmos_model or spice_cfg.get("pmos_model", "pmos")
    nmos_bulk = _sanitize_spice_name(nmos_bulk or spice_cfg.get("nmos_bulk", "VSS"))
    pmos_bulk = _sanitize_spice_name(pmos_bulk or spice_cfg.get("pmos_bulk", "VDD"))
    if nrs_nrd_zero is None:
        nrs_nrd_zero = bool(spice_cfg.get("nrs_nrd_zero", True))

    logs = []
    warnings = []

    def emit_log(msg):
        logs.append(msg)
        if log is not None:
            log(msg)

    def emit_warn(msg):
        warnings.append(msg)
        emit_log(msg)

    # 1. Read raw layers & build PASSIVE conductor regions (channels kept separate)
    raw_layers = {name: get_region(layout, top, ld, merged=True)
                  for name, ld in tech["layers"].items()}

    cond_regions = {}
    cond_meta = {}
    for cdef in tech["conductors"]:
        if cdef.get("is_channel", False):
            continue
        reg = eval_region_expr(cdef["expr"], raw_layers)
        if not reg.is_empty():
            cond_regions[cdef["name"]] = reg
            cond_meta[cdef["name"]] = cdef

    if not cond_regions:
        raise Exception("No passive conductor layers found for %s." % tech.get("name", "tech"))

    priority = [c for c in tech.get("terminal_priority", []) if c in cond_regions]
    for c in cond_regions:
        if c not in priority:
            priority.append(c)

    # 2. Gather External Ports
    raw_ports = []
    if ports is None:
        pins = extract_pin_labels(layout, top, tech)
        if not pins:
            raise Exception(
                "No pin labels found in %s. Switch Port Source to 'Start (A) & End (B) Probes' "
                "or add pin Text labels on metal label layers." % top.name
            )
        for p in pins:
            raw_ports.append(SpicePort(
                name=p.text,
                region=make_point_probe_region(p.x_um, p.y_um, probe_um, dbu),
                layer=p.conductor if p.conductor in cond_regions else None,
                is_external=True,
            ))
    else:
        for item in ports:
            if isinstance(item, SpicePort):
                raw_ports.append(item)
            else:
                nm, reg, lay = item
                raw_ports.append(SpicePort(name=nm, region=reg, layer=lay, is_external=True))

    if not raw_ports:
        raise Exception("No external ports specified for SPICE extraction.")

    ext_port_order = []
    ext_attachments = []  # [(port_name, cond_name, reg)]
    ext_ov_by_cond = defaultdict(list)  # cond_name -> [(port_name, reg)]

    for sp_item in raw_ports:
        pname = _sanitize_spice_name(sp_item.name)
        if pname not in ext_port_order:
            ext_port_order.append(pname)
        reg = sp_item.region.merged()
        if reg.is_empty():
            raise Exception("Port %s has empty geometry." % pname)
        chosen_layer = resolve_terminal_conductor(
            reg, cond_regions, priority, sp_item.layer, pname, emit_log, emit_warn
        )
        ov = (cond_regions[chosen_layer] & reg).merged()
        ext_attachments.append((pname, chosen_layer, ov))
        ext_ov_by_cond[chosen_layer].append((pname, ov))

    # 3. Mode B: Extract MOSFET fingers & internal D/S/G port attachments
    mosfets = []
    internal_attachments = []  # [(port_name, cond_name, reg)]
    gate_port_set = set()
    if include_mosfets:
        mosfets, internal_attachments, gate_port_set = _extract_mosfet_fingers(
            tech, raw_layers, cond_regions, cond_meta,
            nmos_model, pmos_model, nmos_bulk, pmos_bulk,
            dbu, emit_warn,
        )
        if not mosfets:
            emit_warn("Note: Option B enabled, but no NMOS/PMOS channel polygons were found.")

    # Assign unified port node IDs: 0 .. P-1
    all_port_names = list(ext_port_order)
    port_id_map = {nm: i for i, nm in enumerate(all_port_names)}
    for pname, _, _ in internal_attachments:
        if pname not in port_id_map:
            port_id_map[pname] = len(all_port_names)
            all_port_names.append(pname)
    n_ports = len(all_port_names)
    ext_port_set = set(ext_port_order)

    # 4. Multi-seed polygon pruning across active conductors
    seeds = [(cname, reg) for _, cname, reg in (ext_attachments + internal_attachments)]
    pruned_conds = _prune_multiport(cond_regions, cond_meta, tech["vias"], raw_layers, seeds)
    if not pruned_conds:
        raise Exception("No conducting geometry connected to any port.")

    # 5. Build conforming 2D meshes per conductor (mesh vertices start at offset `n_ports`)
    meshes = {}
    node_offset = n_ports
    total_tris = 0
    for cname, reg in pruned_conds.items():
        meta = cond_meta[cname]
        h_layer = mesh_size * float(meta.get("mesh_scale", 1.0))
        max_area_um2 = 0.433 * h_layer * h_layer
        ext_ovs = [(pn, (ov & reg).merged()) for pn, ov in ext_ov_by_cond.get(cname, []) if not (ov & reg).is_empty()]
        mesh = _MultiPortLayerMesh(
            cname, reg, meta["rsh"], dbu, max_area_um2, min_b, node_offset,
            ext_port_overlaps=ext_ovs,
            thickness_um=meta.get("thickness_um"),
        )
        meshes[cname] = mesh
        node_offset += mesh.n_verts
        total_tris += mesh.n_tris

    n_total_nodes = node_offset
    emit_log("SPICE FEM: %d ports (%d external, %d MOS nodes), %d mesh nodes, %d tris across %d layers"
             % (n_ports, len(ext_port_order), n_ports - len(ext_port_order),
                n_total_nodes - n_ports, total_tris, len(meshes)))

    # 6. Assemble intra-layer stiffness + co-planar mortar + via quadrature
    coo_rows, coo_cols, coo_vals = [], [], []
    for mesh in meshes.values():
        r, c, v = mesh.assemble_stiffness()
        if len(r):
            coo_rows.append(r)
            coo_cols.append(c)
            coo_vals.append(v)

    coup_rows, coup_cols, coup_vals = [], [], []

    # Co-planar lateral interface coupling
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
                gp = (0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0))

                for edge in shared.each():
                    x0, y0 = edge.p1.x * dbu, edge.p1.y * dbu
                    x1, y1 = edge.p2.x * dbu, edge.p2.y * dbu
                    L = math.hypot(x1 - x0, y1 - y0)
                    if L <= 1e-9:
                        continue
                    n_seg = max(2, int(math.ceil(L / h_sample)))
                    ds = L / n_seg
                    g_pt = 0.5 * g_per_um * ds
                    for s_idx in range(n_seg):
                        for xi in gp:
                            t_param = (s_idx + xi) / n_seg
                            xq = x0 + t_param * (x1 - x0)
                            yq = y0 + t_param * (y1 - y0)
                            loc1 = m1.locate_mp(xq, yq, port_id_map)
                            loc2 = m2.locate_mp(xq, yq, port_id_map)
                            if loc1 is None or loc2 is None:
                                continue
                            nodes = loc1[0] + loc2[0]
                            weights = loc1[1] + tuple(-w for w in loc2[1])
                            stamp_rank1(coup_rows, coup_cols, coup_vals, nodes, weights, g_pt)

    # Inter-layer via & contact coupling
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
                    qpts = region_quadrature_points(pya.Region(poly), dbu)
                    for xq, yq, wq in qpts:
                        loc_b = m_bot.locate_mp(xq, yq, port_id_map)
                        loc_t = m_top.locate_mp(xq, yq, port_id_map)
                        if loc_b is None or loc_t is None:
                            continue
                        g_q = g_total * wq
                        nodes = loc_b[0] + loc_t[0]
                        weights = loc_b[1] + tuple(-w for w in loc_t[1])
                        stamp_rank1(coup_rows, coup_cols, coup_vals, nodes, weights, g_q)

    # 7. Bind port attachments onto mesh vertices via node contraction (and collision shorts)
    node_map = np.arange(n_total_nodes, dtype=np.int32)
    short_pairs = []  # [(p1, p2, g_short)]

    def bind_attachment(pname, cname, reg, expand_dbu, fallback_rsh_mult):
        pid = port_id_map[pname]
        if cname not in meshes or reg.is_empty():
            return
        mesh = meshes[cname]
        verts = mesh.vertices_in_region(reg.sized(expand_dbu))
        if verts:
            for v in verts:
                cur = int(node_map[v])
                if cur == v:
                    node_map[v] = pid
                elif cur != pid:
                    short_pairs.append((cur, pid, 1e6))
        else:
            b = reg.bbox()
            loc = mesh.locate_mp(b.center().x * dbu, b.center().y * dbu, port_id_map)
            if loc is not None:
                nodes = (pid,) + loc[0]
                weights = (1.0,) + tuple(-w for w in loc[1])
                g_tie = fallback_rsh_mult / max(mesh.rsh, 1e-4)
                stamp_rank1(coup_rows, coup_cols, coup_vals, nodes, weights, g_tie)

    for pname, cname, ov in ext_attachments:
        bind_attachment(pname, cname, ov, expand_dbu=1, fallback_rsh_mult=1e4)

    for pname, cname, reg in internal_attachments:
        bind_attachment(pname, cname, reg, expand_dbu=2, fallback_rsh_mult=1e4)

    for p1, p2, g_s in short_pairs:
        stamp_rank1(coup_rows, coup_cols, coup_vals, (p1, p2), (1.0, -1.0), g_s)

    if coup_rows:
        coo_rows.append(np.asarray(coup_rows, dtype=np.int32))
        coo_cols.append(np.asarray(coup_cols, dtype=np.int32))
        coo_vals.append(np.asarray(coup_vals, dtype=np.float64))

    if not coo_rows:
        raise Exception("Empty SPICE FEM stiffness system.")

    all_rows = node_map[np.concatenate(coo_rows)]
    all_cols = node_map[np.concatenate(coo_cols)]
    all_vals = np.concatenate(coo_vals)

    K = sp.coo_matrix((all_vals, (all_rows, all_cols)), shape=(n_total_nodes, n_total_nodes)).tocsc()

    # 8. Connected-component Schur-complement (Kron) reduction
    n_comp, comp_labels = sp.csgraph.connected_components(K, directed=False)
    Y_port = np.zeros((n_ports, n_ports), dtype=np.float64)
    node_ids = np.arange(n_total_nodes)

    for comp_id in range(n_comp):
        p_idx = np.where((comp_labels == comp_id) & (node_ids < n_ports))[0]
        if len(p_idx) < 2:
            continue
        i_idx = np.where((comp_labels == comp_id) & (node_ids >= n_ports))[0]
        K_BB = K[p_idx, :][:, p_idx].toarray()
        if len(i_idx) > 0:
            K_II = K[i_idx, :][:, i_idx].tocsc()
            K_IB = K[i_idx, :][:, p_idx].toarray()
            lu = spla.splu(K_II, permc_spec="COLAMD")
            X = lu.solve(K_IB)
            Y_c = K_BB - (K_IB.T @ X)
        else:
            Y_c = K_BB
        Y_c = 0.5 * (Y_c + Y_c.T)
        Y_port[np.ix_(p_idx, p_idx)] += Y_c

    if include_mosfets and mosfets:
        # Keep only MOSFETs electrically connected (on D, G, or S) to at least one external port
        ext_comps = set(int(comp_labels[port_id_map[pn]]) for pn in ext_port_set)
        mosfets = [
            m for m in mosfets
            if any(
                pn in port_id_map and int(comp_labels[port_id_map[pn]]) in ext_comps
                for pn in (m.d_node, m.g_node, m.s_node)
            )
        ]

    # 9. Promote floating gate components (e.g. standalone multi-finger transistor probed only at S & D)
    rename_map = {}
    if include_mosfets and mosfets and gate_port_set:
        active_gates = set(m.g_node for m in mosfets)
        promoted_idx = 0
        for comp_id in range(n_comp):
            p_idx = np.where((comp_labels == comp_id) & (node_ids < n_ports))[0]
            if len(p_idx) == 0:
                continue
            p_names = [all_port_names[p] for p in p_idx]
            if any(pn in ext_port_set for pn in p_names):
                continue
            g_cands = [pn for pn in p_names if pn in active_gates]
            if g_cands:
                promoted_idx += 1
                base_g = "GATE" if promoted_idx == 1 else ("GATE_%d" % promoted_idx)
                while base_g in port_id_map or base_g in ext_port_order:
                    promoted_idx += 1
                    base_g = "GATE_%d" % promoted_idx
                rep = g_cands[0]
                rename_map[rep] = base_g
                ext_port_order.append(base_g)

    def final_node_name(pid):
        nm = all_port_names[pid]
        return rename_map.get(nm, nm)

    # 10. Extract reduced resistors & format SPICE .subckt
    keep_comps = set(int(comp_labels[port_id_map[pn]]) for pn in ext_port_set)
    for nm in rename_map:
        keep_comps.add(int(comp_labels[port_id_map[nm]]))

    resistors = []
    r_idx = 0
    for i in range(n_ports):
        if int(comp_labels[i]) not in keep_comps:
            continue
        ni = final_node_name(i)
        for j in range(i + 1, n_ports):
            if int(comp_labels[j]) != int(comp_labels[i]):
                continue
            nj = final_node_name(j)
            if ni == nj:
                continue
            g_ij = -float(Y_port[i, j])
            g_ref = max(abs(float(Y_port[i, i])), abs(float(Y_port[j, j])), 1e-18)
            if g_ij > max(1e-12, prune_tol * g_ref):
                r_idx += 1
                r_ohm = 1.0 / g_ij
                resistors.append(("R_%d" % r_idx, ni, nj, r_ohm))

    if include_mosfets and mosfets:
        for m in mosfets:
            m.d_node = rename_map.get(m.d_node, m.d_node)
            m.g_node = rename_map.get(m.g_node, m.g_node)
            m.s_node = rename_map.get(m.s_node, m.s_node)
        if any(mx.dev_type == "nmos" for mx in mosfets) and nmos_bulk not in ext_port_order:
            ext_port_order.append(nmos_bulk)
        if any(mx.dev_type == "pmos" for mx in mosfets) and pmos_bulk not in ext_port_order:
            ext_port_order.append(pmos_bulk)

    if not resistors:
        if include_mosfets:
            emit_warn("Note: 0 interconnect resistors emitted (external ports may tie directly to single-point MOSFET ports).")
        else:
            emit_warn(
                "Note: 0 passive resistors emitted because every connected net has at most 1 port. "
                "Add multiple ports on the same net, use Start/End probes on one conductive path, "
                "or enable 'Include auto-extracted MOSFET fingers (Option B)'."
            )

    elapsed_s = time.perf_counter() - t_start
    mode_desc = "Full Post-Layout (Interconnect R + Extracted MOSFETs)" if include_mosfets else "Passive Multi-Port Interconnect (Option A)"
    lines = [
        "* Extracted by series_r_fem (2.5D Conforming Triangular FEM + Kron Reduction)",
        "* Tech: %s | Mode: %s | Mesh: %.3g um | Prune tol: %.1e" % (
            tech.get("name", "custom"), mode_desc, mesh_size, prune_tol
        ),
        "* FEM: %d mesh nodes, %d triangles -> %d reduced R, %d MOSFET fingers (%.3fs)" % (
            n_total_nodes - n_ports, total_tris, len(resistors), len(mosfets), elapsed_s
        ),
    ]
    if warnings:
        for w in warnings:
            lines.append("* %s" % w)
    lines.append(".subckt %s %s" % (subckt, " ".join(ext_port_order)))
    if resistors:
        lines.append("* --- Kron-reduced parasitic resistance network ---")
        for rname, n1, n2, r_val in resistors:
            lines.append("%s %s %s %.6g" % (rname, n1, n2, r_val))
    if mosfets:
        lines.append("* --- Auto-extracted MOSFET fingers (nrs=0 nrd=0 avoids double-counting diff R) ---")
        nrs_str = " nrs=0 nrd=0" if nrs_nrd_zero else ""
        for m in mosfets:
            lines.append(
                "%s %s %s %s %s %s w=%.4gu l=%.4gu%s"
                % (m.name, m.d_node, m.g_node, m.s_node, m.b_node, m.model, m.w_um, m.l_um, nrs_str)
            )
    lines.append(".ends %s" % subckt)
    netlist_text = "\n".join(lines) + "\n"

    emit_log("SPICE export built in %.3fs: %d ports, %d R, %d MOSFETs"
             % (elapsed_s, len(ext_port_order), len(resistors), len(mosfets)))

    return SpiceExtractionResult(
        subckt_name=subckt,
        ports=ext_port_order,
        resistors=resistors,
        mosfets=mosfets,
        tech_name=tech.get("name", "custom"),
        include_mosfets=include_mosfets,
        mesh_size=mesh_size,
        n_fem_nodes=n_total_nodes - n_ports,
        n_fem_tris=total_tris,
        elapsed_s=elapsed_s,
        warnings=warnings,
        logs=logs,
        netlist_text=netlist_text,
    )
