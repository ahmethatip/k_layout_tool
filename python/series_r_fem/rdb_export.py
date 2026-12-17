"""
Non-destructive on-canvas hotspot markers via KLayout ReportDatabase (Marker Browser / .lyrdb).

Extracts:
  - Top spatially distinct current-density peaks per non-channel conductor layer
  - Top highest-current vias and contacts (per cut)
  - Separate EM_FAIL (>100%) and EM_WARN (70-100%) violation categories
  - Start (A) and End (B) terminal probe bounding boxes
"""

from collections import defaultdict

import numpy as np

try:
    import pya
except ImportError:
    import klayout.db as pya


def extract_hotspots(res, drive_voltage_v=1.0, drive_current_ma=None, top_k=5, min_sep_um=None):
    """
    Identify top spatially separated metal/conductor hotspots and via/contact hotspots
    for the given drive stimulus.
    """
    v_drop, i_tot_ma, scale = res.drive_scale(drive_voltage_v, drive_current_ma)
    sep = float(min_sep_um) if min_sep_um is not None else max(0.5, 2.0 * res.mesh_size)
    sep2 = sep * sep

    ch = set(res.channel_layers)
    metal_hotspots = []
    via_hotspots = []
    em_fails = []
    em_warns = []

    # 1. Metal / diffusion / poly hotspots (greedy spatial non-maximum suppression)
    for cname, mesh in res.meshes.items():
        if cname in ch or mesh.n_tris == 0:
            continue
        _, _, k_mag = mesh.triangle_current_density(res.voltages, voltage_scale=scale)
        order = np.argsort(-k_mag)
        t_um = mesh.thickness_um
        cx_all = (mesh.p0[:, 0] + mesh.p1[:, 0] + mesh.p2[:, 0]) / 3.0
        cy_all = (mesh.p0[:, 1] + mesh.p1[:, 1] + mesh.p2[:, 1]) / 3.0

        picked_centers = []
        picked_count = 0
        for t in order:
            k_val = float(k_mag[t])
            if k_val <= 1e-9:
                break
            cx = float(cx_all[t])
            cy = float(cy_all[t])
            if any((cx - px) * (cx - px) + (cy - py) * (cy - py) < sep2 for px, py in picked_centers):
                continue
            picked_centers.append((cx, cy))
            picked_count += 1

            j_val = (k_val / t_um) if t_um else None
            lim_entry = res.em_limits.get(cname)
            status, pct = "", None
            if lim_entry and lim_entry[0] > 0.0:
                pct = 100.0 * k_val / lim_entry[0]
                status = "FAIL" if pct > 100.0 else ("WARN" if pct >= 70.0 else "OK")

            verts = [
                (float(mesh.p0[t, 0]), float(mesh.p0[t, 1])),
                (float(mesh.p1[t, 0]), float(mesh.p1[t, 1])),
                (float(mesh.p2[t, 0]), float(mesh.p2[t, 1])),
            ]
            rec = {
                "kind": "conductor",
                "layer": cname,
                "k_ma_um": k_val,
                "j_ma_um2": j_val,
                "em_status": status,
                "em_pct": pct,
                "verts_um": verts,
                "center_um": (cx, cy),
            }
            metal_hotspots.append(rec)
            if status == "FAIL":
                em_fails.append(rec)
            elif status == "WARN":
                em_warns.append(rec)
            if picked_count >= top_k:
                break

    # 2. Via / contact hotspots (top_k per via type)
    by_vname = defaultdict(list)
    for vname, i_1v_ma, n_cuts, bbox_um in res.via_hotspots_1v:
        i_cut = i_1v_ma * scale
        if i_cut <= 1e-9:
            continue
        lim_entry = res.em_limits.get(vname)
        status, pct = "", None
        if lim_entry and lim_entry[0] > 0.0:
            pct = 100.0 * i_cut / lim_entry[0]
            status = "FAIL" if pct > 100.0 else ("WARN" if pct >= 70.0 else "OK")
        by_vname[vname].append({
            "kind": "via",
            "layer": vname,
            "i_ma_cut": float(i_cut),
            "n_cuts": float(n_cuts),
            "bbox_um": bbox_um,
            "em_status": status,
            "em_pct": pct,
        })

    for vname, vlist in by_vname.items():
        vlist.sort(key=lambda d: -d["i_ma_cut"])
        for rec in vlist[:top_k]:
            via_hotspots.append(rec)
            if rec["em_status"] == "FAIL":
                em_fails.append(rec)
            elif rec["em_status"] == "WARN":
                em_warns.append(rec)

    metal_hotspots.sort(key=lambda d: -(d["em_pct"] if d["em_pct"] is not None else d["k_ma_um"]))
    via_hotspots.sort(key=lambda d: -(d["em_pct"] if d["em_pct"] is not None else d["i_ma_cut"]))

    return {
        "metal_hotspots": metal_hotspots,
        "via_hotspots": via_hotspots,
        "em_fails": em_fails,
        "em_warns": em_warns,
        "v_drop": v_drop,
        "i_tot_ma": i_tot_ma,
    }


def _format_hotspot_label(rec):
    em_tag = ""
    if rec["em_status"]:
        em_tag = " [EM: %s %.0f%%]" % (rec["em_status"], rec["em_pct"])
    if rec["kind"] == "conductor":
        if rec["j_ma_um2"] is not None:
            return "%s: %.3g mA/um (%.3g mA/um^2)%s" % (rec["layer"], rec["k_ma_um"], rec["j_ma_um2"], em_tag)
        return "%s: %.3g mA/um%s" % (rec["layer"], rec["k_ma_um"], em_tag)
    return "%s: %.3g mA/cut%s (%.2g cut)" % (rec["layer"], rec["i_ma_cut"], em_tag, rec["n_cuts"])


def _add_hotspot_item(rdb, cell_id, cat_id, rec):
    item = rdb.create_item(cell_id, cat_id)
    if rec["kind"] == "conductor":
        item.add_value(pya.DPolygon([pya.DPoint(x, y) for x, y in rec["verts_um"]]))
    else:
        x0, y0, x1, y1 = rec["bbox_um"]
        item.add_value(pya.DBox(x0, y0, x1, y1))
    item.add_value(_format_hotspot_label(rec))


def build_hotspot_rdb(res, top_cell_name, drive_voltage_v=1.0, drive_current_ma=None, top_k=5):
    """
    Build a `pya.ReportDatabase` containing EM violations, top metal hotspots,
    top via/contact hotspots, and probe bounding boxes.
    Returns `(rdb, counts_dict)`.
    """
    hs = extract_hotspots(res, drive_voltage_v=drive_voltage_v, drive_current_ma=drive_current_ma, top_k=top_k)

    rdb = pya.ReportDatabase("Series R Hotspots (2.5D FEM)")
    rdb.top_cell_name = top_cell_name
    rdb_cell = rdb.create_cell(top_cell_name)
    cell_id = rdb_cell.rdb_id()

    cat_specs = [
        ("EM_FAIL", "Electromigration violations (>100% of limit)", hs["em_fails"]),
        ("EM_WARN", "Electromigration warnings (70-100% of limit)", hs["em_warns"]),
        ("Metal_Hotspots", "Top spatially distinct current-density peaks per conductor layer", hs["metal_hotspots"]),
        ("Via_Hotspots", "Top highest-current vias and contacts", hs["via_hotspots"]),
    ]

    for cname, cdesc, recs in cat_specs:
        cat = rdb.create_category(cname)
        cat.description = cdesc
        cid = cat.rdb_id()
        for rec in recs:
            _add_hotspot_item(rdb, cell_id, cid, rec)

    cat_probes = rdb.create_category("Probes")
    cat_probes.description = "Start (A) and End (B) terminal probe regions"
    p_cid = cat_probes.rdb_id()
    probe_count = 0
    if res.term_a_bbox_um is not None:
        x0, y0, x1, y1 = res.term_a_bbox_um
        it_a = rdb.create_item(cell_id, p_cid)
        it_a.add_value(pya.DBox(x0, y0, x1, y1))
        it_a.add_value("Start Probe A (%s, %.3g V)" % (res.term_a_layer, hs["v_drop"]))
        probe_count += 1
    if res.term_b_bbox_um is not None:
        x0, y0, x1, y1 = res.term_b_bbox_um
        it_b = rdb.create_item(cell_id, p_cid)
        it_b.add_value(pya.DBox(x0, y0, x1, y1))
        it_b.add_value("End Probe B (%s, 0 V)" % res.term_b_layer)
        probe_count += 1

    counts = {
        "em_fails": len(hs["em_fails"]),
        "em_warns": len(hs["em_warns"]),
        "metal_hotspots": len(hs["metal_hotspots"]),
        "via_hotspots": len(hs["via_hotspots"]),
        "probes": probe_count,
        "total_items": len(hs["em_fails"]) + len(hs["em_warns"]) + len(hs["metal_hotspots"]) + len(hs["via_hotspots"]) + probe_count,
    }
    return rdb, counts


def show_hotspots_in_view(view, cv, res, prev_rdb_idx=None, drive_voltage_v=1.0, drive_current_ma=None, top_k=5):
    """
    Load hotspot markers into KLayout's Marker Browser for the active LayoutView.
    Replaces `prev_rdb_idx` if present so repeated runs don't clutter the RDB list.
    Returns `(rdb_idx, counts_dict)`.
    """
    if prev_rdb_idx is not None:
        try:
            view.remove_rdb(prev_rdb_idx)
        except Exception:
            pass

    rdb, counts = build_hotspot_rdb(
        res, cv.cell.name,
        drive_voltage_v=drive_voltage_v,
        drive_current_ma=drive_current_ma,
        top_k=top_k,
    )
    rdb_idx = view.add_rdb(rdb)
    try:
        view.show_rdb(rdb_idx, view.active_cellview_index)
    except Exception:
        pass
    return rdb_idx, counts
