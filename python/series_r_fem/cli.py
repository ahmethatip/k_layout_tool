"""
Command-line entry point for series_r_fem.

Supports both:
  - KLayout batch mode:
      klayout_app.exe -b -r series_r_extract.py -rd gds=layout.gds [-rd tech=...] [-rd pin_a=VDD -rd pin_b=OUT]
  - Standalone Python:
      python -m series_r_fem layout.gds [--tech tech.json] [--pin-a VDD --pin-b OUT] [--channel both|nmos|pmos|off] [--mesh 0.25] [--json out.json]
"""

import json
import os
import sys

try:
    import pya
except ImportError:
    import klayout.db as pya

from .klayout_io import (
    discover_tech_files,
    extract_pin_labels,
    load_tech_file,
    make_point_probe_region,
)
from .rdb_export import build_hotspot_rdb
from .solver import DEFAULT_MESH_SIZE, DEFAULT_TECH, extract
from .spice_export import SpicePort, extract_spice


def _as_bool(v):
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def run_cli(argv=None, klayout_globals=None):
    kg = klayout_globals or {}
    gds_path = kg.get("gds")
    tech_path = kg.get("tech")
    mesh_sz = float(kg.get("mesh", DEFAULT_MESH_SIZE))
    chan_mode = str(kg.get("channel", "off" if "no_channel" in kg else "both"))
    cell_name = kg.get("cell")
    pin_a_name = kg.get("pin_a")
    pin_b_name = kg.get("pin_b")
    probe_um = float(kg.get("probe", 0.30))
    attach_a = kg.get("attach_a")
    attach_b = kg.get("attach_b")
    drive_v = float(kg.get("voltage", 1.0)) if "voltage" in kg else None
    drive_i_ma = float(kg.get("current_ma")) if "current_ma" in kg else None
    out_json = kg.get("json_out")
    out_csv = kg.get("csv_out")
    out_rdb = kg.get("rdb_out")
    out_spice = kg.get("spice_out")
    spice_mosfets = _as_bool(kg.get("spice_mosfets", False))
    spice_ports_mode = str(kg.get("spice_ports", "pins"))
    spice_prune = float(kg.get("spice_prune", 1e-6))

    args = list(sys.argv[1:] if argv is None else argv)
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--tech" and i + 1 < len(args):
            tech_path = args[i + 1]; i += 2
        elif a == "--mesh" and i + 1 < len(args):
            mesh_sz = float(args[i + 1]); i += 2
        elif a == "--cell" and i + 1 < len(args):
            cell_name = args[i + 1]; i += 2
        elif a == "--channel" and i + 1 < len(args):
            chan_mode = args[i + 1]; i += 2
        elif a == "--no-channel":
            chan_mode = "off"; i += 1
        elif a == "--pin-a" and i + 1 < len(args):
            pin_a_name = args[i + 1]; i += 2
        elif a == "--pin-b" and i + 1 < len(args):
            pin_b_name = args[i + 1]; i += 2
        elif a == "--probe" and i + 1 < len(args):
            probe_um = float(args[i + 1]); i += 2
        elif a == "--attach-a" and i + 1 < len(args):
            attach_a = args[i + 1]; i += 2
        elif a == "--attach-b" and i + 1 < len(args):
            attach_b = args[i + 1]; i += 2
        elif a == "--voltage" and i + 1 < len(args):
            drive_v = float(args[i + 1]); i += 2
        elif a == "--current-ma" and i + 1 < len(args):
            drive_i_ma = float(args[i + 1]); i += 2
        elif a == "--json" and i + 1 < len(args):
            out_json = args[i + 1]; i += 2
        elif a == "--csv" and i + 1 < len(args):
            out_csv = args[i + 1]; i += 2
        elif a == "--rdb" and i + 1 < len(args):
            out_rdb = args[i + 1]; i += 2
        elif a == "--spice" and i + 1 < len(args):
            out_spice = args[i + 1]; i += 2
        elif a == "--spice-mosfets":
            spice_mosfets = True; i += 1
        elif a == "--spice-ports" and i + 1 < len(args):
            spice_ports_mode = args[i + 1]; i += 2
        elif a == "--spice-prune" and i + 1 < len(args):
            spice_prune = float(args[i + 1]); i += 2
        elif not a.startswith("-") and gds_path is None:
            gds_path = a; i += 1
        else:
            i += 1

    if not gds_path:
        print(
            "Usage: python series_r_extract.py <layout.gds> [options]\n"
            "Options:\n"
            "  --tech <file.json>        Technology stack JSON (default: auto-discover or GF180MCU)\n"
            "  --pin-a <LABEL>           Probe Terminal A at Text label (e.g. VDD)\n"
            "  --pin-b <LABEL>           Probe Terminal B at Text label (e.g. OUT)\n"
            "  --probe <um>              Point probe width for labels (default: 0.30)\n"
            "  --attach-a <CONDUCTOR>    Force conductor layer for Terminal A\n"
            "  --attach-b <CONDUCTOR>    Force conductor layer for Terminal B\n"
            "  --channel <mode>          both | nmos | pmos | off (default: both)\n"
            "  --mesh <um>               Base FEM edge size in um (default: 0.25)\n"
            "  --voltage <V>             Applied drive voltage in V for current density (default: 1.0)\n"
            "  --current-ma <mA>         Applied drive current in mA (overrides --voltage)\n"
            "  --cell <NAME>             Cell name (default: top cell)\n"
            "  --json <out.json>         Write JSON report\n"
            "  --csv <out.csv>           Write CSV report\n"
            "  --rdb <out.lyrdb>         Write KLayout Marker Database hotspot report\n"
            "  --spice <out.spice>       Write Kron-reduced SPICE .subckt netlist\n"
            "  --spice-mosfets           Include auto-extracted NMOS/PMOS fingers (Option B)\n"
            "  --spice-ports <mode>      pins | probes (default: pins)\n"
            "  --spice-prune <tol>       Conductance prune ratio vs port G (default: 1e-6)"
        )
        return 1

    layout = pya.Layout()
    layout.read(gds_path)
    top = layout.cell(cell_name) if cell_name else layout.top_cell()
    if top is None:
        raise RuntimeError("Cell %r not found in %s." % (cell_name, gds_path))

    if tech_path:
        tech = load_tech_file(tech_path)
    else:
        found = discover_tech_files(gds_path)
        tech = found[0][2] if found else DEFAULT_TECH

    term_a_reg = None
    term_b_reg = None
    spice_port_names = ("PORT_A", "PORT_B")
    if pin_a_name or pin_b_name:
        if not (pin_a_name and pin_b_name):
            raise RuntimeError("Specify both --pin-a and --pin-b when probing by pin labels.")
        pins = extract_pin_labels(layout, top, tech)
        pa = next((p for p in pins if p.text == pin_a_name), None)
        pb = next((p for p in pins if p.text == pin_b_name), None)
        if pa is None or pb is None:
            avail = sorted(set(p.text for p in pins))
            raise RuntimeError("Pin %r or %r not found. Available labels: %s" % (pin_a_name, pin_b_name, avail))
        term_a_reg = make_point_probe_region(pa.x_um, pa.y_um, probe_um, layout.dbu)
        term_b_reg = make_point_probe_region(pb.x_um, pb.y_um, probe_um, layout.dbu)
        attach_a = attach_a or pa.conductor
        attach_b = attach_b or pb.conductor
        spice_port_names = (pa.text, pb.text)

    need_2port = (not out_spice) or bool(out_json or out_csv or out_rdb or pin_a_name or pin_b_name)
    if need_2port:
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
        if drive_i_ma is None and drive_v is None:
            drive_v = 1.0
        drv_kwargs = {"drive_voltage_v": None if drive_i_ma is not None else drive_v, "drive_current_ma": drive_i_ma}

        print(res.format_report(**drv_kwargs))

        if out_json:
            with open(out_json, "w", encoding="utf-8") as f:
                json.dump(res.to_dict(**drv_kwargs), f, indent=2)
        if out_csv:
            with open(out_csv, "w", encoding="utf-8") as f:
                f.write(res.to_csv(**drv_kwargs) + "\n")
        if out_rdb:
            rdb, _ = build_hotspot_rdb(res, top.name, **drv_kwargs)
            rdb.save(out_rdb)

    if out_spice:
        sp_ports = None
        if spice_ports_mode == "probes":
            if term_a_reg is None or term_b_reg is None:
                from .solver import get_region
                tcfg = tech.get("terminals", {})
                term_a_reg = get_region(layout, top, tcfg.get("term_a", [1000, 0]), merged=True)
                term_b_reg = get_region(layout, top, tcfg.get("term_b", [1001, 0]), merged=True)
            sp_ports = [
                SpicePort(spice_port_names[0], term_a_reg, attach_a),
                SpicePort(spice_port_names[1], term_b_reg, attach_b),
            ]
        sp_res = extract_spice(
            layout, top,
            tech=tech,
            ports=sp_ports,
            mesh_size=mesh_sz,
            include_mosfets=spice_mosfets,
            prune_tol=spice_prune,
            probe_um=probe_um,
            log=print,
        )
        with open(out_spice, "w", encoding="utf-8") as f:
            f.write(sp_res.netlist_text)
        print("Wrote SPICE netlist to %s (%d ports, %d R, %d MOSFETs)"
              % (out_spice, len(sp_res.ports), len(sp_res.resistors), len(sp_res.mosfets)))
    return 0
