"""
Automated verification suite for series_r_fem (run inside KLayout `-b -r`).
Tests:
  1. Straight bar analytical accuracy (exact 0.45000 ohm)
  2. 45-degree diagonal bar analytical accuracy (exact 0.45000 ohm, zero staircasing)
  3. 3x Bar Via1 exact area scaling (expected Via1 = 1.500 ohm)
  4. CMOS Inverter with Metal1_Label (34/10) pins:
       - Pin label auto-extraction (VDD, VSS, OUT, IN)
       - Pull-up (VDD -> OUT, channel_mode="pmos")
       - Pull-down (OUT -> VSS, channel_mode="nmos")
       - Passive-only (VDD -> VSS, channel_mode="off" => open circuit)
       - Multi-polygon short warning on oversized marker box
  5. Voltage & Hotspot Map PNG rendering via matplotlib Agg
  6. Tech file discovery & CLI end-to-end execution
"""

import json
import math
import os
import sys
import tempfile

_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
_PY = os.path.join(_ROOT, "python")
if _PY not in sys.path:
    sys.path.insert(0, _PY)

import pya
from series_r_fem.solver import DEFAULT_TECH, extract
from series_r_fem.klayout_io import (
    discover_tech_files,
    extract_pin_labels,
    make_point_probe_region,
)
from series_r_fem.gui import render_hotspot_png
from series_r_fem.cli import run_cli


def um(v):
    return int(round(v * 1000))


def new_layout():
    ly = pya.Layout()
    ly.dbu = 0.001
    top = ly.create_cell("TOP")
    return ly, top


def lay(ly, l, d=0):
    return ly.layer(pya.LayerInfo(l, d))


def build_cmos_inverter():
    """Build a realistic GF180MCU CMOS inverter with Metal1_Label pins VDD, VSS, OUT, IN."""
    ly, top = new_layout()
    comp, poly = lay(ly, 22), lay(ly, 30)
    pplus, nplus = lay(ly, 31), lay(ly, 32)
    cont, m1, m1_lbl = lay(ly, 33), lay(ly, 34), lay(ly, 34, 10)

    # NMOS (bottom, 2 fingers: L=0.28, W=0.60, S-D-S)
    # x: S0=[0,0.6], G0=[0.6,0.88], D=[0.88,1.48], G1=[1.48,1.76], S1=[1.76,2.36]
    top.shapes(comp).insert(pya.Box(um(0.0), um(0.6), um(2.36), um(1.2)))
    top.shapes(nplus).insert(pya.Box(um(-0.2), um(0.4), um(2.56), um(1.4)))

    # PMOS (top, 2 fingers: L=0.28, W=1.00, S-D-S)
    top.shapes(comp).insert(pya.Box(um(0.0), um(2.0), um(2.36), um(3.0)))
    top.shapes(pplus).insert(pya.Box(um(-0.2), um(1.8), um(2.56), um(3.2)))

    # Shared 2 Poly gates + left gate contact bar
    top.shapes(poly).insert(pya.Box(um(0.60), um(0.4), um(0.88), um(3.2)))
    top.shapes(poly).insert(pya.Box(um(1.48), um(0.4), um(1.76), um(3.2)))
    top.shapes(poly).insert(pya.Box(um(-0.60), um(1.45), um(1.76), um(1.75)))
    top.shapes(cont).insert(pya.Box(um(-0.51), um(1.49), um(-0.29), um(1.71)))
    top.shapes(m1).insert(pya.Box(um(-0.60), um(1.40), um(-0.20), um(1.80)))
    top.shapes(m1_lbl).insert(pya.Text("IN", pya.Trans(um(-0.40), um(1.60))))

    # NMOS contacts (S0, D, S1)
    for cx in (0.30, 1.18, 2.06):
        top.shapes(cont).insert(pya.Box(um(cx - 0.11), um(0.79), um(cx + 0.11), um(1.01)))
    # PMOS contacts (S0, D, S1)
    for cx in (0.30, 1.18, 2.06):
        top.shapes(cont).insert(pya.Box(um(cx - 0.11), um(2.39), um(cx + 0.11), um(2.61)))

    # VSS Metal1 rail (bottom) connected to NMOS S0 & S1
    top.shapes(m1).insert(pya.Box(um(0.0), um(0.0), um(2.40), um(0.40)))
    top.shapes(m1).insert(pya.Box(um(0.14), um(0.30), um(0.46), um(1.10)))
    top.shapes(m1).insert(pya.Box(um(1.90), um(0.30), um(2.22), um(1.10)))
    top.shapes(m1_lbl).insert(pya.Text("VSS", pya.Trans(um(1.20), um(0.20))))

    # VDD Metal1 rail (top) connected to PMOS S0 & S1
    top.shapes(m1).insert(pya.Box(um(0.0), um(3.20), um(2.40), um(3.60)))
    top.shapes(m1).insert(pya.Box(um(0.14), um(2.30), um(0.46), um(3.30)))
    top.shapes(m1).insert(pya.Box(um(1.90), um(2.30), um(2.22), um(3.30)))
    top.shapes(m1_lbl).insert(pya.Text("VDD", pya.Trans(um(1.20), um(3.40))))

    # OUT Metal1 connecting NMOS D + PMOS D out to the right
    top.shapes(m1).insert(pya.Box(um(1.02), um(0.70), um(1.34), um(2.70)))
    top.shapes(m1).insert(pya.Box(um(1.20), um(1.45), um(3.00), um(1.75)))
    top.shapes(m1_lbl).insert(pya.Text("OUT", pya.Trans(um(2.80), um(1.60))))

    return ly, top


def run_all_tests():
    report = []

    # 1. Straight bar (exact 0.45000 ohm)
    ly, top = new_layout()
    m2, ta, tb = lay(ly, 36), lay(ly, 1000), lay(ly, 1001)
    top.shapes(m2).insert(pya.Box(um(-0.2), um(0), um(10.2), um(2.0)))
    top.shapes(ta).insert(pya.Box(um(-0.2), um(0), um(0.0), um(2.0)))
    top.shapes(tb).insert(pya.Box(um(10.0), um(0), um(10.2), um(2.0)))
    res = extract(ly, top, mesh_size=0.25)
    err = abs(res.r_total - 0.45) / 0.45
    assert err < 1e-3, f"Straight bar err={err}"
    report.append(f"PASS Test 1 (Straight bar): {res.r_total:.5f} ohm (err {100*err:.3f}%)")

    # 2. 45-degree diagonal bar (exact 0.45000 ohm)
    ly, top = new_layout()
    m2, ta, tb = lay(ly, 36), lay(ly, 1000), lay(ly, 1001)
    c = s = math.sqrt(0.5)
    def rot(x0, y0, x1, y1):
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        return pya.Polygon([pya.Point(um(x*c - y*s), um(x*s + y*c)) for x, y in pts])
    top.shapes(m2).insert(rot(-0.2, 0.0, 10.2, 2.0))
    top.shapes(ta).insert(rot(-0.2, 0.0, 0.0, 2.0))
    top.shapes(tb).insert(rot(10.0, 0.0, 10.2, 2.0))
    res = extract(ly, top, mesh_size=0.25)
    err = abs(res.r_total - 0.45) / 0.45
    assert err < 2e-3, f"Diagonal bar err={err}"
    report.append(f"PASS Test 2 (45-deg bar): {res.r_total:.5f} ohm (err {100*err:.3f}%)")

    # 3. 3x Bar Via1 (expected Via1 = 1.500 ohm)
    ly, top = new_layout()
    m1, v1, m2, ta, tb = lay(ly, 34), lay(ly, 35), lay(ly, 36), lay(ly, 1000), lay(ly, 1001)
    top.shapes(m1).insert(pya.Box(um(0), um(0), um(2.0), um(1.0)))
    top.shapes(m2).insert(pya.Box(um(1.0), um(0), um(3.0), um(1.0)))
    top.shapes(v1).insert(pya.Box(um(1.10), um(0.37), um(1.88), um(0.63)))
    top.shapes(ta).insert(pya.Box(um(0), um(0), um(0.2), um(1.0)))
    top.shapes(tb).insert(pya.Box(um(2.8), um(0), um(3.0), um(1.0)))
    res = extract(ly, top, mesh_size=0.20)
    r_v1 = res.breakdown.get("Via1", 0.0)
    assert abs(r_v1 - 1.5) < 0.01, f"Bar via got {r_v1}"
    report.append(f"PASS Test 3 (3x Bar Via1): Via1 = {r_v1:.4f} ohm (expected 1.500)")

    # 4. CMOS Inverter: Pin Labels + Channel Modes + Short Warning + Hotspot PNG
    ly, top = build_cmos_inverter()
    pins = extract_pin_labels(ly, top, DEFAULT_TECH)
    pin_map = {p.text: p for p in pins}
    assert set(pin_map.keys()) == {"IN", "OUT", "VDD", "VSS"}, f"Unexpected pins: {pin_map.keys()}"

    # 4a. Pull-up VDD -> OUT (PMOS only)
    pa, pb = pin_map["VDD"], pin_map["OUT"]
    res_pu = extract(
        ly, top, tech=DEFAULT_TECH, mesh_size=0.20, channel_mode="pmos",
        term_a_region=make_point_probe_region(pa.x_um, pa.y_um, 0.30, ly.dbu),
        term_b_region=make_point_probe_region(pb.x_um, pb.y_um, 0.30, ly.dbu),
        attach_a=pa.conductor, attach_b=pb.conductor,
    )
    assert "PMOS channel" in res_pu.breakdown and "NMOS channel" not in res_pu.breakdown
    assert abs(res_pu.breakdown["Contacts (P+)"] - 7.8) < 0.1  # 5.2 + 5.2/2 = 7.8 ohm
    report.append(f"PASS Test 4a (Inverter Pull-Up VDD->OUT): R={res_pu.r_total:.1f} ohm, PMOS={res_pu.breakdown['PMOS channel']:.1f}, P+Cont={res_pu.breakdown['Contacts (P+)']:.2f}")

    # 4b. Pull-down OUT -> VSS (NMOS only)
    pa, pb = pin_map["OUT"], pin_map["VSS"]
    res_pd = extract(
        ly, top, tech=DEFAULT_TECH, mesh_size=0.20, channel_mode="nmos",
        term_a_region=make_point_probe_region(pa.x_um, pa.y_um, 0.30, ly.dbu),
        term_b_region=make_point_probe_region(pb.x_um, pb.y_um, 0.30, ly.dbu),
        attach_a=pa.conductor, attach_b=pb.conductor,
    )
    assert "NMOS channel" in res_pd.breakdown and "PMOS channel" not in res_pd.breakdown
    assert abs(res_pd.breakdown["Contacts (N+)"] - 9.45) < 0.1  # 6.3 + 6.3/2 = 9.45 ohm
    report.append(f"PASS Test 4b (Inverter Pull-Down OUT->VSS): R={res_pd.r_total:.1f} ohm, NMOS={res_pd.breakdown['NMOS channel']:.1f}, N+Cont={res_pd.breakdown['Contacts (N+)']:.2f}")

    # 4c. Passive-only VDD -> VSS must detect open circuit
    pa, pb = pin_map["VDD"], pin_map["VSS"]
    got_open = False
    try:
        extract(
            ly, top, tech=DEFAULT_TECH, mesh_size=0.25, channel_mode="off",
            term_a_region=make_point_probe_region(pa.x_um, pa.y_um, 0.30, ly.dbu),
            term_b_region=make_point_probe_region(pb.x_um, pb.y_um, 0.30, ly.dbu),
            attach_a=pa.conductor, attach_b=pb.conductor,
        )
    except Exception as e:
        got_open = "No conducting path" in str(e)
    assert got_open, "Expected open circuit for passive VDD -> VSS"
    report.append("PASS Test 4c (Passive VDD->VSS open circuit detected)")

    # 4d. Multi-polygon short warning (oversized box covering BOTH VDD and OUT)
    big_a = pya.Region(pya.Box(um(0.0), um(1.4), um(3.0), um(3.6)))
    small_b = make_point_probe_region(pin_map["VSS"].x_um, pin_map["VSS"].y_um, 0.30, ly.dbu)
    res_warn = extract(ly, top, tech=DEFAULT_TECH, mesh_size=0.25, channel_mode="both",
                       term_a_region=big_a, term_b_region=small_b)
    assert any("separate Metal1 polygons" in w for w in res_warn.warnings), f"Expected short warning, got {res_warn.warnings}"
    report.append(f"PASS Test 4d (Accidental net-short warning triggered: {res_warn.warnings[0]})")

    # 5. Hotspot PNG rendering
    with tempfile.TemporaryDirectory() as td:
        png_path = os.path.join(td, "hotspot.png")
        render_hotspot_png(res_pd, "Metal1", png_path)
        sz = os.path.getsize(png_path)
        assert sz > 5000, f"Hotspot PNG too small: {sz}"
        report.append(f"PASS Test 5 (Hotspot PNG rendered cleanly: {sz} bytes)")

        # 6. CLI end-to-end with saved GDS + JSON/CSV output
        gds_path = os.path.join(td, "inv.gds")
        json_path = os.path.join(td, "out.json")
        csv_path = os.path.join(td, "out.csv")
        ly.write(gds_path)
        rc = run_cli([gds_path, "--pin-a", "VDD", "--pin-b", "OUT", "--channel", "pmos", "--json", json_path, "--csv", csv_path])
        assert rc == 0 and os.path.isfile(json_path) and os.path.isfile(csv_path)
        with open(json_path, "r") as f:
            jdata = json.load(f)
        assert abs(jdata["r_total_ohm"] - res_pu.r_total) / res_pu.r_total < 0.02
        report.append(f"PASS Test 6 (CLI --pin-a/--pin-b/--json/--csv): R={jdata['r_total_ohm']:.1f} ohm")

    # 7. Tech discovery
    techs = discover_tech_files()
    names = [t[2]["name"] for t in techs]
    assert "GF180MCU" in names and "SKY130" in names, f"Expected GF180MCU & SKY130, got {names}"
    report.append(f"PASS Test 7 (Tech discovery): {names}")

    return report


if __name__ == "__main__":
    lines = run_all_tests()
    out_text = "\n".join(lines) + "\nALL TESTS PASSED!\n"
    print(out_text)
    out_file = globals().get("out_file")
    if out_file:
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(out_text)
