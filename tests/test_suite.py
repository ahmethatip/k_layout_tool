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
    build_conductor_regions,
    detect_conductors_at_region,
    discover_tech_files,
    extract_pin_labels,
    make_point_probe_region,
)
from series_r_fem.gui import render_hotspot_png
from series_r_fem.canvas_overlay import render_canvas_overlay_png
from series_r_fem.rdb_export import build_hotspot_rdb, extract_hotspots
from series_r_fem.spice_export import SpicePort, extract_spice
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

    # 8. Current density, via-cut current, layer detection, and plotting metrics
    # 8a. Straight Metal2 bar (L=10 um, W=2 um, t=0.55 um, R=0.45 ohm): at I=10 mA => K=5.0 mA/um, J=9.091 mA/um^2
    ly_b, top_b = new_layout()
    m2_b, ta_b, tb_b = lay(ly_b, 36), lay(ly_b, 1000), lay(ly_b, 1001)
    top_b.shapes(m2_b).insert(pya.Box(um(-0.2), um(0), um(10.2), um(2.0)))
    top_b.shapes(ta_b).insert(pya.Box(um(-0.2), um(0), um(0.0), um(2.0)))
    top_b.shapes(tb_b).insert(pya.Box(um(10.0), um(0), um(10.2), um(2.0)))
    res_b = extract(ly_b, top_b, mesh_size=0.25)
    _, _, scale_10ma = res_b.drive_scale(drive_current_ma=10.0)
    k_peak_10ma = res_b.peak_sheet_j_1v_ma_um["Metal2"] * scale_10ma
    j_peak_10ma = k_peak_10ma / res_b.layer_thickness_um["Metal2"]
    assert abs(k_peak_10ma - 5.0) / 5.0 < 0.01, f"Expected K=5.0 mA/um, got {k_peak_10ma}"
    assert abs(j_peak_10ma - (5.0 / 0.55)) / (5.0 / 0.55) < 0.01, f"Expected J=9.091, got {j_peak_10ma}"

    # 8b. 3x Bar Via1 at I=9 mA => I_cut = 3.0 mA/cut
    ly_v, top_v = new_layout()
    m1_v, v1_v, m2_v, ta_v, tb_v = lay(ly_v, 34), lay(ly_v, 35), lay(ly_v, 36), lay(ly_v, 1000), lay(ly_v, 1001)
    top_v.shapes(m1_v).insert(pya.Box(um(0), um(0), um(2.0), um(1.0)))
    top_v.shapes(m2_v).insert(pya.Box(um(1.0), um(0), um(3.0), um(1.0)))
    top_v.shapes(v1_v).insert(pya.Box(um(1.10), um(0.37), um(1.88), um(0.63)))
    top_v.shapes(ta_v).insert(pya.Box(um(0), um(0), um(0.2), um(1.0)))
    top_v.shapes(tb_v).insert(pya.Box(um(2.8), um(0), um(3.0), um(1.0)))
    res_v = extract(ly_v, top_v, mesh_size=0.20)
    _, _, scale_9ma = res_v.drive_scale(drive_current_ma=9.0)
    i_cut_9ma = res_v.peak_via_i_1v_ma_cut["Via1"] * scale_9ma
    assert abs(i_cut_9ma - 3.0) / 3.0 < 0.01, f"Expected 3.0 mA/cut, got {i_cut_9ma}"

    # 8c. Layer detection under point probe on inverter + sheet_j/vol_j PNG plots
    ly_i, top_i = build_cmos_inverter()
    cregs, prio = build_conductor_regions(ly_i, top_i, DEFAULT_TECH, include_channels=False)
    # Probe over NMOS source contact area (x=0.30, y=0.90): overlaps Metal1 and N+ diffusion
    probe_sd = make_point_probe_region(0.30, 0.90, 0.20, ly_i.dbu)
    hits_sd = detect_conductors_at_region(probe_sd, cregs, prio)
    assert hits_sd == ["Metal1", "N+ diffusion"], f"Expected ['Metal1', 'N+ diffusion'], got {hits_sd}"

    with tempfile.TemporaryDirectory() as td:
        for metric_name in ("sheet_j", "vol_j", "power"):
            p_png = os.path.join(td, f"map_{metric_name}.png")
            render_hotspot_png(res_pd, "Metal1", p_png, metric=metric_name, drive_current_ma=2.0, show_arrows=True)
            assert os.path.getsize(p_png) > 5000

    report.append(
        f"PASS Test 8 (Current density & layer detect): K={k_peak_10ma:.3f} mA/um, "
        f"J={j_peak_10ma:.3f} mA/um^2, Via1={i_cut_9ma:.3f} mA/cut, hits={hits_sd}"
    )

    # 9. Parasitic R, EM Pass/Warn/Fail utilization, and Context-Aware Diagnostic Tips
    # 9a. Parasitic R excludes PMOS channel on inverter pull-up
    r_para_pu = res_pu.parasitic_r()
    expected_para = sum(r for c, r in res_pu.breakdown.items() if c != "PMOS channel")
    assert abs(r_para_pu - expected_para) < 1e-9
    assert abs(r_para_pu - (res_pu.r_total - res_pu.breakdown["PMOS channel"])) < 0.01 * res_pu.r_total
    assert r_para_pu < 20.0, f"Unexpected parasitic R: {r_para_pu}"

    # 9b. EM status thresholds on Metal2 bar (limit = 1.0 mA/um, W=2 um):
    # I=1.0 mA -> 0.5 mA/um (50% OK); I=1.6 mA -> 0.8 mA/um (80% WARN); I=2.5 mA -> 1.25 mA/um (125% FAIL)
    for i_ma, expected_stat in ((1.0, "OK"), (1.6, "WARN"), (2.5, "FAIL")):
        _, _, sc = res_b.drive_scale(drive_current_ma=i_ma)
        _, _, st = res_b.em_utilization("Metal2", sc)
        assert st == expected_stat, f"Metal2 at {i_ma} mA expected {expected_stat}, got {st}"

    # 9c. EM status on 3x Bar Via1 (limit = 0.25 mA/cut): I=0.9 mA -> 0.3 mA/cut (120% FAIL)
    _, _, sc_v = res_v.drive_scale(drive_current_ma=0.9)
    _, _, st_v = res_v.em_utilization("Via1", sc_v)
    assert st_v == "FAIL", f"Via1 at 0.9 mA expected FAIL, got {st_v}"

    # 9d. Same-polygon diagnostic tip when both probes sit on one Metal2 bar with channel_mode="both"
    ly_sp, top_sp = new_layout()
    m2_sp, ta_sp, tb_sp = lay(ly_sp, 36), lay(ly_sp, 1000), lay(ly_sp, 1001)
    top_sp.shapes(m2_sp).insert(pya.Box(um(0), um(0), um(10), um(2)))
    top_sp.shapes(ta_sp).insert(pya.Box(um(0.5), um(0.5), um(1.0), um(1.5)))
    top_sp.shapes(tb_sp).insert(pya.Box(um(8.0), um(0.5), um(8.5), um(1.5)))
    res_sp = extract(ly_sp, top_sp, mesh_size=0.35, channel_mode="both")
    assert any("same Metal2 polygon" in t for t in res_sp.tips), f"Expected same-polygon tip, got {res_sp.tips}"

    # 9e. Shoot-through diagnostic tip on inverter VDD -> VSS with channel_mode="both"
    p_vdd, p_vss = pin_map["VDD"], pin_map["VSS"]
    res_st = extract(
        ly_i, top_i, tech=DEFAULT_TECH, mesh_size=0.25, channel_mode="both",
        term_a_region=make_point_probe_region(p_vdd.x_um, p_vdd.y_um, 0.30, ly_i.dbu),
        term_b_region=make_point_probe_region(p_vss.x_um, p_vss.y_um, 0.30, ly_i.dbu),
        attach_a=p_vdd.conductor, attach_b=p_vss.conductor,
    )
    assert any("NMOS and PMOS channels conducted simultaneously" in t for t in res_st.tips), f"Expected shoot-through tip, got {res_st.tips}"

    report.append(
        f"PASS Test 9 (Parasitic R, EM status & Tips): ParaR={r_para_pu:.2f} ohm, "
        f"EM=OK/WARN/FAIL, Tips={len(res_sp.tips)}+{len(res_st.tips)}"
    )

    # 10. On-canvas Marker Database (RDB) Hotspot extraction, .lyrdb save, and CLI --rdb
    hs = extract_hotspots(res_pu, drive_current_ma=1.5, top_k=5)
    assert hs["metal_hotspots"], "Expected metal hotspots"
    assert hs["via_hotspots"], "Expected via hotspots"
    assert hs["em_fails"], "Expected EM_FAIL items at 1.5 mA"

    rdb, counts = build_hotspot_rdb(res_pu, top_i.name, drive_current_ma=1.5, top_k=5)
    assert counts["em_fails"] >= 1 and counts["metal_hotspots"] >= 1 and counts["via_hotspots"] >= 1 and counts["probes"] == 2

    with tempfile.TemporaryDirectory() as td:
        rdb_path = os.path.join(td, "hotspots.lyrdb")
        rdb.save(rdb_path)
        assert os.path.isfile(rdb_path) and os.path.getsize(rdb_path) > 500
        with open(rdb_path, "r", encoding="utf-8") as f:
            xml_txt = f.read()
        for tag in ("EM_FAIL", "Metal_Hotspots", "Via_Hotspots", "Probes"):
            assert tag in xml_txt, f"Missing RDB category {tag}"

        gds_path = os.path.join(td, "inv.gds")
        cli_rdb = os.path.join(td, "cli_hotspots.lyrdb")
        ly_i.write(gds_path)
        rc = run_cli([gds_path, "--pin-a", "VDD", "--pin-b", "OUT", "--channel", "pmos", "--current-ma", "1.5", "--rdb", cli_rdb])
        assert rc == 0 and os.path.isfile(cli_rdb) and os.path.getsize(cli_rdb) > 500

    report.append(
        f"PASS Test 10 (RDB Hotspot Overlay & CLI --rdb): items={counts['total_items']} "
        f"(FAIL={counts['em_fails']}, Metal={counts['metal_hotspots']}, Via={counts['via_hotspots']})"
    )

    # 11. SPICE Export Option A: Passive 2-Port Bar & 3-Port T-Junction Kron-Reduction Exactness
    import numpy as np

    # 11a. 2-port Metal1 bar (10 um x 1 um, Rsh=0.090 -> 0.900 ohm)
    ly_s2, top_s2 = new_layout()
    m1_s2 = lay(ly_s2, 34)
    top_s2.shapes(m1_s2).insert(pya.Box(um(-0.2), um(0.0), um(10.2), um(1.0)))
    sp2 = extract_spice(
        ly_s2, top_s2, tech=DEFAULT_TECH, mesh_size=0.25, include_mosfets=False,
        ports=[
            SpicePort("IN", pya.Region(pya.Box(um(-0.2), um(0.0), um(0.0), um(1.0))), "Metal1"),
            SpicePort("OUT", pya.Region(pya.Box(um(10.0), um(0.0), um(10.2), um(1.0))), "Metal1"),
        ],
    )
    assert len(sp2.resistors) == 1, f"Expected 1 resistor, got {sp2.resistors}"
    r2_sp = sp2.resistors[0][3]
    assert abs(r2_sp - 0.90) / 0.90 < 0.005, f"2-port SPICE bar got {r2_sp} ohm"

    # 11b. 3-port Metal1 T-junction (P1 left stem, P2 top branch, P3 bottom branch)
    ly_t, top_t = new_layout()
    m1_t, m1t_lbl = lay(ly_t, 34), lay(ly_t, 34, 10)
    top_t.shapes(m1_t).insert(pya.Box(um(0.0), um(0.0), um(5.0), um(1.0)))     # horizontal stem
    top_t.shapes(m1_t).insert(pya.Box(um(4.0), um(-3.0), um(5.0), um(4.0)))    # vertical branches
    top_t.shapes(m1t_lbl).insert(pya.Text("P1", pya.Trans(um(0.20), um(0.50))))
    top_t.shapes(m1t_lbl).insert(pya.Text("P2", pya.Trans(um(4.50), um(3.80))))
    top_t.shapes(m1t_lbl).insert(pya.Text("P3", pya.Trans(um(4.50), um(-2.80))))

    sp3 = extract_spice(ly_t, top_t, tech=DEFAULT_TECH, mesh_size=0.20, include_mosfets=False, probe_um=0.30)
    assert set(sp3.ports) == {"P1", "P2", "P3"}, f"Unexpected ports: {sp3.ports}"
    assert len(sp3.resistors) == 3, f"Expected delta of 3 resistors, got {sp3.resistors}"

    # Reconstruct 3x3 nodal admittance from exported SPICE resistors and verify R(P1->P2) and R(P1->P3)
    pidx = {name: k for k, name in enumerate(sp3.ports)}
    G_sp = np.zeros((3, 3), dtype=np.float64)
    for _, n1, n2, rval in sp3.resistors:
        g = 1.0 / rval
        a, b = pidx[n1], pidx[n2]
        G_sp[a, a] += g
        G_sp[b, b] += g
        G_sp[a, b] -= g
        G_sp[b, a] -= g

    def sp_two_port_r(pa_nm, pb_nm):
        ia, ib = pidx[pa_nm], pidx[pb_nm]
        free_k = [k for k in range(3) if k not in (ia, ib)][0]
        v_free = -G_sp[free_k, ia] / G_sp[free_k, free_k]
        i_in = G_sp[ia, ia] * 1.0 + G_sp[ia, free_k] * v_free
        return 1.0 / i_in

    pins_t = {p.text: p for p in extract_pin_labels(ly_t, top_t, DEFAULT_TECH)}
    for target_pin in ("P2", "P3"):
        r_direct = extract(
            ly_t, top_t, tech=DEFAULT_TECH, mesh_size=0.20, channel_mode="off",
            term_a_region=make_point_probe_region(pins_t["P1"].x_um, pins_t["P1"].y_um, 0.30, ly_t.dbu),
            term_b_region=make_point_probe_region(pins_t[target_pin].x_um, pins_t[target_pin].y_um, 0.30, ly_t.dbu),
            attach_a="Metal1", attach_b="Metal1",
        ).r_total
        r_kron = sp_two_port_r("P1", target_pin)
        assert abs(r_kron - r_direct) / r_direct < 0.01, f"T-junction P1->{target_pin}: direct={r_direct:.5f}, kron={r_kron:.5f}"

    report.append(
        f"PASS Test 11 (SPICE Option A Kron exactness): 2-port={r2_sp:.4f} ohm, "
        f"3-port T={sp_two_port_r('P1', 'P2'):.4f} ohm"
    )

    # 12. SPICE Export Option B: Full CMOS Inverter (4 MOSFET fingers + R network) & CLI --spice
    sp_inv = extract_spice(ly_i, top_i, tech=DEFAULT_TECH, mesh_size=0.20, include_mosfets=True, probe_um=0.30)
    assert set(["VDD", "VSS", "OUT", "IN"]).issubset(set(sp_inv.ports)), f"Missing inverter ports: {sp_inv.ports}"
    nmos_fets = [m for m in sp_inv.mosfets if m.dev_type == "nmos"]
    pmos_fets = [m for m in sp_inv.mosfets if m.dev_type == "pmos"]
    assert len(nmos_fets) == 2 and len(pmos_fets) == 2, f"Expected 2 NMOS + 2 PMOS fingers, got {len(nmos_fets)}+{len(pmos_fets)}"
    for m in nmos_fets:
        assert abs(m.w_um - 0.60) < 0.02 and abs(m.l_um - 0.28) < 0.01, f"NMOS W/L mismatch: {m}"
        assert m.model == "nfet_03v3" and m.b_node == "VSS"
    for m in pmos_fets:
        assert abs(m.w_um - 1.00) < 0.02 and abs(m.l_um - 0.28) < 0.01, f"PMOS W/L mismatch: {m}"
        assert m.model == "pfet_03v3" and m.b_node == "VDD"
    assert len(sp_inv.resistors) >= 8, f"Expected parasitic resistors to D/G/S nodes, got {len(sp_inv.resistors)}"
    assert "nrs=0 nrd=0" in sp_inv.netlist_text

    with tempfile.TemporaryDirectory() as td:
        gds_sp = os.path.join(td, "inv_sp.gds")
        out_sp = os.path.join(td, "inv_extracted.spice")
        ly_i.write(gds_sp)
        rc = run_cli([gds_sp, "--spice", out_sp, "--spice-mosfets", "--spice-ports", "pins"])
        assert rc == 0 and os.path.isfile(out_sp)
        with open(out_sp, "r", encoding="utf-8") as f:
            sp_txt = f.read()
        for tok in (".subckt TOP", "R_1", "M_n1", "M_p1", "nrs=0 nrd=0", ".ends TOP"):
            assert tok in sp_txt, f"Missing token {tok!r} in CLI SPICE output"

    report.append(
        f"PASS Test 12 (SPICE Option B Inverter + CLI --spice): "
        f"{len(sp_inv.resistors)} R, {len(sp_inv.mosfets)} MOSFETs"
    )

    # 13. Direct On-Canvas Overlay PNG rendering (transparent RGBA, exact GDS micron bounds)
    with tempfile.TemporaryDirectory() as td:
        for metric_name in ("sheet_j", "voltage", "power"):
            ov_png = os.path.join(td, f"overlay_{metric_name}.png")
            xmin, ymin, xmax, ymax = render_canvas_overlay_png(
                res_b, "Metal2", ov_png, metric=metric_name, drive_current_ma=2.0, show_arrows=True
            )
            assert os.path.isfile(ov_png) and os.path.getsize(ov_png) > 2000
            assert abs(xmin - 0.0) < 1e-3 and abs(xmax - 10.0) < 1e-3, (xmin, xmax)
            assert abs(ymin - 0.0) < 1e-3 and abs(ymax - 2.0) < 1e-3, (ymin, ymax)

    report.append("PASS Test 13 (Direct Canvas Overlay RGBA PNG & exact micron bounds)")

    return report


if __name__ == "__main__":
    lines = run_all_tests()
    out_text = "\n".join(lines) + "\nALL TESTS PASSED!\n"
    print(out_text)
    out_file = globals().get("out_file")
    if out_file:
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(out_text)
