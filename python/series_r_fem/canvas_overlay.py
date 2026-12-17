"""
Direct, non-destructive on-canvas Voltage & Current Density heatmap overlay
using KLayout's native `pya.Image` layer (completely independent of DRC / RDB).
"""

import os
import tempfile

import numpy as np

try:
    import pya
except ImportError:
    import klayout.db as pya


def _qprop(val):
    return val() if callable(val) else val


def render_canvas_overlay_png(
    res,
    layer_name,
    png_path,
    metric="sheet_j",
    drive_voltage_v=1.0,
    drive_current_ma=None,
    show_arrows=True,
    alpha=0.72,
):
    """
    Render a borderless, transparent-background RGBA heatmap PNG whose pixel
    bounds match exact GDS coordinates `(xmin, ymin, xmax, ymax)` in microns.

    `metric`: "sheet_j" | "vol_j" | "voltage" | "power"
    Returns `(xmin, ymin, xmax, ymax)`.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri

    mesh = res.meshes[layer_name]
    if mesh.n_tris == 0:
        raise RuntimeError("Layer %r has no meshed triangles to overlay." % layer_name)

    v_drop, _, scale = res.drive_scale(drive_voltage_v, drive_current_ma)
    V_layer = res.voltages[mesh.node_offset:mesh.node_offset + mesh.n_verts] * scale
    triang = mtri.Triangulation(mesh.coords[:, 0], mesh.coords[:, 1], mesh.tris)
    kx, ky, k_mag = mesh.triangle_current_density(res.voltages, voltage_scale=scale)

    xmin = float(np.min(mesh.coords[:, 0]))
    xmax = float(np.max(mesh.coords[:, 0]))
    ymin = float(np.min(mesh.coords[:, 1]))
    ymax = float(np.max(mesh.coords[:, 1]))
    span_x = max(xmax - xmin, 1e-4)
    span_y = max(ymax - ymin, 1e-4)

    # Size canvas cleanly (~900 px along longest axis) with [0,0,1,1] full-bleed axes
    target_in = 6.0 / max(span_x, span_y)
    fig_w = max(span_x * target_in, 0.4)
    fig_h = max(span_y * target_in, 0.4)

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=150)
    fig.patch.set_alpha(0.0)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.patch.set_alpha(0.0)
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.axis("off")

    eff_metric = metric
    t_um = mesh.thickness_um
    if eff_metric == "vol_j" and not t_um:
        eff_metric = "sheet_j"

    if eff_metric == "voltage":
        ax.tripcolor(
            triang, V_layer, shading="gouraud", cmap="viridis",
            vmin=0.0, vmax=max(v_drop, 1e-12), alpha=alpha,
        )
    elif eff_metric == "sheet_j":
        vmax = max(float(np.percentile(k_mag, 99.5)), 1e-12)
        ax.tripcolor(
            triang, facecolors=k_mag, cmap="plasma",
            vmin=0.0, vmax=vmax, alpha=alpha,
        )
    elif eff_metric == "vol_j":
        j_vol = k_mag / t_um
        vmax = max(float(np.percentile(j_vol, 99.5)), 1e-12)
        ax.tripcolor(
            triang, facecolors=j_vol, cmap="plasma",
            vmin=0.0, vmax=vmax, alpha=alpha,
        )
    else:
        pdens_mw = mesh.triangle_power_density(res.voltages) * (scale * scale) * 1000.0
        log_p = np.log10(np.maximum(pdens_mw, 1e-18))
        vmax = float(np.percentile(log_p, 99.5))
        vmin = max(vmax - 5.0, float(np.min(log_p)))
        ax.tripcolor(
            triang, facecolors=log_p, cmap="inferno",
            vmin=vmin, vmax=vmax, alpha=alpha,
        )

    if show_arrows and mesh.n_tris > 0:
        from .gui import _binned_current_arrows
        arrows = _binned_current_arrows(mesh, kx, ky, k_mag, n_bins=18)
        if arrows is not None:
            ax_x, ax_y, u, v = arrows
            arrow_color = "white" if eff_metric in ("voltage", "power", "sheet_j", "vol_j") else "black"
            ax.quiver(
                ax_x, ax_y, u, v,
                color=arrow_color, alpha=0.9,
                pivot="mid", scale=22, width=0.004, headwidth=3.5,
            )

    fig.savefig(png_path, dpi=150, transparent=True)
    plt.close(fig)
    return xmin, ymin, xmax, ymax


def clear_canvas_overlay(view, img_id):
    """Remove a previously inserted overlay image from `view` safely."""
    if view is not None and img_id is not None:
        try:
            view.erase_image(int(img_id))
        except Exception:
            pass


def show_canvas_overlay(
    view,
    res,
    layer_name,
    prev_img_id=None,
    metric="sheet_j",
    drive_voltage_v=1.0,
    drive_current_ma=None,
    show_arrows=True,
    alpha=0.72,
):
    """
    Render and insert an exact-coordinate heatmap overlay directly onto `view`'s
    canvas (no DRC Marker Browser needed). Replaces `prev_img_id` if provided.
    Returns `img_id`.
    """
    clear_canvas_overlay(view, prev_img_id)

    png_path = os.path.join(tempfile.gettempdir(), "klayout_series_r_canvas_overlay.png")
    xmin, ymin, xmax, ymax = render_canvas_overlay_png(
        res, layer_name, png_path,
        metric=metric,
        drive_voltage_v=drive_voltage_v,
        drive_current_ma=drive_current_ma,
        show_arrows=show_arrows,
        alpha=alpha,
    )

    img = pya.Image(png_path)
    w_px = max(1, int(_qprop(img.width)))
    h_px = max(1, int(_qprop(img.height)))
    img.pixel_width = (xmax - xmin) / float(w_px)
    img.pixel_height = (ymax - ymin) / float(h_px)
    img.trans = pya.DCplxTrans(1.0, 0.0, False, pya.DVector(xmin, ymin))
    try:
        img.z_position = -1  # Paint behind translucent layout hatches so contacts/vias remain visible
    except Exception:
        pass

    view.insert_image(img)
    return int(_qprop(img.id))
