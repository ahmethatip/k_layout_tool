# series_r_extract.py
# Direct entry point for KLayout Macro IDE and CLI.
#
# In KLayout GUI:
#   Opens the interactive Series Resistance Extractor (2.5D FEM) dialog
#   (supports Pin Labels, KLayout Rulers, Selected Shapes, and Marker Layers).
#
# On CLI (with KLayout):
#   klayout_app.exe -b -r series_r_extract.py -rd gds=my_layout.gds [-rd pin_a=VDD -rd pin_b=OUT]
#
# On CLI (standalone Python):
#   python series_r_extract.py my_layout.gds [--tech tech/tech_gf180mcu.json] [--pin-a VDD --pin-b OUT]

import os
import sys

try:
    _ROOT = os.path.dirname(os.path.abspath(__file__))
    _PY_DIR = os.path.join(_ROOT, "python")
    if os.path.isdir(_PY_DIR) and _PY_DIR not in sys.path:
        sys.path.insert(0, _PY_DIR)
except NameError:
    pass

try:
    import pya
except ImportError:
    import klayout.db as pya

from series_r_fem.cli import run_cli
from series_r_fem.solver import DEFAULT_TECH, extract, format_report


def main():
    view = None
    try:
        view = pya.LayoutView.current()
    except Exception:
        pass

    if view is not None and "gds" not in globals():
        from series_r_fem.gui import show_dialog
        show_dialog()
    else:
        run_cli(klayout_globals=globals())


if __name__ == "__main__":
    main()
