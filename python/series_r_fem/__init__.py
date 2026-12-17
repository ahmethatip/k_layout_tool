"""
series_r_fem — Technology-agnostic 2.5D Conforming Triangular FEM
series-resistance extractor for KLayout.
"""

from .solver import (
    DEFAULT_TECH,
    ExtractionResult,
    LayerMesh,
    extract,
    format_report,
)
from .spice_export import (
    ExtractedMosfet,
    SpiceExtractionResult,
    SpicePort,
    extract_spice,
)

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_TECH",
    "ExtractionResult",
    "ExtractedMosfet",
    "LayerMesh",
    "SpiceExtractionResult",
    "SpicePort",
    "extract",
    "extract_spice",
    "format_report",
    "__version__",
]
