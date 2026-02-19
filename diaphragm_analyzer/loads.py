"""
Lateral load definitions for flexible diaphragm analysis.

Reference: Breyer, Design of Wood Structures, Ch. 9
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


Unit = Literal["plf", "klf"]
Direction = Literal["x", "y"]


@dataclass
class LateralLoad:
    """
    Uniform lateral load applied to the diaphragm.

    Attributes
    ----------
    w : float
        Magnitude of the uniform lateral load.
    unit : "plf" | "klf"
        Units of w. "plf" = pounds per linear foot, "klf" = kips per linear foot.
    direction : "x" | "y"
        Axis of loading (x = along the span direction defined by the geometry).

    Notes
    -----
    All internal calculations use kip/ft (klf). Use the `w_kips` property to
    convert automatically regardless of the input unit.

    Example
    -------
    load = LateralLoad(w=200, unit="plf")   # 200 plf = 0.200 klf
    load.w_kips  # → 0.200
    """
    w: float
    unit: Unit = "plf"
    direction: Direction = "x"

    def __post_init__(self) -> None:
        if self.w <= 0:
            raise ValueError(f"Lateral load w must be positive, got {self.w}")
        if self.unit not in ("plf", "klf"):
            raise ValueError(f"unit must be 'plf' or 'klf', got '{self.unit}'")

    @property
    def w_kips(self) -> float:
        """Return load in kip/ft regardless of input unit."""
        if self.unit == "plf":
            return self.w / 1000.0
        return self.w

    @property
    def w_display(self) -> str:
        """Human-readable string of the load value with units."""
        return f"{self.w:,.1f} {self.unit}"
