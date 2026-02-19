"""
Shear wall load schedule.

Summarizes total lateral loads and unit shears on each named shear wall.

Reference: Breyer, Design of Wood Structures, Ch. 9
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class ShearWallSchedule:
    """
    Final summary of loads on all shear walls in the system.

    Attributes
    ----------
    wall_loads : dict
        {wall_label: total_lateral_load_kips}
    wall_lengths : dict
        {wall_label: length_ft}  — set by the user; optional
    unit_shears : dict
        {wall_label: unit_shear_klf}  — computed when wall lengths are set
    """
    wall_loads: Dict[str, float] = field(default_factory=dict)
    wall_lengths: Dict[str, float] = field(default_factory=dict)
    unit_shears: Dict[str, float] = field(default_factory=dict)

    def set_wall_lengths(self, lengths: Dict[str, float]) -> None:
        """
        Supply shear wall lengths and compute unit shear for each wall.

        Unit shear: v_wall = V_wall / L_wall  (klf)

        Parameters
        ----------
        lengths : dict
            {wall_label: length_ft}
        """
        self.wall_lengths = {k: v for k, v in lengths.items()}
        self.unit_shears = {}
        for label, load in self.wall_loads.items():
            length = self.wall_lengths.get(label, 0.0)
            if length > 0:
                self.unit_shears[label] = load / length
            else:
                self.unit_shears[label] = float("nan")

    def summary_table(self) -> "pandas.DataFrame":
        """
        Return a pandas DataFrame summarizing the shear wall schedule.

        Columns:
            Wall Label | Total Load (kips) | Wall Length (ft) | Unit Shear (klf) | Unit Shear (plf)

        Rows with unknown wall length show '--' for unit shear.
        """
        import math
        import pandas as pd

        rows = []
        for label, load in sorted(self.wall_loads.items()):
            length = self.wall_lengths.get(label, None)
            v_klf = self.unit_shears.get(label, None)

            length_str = f"{length:.1f}" if length else "--"
            if v_klf is None or (isinstance(v_klf, float) and math.isnan(v_klf)):
                v_klf_str = "--"
                v_plf_str = "--"
            else:
                v_klf_str = f"{v_klf:.4f}"
                v_plf_str = f"{v_klf * 1000:.1f}"

            rows.append({
                "Wall Label": label,
                "Total Load (kips)": round(load, 3),
                "Wall Length (ft)": length_str,
                "Unit Shear (klf)": v_klf_str,
                "Unit Shear (plf)": v_plf_str,
            })

        return pd.DataFrame(rows)
