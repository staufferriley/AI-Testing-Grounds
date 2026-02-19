"""
Orchestration layer for flexible diaphragm analysis.

Handles:
  - Tributary load apportionment to sub-diaphragms (by depth ratio)
  - Running simple beam analysis on each sub
  - Boundary transfer (collector) force computation between adjacent subs
  - Aggregating total loads on each named shear wall

Reference: Breyer, Design of Wood Structures, Ch. 9;
           Analysis of Irregular Shaped Structures — sub-diaphragm method
"""
from __future__ import annotations

from typing import Dict, List

from .analysis import (
    SubDiaphragmResult,
    chord_force,
    compute_reactions,
    drag_strut_force,
    max_unit_shear,
    moment_diagram,
    shear_diagram,
    unit_shear,
)
from .geometry import Diaphragm, SubDiaphragm
from .loads import LateralLoad


def analyze_sub_diaphragm(
    sub: SubDiaphragm,
    w_tributary: float,
) -> SubDiaphragmResult:
    """
    Run the full simple-beam analogy for one SubDiaphragm.

    Parameters
    ----------
    sub : SubDiaphragm
        Geometry of the sub-diaphragm.
    w_tributary : float
        Uniform load already apportioned to this sub (klf).

    Returns
    -------
    SubDiaphragmResult with all computed values.
    """
    R_left, R_right = compute_reactions(w_tributary, sub.span)
    x_arr, V_arr = shear_diagram(w_tributary, sub.span)
    _, M_arr = moment_diagram(w_tributary, sub.span)
    v_arr = unit_shear(V_arr, sub.depth)

    V_max = float(max(abs(V_arr)))
    M_max = float(max(M_arr))
    v_max = max_unit_shear(w_tributary, sub.span, sub.depth)

    T_chord = chord_force(M_max, sub.depth)
    F_drag = (
        drag_strut_force(w_tributary, sub.reentrant_corner_dimension)
        if sub.reentrant_corner_dimension > 0
        else 0.0
    )

    return SubDiaphragmResult(
        label=sub.label,
        span=sub.span,
        depth=sub.depth,
        w_tributary=w_tributary,
        R_left=R_left,
        R_right=R_right,
        V_max=V_max,
        M_max=M_max,
        v_max=v_max,
        chord=T_chord,
        drag_strut=F_drag,
        x_array=x_arr,
        V_array=V_arr,
        M_array=M_arr,
        v_array=v_arr,
        reentrant_corner_dimension=sub.reentrant_corner_dimension,
    )


def _tributary_load(sub: SubDiaphragm, total_depth: float, w_total: float) -> float:
    """
    Return the uniform load (klf) apportioned to a sub-diaphragm.

    Apportionment is by depth ratio:
        w_sub = w_total * (sub.depth / total_depth)

    This follows the tributary area approach for flexible diaphragms where
    each sub carries load proportional to its plan area perpendicular to the
    load direction (i.e., its depth).

    Reference: Breyer Ch. 9 / irregular structures sub-diaphragm method
    """
    if total_depth <= 0:
        raise ValueError("total_depth must be positive")
    return w_total * (sub.depth / total_depth)


def analyze_diaphragm(
    diaphragm: Diaphragm,
    load: LateralLoad,
) -> List[SubDiaphragmResult]:
    """
    Orchestrate the full analysis of any Diaphragm (rectangular or irregular).

    Steps:
      1. Compute tributary load per sub-diaphragm (depth ratio method).
      2. Run analyze_sub_diaphragm() for each sub.
      3. Return list of SubDiaphragmResult, one per sub.

    Parameters
    ----------
    diaphragm : Diaphragm
        Geometry definition (one or more sub-diaphragms).
    load : LateralLoad
        Applied uniform lateral load.

    Returns
    -------
    List[SubDiaphragmResult] ordered to match diaphragm.sub_diaphragms.
    """
    total_depth = diaphragm.total_depth
    w_kips = load.w_kips

    results: List[SubDiaphragmResult] = []
    for sub in diaphragm.sub_diaphragms:
        w_trib = _tributary_load(sub, total_depth, w_kips)
        result = analyze_sub_diaphragm(sub, w_trib)
        results.append(result)

    return results


def compute_boundary_transfer(
    result_a: SubDiaphragmResult,
    result_b: SubDiaphragmResult,
) -> float:
    """
    Compute the collector (drag strut) force at the shared boundary between
    two adjacent sub-diaphragms.

    The transfer force equals the difference in reactions at the shared wall:
        F_transfer = |R_a_boundary - R_b_boundary|

    For symmetric loading with equal tributary loads, this is zero. When the
    subs carry different loads (due to different depths), a non-zero transfer
    force must be resisted by a drag strut/collector element.

    Parameters
    ----------
    result_a : SubDiaphragmResult
        Result for the sub-diaphragm to the left of the boundary.
        Its R_right is the reaction at the shared wall.
    result_b : SubDiaphragmResult
        Result for the sub-diaphragm to the right of the boundary.
        Its R_left is the reaction at the shared wall.

    Returns
    -------
    Transfer force in kips (always non-negative).
    """
    return abs(result_a.R_right - result_b.R_left)


def aggregate_wall_loads(
    results: List[SubDiaphragmResult],
    diaphragm: Diaphragm,
) -> Dict[str, float]:
    """
    Aggregate total load on each named shear wall across all sub-diaphragms.

    A wall that is shared between two subs (same label) accumulates reactions
    from both subs.

    Parameters
    ----------
    results : list of SubDiaphragmResult
        One result per sub-diaphragm, ordered to match diaphragm.sub_diaphragms.
    diaphragm : Diaphragm
        The diaphragm geometry (used to read wall labels).

    Returns
    -------
    dict : {wall_label: total_lateral_load_kips}
    """
    wall_loads: Dict[str, float] = {}

    for sub, result in zip(diaphragm.sub_diaphragms, results):
        if len(sub.walls) >= 2:
            left_label = sub.walls[0].label
            right_label = sub.walls[1].label
            wall_loads[left_label] = wall_loads.get(left_label, 0.0) + result.R_left
            wall_loads[right_label] = wall_loads.get(right_label, 0.0) + result.R_right

    return wall_loads
