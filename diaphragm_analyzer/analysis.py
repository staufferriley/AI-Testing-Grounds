"""
Core structural math for flexible diaphragm analysis.

All functions are pure (no side effects) and operate on plain numbers or
numpy arrays. This makes them trivially testable and auditable against
textbook worked examples.

Reference: Breyer, Design of Wood Structures, 8th Ed., Ch. 9
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Simple beam analogy — Breyer Ch. 9
# ---------------------------------------------------------------------------

def compute_reactions(w: float, L: float) -> Tuple[float, float]:
    """
    Compute simple beam reactions for a uniformly loaded diaphragm span.

    # Breyer Ch. 9 — R = wL/2 for symmetric uniform load

    Parameters
    ----------
    w : float
        Uniform load (kip/ft = klf).
    L : float
        Span length (ft).

    Returns
    -------
    (R_left, R_right) in kips.
    """
    if L <= 0:
        raise ValueError(f"Span L must be positive, got {L}")
    R = w * L / 2.0
    return R, R


def shear_diagram(
    w: float,
    L: float,
    n_points: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the shear force diagram V(x) across the span.

    # Breyer Ch. 9 — V(x) = R_left − w·x

    Parameters
    ----------
    w : float  Uniform load (klf).
    L : float  Span (ft).
    n_points : int  Number of evaluation points.

    Returns
    -------
    (x_array [ft], V_array [kips])
    """
    R_left, _ = compute_reactions(w, L)
    x = np.linspace(0.0, L, n_points)
    V = R_left - w * x
    return x, V


def moment_diagram(
    w: float,
    L: float,
    n_points: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the bending moment diagram M(x) across the span.

    # Breyer Ch. 9 — M(x) = R_left·x − w·x²/2
    # M_max = wL²/8  at midspan

    Parameters
    ----------
    w : float  Uniform load (klf).
    L : float  Span (ft).
    n_points : int  Number of evaluation points.

    Returns
    -------
    (x_array [ft], M_array [kip-ft])
    """
    R_left, _ = compute_reactions(w, L)
    x = np.linspace(0.0, L, n_points)
    M = R_left * x - w * x**2 / 2.0
    return x, M


def unit_shear(V: np.ndarray, b: float) -> np.ndarray:
    """
    Compute unit shear across the diaphragm.

    # Breyer Ch. 9 — v = V / b

    Parameters
    ----------
    V : array-like  Shear force values (kips).
    b : float       Diaphragm depth perpendicular to load (ft).

    Returns
    -------
    v_array in kip/ft (klf).
    """
    if b <= 0:
        raise ValueError(f"Diaphragm depth b must be positive, got {b}")
    return np.asarray(V) / b


def chord_force(M_max: float, d: float) -> float:
    """
    Compute chord tension/compression force.

    # Breyer Ch. 9 — T = C = M_max / d

    Parameters
    ----------
    M_max : float  Maximum moment in the span (kip-ft).
    d     : float  Diaphragm depth perpendicular to load (ft).

    Returns
    -------
    Chord force in kips (positive = tension in bottom chord for positive moment).
    """
    if d <= 0:
        raise ValueError(f"Diaphragm depth d must be positive, got {d}")
    return M_max / d


def max_unit_shear(w: float, L: float, b: float) -> float:
    """
    Convenience function: maximum unit shear at the supports.

    # Breyer Ch. 9 — v_max = (wL/2) / b

    Parameters
    ----------
    w : float  Uniform load (klf).
    L : float  Span (ft).
    b : float  Diaphragm depth (ft).

    Returns
    -------
    v_max in kip/ft (klf).
    """
    R_left, _ = compute_reactions(w, L)
    return R_left / b


def drag_strut_force(w: float, a: float) -> float:
    """
    Compute force in drag strut (collector) at a re-entrant corner.

    # Breyer Ch. 9 / Irregular Structures reference — F_drag = w · a

    Parameters
    ----------
    w : float  Unit lateral load on the sub-diaphragm (klf).
    a : float  Re-entrant corner dimension (ft).

    Returns
    -------
    Drag strut force in kips.
    """
    if a < 0:
        raise ValueError(f"Re-entrant corner dimension a must be >= 0, got {a}")
    return w * a


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SubDiaphragmResult:
    """
    All computed results for one SubDiaphragm.

    Attributes
    ----------
    label : str
    span, depth : geometry (ft)
    w_tributary : uniform load applied to this sub (klf)
    R_left, R_right : shear wall reactions (kips)
    V_max : maximum absolute shear (kips)
    M_max : maximum moment at midspan (kip-ft)
    v_max : maximum unit shear at supports (klf)
    chord : chord tension/compression force (kips)
    drag_strut : drag strut force at re-entrant corner (kips); 0 if no corner
    x_array : position along span (ft)
    V_array : shear force diagram (kips)
    M_array : moment diagram (kip-ft)
    v_array : unit shear diagram (klf)
    reentrant_corner_dimension : 'a' dimension used for drag strut (ft)
    """
    label: str
    span: float
    depth: float
    w_tributary: float
    R_left: float
    R_right: float
    V_max: float
    M_max: float
    v_max: float
    chord: float
    drag_strut: float
    x_array: np.ndarray
    V_array: np.ndarray
    M_array: np.ndarray
    v_array: np.ndarray
    reentrant_corner_dimension: float = 0.0
