"""
Diaphragm geometry definitions and factory functions.

All coordinates in feet. The x-axis is the span direction (direction of lateral load).
The y-axis is perpendicular to load (depth direction).

Reference: Breyer, Design of Wood Structures, Ch. 9
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Tuple


DiaphragmShape = Literal["rectangular", "L", "T", "U", "custom"]
WingPosition = Literal["top", "bottom"]


@dataclass
class ShearWall:
    """
    A shear wall that supports the diaphragm at a given span position.

    Attributes
    ----------
    label : str
        User-facing name (e.g., "North Wall", "Wall A").
    position : float
        Location along the span axis (ft from origin).
    tributary_width : float
        Depth of diaphragm served by this wall (ft). Populated during analysis.
    """
    label: str
    position: float
    tributary_width: float = 0.0


@dataclass
class SubDiaphragm:
    """
    One rectangular region that comprises part of a diaphragm.

    Attributes
    ----------
    label : str
        e.g. "Sub-D1"
    span : float
        Length in the direction of lateral load (ft).
    depth : float
        Width perpendicular to lateral load (ft).
    origin_x : float
        Global x-coordinate of left edge (ft), used for plotting.
    origin_y : float
        Global y-coordinate of bottom edge (ft), used for plotting.
    walls : List[ShearWall]
        The two support walls for this sub-diaphragm (left and right).
    reentrant_corner_dimension : float
        Dimension 'a' at a re-entrant corner within this sub (ft). 0 if none.
        Reference: Breyer Ch. 9 / irregular structures — F_drag = w * a
    """
    label: str
    span: float
    depth: float
    origin_x: float
    origin_y: float
    walls: List[ShearWall] = field(default_factory=list)
    reentrant_corner_dimension: float = 0.0


@dataclass
class Diaphragm:
    """
    Top-level diaphragm object. For rectangular types this holds a single
    SubDiaphragm; for irregular types it holds multiple.

    Attributes
    ----------
    label : str
    shape : DiaphragmShape
    sub_diaphragms : List[SubDiaphragm]
    """
    label: str
    shape: DiaphragmShape
    sub_diaphragms: List[SubDiaphragm] = field(default_factory=list)

    @property
    def total_depth(self) -> float:
        """Maximum depth across all sub-diaphragms (ft)."""
        if not self.sub_diaphragms:
            return 0.0
        # For irregular shapes the total depth is the bounding box height
        max_y = max(s.origin_y + s.depth for s in self.sub_diaphragms)
        min_y = min(s.origin_y for s in self.sub_diaphragms)
        return max_y - min_y

    @property
    def total_span(self) -> float:
        """Total span in the load direction (ft)."""
        if not self.sub_diaphragms:
            return 0.0
        max_x = max(s.origin_x + s.span for s in self.sub_diaphragms)
        min_x = min(s.origin_x for s in self.sub_diaphragms)
        return max_x - min_x


# ---------------------------------------------------------------------------
# Factory functions — user-facing constructors for common shapes
# ---------------------------------------------------------------------------

def rectangular_diaphragm(
    label: str,
    span: float,
    depth: float,
    wall_labels: Tuple[str, str] = ("Left Wall", "Right Wall"),
) -> Diaphragm:
    """
    Build a simple rectangular diaphragm with two support walls.

    Parameters
    ----------
    label : str
        Name for the diaphragm.
    span : float
        Dimension in the direction of lateral load (ft).
    depth : float
        Dimension perpendicular to lateral load (ft).
    wall_labels : tuple of two str
        Names for the left (x=0) and right (x=span) support walls.

    Returns
    -------
    Diaphragm with one SubDiaphragm.

    Example
    -------
    Plan view (load → right):

        ║══════════════════════════╗
        ║  span=60 ft, depth=40 ft ║
        ╚══════════════════════════╝
        Left Wall              Right Wall
    """
    left_wall = ShearWall(label=wall_labels[0], position=0.0)
    right_wall = ShearWall(label=wall_labels[1], position=span)
    sub = SubDiaphragm(
        label=f"{label} — Sub-D1",
        span=span,
        depth=depth,
        origin_x=0.0,
        origin_y=0.0,
        walls=[left_wall, right_wall],
    )
    return Diaphragm(label=label, shape="rectangular", sub_diaphragms=[sub])


def L_shape_diaphragm(
    label: str,
    span_main: float,
    depth_main: float,
    span_wing: float,
    depth_wing: float,
    wing_position: WingPosition = "top",
    wall_labels: Tuple[str, str, str] = ("Left Wall", "Center Wall", "Right Wall"),
) -> Diaphragm:
    """
    Build an L-shaped diaphragm decomposed into two sub-diaphragms.

    The main body spans the full width; the wing extends from the left edge.

    Plan view (wing_position="top", load → right):

        ┌──────────┐
        │   Wing   │  ← span_wing × depth_wing
        ├──────────┴────────────────┐
        │           Main            │  ← span_main × depth_main
        └───────────────────────────┘
      Left Wall   Center Wall    Right Wall

    The center wall is the shared boundary at x = span_wing.

    Parameters
    ----------
    span_main, depth_main : dimensions of the main (lower) rectangle (ft)
    span_wing, depth_wing : dimensions of the wing (upper) rectangle (ft)
    wing_position : "top" (wing above main) or "bottom" (wing below main)
    wall_labels : (left, center, right) wall names
    """
    if span_wing > span_main:
        raise ValueError("span_wing must be <= span_main for an L-shape")

    left_wall = ShearWall(label=wall_labels[0], position=0.0)
    center_wall = ShearWall(label=wall_labels[1], position=span_wing)
    right_wall = ShearWall(label=wall_labels[2], position=span_main)

    wing_y = depth_main if wing_position == "top" else -depth_wing

    sub_wing = SubDiaphragm(
        label=f"{label} — Wing (Sub-D1)",
        span=span_wing,
        depth=depth_wing,
        origin_x=0.0,
        origin_y=wing_y,
        walls=[
            ShearWall(label=wall_labels[0], position=0.0),
            ShearWall(label=wall_labels[1], position=span_wing),
        ],
    )
    sub_main = SubDiaphragm(
        label=f"{label} — Main (Sub-D2)",
        span=span_main,
        depth=depth_main,
        origin_x=0.0,
        origin_y=0.0,
        walls=[
            ShearWall(label=wall_labels[0], position=0.0),
            ShearWall(label=wall_labels[2], position=span_main),
        ],
    )
    return Diaphragm(label=label, shape="L", sub_diaphragms=[sub_wing, sub_main])


def T_shape_diaphragm(
    label: str,
    span_main: float,
    depth_main: float,
    span_stem: float,
    depth_stem: float,
    wall_labels: Tuple[str, str, str, str] = (
        "Left Wall", "Left-Center Wall", "Right-Center Wall", "Right Wall"
    ),
) -> Diaphragm:
    """
    Build a T-shaped diaphragm: a wide main body with a centered stem.

    Plan view (load → right):

        ┌──────────────────────────────┐
        │            Main              │  ← span_main × depth_main
        └──────┬──────────────┬────────┘
               │     Stem     │  ← span_stem × depth_stem
               └──────────────┘
          LW  LC              RC      RW

    The stem is centered on the main body.
    The main body is split into three sub-diaphragms:
      Left flange | Stem region | Right flange
    or if stem_span ≈ main_span, just two subs.

    For simplicity this implementation creates two sub-diaphragms:
      Sub-D1: left portion (0 → stem_start) + stem on left half
      Sub-D2: right portion (stem_end → span_main) + stem on right half

    The stem x-extents: stem_start = (span_main - span_stem) / 2
    """
    stem_start = (span_main - span_stem) / 2.0
    stem_end = stem_start + span_stem

    lc_wall = ShearWall(label=wall_labels[1], position=stem_start)
    rc_wall = ShearWall(label=wall_labels[2], position=stem_end)

    # Left sub: from 0 to stem_end (includes left flange + left half of stem zone)
    sub_left = SubDiaphragm(
        label=f"{label} — Left (Sub-D1)",
        span=stem_end,
        depth=depth_main + depth_stem,
        origin_x=0.0,
        origin_y=0.0,
        walls=[
            ShearWall(label=wall_labels[0], position=0.0),
            ShearWall(label=wall_labels[2], position=stem_end),
        ],
        reentrant_corner_dimension=stem_start,
    )
    # Right sub: from stem_start to span_main
    sub_right = SubDiaphragm(
        label=f"{label} — Right (Sub-D2)",
        span=span_main - stem_start,
        depth=depth_main + depth_stem,
        origin_x=stem_start,
        origin_y=0.0,
        walls=[
            ShearWall(label=wall_labels[1], position=stem_start),
            ShearWall(label=wall_labels[3], position=span_main),
        ],
        reentrant_corner_dimension=span_main - stem_end,
    )
    return Diaphragm(label=label, shape="T", sub_diaphragms=[sub_left, sub_right])


def U_shape_diaphragm(
    label: str,
    span_outer: float,
    depth_outer: float,
    opening_span: float,
    opening_depth: float,
    wall_labels: Tuple[str, str, str, str] = (
        "Left Wall", "Inner-Left Wall", "Inner-Right Wall", "Right Wall"
    ),
) -> Diaphragm:
    """
    Build a U-shaped diaphragm: outer rectangle with a rectangular void at top center.

    Plan view (load → right, opening at top):

        ┌──────┐              ┌──────┐
        │ Left │              │Right │
        │ Arm  │              │ Arm  │
        ├──────┴──────────────┴──────┤
        │           Base             │
        └────────────────────────────┘

    Decomposed into three sub-diaphragms:
      Sub-D1: Left arm
      Sub-D2: Base (full width, bottom portion)
      Sub-D3: Right arm

    Parameters
    ----------
    span_outer, depth_outer : outer bounding rectangle (ft)
    opening_span, opening_depth : size of the void at the top center (ft)
    """
    arm_span = (span_outer - opening_span) / 2.0
    arm_depth = opening_depth
    base_depth = depth_outer - opening_depth

    inner_left_x = arm_span
    inner_right_x = arm_span + opening_span

    sub_left_arm = SubDiaphragm(
        label=f"{label} — Left Arm (Sub-D1)",
        span=arm_span,
        depth=arm_depth,
        origin_x=0.0,
        origin_y=base_depth,
        walls=[
            ShearWall(label=wall_labels[0], position=0.0),
            ShearWall(label=wall_labels[1], position=arm_span),
        ],
    )
    sub_base = SubDiaphragm(
        label=f"{label} — Base (Sub-D2)",
        span=span_outer,
        depth=base_depth,
        origin_x=0.0,
        origin_y=0.0,
        walls=[
            ShearWall(label=wall_labels[0], position=0.0),
            ShearWall(label=wall_labels[3], position=span_outer),
        ],
    )
    sub_right_arm = SubDiaphragm(
        label=f"{label} — Right Arm (Sub-D3)",
        span=arm_span,
        depth=arm_depth,
        origin_x=inner_right_x,
        origin_y=base_depth,
        walls=[
            ShearWall(label=wall_labels[2], position=inner_right_x),
            ShearWall(label=wall_labels[3], position=span_outer),
        ],
    )
    return Diaphragm(
        label=label,
        shape="U",
        sub_diaphragms=[sub_left_arm, sub_base, sub_right_arm],
    )


def custom_diaphragm(
    label: str,
    sub_diaphragms: List[SubDiaphragm],
) -> Diaphragm:
    """
    Accept a user-specified list of SubDiaphragm objects for non-standard shapes.

    Shared walls between adjacent subs must use the same wall label so that
    aggregate_wall_loads() can accumulate reactions correctly.

    Example
    -------
    sub1 = SubDiaphragm("Sub-1", span=40, depth=30, origin_x=0, origin_y=0,
                        walls=[ShearWall("West", 0), ShearWall("Center", 40)])
    sub2 = SubDiaphragm("Sub-2", span=25, depth=20, origin_x=40, origin_y=0,
                        walls=[ShearWall("Center", 40), ShearWall("East", 65)])
    diaphragm = custom_diaphragm("My Building", [sub1, sub2])
    """
    return Diaphragm(label=label, shape="custom", sub_diaphragms=sub_diaphragms)
