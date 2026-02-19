"""
Example: L-Shaped Diaphragm with Re-entrant Corner Drag Strut

An L-shaped diaphragm creates re-entrant corners that require drag struts
(collectors) to transfer forces around the notch.

Geometry (load → East/right):
  Main body:  80 ft span × 50 ft depth
  Wing:       40 ft span × 20 ft depth (at top/north)
  Re-entrant corner at x = 40 ft, dimension a = 30 ft (= depth_main - depth_wing)

Drag strut force at re-entrant corner:
  F_drag = w_trib_main * a

Reference:
  Breyer, Design of Wood Structures, Ch. 9
  Analysis of Irregular Shaped Structures: Diaphragms and Shear Walls
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diaphragm_analyzer.geometry import (
    SubDiaphragm, ShearWall, custom_diaphragm
)
from diaphragm_analyzer.loads import LateralLoad
from diaphragm_analyzer.sub_diaphragm import analyze_diaphragm, aggregate_wall_loads
from diaphragm_analyzer.shear_walls import ShearWallSchedule
from diaphragm_analyzer.visualization import plot_all_results

# ── 1. Define geometry with explicit re-entrant corner ───────────────────────
# The main sub has a re-entrant corner: the depth steps from 50 ft (main) to
# 20 ft (wing). The missing 30 ft at x=40 ft is the re-entrant corner.
# A drag strut is required at that location.

sub_wing = SubDiaphragm(
    label="Wing (Sub-D1)",
    span=40.0,
    depth=20.0,
    origin_x=0.0,
    origin_y=50.0,
    walls=[
        ShearWall("West Wall", 0.0),
        ShearWall("Center Wall", 40.0),
    ],
    reentrant_corner_dimension=0.0,  # corner is on the main sub
)

sub_main = SubDiaphragm(
    label="Main (Sub-D2)",
    span=80.0,
    depth=50.0,
    origin_x=0.0,
    origin_y=0.0,
    walls=[
        ShearWall("West Wall", 0.0),
        ShearWall("East Wall", 80.0),
    ],
    reentrant_corner_dimension=30.0,  # a = depth_main - depth_wing = 50 - 20 = 30 ft
)

diaphragm = custom_diaphragm(
    "Level 2 — L-Shape with Re-entrant Corner",
    [sub_wing, sub_main],
)

# ── 2. Define load ───────────────────────────────────────────────────────────
load = LateralLoad(w=300, unit="plf")

# ── 3. Analyze ───────────────────────────────────────────────────────────────
results = analyze_diaphragm(diaphragm, load)
wall_loads = aggregate_wall_loads(results, diaphragm)

schedule = ShearWallSchedule(wall_loads=wall_loads)
schedule.set_wall_lengths({
    "West Wall": 20.0,
    "Center Wall": 12.0,
    "East Wall": 20.0,
})

# ── 4. Print results ─────────────────────────────────────────────────────────
print(f"Diaphragm: {diaphragm.label}")
print(f"Applied Load: {load.w_display} ({load.w_kips:.4f} klf)")

for r in results:
    print(f"\n{'='*60}")
    print(f"Sub-Diaphragm: {r.label}")
    print(f"  Tributary load:    {r.w_tributary:.4f} klf ({r.w_tributary*1000:.1f} plf)")
    print(f"  R_left:            {r.R_left:.3f} kips")
    print(f"  R_right:           {r.R_right:.3f} kips")
    print(f"  V_max:             {r.V_max:.3f} kips")
    print(f"  M_max:             {r.M_max:.3f} kip-ft")
    print(f"  v_max:             {r.v_max:.4f} klf ({r.v_max*1000:.1f} plf)")
    print(f"  Chord force T=C:   {r.chord:.3f} kips")
    if r.drag_strut > 0:
        print(f"  >>> DRAG STRUT:    {r.drag_strut:.3f} kips  (a = {r.reentrant_corner_dimension:.1f} ft)")

print(f"\n{'='*60}")
print("Shear Wall Schedule:")
print(schedule.summary_table().to_string(index=False))

# ── 5. Plot ──────────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
fig = plot_all_results(results, diaphragm)
plt.savefig("example_reentrant_results.png", dpi=120, bbox_inches="tight")
print("\nPlot saved: example_reentrant_results.png")
