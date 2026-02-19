"""
Example: L-Shaped Diaphragm

Geometry (load → East/right):
  Main body:  60 ft span × 40 ft depth
  Wing:       30 ft span × 20 ft depth (at top/north)
  Total depth in plan: 60 ft (stacked)

Uniform lateral load: 250 plf

Sub-diaphragm method:
  Each sub gets load proportional to its depth:
    w_wing = 250 * (20/60) = 83.3 plf
    w_main = 250 * (40/60) = 166.7 plf

Reference: Breyer, Design of Wood Structures, Ch. 9
           Analysis of Irregular Shaped Structures — sub-diaphragm method
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diaphragm_analyzer.geometry import L_shape_diaphragm
from diaphragm_analyzer.loads import LateralLoad
from diaphragm_analyzer.sub_diaphragm import analyze_diaphragm, aggregate_wall_loads, compute_boundary_transfer
from diaphragm_analyzer.shear_walls import ShearWallSchedule
from diaphragm_analyzer.visualization import plot_all_results, plot_wall_load_bar_chart

# ── 1. Define geometry ───────────────────────────────────────────────────────
diaphragm = L_shape_diaphragm(
    label="Level 3 — L-Shape Diaphragm",
    span_main=60.0,
    depth_main=40.0,
    span_wing=30.0,
    depth_wing=20.0,
    wing_position="top",
    wall_labels=("West Wall", "Center Wall", "East Wall"),
)

# ── 2. Define load ───────────────────────────────────────────────────────────
load = LateralLoad(w=250, unit="plf")

# ── 3. Analyze ───────────────────────────────────────────────────────────────
results = analyze_diaphragm(diaphragm, load)
wall_loads = aggregate_wall_loads(results, diaphragm)

schedule = ShearWallSchedule(wall_loads=wall_loads)
schedule.set_wall_lengths({
    "West Wall": 20.0,
    "Center Wall": 14.0,
    "East Wall": 20.0,
})

# ── 4. Boundary transfer force ───────────────────────────────────────────────
transfer = compute_boundary_transfer(results[0], results[1])

# ── 5. Print results ─────────────────────────────────────────────────────────
print(f"Diaphragm: {diaphragm.label}")
print(f"Shape: {diaphragm.shape.upper()}")
print(f"Applied Load: {load.w_display}  ({load.w_kips:.4f} klf)")

for r in results:
    print(f"\n{'='*60}")
    print(f"Sub-Diaphragm: {r.label}")
    print(f"  Span:              {r.span:.1f} ft")
    print(f"  Depth:             {r.depth:.1f} ft")
    print(f"  Tributary load:    {r.w_tributary:.4f} klf ({r.w_tributary*1000:.1f} plf)")
    print(f"  R_left:            {r.R_left:.3f} kips")
    print(f"  R_right:           {r.R_right:.3f} kips")
    print(f"  V_max:             {r.V_max:.3f} kips")
    print(f"  M_max:             {r.M_max:.3f} kip-ft")
    print(f"  v_max:             {r.v_max:.4f} klf ({r.v_max*1000:.1f} plf)")
    print(f"  Chord force T=C:   {r.chord:.3f} kips")

print(f"\n{'='*60}")
print(f"Boundary Transfer Force at Center Wall: {transfer:.3f} kips")
print("(This force must be resisted by the collector/drag strut at the boundary)")

print(f"\n{'='*60}")
print("Shear Wall Schedule:")
print(schedule.summary_table().to_string(index=False))

# ── 6. Plot ──────────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
fig = plot_all_results(results, diaphragm)
plt.savefig("example_L_shape_results.png", dpi=120, bbox_inches="tight")
print("\nPlot saved: example_L_shape_results.png")
