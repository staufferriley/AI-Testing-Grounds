"""
Example: Simple Rectangular Diaphragm

Geometry:
  60 ft span (load direction) × 40 ft depth
  Uniform lateral load: 200 plf

Reference: Breyer, Design of Wood Structures, Ch. 9
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diaphragm_analyzer.geometry import rectangular_diaphragm
from diaphragm_analyzer.loads import LateralLoad
from diaphragm_analyzer.sub_diaphragm import analyze_diaphragm, aggregate_wall_loads
from diaphragm_analyzer.shear_walls import ShearWallSchedule
from diaphragm_analyzer.visualization import plot_all_results, plot_wall_load_bar_chart

# ── 1. Define geometry ───────────────────────────────────────────────────────
diaphragm = rectangular_diaphragm(
    label="Level 2 Diaphragm",
    span=60.0,
    depth=40.0,
    wall_labels=("West Wall", "East Wall"),
)

# ── 2. Define load ───────────────────────────────────────────────────────────
load = LateralLoad(w=200, unit="plf")

# ── 3. Analyze ───────────────────────────────────────────────────────────────
results = analyze_diaphragm(diaphragm, load)
wall_loads = aggregate_wall_loads(results, diaphragm)

schedule = ShearWallSchedule(wall_loads=wall_loads)
schedule.set_wall_lengths({"West Wall": 16.0, "East Wall": 16.0})

# ── 4. Print results ─────────────────────────────────────────────────────────
for r in results:
    print(f"\n{'='*60}")
    print(f"Sub-Diaphragm: {r.label}")
    print(f"  Span:              {r.span:.1f} ft")
    print(f"  Depth:             {r.depth:.1f} ft")
    print(f"  Tributary load:    {r.w_tributary:.4f} klf ({r.w_tributary*1000:.0f} plf)")
    print(f"  R_left:            {r.R_left:.3f} kips")
    print(f"  R_right:           {r.R_right:.3f} kips")
    print(f"  V_max:             {r.V_max:.3f} kips")
    print(f"  M_max:             {r.M_max:.3f} kip-ft")
    print(f"  v_max:             {r.v_max:.4f} klf ({r.v_max*1000:.0f} plf)")
    print(f"  Chord force T=C:   {r.chord:.3f} kips")

print(f"\n{'='*60}")
print("Shear Wall Schedule:")
print(schedule.summary_table().to_string(index=False))

# ── 5. Plot ──────────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
fig = plot_all_results(results, diaphragm)
plt.tight_layout()
plt.savefig("example_rectangular_results.png", dpi=120, bbox_inches="tight")
print("\nPlot saved: example_rectangular_results.png")

fig2 = plot_wall_load_bar_chart(schedule)
plt.tight_layout()
plt.savefig("example_rectangular_walls.png", dpi=120, bbox_inches="tight")
print("Wall chart saved: example_rectangular_walls.png")
