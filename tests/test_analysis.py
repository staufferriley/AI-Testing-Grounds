"""
Known-answer tests for analysis.py — verified against Breyer Ch. 9 examples.

Example basis:
  w = 200 plf = 0.200 klf, L = 40 ft, b = 20 ft
  R = wL/2 = 0.200 * 40 / 2 = 4.000 kips
  M_max = wL^2/8 = 0.200 * 40^2 / 8 = 40.000 kip-ft
  v_max = R / b = 4.000 / 20 = 0.200 klf = 200 plf
  T = C = M_max / d = 40 / 20 = 2.000 kips
  F_drag (a=10 ft) = 0.200 * 10 = 2.000 kips
"""
import numpy as np
import pytest

from diaphragm_analyzer.analysis import (
    chord_force,
    compute_reactions,
    drag_strut_force,
    max_unit_shear,
    moment_diagram,
    shear_diagram,
    unit_shear,
)

# ── Breyer example constants ────────────────────────────────────────────────
W = 0.200   # klf
L = 40.0    # ft
B = 20.0    # ft (depth)
TOL = 1e-6  # numerical tolerance


class TestComputeReactions:
    def test_symmetric_uniform_load(self):
        R_L, R_R = compute_reactions(W, L)
        assert abs(R_L - 4.0) < TOL
        assert abs(R_R - 4.0) < TOL

    def test_reactions_are_equal_for_uniform_load(self):
        R_L, R_R = compute_reactions(W, L)
        assert abs(R_L - R_R) < TOL

    def test_double_load_doubles_reactions(self):
        R_L, _ = compute_reactions(2 * W, L)
        R_orig, _ = compute_reactions(W, L)
        assert abs(R_L - 2 * R_orig) < TOL

    def test_double_span_doubles_reactions(self):
        R_L, _ = compute_reactions(W, 2 * L)
        R_orig, _ = compute_reactions(W, L)
        assert abs(R_L - 2 * R_orig) < TOL

    def test_negative_span_raises(self):
        with pytest.raises(ValueError):
            compute_reactions(W, -1.0)

    def test_zero_span_raises(self):
        with pytest.raises(ValueError):
            compute_reactions(W, 0.0)


class TestShearDiagram:
    def test_shear_at_left_support(self):
        x, V = shear_diagram(W, L)
        assert abs(V[0] - 4.0) < 1e-3

    def test_shear_at_right_support(self):
        x, V = shear_diagram(W, L)
        assert abs(V[-1] - (-4.0)) < 1e-3

    def test_shear_zero_at_midspan(self):
        # Discrete sampling won't land exactly at L/2; tolerance accounts for step size
        x, V = shear_diagram(W, L)
        mid_idx = np.argmin(np.abs(x - L / 2))
        assert abs(V[mid_idx]) < 0.1  # ≈ w * (step/2) at worst

    def test_returns_correct_shapes(self):
        x, V = shear_diagram(W, L, n_points=100)
        assert len(x) == 100
        assert len(V) == 100

    def test_x_starts_at_zero(self):
        x, _ = shear_diagram(W, L)
        assert x[0] == 0.0

    def test_x_ends_at_span(self):
        x, _ = shear_diagram(W, L)
        assert abs(x[-1] - L) < TOL


class TestMomentDiagram:
    def test_max_moment_at_midspan(self):
        # M_max = wL^2/8 = 0.200 * 1600 / 8 = 40 kip-ft
        # Discrete sampling introduces a small error; tolerance ~0.01 kip-ft
        x, M = moment_diagram(W, L)
        assert abs(max(M) - 40.0) < 0.05

    def test_moment_zero_at_supports(self):
        x, M = moment_diagram(W, L)
        assert abs(M[0]) < 1e-3
        assert abs(M[-1]) < 1e-3

    def test_moment_is_parabolic(self):
        # Max moment at midspan for symmetric loading
        x, M = moment_diagram(W, L)
        mid_idx = np.argmin(np.abs(x - L / 2))
        assert M[mid_idx] == max(M)

    def test_returns_correct_shape(self):
        x, M = moment_diagram(W, L, n_points=50)
        assert len(x) == len(M) == 50


class TestUnitShear:
    def test_unit_shear_at_support(self):
        x, V = shear_diagram(W, L)
        v = unit_shear(V, B)
        assert abs(v[0] - 0.200) < 1e-3

    def test_unit_shear_zero_at_midspan(self):
        # Discrete sampling tolerance — same reason as shear midspan test
        x, V = shear_diagram(W, L)
        v = unit_shear(V, B)
        mid_idx = np.argmin(np.abs(x - L / 2))
        assert abs(v[mid_idx]) < 0.01

    def test_zero_depth_raises(self):
        with pytest.raises(ValueError):
            unit_shear(np.array([1.0, 2.0]), 0.0)

    def test_output_length_matches_input(self):
        arr = np.linspace(4, -4, 200)
        v = unit_shear(arr, B)
        assert len(v) == 200


class TestChordForce:
    def test_breyer_example(self):
        # T = C = 40 kip-ft / 20 ft = 2.000 kips
        T = chord_force(M_max=40.0, d=20.0)
        assert abs(T - 2.0) < TOL

    def test_proportional_to_moment(self):
        T1 = chord_force(20.0, 20.0)
        T2 = chord_force(40.0, 20.0)
        assert abs(T2 - 2 * T1) < TOL

    def test_inversely_proportional_to_depth(self):
        T1 = chord_force(40.0, 20.0)
        T2 = chord_force(40.0, 40.0)
        assert abs(T2 - T1 / 2) < TOL

    def test_zero_depth_raises(self):
        with pytest.raises(ValueError):
            chord_force(40.0, 0.0)


class TestMaxUnitShear:
    def test_breyer_example(self):
        # v_max = (wL/2) / b = (0.200*40/2) / 20 = 4/20 = 0.200 klf
        v = max_unit_shear(W, L, B)
        assert abs(v - 0.200) < TOL

    def test_in_plf(self):
        v_klf = max_unit_shear(W, L, B)
        assert abs(v_klf * 1000 - 200.0) < 1e-3


class TestDragStrutForce:
    def test_breyer_example(self):
        # F = w * a = 0.200 * 10 = 2.000 kips
        F = drag_strut_force(0.200, 10.0)
        assert abs(F - 2.0) < TOL

    def test_zero_dimension_gives_zero_force(self):
        F = drag_strut_force(0.200, 0.0)
        assert F == 0.0

    def test_negative_dimension_raises(self):
        with pytest.raises(ValueError):
            drag_strut_force(0.200, -1.0)

    def test_proportional_to_load(self):
        F1 = drag_strut_force(0.100, 10.0)
        F2 = drag_strut_force(0.200, 10.0)
        assert abs(F2 - 2 * F1) < TOL
