"""
Tests for sub_diaphragm.py orchestration functions.
"""
import pytest

from diaphragm_analyzer.geometry import (
    L_shape_diaphragm,
    SubDiaphragm,
    ShearWall,
    custom_diaphragm,
    rectangular_diaphragm,
)
from diaphragm_analyzer.loads import LateralLoad
from diaphragm_analyzer.sub_diaphragm import (
    _tributary_load,
    aggregate_wall_loads,
    analyze_diaphragm,
    analyze_sub_diaphragm,
    compute_boundary_transfer,
)


W = 0.200   # klf
L = 40.0    # ft
B = 20.0    # ft


class TestAnalyzeSubDiaphragm:
    def setup_method(self):
        self.sub = SubDiaphragm(
            label="Test Sub",
            span=L,
            depth=B,
            origin_x=0,
            origin_y=0,
            walls=[ShearWall("Left", 0), ShearWall("Right", L)],
        )

    def test_reactions_match_breyer(self):
        result = analyze_sub_diaphragm(self.sub, W)
        assert abs(result.R_left - 4.0) < 1e-6
        assert abs(result.R_right - 4.0) < 1e-6

    def test_max_moment_matches_breyer(self):
        # Discrete sampling introduces small error vs analytical wL²/8
        result = analyze_sub_diaphragm(self.sub, W)
        assert abs(result.M_max - 40.0) < 0.05

    def test_v_max_matches_breyer(self):
        # v_max = R/b = exact, no sampling error
        result = analyze_sub_diaphragm(self.sub, W)
        assert abs(result.v_max - 0.200) < 1e-6

    def test_chord_force_matches_breyer(self):
        # chord = M_max / d; inherits small discrete-sampling error from M_max
        result = analyze_sub_diaphragm(self.sub, W)
        assert abs(result.chord - 2.0) < 0.005

    def test_no_drag_strut_when_no_reentrant(self):
        result = analyze_sub_diaphragm(self.sub, W)
        assert result.drag_strut == 0.0

    def test_drag_strut_computed_when_reentrant(self):
        sub_rc = SubDiaphragm(
            label="RC Sub",
            span=L,
            depth=B,
            origin_x=0,
            origin_y=0,
            walls=[ShearWall("Left", 0), ShearWall("Right", L)],
            reentrant_corner_dimension=10.0,
        )
        result = analyze_sub_diaphragm(sub_rc, W)
        # F_drag = 0.200 * 10 = 2.0 kips
        assert abs(result.drag_strut - 2.0) < 1e-6

    def test_result_label_matches_sub(self):
        result = analyze_sub_diaphragm(self.sub, W)
        assert result.label == "Test Sub"


class TestTributaryLoad:
    def test_full_depth_gets_full_load(self):
        sub = SubDiaphragm("S", 40, 20, 0, 0)
        w = _tributary_load(sub, total_depth=20, w_total=0.200)
        assert abs(w - 0.200) < 1e-9

    def test_half_depth_gets_half_load(self):
        sub = SubDiaphragm("S", 40, 10, 0, 0)
        w = _tributary_load(sub, total_depth=20, w_total=0.200)
        assert abs(w - 0.100) < 1e-9

    def test_zero_total_depth_raises(self):
        sub = SubDiaphragm("S", 40, 10, 0, 0)
        with pytest.raises(ValueError):
            _tributary_load(sub, total_depth=0, w_total=0.200)


class TestAnalyzeDiaphragm:
    def test_rectangular_returns_one_result(self):
        d = rectangular_diaphragm("Test", span=40, depth=20)
        load = LateralLoad(w=200, unit="plf")
        results = analyze_diaphragm(d, load)
        assert len(results) == 1

    def test_rectangular_full_load_applied(self):
        d = rectangular_diaphragm("Test", span=40, depth=20)
        load = LateralLoad(w=200, unit="plf")
        results = analyze_diaphragm(d, load)
        # Only one sub with full depth — gets full load
        assert abs(results[0].w_tributary - 0.200) < 1e-9

    def test_L_shape_returns_two_results(self):
        d = L_shape_diaphragm("L", span_main=60, depth_main=40,
                               span_wing=30, depth_wing=20)
        load = LateralLoad(w=200, unit="plf")
        results = analyze_diaphragm(d, load)
        assert len(results) == 2

    def test_L_shape_load_apportioned_by_depth(self):
        # total_depth = 40 + 20 = 60 ft
        # wing (depth=20): w_trib = 0.200 * 20/60 = 0.0667 klf
        # main (depth=40): w_trib = 0.200 * 40/60 = 0.1333 klf
        d = L_shape_diaphragm("L", span_main=60, depth_main=40,
                               span_wing=30, depth_wing=20)
        load = LateralLoad(w=200, unit="plf")
        results = analyze_diaphragm(d, load)
        assert abs(results[0].w_tributary - 0.200 * 20 / 60) < 1e-9
        assert abs(results[1].w_tributary - 0.200 * 40 / 60) < 1e-9


class TestBoundaryTransfer:
    def test_zero_transfer_for_equal_loads(self):
        # Two subs with same tributary load → same reactions → zero transfer
        sub1 = SubDiaphragm("S1", span=30, depth=20, origin_x=0, origin_y=0,
                             walls=[ShearWall("L", 0), ShearWall("C", 30)])
        sub2 = SubDiaphragm("S2", span=30, depth=20, origin_x=30, origin_y=0,
                             walls=[ShearWall("C", 30), ShearWall("R", 60)])
        r1 = analyze_sub_diaphragm(sub1, 0.200)
        r2 = analyze_sub_diaphragm(sub2, 0.200)
        transfer = compute_boundary_transfer(r1, r2)
        assert abs(transfer) < 1e-9

    def test_nonzero_transfer_for_unequal_loads(self):
        sub1 = SubDiaphragm("S1", span=30, depth=20, origin_x=0, origin_y=0,
                             walls=[ShearWall("L", 0), ShearWall("C", 30)])
        sub2 = SubDiaphragm("S2", span=30, depth=20, origin_x=30, origin_y=0,
                             walls=[ShearWall("C", 30), ShearWall("R", 60)])
        r1 = analyze_sub_diaphragm(sub1, 0.200)
        r2 = analyze_sub_diaphragm(sub2, 0.100)
        transfer = compute_boundary_transfer(r1, r2)
        # r1.R_right = 0.200*30/2 = 3.0, r2.R_left = 0.100*30/2 = 1.5 → transfer = 1.5
        assert abs(transfer - 1.5) < 1e-6


class TestAggregateWallLoads:
    def test_single_sub_correct_wall_loads(self):
        d = rectangular_diaphragm("Test", span=40, depth=20,
                                   wall_labels=("West", "East"))
        load = LateralLoad(w=200, unit="plf")
        results = analyze_diaphragm(d, load)
        walls = aggregate_wall_loads(results, d)
        assert abs(walls["West"] - 4.0) < 1e-6
        assert abs(walls["East"] - 4.0) < 1e-6

    def test_shared_wall_accumulates_from_both_subs(self):
        sub1 = SubDiaphragm("S1", span=30, depth=20, origin_x=0, origin_y=0,
                             walls=[ShearWall("Left", 0), ShearWall("Center", 30)])
        sub2 = SubDiaphragm("S2", span=20, depth=20, origin_x=30, origin_y=0,
                             walls=[ShearWall("Center", 30), ShearWall("Right", 50)])
        d = custom_diaphragm("Custom", [sub1, sub2])
        load = LateralLoad(w=200, unit="plf")
        results = analyze_diaphragm(d, load)
        walls = aggregate_wall_loads(results, d)
        # Center wall gets R_right from S1 + R_left from S2
        # R1_right = 0.200 * 30 / 2 = 3.0 (but load apportioned: w_trib = 0.200 * 20/40 = 0.100)
        # Actually total_depth = 20 (both subs same depth), so each gets w * 20/40 = 0.100 klf
        # R1_right = 0.100 * 30 / 2 = 1.5
        # R2_left  = 0.100 * 20 / 2 = 1.0
        # Center total = 2.5
        assert "Center" in walls
        assert walls["Center"] > 0
