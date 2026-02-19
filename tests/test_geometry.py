"""
Tests for geometry.py factory functions.
"""
import pytest

from diaphragm_analyzer.geometry import (
    Diaphragm,
    L_shape_diaphragm,
    SubDiaphragm,
    T_shape_diaphragm,
    U_shape_diaphragm,
    custom_diaphragm,
    rectangular_diaphragm,
)


class TestRectangularDiaphragm:
    def test_creates_one_sub(self):
        d = rectangular_diaphragm("Test", span=60, depth=40)
        assert len(d.sub_diaphragms) == 1

    def test_shape_is_rectangular(self):
        d = rectangular_diaphragm("Test", span=60, depth=40)
        assert d.shape == "rectangular"

    def test_sub_has_correct_span_and_depth(self):
        d = rectangular_diaphragm("Test", span=60, depth=40)
        sub = d.sub_diaphragms[0]
        assert sub.span == 60
        assert sub.depth == 40

    def test_sub_has_two_walls(self):
        d = rectangular_diaphragm("Test", span=60, depth=40)
        sub = d.sub_diaphragms[0]
        assert len(sub.walls) == 2

    def test_left_wall_at_zero(self):
        d = rectangular_diaphragm("Test", span=60, depth=40)
        sub = d.sub_diaphragms[0]
        assert sub.walls[0].position == 0.0

    def test_right_wall_at_span(self):
        d = rectangular_diaphragm("Test", span=60, depth=40)
        sub = d.sub_diaphragms[0]
        assert sub.walls[1].position == 60.0

    def test_custom_wall_labels(self):
        d = rectangular_diaphragm("Test", span=60, depth=40,
                                  wall_labels=("South", "North"))
        assert d.sub_diaphragms[0].walls[0].label == "South"
        assert d.sub_diaphragms[0].walls[1].label == "North"

    def test_total_depth(self):
        d = rectangular_diaphragm("Test", span=60, depth=40)
        assert d.total_depth == 40.0

    def test_total_span(self):
        d = rectangular_diaphragm("Test", span=60, depth=40)
        assert d.total_span == 60.0

    def test_no_reentrant_corner(self):
        d = rectangular_diaphragm("Test", span=60, depth=40)
        assert d.sub_diaphragms[0].reentrant_corner_dimension == 0.0


class TestLShapeDiaphragm:
    def setup_method(self):
        self.d = L_shape_diaphragm(
            "L-Test",
            span_main=60, depth_main=40,
            span_wing=30, depth_wing=20,
            wing_position="top",
        )

    def test_creates_two_subs(self):
        assert len(self.d.sub_diaphragms) == 2

    def test_shape_is_L(self):
        assert self.d.shape == "L"

    def test_wing_span(self):
        wing = self.d.sub_diaphragms[0]
        assert wing.span == 30

    def test_main_span(self):
        main = self.d.sub_diaphragms[1]
        assert main.span == 60

    def test_wing_above_main_for_top_position(self):
        wing = self.d.sub_diaphragms[0]
        main = self.d.sub_diaphragms[1]
        assert wing.origin_y == main.origin_y + main.depth

    def test_wing_span_too_large_raises(self):
        with pytest.raises(ValueError):
            L_shape_diaphragm("Bad", span_main=40, depth_main=20,
                               span_wing=50, depth_wing=10)

    def test_center_wall_shared_position(self):
        # Both subs should have a wall at x = span_wing = 30
        wing = self.d.sub_diaphragms[0]
        center_pos = wing.walls[1].position
        assert center_pos == 30.0


class TestTShapeDiaphragm:
    def setup_method(self):
        self.d = T_shape_diaphragm(
            "T-Test",
            span_main=60, depth_main=30,
            span_stem=20, depth_stem=10,
        )

    def test_creates_two_subs(self):
        assert len(self.d.sub_diaphragms) == 2

    def test_shape_is_T(self):
        assert self.d.shape == "T"

    def test_stem_centered(self):
        # stem_start = (60 - 20) / 2 = 20
        left_sub = self.d.sub_diaphragms[0]
        assert left_sub.reentrant_corner_dimension == 20.0  # stem_start

    def test_right_sub_reentrant_dimension(self):
        # right reentrant = 60 - (20 + 20) = 20
        right_sub = self.d.sub_diaphragms[1]
        assert right_sub.reentrant_corner_dimension == 20.0


class TestUShapeDiaphragm:
    def setup_method(self):
        self.d = U_shape_diaphragm(
            "U-Test",
            span_outer=80, depth_outer=50,
            opening_span=40, opening_depth=20,
        )

    def test_creates_three_subs(self):
        assert len(self.d.sub_diaphragms) == 3

    def test_shape_is_U(self):
        assert self.d.shape == "U"

    def test_arm_span(self):
        # arm_span = (80 - 40) / 2 = 20
        left_arm = self.d.sub_diaphragms[0]
        assert left_arm.span == 20.0

    def test_base_span(self):
        base = self.d.sub_diaphragms[1]
        assert base.span == 80.0

    def test_base_depth(self):
        # base_depth = 50 - 20 = 30
        base = self.d.sub_diaphragms[1]
        assert base.depth == 30.0


class TestCustomDiaphragm:
    def test_custom_accepts_sub_list(self):
        from diaphragm_analyzer.geometry import ShearWall
        sub = SubDiaphragm(
            "S1", span=40, depth=30,
            origin_x=0, origin_y=0,
            walls=[ShearWall("W", 0), ShearWall("E", 40)],
        )
        d = custom_diaphragm("Custom", [sub])
        assert d.shape == "custom"
        assert len(d.sub_diaphragms) == 1
