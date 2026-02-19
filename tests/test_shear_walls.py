"""
Tests for shear_walls.py — ShearWallSchedule.
"""
import math
import pytest

from diaphragm_analyzer.shear_walls import ShearWallSchedule


class TestShearWallSchedule:
    def setup_method(self):
        self.schedule = ShearWallSchedule(
            wall_loads={"North Wall": 8.0, "South Wall": 6.0, "East Wall": 4.0}
        )

    def test_summary_table_has_correct_columns(self):
        df = self.schedule.summary_table()
        expected_cols = {
            "Wall Label",
            "Total Load (kips)",
            "Wall Length (ft)",
            "Unit Shear (klf)",
            "Unit Shear (plf)",
        }
        assert expected_cols == set(df.columns)

    def test_summary_table_row_count(self):
        df = self.schedule.summary_table()
        assert len(df) == 3

    def test_unit_shear_unknown_without_lengths(self):
        df = self.schedule.summary_table()
        assert all(row == "--" for row in df["Unit Shear (klf)"])

    def test_set_wall_lengths_computes_unit_shear(self):
        self.schedule.set_wall_lengths({
            "North Wall": 20.0,
            "South Wall": 15.0,
            "East Wall": 10.0,
        })
        # v = V / L
        assert abs(self.schedule.unit_shears["North Wall"] - 8.0 / 20.0) < 1e-9
        assert abs(self.schedule.unit_shears["South Wall"] - 6.0 / 15.0) < 1e-9
        assert abs(self.schedule.unit_shears["East Wall"] - 4.0 / 10.0) < 1e-9

    def test_unit_shear_nan_for_zero_length_wall(self):
        self.schedule.set_wall_lengths({"North Wall": 0.0})
        assert math.isnan(self.schedule.unit_shears["North Wall"])

    def test_summary_table_shows_computed_unit_shear(self):
        self.schedule.set_wall_lengths({
            "North Wall": 20.0,
            "South Wall": 15.0,
            "East Wall": 10.0,
        })
        df = self.schedule.summary_table()
        north_row = df[df["Wall Label"] == "North Wall"].iloc[0]
        expected_klf = f"{8.0/20.0:.4f}"
        assert north_row["Unit Shear (klf)"] == expected_klf

    def test_unit_shear_in_plf(self):
        self.schedule.set_wall_lengths({"North Wall": 20.0, "South Wall": 15.0, "East Wall": 10.0})
        df = self.schedule.summary_table()
        north_row = df[df["Wall Label"] == "North Wall"].iloc[0]
        expected_plf = f"{(8.0/20.0) * 1000:.1f}"
        assert north_row["Unit Shear (plf)"] == expected_plf

    def test_wall_loads_retained_after_set_lengths(self):
        self.schedule.set_wall_lengths({"North Wall": 20.0})
        assert self.schedule.wall_loads["North Wall"] == 8.0

    def test_empty_schedule_returns_empty_dataframe(self):
        empty = ShearWallSchedule()
        df = empty.summary_table()
        assert len(df) == 0
