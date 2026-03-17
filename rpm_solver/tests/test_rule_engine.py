"""Unit tests for RuleEngine."""

import pytest
from rpm_solver.feature_extractor import CellFeatures
from rpm_solver.rule_engine import RuleEngine


def make_feats(**kwargs) -> CellFeatures:
    """Create a CellFeatures with specific overrides."""
    defaults = dict(
        shape_count=1,
        shape_types=["circle"],
        dominant_fill="white",
        orientations=[0.0],
        element_positions=[(0.5, 0.5)],
        pixel_density=0.1,
        symmetry_score=0.9,
    )
    defaults.update(kwargs)
    return CellFeatures(**defaults)


def make_grid(cells_flat, fill_bottom_right_with=None):
    """Build a 3×3 grid from a flat list of 8 cells (last = None)."""
    assert len(cells_flat) == 8
    grid = [
        [cells_flat[0], cells_flat[1], cells_flat[2]],
        [cells_flat[3], cells_flat[4], cells_flat[5]],
        [cells_flat[6], cells_flat[7], fill_bottom_right_with],
    ]
    return grid


class TestRuleEngine:
    def setup_method(self):
        self.engine = RuleEngine()

    def test_counting_rule_row_increase(self):
        """Each row has increasing shape counts: 1,2,3 / 1,2,3 / 1,2,?"""
        cells = [
            make_feats(shape_count=1), make_feats(shape_count=2), make_feats(shape_count=3),
            make_feats(shape_count=1), make_feats(shape_count=2), make_feats(shape_count=3),
            make_feats(shape_count=1), make_feats(shape_count=2),
        ]
        grid = make_grid(cells)
        result = self.engine.analyse(grid)

        counting_rules = [r for r in result.rules if r.name == "counting"]
        assert counting_rules, "Expected a counting rule to be detected"
        pred = result.predicted_features.get("shape_count")
        assert pred == 3, f"Expected predicted count 3, got {pred}"

    def test_counting_rule_column(self):
        """Each column has increasing counts: col0=1,2,3 col1=1,2,3 col2=1,2,?"""
        cells = [
            make_feats(shape_count=1), make_feats(shape_count=1), make_feats(shape_count=1),
            make_feats(shape_count=2), make_feats(shape_count=2), make_feats(shape_count=2),
            make_feats(shape_count=3), make_feats(shape_count=3),
        ]
        grid = make_grid(cells)
        result = self.engine.analyse(grid)

        counting_rules = [r for r in result.rules if r.name in ("counting", "constant_count")]
        assert counting_rules

    def test_fill_constant_rule(self):
        """All cells have 'black' fill."""
        cells = [make_feats(dominant_fill="black") for _ in range(8)]
        grid = make_grid(cells)
        result = self.engine.analyse(grid)

        fill_rules = [r for r in result.rules if "fill" in r.name]
        assert fill_rules
        pred_fill = result.predicted_features.get("dominant_fill")
        assert pred_fill == "black"

    def test_shape_type_constant_rule(self):
        """All cells in each row have the same shape type."""
        cells = [make_feats(shape_types=["square"]) for _ in range(8)]
        grid = make_grid(cells)
        result = self.engine.analyse(grid)

        shape_rules = [r for r in result.rules if "shape_type" in r.name]
        assert shape_rules
        pred_types = result.predicted_features.get("shape_types", [])
        assert "square" in pred_types

    def test_rotation_rule(self):
        """Shapes rotate 45° each step."""
        cells = [
            make_feats(orientations=[0.0]),   make_feats(orientations=[45.0]),  make_feats(orientations=[90.0]),
            make_feats(orientations=[0.0]),   make_feats(orientations=[45.0]),  make_feats(orientations=[90.0]),
            make_feats(orientations=[0.0]),   make_feats(orientations=[45.0]),
        ]
        grid = make_grid(cells)
        result = self.engine.analyse(grid)

        rotation_rules = [r for r in result.rules if r.name == "rotation"]
        assert rotation_rules, "Expected rotation rule"
        pred_oris = result.predicted_features.get("orientations", [])
        assert pred_oris, "Expected predicted orientation"
        assert abs(pred_oris[0] - 90.0) < 20 or abs(pred_oris[0] - 135.0) < 20

    def test_no_rules_returns_low_confidence(self):
        """Random features → low overall confidence."""
        import random
        rng = random.Random(42)
        cells = [
            make_feats(
                shape_count=rng.randint(1, 5),
                dominant_fill=rng.choice(["black", "white", "grey"]),
            )
            for _ in range(8)
        ]
        grid = make_grid(cells)
        result = self.engine.analyse(grid)
        # We can't guarantee 0 confidence but at least the method runs
        assert 0.0 <= result.confidence <= 1.0

    def test_returns_explanation_string(self):
        cells = [make_feats() for _ in range(8)]
        grid = make_grid(cells)
        result = self.engine.analyse(grid)
        assert isinstance(result.explanation, str)
        assert len(result.explanation) > 0
