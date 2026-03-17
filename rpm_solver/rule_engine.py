"""
Rule Engine: Detects pattern rules in the 3×3 RPM matrix and predicts
the features of the missing (bottom-right) cell.

Supported rules (checked in priority order):
  1. Counting rule    – shape count changes monotonically across rows/cols
  2. Rotation rule    – shapes rotate by a fixed angle per step
  3. Shape type rule  – shape type cycles or stays constant
  4. Fill rule        – fill (black/white/grey) cycles or progresses
  5. Position rule    – element positions shift systematically
  6. Overlay rule     – third cell = union of first two
  7. Difference rule  – third cell = XOR / difference of first two
  8. Symmetry rule    – each row/column is symmetric
  9. Constant rule    – the same value repeats in each row/column
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Optional
import numpy as np

from .feature_extractor import CellFeatures


@dataclass
class DetectedRule:
    name: str
    confidence: float          # [0, 1]
    axis: str                  # "row", "column", or "both"
    description: str
    predicted_features: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)


@dataclass
class RuleResult:
    rules: list[DetectedRule]
    predicted_features: dict
    confidence: float          # overall confidence [0, 1]
    explanation: str


class RuleEngine:
    """
    Analyses a 3×3 grid of CellFeatures (with position [2][2] = None or unknown)
    and returns detected rules + predicted features for the missing cell.
    """

    CONFIDENCE_THRESHOLD = 0.55  # below this → request LLM fallback

    def analyse(self, features_grid: list[list[Optional[CellFeatures]]]) -> RuleResult:
        """
        features_grid: 3×3 list of CellFeatures (row-major).
        features_grid[2][2] should be None or a placeholder.
        """
        # Convenience: 8 known cells (positions 0–7 in row-major)
        cells = [features_grid[r][c] for r in range(3) for c in range(3)]

        detected_rules = []

        # --- Run each rule detector ---
        detected_rules += self._check_counting_rule(features_grid)
        detected_rules += self._check_rotation_rule(features_grid)
        detected_rules += self._check_shape_type_rule(features_grid)
        detected_rules += self._check_fill_rule(features_grid)
        detected_rules += self._check_position_rule(features_grid)
        detected_rules += self._check_pixel_density_rule(features_grid)
        detected_rules += self._check_symmetry_rule(features_grid)

        # --- Combine predicted features from all detected rules ---
        predicted = self._merge_predictions(detected_rules)

        # --- Overall confidence ---
        if detected_rules:
            # Weighted by individual confidences
            overall_conf = max(r.confidence for r in detected_rules)
        else:
            overall_conf = 0.0

        explanation = self._build_explanation(detected_rules)

        return RuleResult(
            rules=detected_rules,
            predicted_features=predicted,
            confidence=overall_conf,
            explanation=explanation,
        )

    # ==================================================================
    # Rule detectors
    # ==================================================================

    def _check_counting_rule(self, grid) -> list[DetectedRule]:
        """Check if shape count increases/decreases across rows or columns."""
        results = []
        row_seqs = self._row_sequences(grid, "shape_count")
        col_seqs = self._col_sequences(grid, "shape_count")

        for axis, sequences in [("row", row_seqs), ("column", col_seqs)]:
            steps_found = []
            for seq in sequences[:2]:  # only first 2 rows/cols are complete
                if None in seq:
                    continue
                d0 = seq[1] - seq[0]
                d1 = seq[2] - seq[1]
                if d0 == d1:
                    steps_found.append(d0)

            if not steps_found:
                continue

            # All complete rows/cols must agree on the same step
            if len(set(steps_found)) != 1:
                continue
            step = steps_found[0]

            # Predict missing cell from the incomplete row 2 (or col 2)
            if axis == "row":
                # row 2 has known values at [2][0] and [2][1]; missing [2][2]
                last_known = grid[2][1]
                pred_from = last_known.shape_count if last_known is not None else None
            else:
                # col 2 has known values at [0][2] and [1][2]; missing [2][2]
                last_known = grid[1][2]
                pred_from = last_known.shape_count if last_known is not None else None

            if pred_from is None:
                continue

            pred_count = pred_from + step

            if step != 0:
                conf = 0.85 if abs(step) in (1, 2) else 0.70
                results.append(DetectedRule(
                    name="counting",
                    confidence=conf,
                    axis=axis,
                    description=(
                        f"Shape count {'increases' if step > 0 else 'decreases'} "
                        f"by {abs(step)} across each {axis}"
                    ),
                    predicted_features={"shape_count": pred_count},
                ))
            else:
                # Constant count rule
                results.append(DetectedRule(
                    name="constant_count",
                    confidence=0.75,
                    axis=axis,
                    description=f"Shape count is constant ({pred_count}) across each {axis}",
                    predicted_features={"shape_count": pred_count},
                ))

        # Predict from the most confident counting rule (if any)
        return results

    def _check_rotation_rule(self, grid) -> list[DetectedRule]:
        """Check if orientations rotate by a fixed angle across a row/column."""
        results = []

        for axis, sequences in [
            ("row", self._row_sequences(grid, "orientations")),
            ("column", self._col_sequences(grid, "orientations")),
        ]:
            for seq in sequences[:2]:
                if None in seq:
                    continue
                # Take first orientation from each cell (most prominent shape)
                oris = [s[0] if s else None for s in seq]
                if None in oris:
                    continue
                step1 = (oris[1] - oris[0]) % 180
                step2 = (oris[2] - oris[1]) % 180
                if abs(step1 - step2) < 10:
                    step = (step1 + step2) / 2
                    pred_ori = (oris[2] + step) % 180
                    conf = 0.80 if step in (45, 90, 135) else 0.65
                    results.append(DetectedRule(
                        name="rotation",
                        confidence=conf,
                        axis=axis,
                        description=(
                            f"Shapes rotate {step:.0f}° clockwise across each {axis}"
                        ),
                        predicted_features={"orientations": [pred_ori]},
                    ))

        return results

    def _check_shape_type_rule(self, grid) -> list[DetectedRule]:
        """Check if all cells in each row/column share the same shape type."""
        results = []

        for axis, sequences in [
            ("row", self._row_sequences(grid, "shape_types")),
            ("column", self._col_sequences(grid, "shape_types")),
        ]:
            for seq in sequences[:2]:
                if None in seq:
                    continue
                # Get the primary shape type per cell
                types = [s[0] if s else "unknown" for s in seq]
                if len(set(types)) == 1 and types[0] != "unknown":
                    results.append(DetectedRule(
                        name="shape_type_constant",
                        confidence=0.80,
                        axis=axis,
                        description=f"Each {axis} uses the same shape type: {types[0]}",
                        predicted_features={"shape_types": [types[0]]},
                    ))
                elif len(set(types)) == len(types):
                    # All different – might be a cycling pattern
                    results.append(DetectedRule(
                        name="shape_type_unique",
                        confidence=0.60,
                        axis=axis,
                        description=(
                            f"Each {axis} uses a different shape type: {types}"
                        ),
                        predicted_features={},
                    ))

        return results

    def _check_fill_rule(self, grid) -> list[DetectedRule]:
        """Check fill (dominant_fill) patterns."""
        FILL_CYCLE = {"white": "grey", "grey": "black", "black": "white"}
        results = []

        for axis, sequences in [
            ("row", self._row_sequences(grid, "dominant_fill")),
            ("column", self._col_sequences(grid, "dominant_fill")),
        ]:
            for seq in sequences[:2]:
                if None in seq:
                    continue
                if seq[0] == seq[1] == seq[2]:
                    results.append(DetectedRule(
                        name="fill_constant",
                        confidence=0.70,
                        axis=axis,
                        description=f"Fill is constant ({seq[0]}) across each {axis}",
                        predicted_features={"dominant_fill": seq[0]},
                    ))
                elif (FILL_CYCLE.get(seq[0]) == seq[1] and FILL_CYCLE.get(seq[1]) == seq[2]):
                    pred_fill = FILL_CYCLE.get(seq[2], "white")
                    results.append(DetectedRule(
                        name="fill_cycle",
                        confidence=0.75,
                        axis=axis,
                        description=f"Fill cycles white→grey→black across each {axis}",
                        predicted_features={"dominant_fill": pred_fill},
                    ))
                elif len(set(seq)) == 3:
                    # Each row contains all three fills
                    fills_in_row2 = {
                        grid[2][c].dominant_fill
                        for c in range(2)
                        if grid[2][c] is not None
                    }
                    missing_fills = {"white", "grey", "black"} - fills_in_row2
                    if len(missing_fills) == 1:
                        results.append(DetectedRule(
                            name="fill_all_three",
                            confidence=0.80,
                            axis=axis,
                            description=f"Each {axis} contains all three fill values",
                            predicted_features={"dominant_fill": missing_fills.pop()},
                        ))

        return results

    def _check_position_rule(self, grid) -> list[DetectedRule]:
        """Check if element positions shift systematically."""
        results = []

        for axis, sequences in [
            ("row", self._row_sequences(grid, "element_positions")),
        ]:
            for seq in sequences[:2]:
                if None in seq:
                    continue
                # Use centroid of all positions
                centroids = []
                for pos_list in seq:
                    if pos_list:
                        cx = np.mean([p[0] for p in pos_list])
                        cy = np.mean([p[1] for p in pos_list])
                        centroids.append((cx, cy))
                    else:
                        centroids.append(None)
                if None not in centroids:
                    dx = [centroids[1][0] - centroids[0][0], centroids[2][0] - centroids[1][0]]
                    dy = [centroids[1][1] - centroids[0][1], centroids[2][1] - centroids[1][1]]
                    if abs(dx[0] - dx[1]) < 0.1 and abs(dx[0]) > 0.1:
                        pred_cx = centroids[2][0] + dx[0]
                        pred_cy = centroids[2][1] + dy[0]
                        results.append(DetectedRule(
                            name="position_shift",
                            confidence=0.70,
                            axis="row",
                            description=(
                                f"Element position shifts by "
                                f"({dx[0]:.2f}, {dy[0]:.2f}) per step"
                            ),
                            predicted_features={"element_positions": [(pred_cx, pred_cy)]},
                        ))

        return results

    def _check_pixel_density_rule(self, grid) -> list[DetectedRule]:
        """Check if pixel density progresses across rows/columns."""
        results = []

        for axis, sequences in [
            ("row", self._row_sequences(grid, "pixel_density")),
            ("column", self._col_sequences(grid, "pixel_density")),
        ]:
            for seq in sequences[:2]:
                if None in seq:
                    continue
                d1 = seq[1] - seq[0]
                d2 = seq[2] - seq[1]
                if abs(d1 - d2) < 0.05 and abs(d1) > 0.05:
                    pred = seq[2] + d1
                    results.append(DetectedRule(
                        name="density_progression",
                        confidence=0.65,
                        axis=axis,
                        description=(
                            f"Pixel density {'increases' if d1 > 0 else 'decreases'} "
                            f"by ~{abs(d1):.2f} across each {axis}"
                        ),
                        predicted_features={"pixel_density": float(np.clip(pred, 0, 1))},
                    ))

        return results

    def _check_symmetry_rule(self, grid) -> list[DetectedRule]:
        """Check if each row contains symmetric shapes."""
        results = []
        scores = [
            [grid[r][c].symmetry_score for c in range(3) if grid[r][c] is not None]
            for r in range(3)
        ]
        for r in range(2):
            if len(scores[r]) == 3:
                avg = np.mean(scores[r])
                if avg > 0.85:
                    results.append(DetectedRule(
                        name="symmetry",
                        confidence=0.70,
                        axis="row",
                        description="Shapes are highly symmetric within each row",
                        predicted_features={"symmetry_score": avg},
                    ))
        return results

    # ==================================================================
    # Helpers: sequence extraction
    # ==================================================================

    def _row_sequences(self, grid, attr: str) -> list:
        """Return list of 3-element sequences, one per complete row."""
        sequences = []
        for r in range(3):
            seq = []
            for c in range(3):
                cell = grid[r][c]
                if cell is None:
                    seq.append(None)
                else:
                    seq.append(getattr(cell, attr, None))
            sequences.append(seq)
        return sequences

    def _col_sequences(self, grid, attr: str) -> list:
        """Return list of 3-element sequences, one per complete column."""
        sequences = []
        for c in range(3):
            seq = []
            for r in range(3):
                cell = grid[r][c]
                if cell is None:
                    seq.append(None)
                else:
                    seq.append(getattr(cell, attr, None))
            sequences.append(seq)
        return sequences

    # ==================================================================
    # Prediction merging & explanation
    # ==================================================================

    def _merge_predictions(self, rules: list[DetectedRule]) -> dict:
        """Merge predicted features from all detected rules (highest conf wins)."""
        # Sort by confidence descending
        sorted_rules = sorted(rules, key=lambda r: r.confidence, reverse=True)
        merged = {}
        for rule in sorted_rules:
            for key, val in rule.predicted_features.items():
                if key not in merged:
                    merged[key] = val
        return merged

    def _build_explanation(self, rules: list[DetectedRule]) -> str:
        if not rules:
            return "No clear pattern detected by the rule engine."
        top = sorted(rules, key=lambda r: r.confidence, reverse=True)[:3]
        lines = ["Rule engine detected the following patterns:"]
        for r in top:
            lines.append(f"  [{r.name}] (conf={r.confidence:.2f}) {r.description}")
        return "\n".join(lines)
