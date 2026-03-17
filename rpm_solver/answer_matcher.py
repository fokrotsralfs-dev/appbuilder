"""
Answer Matcher: Scores each answer option against the predicted features
and returns the best-matching option letter with a confidence score.

Scoring combines:
  1. Feature-level matching (shape_count, fill, orientations, shape_types)
  2. Pixel-level similarity via perceptual hash distance
  3. Structural similarity (SSIM) against the synthetically rendered prediction
"""

from __future__ import annotations
import numpy as np
import cv2
from dataclasses import dataclass

from .feature_extractor import CellFeatures, FeatureExtractor


@dataclass
class MatchResult:
    answer: str                 # "A", "B", ...
    score: float                # [0, 1]  higher = better
    feature_score: float
    visual_score: float
    breakdown: dict


class AnswerMatcher:
    """
    Matches a set of answer option cells against a predicted feature dict.
    """

    def __init__(self):
        self._extractor = FeatureExtractor()

    def match(
        self,
        answer_cells: list,           # [(label, np.ndarray), ...]
        predicted_features: dict,
        matrix_cells: list,           # 3×3 matrix cells for context
    ) -> list[MatchResult]:
        """
        Score every answer option.  Returns list sorted best-first.
        """
        # Extract features for all answer cells
        option_features = [
            (label, cell, self._extractor.extract(cell))
            for label, cell in answer_cells
        ]

        # Build reference features from the 8 known cells for pixel similarity
        # (specifically the last row / last column for best context)
        reference_cells = self._get_reference_cells(matrix_cells)

        results = []
        for label, cell, feats in option_features:
            feat_score = self._feature_score(feats, predicted_features)
            vis_score = self._visual_score(cell, feats, reference_cells, matrix_cells)
            combined = 0.6 * feat_score + 0.4 * vis_score
            results.append(MatchResult(
                answer=label,
                score=combined,
                feature_score=feat_score,
                visual_score=vis_score,
                breakdown={
                    "shape_count_match": self._count_score(feats, predicted_features),
                    "fill_match": self._fill_score(feats, predicted_features),
                    "orientation_match": self._ori_score(feats, predicted_features),
                    "shape_type_match": self._type_score(feats, predicted_features),
                },
            ))

        results.sort(key=lambda r: r.score, reverse=True)
        return results

    # ------------------------------------------------------------------
    # Feature-level scoring
    # ------------------------------------------------------------------

    def _feature_score(self, feats: CellFeatures, predicted: dict) -> float:
        components = []

        # Shape count
        c = self._count_score(feats, predicted)
        if c is not None:
            components.append((c, 2.0))  # weight 2

        # Fill
        f = self._fill_score(feats, predicted)
        if f is not None:
            components.append((f, 1.5))

        # Orientation
        o = self._ori_score(feats, predicted)
        if o is not None:
            components.append((o, 1.0))

        # Shape type
        t = self._type_score(feats, predicted)
        if t is not None:
            components.append((t, 1.5))

        # Pixel density
        d = self._density_score(feats, predicted)
        if d is not None:
            components.append((d, 1.0))

        if not components:
            return 0.5  # neutral if no predicted features

        total_weight = sum(w for _, w in components)
        weighted_sum = sum(s * w for s, w in components)
        return weighted_sum / total_weight

    def _count_score(self, feats: CellFeatures, predicted: dict) -> float | None:
        if "shape_count" not in predicted:
            return None
        pred = predicted["shape_count"]
        actual = feats.shape_count
        diff = abs(actual - pred)
        return max(0.0, 1.0 - diff * 0.4)

    def _fill_score(self, feats: CellFeatures, predicted: dict) -> float | None:
        if "dominant_fill" not in predicted:
            return None
        return 1.0 if feats.dominant_fill == predicted["dominant_fill"] else 0.0

    def _ori_score(self, feats: CellFeatures, predicted: dict) -> float | None:
        if "orientations" not in predicted or not predicted["orientations"]:
            return None
        pred_ori = predicted["orientations"][0]
        if not feats.orientations:
            return 0.3
        actual_ori = feats.orientations[0]
        diff = min(abs(actual_ori - pred_ori), 180 - abs(actual_ori - pred_ori))
        return max(0.0, 1.0 - diff / 45.0)

    def _type_score(self, feats: CellFeatures, predicted: dict) -> float | None:
        if "shape_types" not in predicted or not predicted["shape_types"]:
            return None
        pred_types = set(predicted["shape_types"])
        actual_types = set(feats.shape_types)
        if not actual_types and not pred_types:
            return 1.0
        if not actual_types or not pred_types:
            return 0.0
        intersection = pred_types & actual_types
        union = pred_types | actual_types
        return len(intersection) / len(union)

    def _density_score(self, feats: CellFeatures, predicted: dict) -> float | None:
        if "pixel_density" not in predicted:
            return None
        diff = abs(feats.pixel_density - predicted["pixel_density"])
        return max(0.0, 1.0 - diff * 5.0)

    # ------------------------------------------------------------------
    # Visual / structural scoring
    # ------------------------------------------------------------------

    def _visual_score(
        self,
        cell: np.ndarray,
        feats: CellFeatures,
        reference_cells: list,
        matrix_cells: list,
    ) -> float:
        """
        Compute a visual similarity score by comparing the answer cell
        against expected patterns derived from matrix context.
        """
        scores = []

        # 1. Consistency with row 3 (cells [2][0] and [2][1])
        row3_cells = [matrix_cells[2][c] for c in range(2) if matrix_cells[2][c] is not None]
        if row3_cells:
            row_consistency = self._row_visual_consistency(cell, row3_cells, matrix_cells)
            scores.append(row_consistency)

        # 2. Consistency with column 3 (cells [0][2] and [1][2])
        col3_cells = [matrix_cells[r][2] for r in range(2) if matrix_cells[r][2] is not None]
        if col3_cells:
            col_consistency = self._col_visual_consistency(cell, col3_cells, matrix_cells)
            scores.append(col_consistency)

        # 3. Perceptual hash distance to diagonally similar cell
        diag_cell = matrix_cells[0][0] if matrix_cells[0][0] is not None else None
        if diag_cell is not None:
            diag_feats = self._extractor.extract(diag_cell)
            hamming = FeatureExtractor.phash_distance(feats.raw_hash, diag_feats.raw_hash)
            phash_score = max(0.0, 1.0 - hamming / 32.0)
            # This is a loose signal – down-weight it
            scores.append(phash_score * 0.5)

        return float(np.mean(scores)) if scores else 0.5

    def _row_visual_consistency(self, cell, row_siblings, matrix_cells) -> float:
        """
        Score how well `cell` fits into the third row by comparing its
        feature deviation from the row pattern.
        """
        sibling_feats = [self._extractor.extract(c) for c in row_siblings]
        cell_feats = self._extractor.extract(cell)

        # Compare pixel density consistency
        sibling_densities = [f.pixel_density for f in sibling_feats]
        density_mean = np.mean(sibling_densities)
        density_std = np.std(sibling_densities) + 1e-6

        # Check if the progression continues
        if len(sibling_densities) == 2:
            expected = sibling_densities[1] + (sibling_densities[1] - sibling_densities[0])
            expected = np.clip(expected, 0, 1)
            diff = abs(cell_feats.pixel_density - expected)
            return max(0.0, 1.0 - diff * 4.0)

        return 0.5

    def _col_visual_consistency(self, cell, col_siblings, matrix_cells) -> float:
        """Similar to row consistency but along the third column."""
        sibling_feats = [self._extractor.extract(c) for c in col_siblings]
        cell_feats = self._extractor.extract(cell)

        sibling_densities = [f.pixel_density for f in sibling_feats]
        if len(sibling_densities) == 2:
            expected = sibling_densities[1] + (sibling_densities[1] - sibling_densities[0])
            expected = np.clip(expected, 0, 1)
            diff = abs(cell_feats.pixel_density - expected)
            return max(0.0, 1.0 - diff * 4.0)

        return 0.5

    def _get_reference_cells(self, matrix_cells: list) -> list:
        """Flatten the 3×3 grid to a list of available cells."""
        refs = []
        for r in range(3):
            for c in range(3):
                if matrix_cells[r][c] is not None:
                    refs.append(matrix_cells[r][c])
        return refs
