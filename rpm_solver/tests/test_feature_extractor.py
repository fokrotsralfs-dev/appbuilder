"""Unit tests for FeatureExtractor."""

import numpy as np
import cv2
import pytest
from rpm_solver.feature_extractor import FeatureExtractor, CellFeatures


def make_white_cell(size=64):
    """Return a blank white cell."""
    return np.ones((size, size, 3), dtype=np.uint8) * 255


def make_circle_cell(size=64, fill_white=False):
    """Return a cell with a single circle."""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    color = 255 if fill_white else 0
    cv2.circle(img, (size // 2, size // 2), size // 3, (color, color, color), -1)
    if not fill_white:
        cv2.circle(img, (size // 2, size // 2), size // 3, (0, 0, 0), -1)
    return img


def make_square_cell(size=64):
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    m = size // 5
    cv2.rectangle(img, (m, m), (size - m, size - m), (0, 0, 0), -1)
    return img


def make_multi_shape_cell(n=3, size=64):
    """Return a cell with n small circles."""
    img = np.ones((size, size, 3), dtype=np.uint8) * 255
    for i in range(n):
        x = int(size * (i + 1) / (n + 1))
        cv2.circle(img, (x, size // 2), size // 8, (0, 0, 0), -1)
    return img


class TestFeatureExtractor:
    def setup_method(self):
        self.fx = FeatureExtractor()

    def test_empty_cell_returns_defaults(self):
        feats = self.fx.extract(np.array([]))
        assert isinstance(feats, CellFeatures)
        assert feats.shape_count == 0

    def test_white_cell_low_density(self):
        feats = self.fx.extract(make_white_cell())
        assert feats.pixel_density < 0.05
        assert feats.dominant_fill == "white"
        assert feats.shape_count == 0

    def test_circle_detected(self):
        feats = self.fx.extract(make_circle_cell())
        assert feats.shape_count >= 1
        assert "circle" in feats.shape_types

    def test_square_detected(self):
        feats = self.fx.extract(make_square_cell())
        assert feats.shape_count >= 1
        assert feats.shape_types[0] in ("square", "rectangle", "polygon")

    def test_multi_shape_counting(self):
        for n in (1, 2, 3):
            feats = self.fx.extract(make_multi_shape_cell(n))
            # allow +/- 1 for noise
            assert abs(feats.shape_count - n) <= 1, (
                f"Expected ~{n} shapes, got {feats.shape_count}"
            )

    def test_pixel_density_increases_with_fill(self):
        white = self.fx.extract(make_white_cell())
        one_circle = self.fx.extract(make_circle_cell())
        assert one_circle.pixel_density > white.pixel_density

    def test_phash_identical_images(self):
        cell = make_circle_cell()
        f1 = self.fx.extract(cell)
        f2 = self.fx.extract(cell.copy())
        dist = FeatureExtractor.phash_distance(f1.raw_hash, f2.raw_hash)
        assert dist <= 4  # near-identical pHash

    def test_symmetry_score_circle(self):
        feats = self.fx.extract(make_circle_cell())
        # Circles are symmetric
        assert feats.symmetry_score > 0.85

    def test_element_positions_normalised(self):
        feats = self.fx.extract(make_circle_cell())
        for cx, cy in feats.element_positions:
            assert 0.0 <= cx <= 1.0
            assert 0.0 <= cy <= 1.0
