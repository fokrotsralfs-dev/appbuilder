"""
Feature Extractor: Extracts visual features from each RPM cell image.

Features extracted per cell:
  - shape_count        : number of distinct shapes/objects
  - shape_types        : set of detected shape type labels
  - dominant_fill      : "black", "white", "grey"
  - orientations       : list of estimated orientations (degrees)
  - element_positions  : list of (cx, cy) normalised to [0,1]
  - line_count         : number of line-like structures
  - symmetry_score     : bilateral symmetry score [0,1]
  - pixel_density      : fraction of dark pixels
  - contour_features   : list of per-contour dicts
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CellFeatures:
    shape_count: int = 0
    shape_types: list = field(default_factory=list)
    dominant_fill: str = "white"
    orientations: list = field(default_factory=list)
    element_positions: list = field(default_factory=list)
    line_count: int = 0
    symmetry_score: float = 0.0
    pixel_density: float = 0.0
    contour_features: list = field(default_factory=list)
    raw_hash: int = 0  # perceptual hash for similarity comparisons

    def to_dict(self) -> dict:
        return {
            "shape_count": self.shape_count,
            "shape_types": self.shape_types,
            "dominant_fill": self.dominant_fill,
            "orientations": self.orientations,
            "element_positions": self.element_positions,
            "line_count": self.line_count,
            "symmetry_score": self.symmetry_score,
            "pixel_density": self.pixel_density,
        }


class FeatureExtractor:
    """Extracts visual features from a cell image (BGR numpy array)."""

    # Minimum contour area as fraction of cell area
    MIN_CONTOUR_AREA_FRAC = 0.005

    def extract(self, cell_img: np.ndarray) -> CellFeatures:
        if cell_img is None or cell_img.size == 0:
            return CellFeatures()

        # Normalise to a standard size
        cell = self._normalise(cell_img)
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY) if len(cell.shape) == 3 else cell
        h, w = gray.shape

        # Binary image (dark shapes on white background)
        binary = self._binarise(gray)

        features = CellFeatures()
        features.pixel_density = float(binary.sum()) / (255 * h * w)
        features.dominant_fill = self._dominant_fill(features.pixel_density)
        features.raw_hash = self._phash(gray)

        # Contour analysis
        contours = self._find_contours(binary)
        min_area = self.MIN_CONTOUR_AREA_FRAC * h * w
        valid_contours = [c for c in contours if cv2.contourArea(c) >= min_area]

        features.shape_count = len(valid_contours)
        features.contour_features = [self._analyse_contour(c, h, w) for c in valid_contours]
        features.shape_types = [cf["shape_type"] for cf in features.contour_features]
        features.orientations = [cf["orientation"] for cf in features.contour_features]
        features.element_positions = [cf["center"] for cf in features.contour_features]

        # Line detection
        features.line_count = self._count_lines(gray)

        # Symmetry
        features.symmetry_score = self._symmetry_score(binary)

        return features

    # ------------------------------------------------------------------
    # Pre-processing helpers
    # ------------------------------------------------------------------

    def _normalise(self, img: np.ndarray, size: int = 64) -> np.ndarray:
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)

    def _binarise(self, gray: np.ndarray) -> np.ndarray:
        """Return binary image with dark pixels = 255."""
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        # Clean noise
        kernel = np.ones((2, 2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        return binary

    def _dominant_fill(self, density: float) -> str:
        if density < 0.15:
            return "white"
        elif density > 0.55:
            return "black"
        return "grey"

    # ------------------------------------------------------------------
    # Contour analysis
    # ------------------------------------------------------------------

    def _find_contours(self, binary: np.ndarray):
        contours, hierarchy = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        return contours

    def _analyse_contour(self, contour, img_h: int, img_w: int) -> dict:
        """Return a dict of shape features for a single contour."""
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)

        # Circularity
        circularity = 0.0
        if perimeter > 0:
            circularity = 4 * np.pi * area / (perimeter ** 2)

        # Solidity
        solidity = area / hull_area if hull_area > 0 else 0.0

        # Bounding box
        x, y, bw, bh = cv2.boundingRect(contour)
        aspect_ratio = bw / bh if bh > 0 else 1.0

        # Center (normalised)
        M = cv2.moments(contour)
        if M["m00"] > 0:
            cx = M["m10"] / M["m00"] / img_w
            cy = M["m01"] / M["m00"] / img_h
        else:
            cx, cy = (x + bw / 2) / img_w, (y + bh / 2) / img_h

        # Orientation (via PCA / minAreaRect)
        orientation = self._contour_orientation(contour)

        # Shape classification
        shape_type = self._classify_shape(
            contour, circularity, solidity, aspect_ratio
        )

        return {
            "area": area,
            "circularity": circularity,
            "solidity": solidity,
            "aspect_ratio": aspect_ratio,
            "center": (round(cx, 3), round(cy, 3)),
            "orientation": orientation,
            "shape_type": shape_type,
        }

    def _contour_orientation(self, contour) -> float:
        """Return dominant orientation in degrees [0, 180)."""
        if len(contour) < 5:
            return 0.0
        (cx, cy), (ma, Ma), angle = cv2.fitEllipse(contour)
        # OpenCV angle is measured from vertical; convert to standard degrees
        return float(angle % 180)

    def _classify_shape(
        self, contour, circularity: float, solidity: float, aspect_ratio: float
    ) -> str:
        """Classify a shape using geometric properties."""
        approx = cv2.approxPolyDP(
            contour, 0.04 * cv2.arcLength(contour, True), True
        )
        n_vertices = len(approx)

        if circularity > 0.80:
            return "circle"
        if n_vertices == 3:
            return "triangle"
        if n_vertices == 4:
            if 0.85 <= aspect_ratio <= 1.15:
                return "square"
            return "rectangle"
        if n_vertices == 5:
            return "pentagon"
        if n_vertices == 6:
            return "hexagon"
        if solidity < 0.5 and n_vertices > 6:
            return "star"
        if aspect_ratio > 4 or aspect_ratio < 0.25:
            return "line"
        if n_vertices > 6 and circularity > 0.5:
            return "circle"
        return "polygon"

    # ------------------------------------------------------------------
    # Line detection
    # ------------------------------------------------------------------

    def _count_lines(self, gray: np.ndarray) -> int:
        """Count distinct line segments via HoughLinesP."""
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(
            edges, 1, np.pi / 180, threshold=20, minLineLength=gray.shape[0] // 5, maxLineGap=5
        )
        if lines is None:
            return 0
        return len(lines)

    # ------------------------------------------------------------------
    # Symmetry
    # ------------------------------------------------------------------

    def _symmetry_score(self, binary: np.ndarray) -> float:
        """Compute bilateral (left-right) symmetry score in [0,1]."""
        flipped = cv2.flip(binary, 1)
        diff = cv2.absdiff(binary, flipped)
        score = 1.0 - float(diff.sum()) / (255 * binary.size)
        return round(max(0.0, score), 3)

    # ------------------------------------------------------------------
    # Perceptual hash
    # ------------------------------------------------------------------

    def _phash(self, gray: np.ndarray, hash_size: int = 8) -> int:
        """Compute a simple perceptual hash (pHash) for fast comparison."""
        resized = cv2.resize(gray, (hash_size, hash_size), interpolation=cv2.INTER_AREA)
        dct = cv2.dct(resized.astype(np.float32))
        dct_low = dct[:hash_size, :hash_size]
        avg = dct_low.mean()
        bits = (dct_low > avg).flatten()
        return int(sum(b << i for i, b in enumerate(bits)))

    @staticmethod
    def phash_distance(h1: int, h2: int) -> int:
        """Hamming distance between two pHash values."""
        xor = h1 ^ h2
        return bin(xor).count("1")
