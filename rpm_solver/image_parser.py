"""
Image Parser: Detects and segments the 3×3 RPM grid and answer options
from an input image using OpenCV.
"""

import cv2
import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ParsedImage:
    """Holds all segmented cells from an RPM image."""
    matrix_cells: list  # 3x3 list of numpy arrays (row-major, missing = None)
    answer_cells: list  # list of (label, numpy_array) e.g. [("A", arr), ...]
    raw_image: np.ndarray = field(repr=False)
    debug_image: Optional[np.ndarray] = field(default=None, repr=False)


class ImageParser:
    """
    Parses an RPM image into individual cells.

    Layout assumptions:
      - The 3×3 matrix occupies the upper portion of the image.
      - Answer options are arranged horizontally below the matrix.
      - Grid lines are visible (dark lines on light background or vice versa).
    """

    def __init__(self, debug: bool = False):
        self.debug = debug

    def parse(self, image_path: str) -> ParsedImage:
        """Load and parse an RPM image file."""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Cannot load image: {image_path}")
        return self.parse_array(img)

    def parse_array(self, img: np.ndarray) -> ParsedImage:
        """Parse an RPM image from a numpy array (BGR)."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Try to detect the matrix and answer regions
        matrix_region, answer_region = self._split_matrix_answers(gray, img)

        # Segment the 3×3 matrix
        matrix_cells = self._segment_matrix(matrix_region)

        # Segment answer options
        answer_cells = self._segment_answers(answer_region)

        debug_img = self._draw_debug(img, matrix_region, answer_region) if self.debug else None

        return ParsedImage(
            matrix_cells=matrix_cells,
            answer_cells=answer_cells,
            raw_image=img,
            debug_image=debug_img,
        )

    # ------------------------------------------------------------------
    # Region splitting
    # ------------------------------------------------------------------

    def _split_matrix_answers(self, gray: np.ndarray, color: np.ndarray):
        """
        Split the image into the 3×3 matrix region and the answer options region.

        Heuristic: find the largest horizontal gap between two dense horizontal
        line clusters.  If that fails, split at 60% of image height.
        """
        h, w = gray.shape

        # Compute horizontal projection (row sums of edges)
        edges = cv2.Canny(gray, 30, 100)
        row_density = edges.sum(axis=1).astype(float)

        # Smooth to find transition zone
        kernel = np.ones(max(5, h // 40)) / max(5, h // 40)
        smoothed = np.convolve(row_density, kernel, mode="same")

        # Find the biggest valley between top 60% and bottom 90%
        search_start = int(h * 0.50)
        search_end = int(h * 0.85)
        valley_row = search_start + int(np.argmin(smoothed[search_start:search_end]))

        matrix_region = color[:valley_row, :]
        answer_region = color[valley_row:, :]

        return matrix_region, answer_region

    # ------------------------------------------------------------------
    # Matrix segmentation
    # ------------------------------------------------------------------

    def _segment_matrix(self, region: np.ndarray) -> list:
        """
        Segment the 3×3 matrix region into individual cells.

        Returns a 3×3 list of numpy arrays.  The bottom-right cell (which
        shows "?") is still extracted but will have near-uniform content.
        """
        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)

        # Step 1: find the tight content bounding box of the grid
        x0, y0, x1, y1 = self._find_content_bbox(gray)
        grid_region = region[y0:y1, x0:x1]
        grid_gray = gray[y0:y1, x0:x1]

        h, w = grid_gray.shape

        # Step 2: try to detect interior grid lines within the cropped region
        row_splits, col_splits = self._detect_grid_lines(grid_gray, n_splits=3)

        cells = []
        for r in range(3):
            row = []
            for c in range(3):
                r0, r1 = row_splits[r], row_splits[r + 1]
                c0, c1 = col_splits[c], col_splits[c + 1]
                cell = grid_region[r0:r1, c0:c1]
                cell = self._crop_padding(cell)
                row.append(cell)
            cells.append(row)

        return cells

    def _find_content_bbox(self, gray: np.ndarray):
        """
        Find the bounding box [x0, y0, x1, y1] of the main grid content
        by looking for where edge activity is concentrated.
        """
        h, w = gray.shape
        edges = cv2.Canny(gray, 30, 100)

        # Row and column projections of edges
        row_proj = edges.sum(axis=1).astype(float)
        col_proj = edges.sum(axis=0).astype(float)

        def find_extent(proj, size, margin_frac=0.03):
            margin = max(2, int(size * margin_frac))
            threshold = proj.max() * 0.05
            active = np.where(proj > threshold)[0]
            if len(active) == 0:
                return margin, size - margin
            lo = max(margin, int(active[0]))
            hi = min(size - margin, int(active[-1]) + 1)
            return lo, hi

        y0, y1 = find_extent(row_proj, h)
        x0, x1 = find_extent(col_proj, w)

        # Ensure minimum size
        if (y1 - y0) < h * 0.5:
            y0, y1 = 0, h
        if (x1 - x0) < w * 0.5:
            x0, x1 = 0, w

        return x0, y0, x1, y1

    def _detect_grid_lines(self, gray: np.ndarray, n_splits: int = 3):
        """
        Detect grid line positions.  Returns (row_positions, col_positions)
        as lists of n_splits+1 boundary indices.
        """
        h, w = gray.shape

        # Use morphological approach: find strong horizontal/vertical lines
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3
        )

        # Horizontal lines kernel
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 8, 20), 1))
        h_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, h_kernel)
        row_density = h_lines.sum(axis=1)

        # Vertical lines kernel
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(h // 8, 20)))
        v_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, v_kernel)
        col_density = v_lines.sum(axis=0)

        row_splits = self._find_split_positions(row_density, h, n_splits)
        col_splits = self._find_split_positions(col_density, w, n_splits)

        return row_splits, col_splits

    def _find_split_positions(self, density: np.ndarray, size: int, n: int) -> list:
        """
        Given a 1-D density profile, find n+1 boundary positions dividing the
        space into n equal sections by locating the strongest peaks (grid lines)
        or falling back to uniform division.
        """
        if density.max() == 0:
            # No lines found – uniform tiling
            return [int(size * i / n) for i in range(n + 1)]

        # Find peaks in density
        from scipy.signal import find_peaks
        smoothed = np.convolve(density.astype(float), np.ones(3) / 3, mode="same")
        peaks, props = find_peaks(smoothed, height=smoothed.max() * 0.3, distance=size // (n * 3))

        # We want exactly n-1 interior split points
        target_interior = n - 1
        if len(peaks) >= target_interior:
            # Choose the n-1 most evenly spaced peaks
            best = self._select_evenly_spaced(peaks, size, target_interior)
            splits = [0] + sorted(best) + [size]
        else:
            # Fallback: uniform
            splits = [int(size * i / n) for i in range(n + 1)]

        return splits

    def _select_evenly_spaced(self, peaks: np.ndarray, size: int, n: int) -> list:
        """Select n peaks that are most evenly spaced across [0, size]."""
        if len(peaks) == n:
            return list(peaks)
        ideal = [size * (i + 1) / (n + 1) for i in range(n)]
        selected = []
        for ideal_pos in ideal:
            closest = peaks[np.argmin(np.abs(peaks - ideal_pos))]
            selected.append(int(closest))
        return selected

    def _crop_padding(self, cell: np.ndarray, pad_frac: float = 0.08) -> np.ndarray:
        """Remove border padding from a cell."""
        h, w = cell.shape[:2]
        pad_h = max(2, int(h * pad_frac))
        pad_w = max(2, int(w * pad_frac))
        return cell[pad_h : h - pad_h, pad_w : w - pad_w]

    # ------------------------------------------------------------------
    # Answer segmentation
    # ------------------------------------------------------------------

    def _segment_answers(self, region: np.ndarray) -> list:
        """
        Segment the answer options region.

        Returns list of (label, cell_array) where label is "A", "B", etc.

        Strategy: crop to content bbox, estimate n_options, then subdivide uniformly.
        """
        if region.shape[0] < 10 or region.shape[1] < 10:
            return []

        gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape

        # Crop to content region (removes blank margins)
        x0, y0, x1, y1 = self._find_content_bbox(gray)
        content_region = region[y0:y1, x0:x1]
        content_gray = gray[y0:y1, x0:x1]
        cw = x1 - x0

        # Estimate number of answer options
        n_options = self._estimate_n_options_from_content(content_gray, cw)

        # Uniformly subdivide the content region
        col_splits = [int(cw * i / n_options) for i in range(n_options + 1)]

        labels = [chr(ord("A") + i) for i in range(n_options)]
        cells = []
        for i, label in enumerate(labels):
            c0, c1 = col_splits[i], col_splits[i + 1]
            cell = content_region[:, c0:c1]
            cell = self._crop_padding(cell)
            cell = self._remove_label_strip(cell)
            cells.append((label, cell))

        return cells

    def _estimate_n_options_from_content(self, gray: np.ndarray, w: int) -> int:
        """
        Estimate number of answer options.
        Uses aspect-ratio heuristic: each cell is approximately square.
        RPM tests typically have 4–6 options.
        Returns a value in [4, 6].
        """
        h = gray.shape[0]
        if h == 0:
            return 6

        # Each cell is ~square, so number of cells ≈ width / height
        aspect_ratio = w / max(h, 1)
        n_raw = round(aspect_ratio)

        # Clamp to valid RPM range [4, 6]
        return max(4, min(6, n_raw))

    def _estimate_n_options(self, col_density: np.ndarray, w: int) -> int:
        """Estimate number of answer options (4–6) from column density profile."""
        from scipy.signal import find_peaks
        smoothed = np.convolve(col_density.astype(float), np.ones(5) / 5, mode="same")
        for n in [6, 5, 4]:
            peaks, _ = find_peaks(
                smoothed,
                height=smoothed.max() * 0.2,
                distance=w // (n * 3),
            )
            if len(peaks) >= n - 1:
                return n
        return 6  # default

    def _remove_label_strip(self, cell: np.ndarray, frac: float = 0.15) -> np.ndarray:
        """Remove the label letter strip from a cell (usually at the bottom)."""
        h = cell.shape[0]
        strip = max(2, int(h * frac))
        return cell[: h - strip, :]

    # ------------------------------------------------------------------
    # Debug visualisation
    # ------------------------------------------------------------------

    def _draw_debug(self, img, matrix_region, answer_region) -> np.ndarray:
        debug = img.copy()
        mh = matrix_region.shape[0]
        cv2.rectangle(debug, (0, 0), (img.shape[1], mh), (0, 255, 0), 3)
        cv2.rectangle(debug, (0, mh), (img.shape[1], img.shape[0]), (0, 0, 255), 3)
        return debug
