"""
generate_test_puzzle.py
-----------------------
Generates a synthetic RPM puzzle image for testing the solver.

Pattern: Each row has an increasing number of filled circles (1, 2, 3).
The correct answer for the missing cell (row 3, col 3) is 3 circles.

The answer options are:
  A: 1 circle  (wrong)
  B: 4 circles (wrong)
  C: 3 circles (CORRECT)
  D: 2 circles (wrong)

Run:
    python generate_test_puzzle.py [output_path]
"""

import sys
import numpy as np
import cv2


CELL_SIZE = 100
GRID_BORDER = 8
ANSWER_LABEL_H = 24
BG_COLOR = 240


def draw_circles(n: int, size: int = CELL_SIZE) -> np.ndarray:
    """Draw n equally-spaced filled circles in a white square cell."""
    img = np.ones((size, size, 3), dtype=np.uint8) * BG_COLOR
    # Use smaller radius to avoid overlapping when n=3
    r = max(5, size // (n * 3 + 2))
    positions = []
    for i in range(n):
        x = int(size * (i + 1) / (n + 1))
        positions.append((x, size // 2))
    for cx, cy in positions:
        cv2.circle(img, (cx, cy), r, (30, 30, 30), -1)
    return img


def draw_question_mark(size: int = CELL_SIZE) -> np.ndarray:
    img = np.ones((size, size, 3), dtype=np.uint8) * BG_COLOR
    cv2.putText(
        img, "?",
        (size // 2 - 18, size // 2 + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        2.0,
        (60, 60, 60),
        3,
        cv2.LINE_AA,
    )
    return img


def draw_grid_lines(img: np.ndarray, rows: int, cols: int, cell_size: int, x0: int, y0: int):
    """Draw grid lines on the image."""
    for r in range(rows + 1):
        y = y0 + r * cell_size
        cv2.line(img, (x0, y), (x0 + cols * cell_size, y), (100, 100, 100), 2)
    for c in range(cols + 1):
        x = x0 + c * cell_size
        cv2.line(img, (x, y0), (x, y0 + rows * cell_size), (100, 100, 100), 2)


def make_puzzle_image():
    """Build and return the RPM puzzle image."""
    cs = CELL_SIZE
    gb = GRID_BORDER

    # Matrix section: 3×3 grid
    matrix_w = 3 * cs + 2 * gb
    matrix_h = 3 * cs + 2 * gb

    # Answer section: 4 options in a row + label strip
    n_answers = 4
    answer_w = n_answers * cs + (n_answers + 1) * gb
    answer_h = cs + gb * 2 + ANSWER_LABEL_H

    total_w = max(matrix_w, answer_w) + 20
    total_h = matrix_h + 20 + answer_h + 20

    img = np.ones((total_h, total_w, 3), dtype=np.uint8) * BG_COLOR

    # --- Draw matrix ---
    mat_x0 = 10
    mat_y0 = 10

    # Matrix cells
    matrix_data = [
        [1, 2, 3],
        [1, 2, 3],
        [1, 2, None],  # None = "?"
    ]
    for r in range(3):
        for c in range(3):
            x = mat_x0 + c * cs
            y = mat_y0 + r * cs
            n = matrix_data[r][c]
            cell_img = draw_circles(n) if n is not None else draw_question_mark()
            img[y : y + cs, x : x + cs] = cell_img

    draw_grid_lines(img, 3, 3, cs, mat_x0, mat_y0)

    # --- Separator line ---
    sep_y = mat_y0 + 3 * cs + 10
    cv2.line(img, (10, sep_y), (total_w - 10, sep_y), (80, 80, 80), 2)

    # --- Draw answer options ---
    # A=1 circle, B=4 circles, C=3 circles (correct), D=2 circles
    answer_counts = [("A", 1), ("B", 4), ("C", 3), ("D", 2)]
    ans_y0 = sep_y + 10

    for i, (label, n) in enumerate(answer_counts):
        x0 = 10 + gb + i * (cs + gb)
        y0 = ans_y0 + gb

        # Cell
        cell_img = draw_circles(n)
        img[y0 : y0 + cs, x0 : x0 + cs] = cell_img

        # Border
        cv2.rectangle(img, (x0 - 1, y0 - 1), (x0 + cs, y0 + cs), (100, 100, 100), 1)

        # Label
        label_y = y0 + cs + ANSWER_LABEL_H - 4
        cv2.putText(
            img, label,
            (x0 + cs // 2 - 8, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 180),
            2,
            cv2.LINE_AA,
        )

    return img


def main():
    output_path = sys.argv[1] if len(sys.argv) > 1 else "sample_images/test_puzzle.png"
    img = make_puzzle_image()
    import os
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, img)
    print(f"Test puzzle saved to: {output_path}")
    print("Correct answer: C (3 circles — matches the counting pattern)")


if __name__ == "__main__":
    main()
