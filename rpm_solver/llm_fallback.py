"""
LLM Fallback: Uses Claude claude-opus-4-6 vision to solve RPM puzzles that the
rule engine cannot confidently solve.

The fallback:
  1. Encodes the full RPM image (or reconstructed grid + options) as base64.
  2. Sends it to Claude with a structured prompt asking for:
     - A description of the visual transformation rules
     - The predicted answer letter
     - A plain-language explanation
  3. Returns a structured result consistent with the rest of the solver.
"""

from __future__ import annotations
import base64
import io
import json
import os
import re
import numpy as np
import cv2
from dataclasses import dataclass
from typing import Optional

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False


@dataclass
class LLMResult:
    answer: str
    explanation: str
    rules_detected: list[str]
    confidence: float
    raw_response: str = ""


_SYSTEM_PROMPT = """You are an expert at solving Raven's Progressive Matrices (RPM)
visual intelligence tests. When given an RPM puzzle image, you:
1. Carefully examine the 3×3 matrix patterns
2. Identify the transformation rules (rotation, counting, fill, position, overlay, etc.)
3. Predict what the missing bottom-right cell should look like
4. Select the best matching answer from the provided options
5. Explain your reasoning clearly

Always respond in valid JSON matching the schema provided."""

_USER_PROMPT_TEMPLATE = """Examine this Raven's Progressive Matrices puzzle carefully.

The image shows:
- A 3×3 grid where the bottom-right cell is marked with "?" (missing)
- {n_options} answer options labeled {option_labels} below the grid

Your task:
1. Describe the visual pattern/rule you observe (row-by-row and column-by-column)
2. Predict what the missing cell should look like
3. Select the answer option that best matches your prediction

Respond ONLY with a JSON object in this exact format:
{{
  "answer": "<single letter, e.g. B>",
  "rules": ["<rule 1>", "<rule 2>"],
  "explanation": "<plain English explanation of the pattern and why you chose this answer>",
  "confidence": <float 0.0–1.0>
}}"""


class LLMFallback:
    """
    Claude vision fallback for RPM puzzles.

    Usage:
        fallback = LLMFallback(api_key="sk-...")
        result = fallback.solve(image_array, answer_labels=["A","B","C","D","E","F"])
    """

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-opus-4-6"):
        if not ANTHROPIC_AVAILABLE:
            raise ImportError(
                "anthropic package is required for LLM fallback. "
                "Install it with: pip install anthropic"
            )
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self._api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY environment variable is not set. "
                "Set it or pass api_key= to LLMFallback()."
            )
        self._model = model
        self._client = anthropic.Anthropic(api_key=self._api_key)

    def solve(
        self,
        image: np.ndarray,
        answer_labels: list[str],
    ) -> LLMResult:
        """
        Send the RPM image to Claude and return its answer.

        Args:
            image: Full RPM image as a BGR numpy array.
            answer_labels: List of answer option labels, e.g. ["A","B","C","D"].

        Returns:
            LLMResult with the chosen answer and explanation.
        """
        image_b64 = self._encode_image(image)
        n_options = len(answer_labels)
        option_labels = ", ".join(answer_labels)

        user_prompt = _USER_PROMPT_TEMPLATE.format(
            n_options=n_options,
            option_labels=option_labels,
        )

        with self._client.messages.stream(
            model=self._model,
            max_tokens=1024,
            system=_SYSTEM_PROMPT,
            thinking={"type": "adaptive"},
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": image_b64,
                            },
                        },
                        {"type": "text", "text": user_prompt},
                    ],
                }
            ],
        ) as stream:
            final = stream.get_final_message()

        raw_text = ""
        for block in final.content:
            if block.type == "text":
                raw_text = block.text
                break

        return self._parse_response(raw_text, answer_labels)

    def solve_with_cells(
        self,
        matrix_cells: list,
        answer_cells: list,
        answer_labels: list[str],
    ) -> LLMResult:
        """
        Reconstruct the RPM image from individual cells and send to Claude.

        Args:
            matrix_cells: 3×3 list of cell numpy arrays.
            answer_cells: List of (label, array) tuples.
            answer_labels: List of answer labels.

        Returns:
            LLMResult with the chosen answer and explanation.
        """
        reconstructed = self._reconstruct_image(matrix_cells, answer_cells)
        return self.solve(reconstructed, answer_labels)

    # ------------------------------------------------------------------
    # Image helpers
    # ------------------------------------------------------------------

    def _encode_image(self, image: np.ndarray) -> str:
        """Encode a BGR numpy array as base64 PNG."""
        success, buffer = cv2.imencode(".png", image)
        if not success:
            raise ValueError("Failed to encode image to PNG.")
        return base64.standard_b64encode(buffer).decode("utf-8")

    def _reconstruct_image(
        self, matrix_cells: list, answer_cells: list, cell_size: int = 80
    ) -> np.ndarray:
        """
        Reconstruct a clean RPM layout from individual cell images.
        Matrix (3×3) on top, answer options below with labels.
        """
        pad = 4
        cs = cell_size

        # Matrix section: 3×3 grid
        matrix_h = 3 * (cs + pad) + pad
        matrix_w = 3 * (cs + pad) + pad
        matrix_img = np.ones((matrix_h, matrix_w, 3), dtype=np.uint8) * 240

        for r in range(3):
            for c in range(3):
                y0 = pad + r * (cs + pad)
                x0 = pad + c * (cs + pad)
                cell = matrix_cells[r][c]
                if cell is not None:
                    cell_resized = cv2.resize(cell, (cs, cs))
                    matrix_img[y0 : y0 + cs, x0 : x0 + cs] = cell_resized
                else:
                    # Draw "?" for missing cell
                    sub = matrix_img[y0 : y0 + cs, x0 : x0 + cs]
                    sub[:] = 255
                    cv2.putText(
                        sub, "?", (cs // 2 - 12, cs // 2 + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3,
                    )

        # Answer section
        n = len(answer_cells)
        ans_w = n * (cs + pad) + pad
        ans_h = cs + pad * 4 + 20  # extra for label text
        ans_img = np.ones((ans_h, ans_w, 3), dtype=np.uint8) * 220

        for i, (label, cell) in enumerate(answer_cells):
            x0 = pad + i * (cs + pad)
            y0 = pad
            cell_resized = cv2.resize(cell, (cs, cs))
            ans_img[y0 : y0 + cs, x0 : x0 + cs] = cell_resized
            cv2.putText(
                ans_img, label, (x0 + cs // 2 - 8, y0 + cs + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 200), 2,
            )

        # Stack matrix + answers
        total_w = max(matrix_w, ans_w)
        matrix_padded = _pad_to_width(matrix_img, total_w)
        ans_padded = _pad_to_width(ans_img, total_w)
        combined = np.vstack([matrix_padded, ans_padded])
        return combined

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_response(self, raw_text: str, valid_labels: list[str]) -> LLMResult:
        """Parse Claude's JSON response into an LLMResult."""
        # Extract JSON from the response (Claude might include extra prose)
        json_match = re.search(r"\{.*\}", raw_text, re.DOTALL)
        if not json_match:
            # Fallback: try to extract just the answer letter
            letter_match = re.search(r"\b([A-F])\b", raw_text)
            answer = letter_match.group(1) if letter_match else valid_labels[0]
            return LLMResult(
                answer=answer,
                explanation=raw_text[:500],
                rules_detected=[],
                confidence=0.5,
                raw_response=raw_text,
            )

        try:
            data = json.loads(json_match.group())
        except json.JSONDecodeError:
            letter_match = re.search(r'"answer"\s*:\s*"([A-F])"', raw_text)
            answer = letter_match.group(1) if letter_match else valid_labels[0]
            return LLMResult(
                answer=answer,
                explanation=raw_text[:500],
                rules_detected=[],
                confidence=0.5,
                raw_response=raw_text,
            )

        answer = str(data.get("answer", valid_labels[0])).strip().upper()
        # Validate answer is one of the valid labels
        if answer not in valid_labels:
            # Try to find a close match
            for label in valid_labels:
                if label in answer:
                    answer = label
                    break
            else:
                answer = valid_labels[0]

        return LLMResult(
            answer=answer,
            explanation=str(data.get("explanation", "")),
            rules_detected=list(data.get("rules", [])),
            confidence=float(data.get("confidence", 0.8)),
            raw_response=raw_text,
        )


def _pad_to_width(img: np.ndarray, target_w: int) -> np.ndarray:
    """Pad an image on the right to reach target_w."""
    h, w = img.shape[:2]
    if w >= target_w:
        return img
    pad = np.ones((h, target_w - w, 3), dtype=np.uint8) * 220
    return np.hstack([img, pad])
