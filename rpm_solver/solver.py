"""
RPMSolver: Main orchestrator that combines ImageParser, FeatureExtractor,
RuleEngine, AnswerMatcher, and LLMFallback into a single solve() call.
"""

from __future__ import annotations
import os
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from .image_parser import ImageParser, ParsedImage
from .feature_extractor import FeatureExtractor, CellFeatures
from .rule_engine import RuleEngine, RuleResult
from .answer_matcher import AnswerMatcher, MatchResult


@dataclass
class SolveResult:
    """Final result returned by RPMSolver.solve()."""
    answer: str                          # Best answer letter, e.g. "B"
    explanation: str                     # Plain-language explanation
    confidence: float                    # Overall confidence [0, 1]
    method: str                          # "rule_engine" | "llm_fallback" | "combined"
    all_scores: list[MatchResult] = field(default_factory=list)
    rule_result: Optional[RuleResult] = None
    debug_image: Optional[np.ndarray] = field(default=None, repr=False)


class RPMSolver:
    """
    End-to-end Raven's Progressive Matrices solver.

    Parameters
    ----------
    confidence_threshold : float
        If the rule engine's confidence is below this value, the LLM fallback
        is invoked.  Default 0.55.
    use_llm_fallback : bool
        Set to False to disable LLM fallback entirely (useful without API key).
    api_key : str | None
        Anthropic API key.  Falls back to ANTHROPIC_API_KEY env var.
    debug : bool
        Produce debug visualisations.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.55,
        use_llm_fallback: bool = True,
        api_key: Optional[str] = None,
        debug: bool = False,
    ):
        self.confidence_threshold = confidence_threshold
        self.use_llm_fallback = use_llm_fallback
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.debug = debug

        self._parser = ImageParser(debug=debug)
        self._extractor = FeatureExtractor()
        self._rule_engine = RuleEngine()
        self._matcher = AnswerMatcher()

    def solve(self, image_path: str) -> SolveResult:
        """
        Solve an RPM puzzle from an image file.

        Parameters
        ----------
        image_path : str
            Path to the RPM image (PNG, JPEG, BMP, etc.)

        Returns
        -------
        SolveResult
        """
        # 1. Parse the image
        parsed = self._parser.parse(image_path)
        return self._solve_parsed(parsed)

    def solve_array(self, image: np.ndarray) -> SolveResult:
        """Solve an RPM puzzle from a numpy BGR image array."""
        parsed = self._parser.parse_array(image)
        return self._solve_parsed(parsed)

    # ------------------------------------------------------------------
    # Internal pipeline
    # ------------------------------------------------------------------

    def _solve_parsed(self, parsed: ParsedImage) -> SolveResult:
        # 2. Extract features from each matrix cell
        features_grid: list[list[Optional[CellFeatures]]] = []
        for r in range(3):
            row = []
            for c in range(3):
                cell = parsed.matrix_cells[r][c]
                if cell is not None and cell.size > 0:
                    feats = self._extractor.extract(cell)
                else:
                    feats = None
                row.append(feats)
            features_grid.append(row)

        # 3. Run rule engine (uses 8 known cells, predicts for [2][2])
        # Mark [2][2] as None so the rule engine knows it's missing
        features_grid[2][2] = None
        rule_result = self._rule_engine.analyse(features_grid)

        # 4. Score answer options against predicted features
        answer_cells = parsed.answer_cells
        if not answer_cells:
            return SolveResult(
                answer="?",
                explanation="No answer options were detected in the image.",
                confidence=0.0,
                method="rule_engine",
                rule_result=rule_result,
            )

        match_results = self._matcher.match(
            answer_cells=answer_cells,
            predicted_features=rule_result.predicted_features,
            matrix_cells=parsed.matrix_cells,
        )

        best_rule = match_results[0] if match_results else None
        overall_conf = rule_result.confidence * (best_rule.score if best_rule else 0)

        # 5. Decide whether to use LLM fallback
        if (
            self.use_llm_fallback
            and overall_conf < self.confidence_threshold
            and self.api_key
        ):
            return self._llm_fallback(
                parsed, rule_result, match_results, overall_conf
            )

        # 6. Build final result from rule engine
        answer = best_rule.answer if best_rule else "A"
        explanation = self._build_explanation(rule_result, match_results)

        return SolveResult(
            answer=answer,
            explanation=explanation,
            confidence=round(overall_conf, 3),
            method="rule_engine",
            all_scores=match_results,
            rule_result=rule_result,
            debug_image=parsed.debug_image,
        )

    def _llm_fallback(
        self,
        parsed: ParsedImage,
        rule_result: RuleResult,
        match_results: list[MatchResult],
        rule_confidence: float,
    ) -> SolveResult:
        """Invoke Claude vision fallback."""
        from .llm_fallback import LLMFallback

        fallback = LLMFallback(api_key=self.api_key)
        labels = [label for label, _ in parsed.answer_cells]

        llm_result = fallback.solve_with_cells(
            matrix_cells=parsed.matrix_cells,
            answer_cells=parsed.answer_cells,
            answer_labels=labels,
        )

        explanation = (
            f"[Rule engine confidence was low ({rule_confidence:.2f}). "
            f"Claude vision was used as fallback.]\n\n"
            f"{llm_result.explanation}"
        )
        if llm_result.rules_detected:
            explanation += "\n\nRules detected by Claude:\n" + "\n".join(
                f"  - {r}" for r in llm_result.rules_detected
            )

        return SolveResult(
            answer=llm_result.answer,
            explanation=explanation,
            confidence=llm_result.confidence,
            method="llm_fallback",
            all_scores=match_results,
            rule_result=rule_result,
            debug_image=parsed.debug_image,
        )

    def _build_explanation(
        self, rule_result: RuleResult, match_results: list[MatchResult]
    ) -> str:
        lines = []

        if rule_result.rules:
            top_rules = sorted(rule_result.rules, key=lambda r: r.confidence, reverse=True)[:3]
            lines.append("Rules detected:")
            for rule in top_rules:
                lines.append(
                    f"  [{rule.name}] (confidence {rule.confidence:.0%}) "
                    f"{rule.description}"
                )
        else:
            lines.append("No strong rules detected by the rule engine.")

        if match_results:
            lines.append("\nAnswer scores:")
            for mr in match_results[:3]:
                lines.append(
                    f"  {mr.answer}: score={mr.score:.3f} "
                    f"(feature={mr.feature_score:.3f}, visual={mr.visual_score:.3f})"
                )
            best = match_results[0]
            lines.append(
                f"\nBest match: option {best.answer} "
                f"(combined score {best.score:.3f})"
            )

        return "\n".join(lines)
