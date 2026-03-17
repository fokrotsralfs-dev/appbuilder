"""
Command-line interface for the RPM Solver.

Usage:
    python -m rpm_solver.cli <image_path> [options]

Examples:
    python -m rpm_solver.cli puzzle.png
    python -m rpm_solver.cli puzzle.png --no-llm
    python -m rpm_solver.cli puzzle.png --debug --save-debug debug_out.png
    python -m rpm_solver.cli puzzle.png --threshold 0.7
"""

import argparse
import sys
import os


def main():
    parser = argparse.ArgumentParser(
        description="Raven's Progressive Matrices Solver",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("image", help="Path to the RPM puzzle image")
    parser.add_argument(
        "--no-llm",
        action="store_true",
        default=False,
        help="Disable LLM fallback (rule engine only)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.55,
        metavar="FLOAT",
        help="Confidence threshold below which LLM fallback is used (default: 0.55)",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        metavar="KEY",
        help="Anthropic API key (defaults to ANTHROPIC_API_KEY env var)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Enable debug mode (shows region boundaries)",
    )
    parser.add_argument(
        "--save-debug",
        default=None,
        metavar="PATH",
        help="Save debug image to this path",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Output result as JSON",
    )

    args = parser.parse_args()

    if not os.path.isfile(args.image):
        print(f"Error: File not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    from .solver import RPMSolver

    solver = RPMSolver(
        confidence_threshold=args.threshold,
        use_llm_fallback=not args.no_llm,
        api_key=args.api_key,
        debug=args.debug,
    )

    print(f"Solving: {args.image}", file=sys.stderr)
    result = solver.solve(args.image)

    if args.json:
        import json as json_mod
        out = {
            "answer": result.answer,
            "confidence": result.confidence,
            "method": result.method,
            "explanation": result.explanation,
        }
        if result.all_scores:
            out["scores"] = [
                {
                    "option": m.answer,
                    "score": round(m.score, 4),
                    "feature_score": round(m.feature_score, 4),
                    "visual_score": round(m.visual_score, 4),
                }
                for m in result.all_scores
            ]
        print(json_mod.dumps(out, indent=2))
    else:
        _print_result(result)

    # Save debug image if requested
    if args.save_debug and result.debug_image is not None:
        import cv2
        cv2.imwrite(args.save_debug, result.debug_image)
        print(f"Debug image saved to: {args.save_debug}", file=sys.stderr)

    return 0


def _print_result(result):
    print("=" * 60)
    print(f"  ANSWER: {result.answer}")
    print(f"  Method: {result.method}  |  Confidence: {result.confidence:.1%}")
    print("=" * 60)
    print()
    print(result.explanation)
    print()

    if result.all_scores:
        print("Option scores (sorted best-first):")
        for mr in result.all_scores:
            bar_len = int(mr.score * 20)
            bar = "█" * bar_len + "░" * (20 - bar_len)
            marker = " ◄ SELECTED" if mr.answer == result.answer else ""
            print(
                f"  {mr.answer}: [{bar}] {mr.score:.3f}{marker}"
            )


if __name__ == "__main__":
    sys.exit(main())
