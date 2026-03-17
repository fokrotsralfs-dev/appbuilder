"""
Raven's Progressive Matrices (RPM) Solver

A hybrid solver combining OpenCV-based rule detection with
Claude vision LLM fallback for complex patterns.
"""

from .solver import RPMSolver
from .image_parser import ImageParser
from .feature_extractor import FeatureExtractor
from .rule_engine import RuleEngine
from .llm_fallback import LLMFallback

__version__ = "1.0.0"
__all__ = ["RPMSolver", "ImageParser", "FeatureExtractor", "RuleEngine", "LLMFallback"]
