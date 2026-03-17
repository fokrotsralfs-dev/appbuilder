#!/usr/bin/env python3
"""
solve.py — Convenience entry-point for the RPM Solver.

Usage:
    python solve.py <image_path> [--no-llm] [--debug] [--json]

This is equivalent to:
    python -m rpm_solver.cli <image_path>
"""
import sys
from rpm_solver.cli import main

sys.exit(main())
