"""Allow running as: python -m rpm_solver <image_path>"""
from .cli import main
import sys

sys.exit(main())
