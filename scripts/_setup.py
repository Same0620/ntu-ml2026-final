"""Imported first by every script: makes `import src...` work and quiets a Windows warning."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count()))
