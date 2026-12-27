"""Download every dataset and get it ready for training. Run this file, or: python get_data.py"""
import subprocess
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
VENV_PYTHON = Path.home() / "essa-ocr" / "venv" / "Scripts" / "python.exe"

if __name__ == "__main__":
    # Use the project's own Python, whichever one this file was started with.
    python = VENV_PYTHON if VENV_PYTHON.exists() else sys.executable
    sys.exit(subprocess.run([str(python), "-u", "-m", "ocr.data"], cwd=PROJECT).returncode)
