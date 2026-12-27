"""Teach the model new data. It keeps what it already knows, so this takes minutes, not hours.

1. Put your data in the list below, one per line.
2. Run this file (the play button in VS Code, or: python add_data.py).
"""
NEW_DATA = [
    # Remove the # from a line and change it, or add your own lines:
    # "https://www.kaggle.com/datasets/owner/name",
    # "https://huggingface.co/datasets/owner/name",
    # r"C:\Users\me\Desktop\my pictures",
    # r"C:\Users\me\Downloads\data.zip",
]
# In a folder or zip, put each picture in a folder named after its text (مرحبا/1.png, hello/1.png),
# or add a labels.csv file with two columns: file,text. Each picture should show one line or word.

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    data = sys.argv[1:] or NEW_DATA
    if not data:
        sys.exit("Open add_data.py and put a link, folder or zip in the NEW_DATA list first.")
    python = Path.home() / "essa-ocr" / "venv" / "Scripts" / "python.exe"  # the project's own Python
    sys.exit(subprocess.run([str(python if python.exists() else sys.executable), "-u", "-m", "ocr.add", *data, "--train"],
                            cwd=Path(__file__).resolve().parent).returncode)
