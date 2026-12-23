"""Start an isolated local app with just Python installed."""

import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = ROOT / ".venv"
PYTHON = ENV / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")


def main():
    if sys.version_info[:2] not in {(3, 11), (3, 12), (3, 13)}:
        sys.exit("Run this launcher with Python 3.11, 3.12 or 3.13.")
    if not PYTHON.is_file():
        venv.create(ENV, with_pip=True)
    requirements = ROOT / "requirements.txt"
    marker = ENV / "installed-requirements.txt"
    if not marker.exists() or marker.read_bytes() != requirements.read_bytes():
        subprocess.run([PYTHON, "-m", "pip", "install", "-r", requirements], check=True, cwd=ROOT)
        marker.write_bytes(requirements.read_bytes())
    command = [PYTHON, "-m", "streamlit", "run", "main.py", "--server.address=127.0.0.1"]
    return subprocess.call([*command, *sys.argv[1:]], cwd=ROOT)


if __name__ == "__main__":
    sys.exit(main())
