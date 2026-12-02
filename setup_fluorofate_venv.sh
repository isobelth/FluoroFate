#!/usr/bin/env bash
# Install FluoroFate into a Python venv on Debian (or Ubuntu) Linux.
#
# Usage:
#   bash setup_fluorofate_venv.sh [--venv DIR] [--gpu | --cpu] [--apt]
#
#   --venv DIR   where to create the venv (default: $HOME/venvs/fluorofate)
#   --cpu        CPU-only PyTorch (default if no NVIDIA GPU is detected; much smaller)
#   --gpu        CUDA 12.6 PyTorch build (default if nvidia-smi works)
#   --apt        also install the system libraries Qt/napari need (uses sudo)
#
# Run it from the FluoroFate folder, next to requirements-linux.lock.txt.

set -euo pipefail

VENV_DIR="$HOME/venvs/fluorofate"
TORCH_MODE=""
INSTALL_APT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --venv) VENV_DIR="$2"; shift 2 ;;
    --cpu)  TORCH_MODE="cpu"; shift ;;
    --gpu)  TORCH_MODE="gpu"; shift ;;
    --apt)  INSTALL_APT=1; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

HERE="$(cd "$(dirname "$0")" && pwd)"
LOCK="$HERE/requirements-linux.lock.txt"
[[ -f "$LOCK" ]] || { echo "Cannot find $LOCK. Run this script from the folder that contains it." >&2; exit 1; }
[[ -f "$HERE/analysis.py" && -f "$HERE/new_gui.ipynb" ]] && echo "FluoroFate repo detected in $HERE" \
  || echo "Note: analysis.py / new_gui.ipynb not found here. Copy the script into the FluoroFate repo folder before running the notebook."

# 1. Optional: system libraries for the Qt GUI (napari / PySide6) ------------
QT_LIBS=(libgl1 libegl1 libdbus-1-3 libfontconfig1 libxkbcommon0 libxkbcommon-x11-0
         libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0
         libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1)
if [[ $INSTALL_APT -eq 1 ]]; then
  sudo apt-get update
  sudo apt-get install -y python3-venv "${QT_LIBS[@]}"
else
  echo "Tip: if napari fails with 'could not load Qt platform plugin', run:"
  echo "  sudo apt-get install -y python3-venv ${QT_LIBS[*]}"
fi

# 2. Get a Python 3.11 interpreter (the conda environment pins 3.11) ---------
PY=""
if command -v python3.11 >/dev/null 2>&1; then
  PY="$(command -v python3.11)"
else
  echo "python3.11 not found. Installing it with uv (works on any Debian release)..."
  if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install --user --break-system-packages uv 2>/dev/null \
      || python3 -m pip install --user uv
    export PATH="$HOME/.local/bin:$PATH"
  fi
  uv python install 3.11
  PY="$(uv python find 3.11)"
fi
echo "Using Python: $PY ($("$PY" --version))"

# 3. Create the venv --------------------------------------------------------
if [[ -e "$VENV_DIR" ]]; then
  echo "Venv already exists at $VENV_DIR, reusing it (delete the folder to start over)."
else
  "$PY" -m venv "$VENV_DIR"
fi
VPY="$VENV_DIR/bin/python"
"$VPY" -m pip install --upgrade pip wheel

# 4. PyTorch first, from the index that matches the hardware -----------------
if [[ -z "$TORCH_MODE" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    TORCH_MODE="gpu"
  else
    TORCH_MODE="cpu"
  fi
fi
if [[ "$TORCH_MODE" == "gpu" ]]; then
  echo "Installing PyTorch with CUDA 12.6 support..."
  "$VPY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
else
  echo "Installing CPU-only PyTorch..."
  "$VPY" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi

# 5. Everything else, pinned to the tested versions --------------------------
# The lock file lists torch and its CUDA packages; those were just installed
# from the index above, so strip them so pip does not replace them.
FILTERED="$(mktemp)"
trap 'rm -f "$FILTERED"' EXIT
grep -v -E '^(torch|torchvision|triton|cuda-|nvidia-)' "$LOCK" > "$FILTERED"
"$VPY" -m pip install -r "$FILTERED"

# 6. Make the venv selectable as a notebook kernel in VS Code / Jupyter ------
"$VPY" -m ipykernel install --user --name fluorofate --display-name "FluoroFate (venv)"

# 7. Check the install -------------------------------------------------------
"$VPY" - <<'EOF'
import torch, napari, cellpose, imagej, jdk4py
from importlib.metadata import version
print("torch", torch.__version__, "| CUDA available:", torch.cuda.is_available())
print("napari", napari.__version__, "| cellpose", version("cellpose"), "| pyimagej", version("pyimagej"))
print("bundled Java (jdk4py) home:", jdk4py.JAVA_HOME)
EOF

cat <<EOF

Done. FluoroFate venv: $VENV_DIR

To use it:
  1. In VS Code: File -> Open Folder -> the FluoroFate repo folder.
  2. Open new_gui.ipynb, click the kernel picker (top right),
     choose "Python Environments" -> $VENV_DIR/bin/python
     (or the "FluoroFate (venv)" kernel).
  3. Run All. The napari window opens with the FluoroFate GUI.

Or from a terminal, with a display available:
  source $VENV_DIR/bin/activate
  cd <FluoroFate folder> && jupyter lab new_gui.ipynb   # needs: pip install jupyterlab

First run downloads Cellpose's model (~1.2 GB) and, on first tracking, FIJI/TrackMate.
EOF
