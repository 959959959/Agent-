#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../.." && pwd)
PYTHON_BIN=${PYTHON_BIN:-python3}

cd "$PROJECT_ROOT"
if ! "$PYTHON_BIN" -m PyInstaller --version >/dev/null 2>&1; then
  if [ "${INSTALL_PYINSTALLER:-0}" != "1" ]; then
    echo "PyInstaller is not installed. Run with INSTALL_PYINSTALLER=1." >&2
    exit 2
  fi
  "$PYTHON_BIN" -m pip install 'pyinstaller>=6.10,<7'
fi

"$PYTHON_BIN" -m PyInstaller --noconfirm --clean packaging/live_clip_agent.spec
echo "Built: $PROJECT_ROOT/dist/Live Clip Agent.app"
