#!/usr/bin/env bash
set -euo pipefail

# Three bundles: full app (online + optional CT2 offline), lite (online only), calibration.

python -m PyInstaller \
  --noconfirm \
  --windowed \
  --name FlyTranslate \
  app.py

python -m PyInstaller \
  --noconfirm \
  --windowed \
  --name FlyTranslateLite \
  app_lite.py

python -m PyInstaller \
  --noconfirm \
  --windowed \
  --name FlyTranslateCalib \
  calibrate_capture.py

echo "Build finished:"
echo "  dist/FlyTranslate.app        (online + optional CTranslate2 offline fallback, no PyTorch)"
echo "  dist/FlyTranslateLite.app    (online only, small — use pip install -r requirements-lite.txt for a minimal venv)"
echo "  dist/FlyTranslateCalib.app"
