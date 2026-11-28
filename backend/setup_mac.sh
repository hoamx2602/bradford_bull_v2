#!/usr/bin/env bash
# Bradford Bulls — macOS (Apple Silicon) one-time environment setup.
# Run from Terminal: bash backend/setup_mac.sh   (from the project root)
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
echo "Project root: $PROJECT_ROOT"

echo
echo "== 1/6  Python version (need 3.11+) =="
PYBIN="${PYBIN:-python3.11}"
if ! command -v "$PYBIN" >/dev/null 2>&1; then
  echo "python3.11 not found. Install it first, e.g.:"
  echo "  brew install python@3.11"
  exit 1
fi
"$PYBIN" --version

echo
echo "== 2/6  Creating venv at ./.venv =="
if [ ! -d .venv ]; then
  "$PYBIN" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo
echo "== 3/6  Installing backend + team-filter extras (editable) =="
cd backend
pip install --upgrade pip
pip install -e . -e ".[team]" -e ".[structure]"

echo
echo "== 4/6  Verifying ultralytics pin (must be 8.3.40 — do not upgrade) =="
python -c "import ultralytics; v=ultralytics.__version__; print('ultralytics', v); assert v=='8.3.40', 'wrong ultralytics version!'"

echo
echo "== 5/6  Checking Apple MPS is visible to PyTorch =="
python -c "import torch; print('MPS available:', torch.backends.mps.is_available())"

echo
echo "== 6/6  Generating kit anchors (one-time; re-run only if kit images change) =="
python scripts/make_kit_anchors.py

echo
echo "Running backend test suite..."
pytest -q

echo
echo "== 7/7  Installing python-pptx (needed to rebuild the v5 findings deck) =="
pip install python-pptx

cat << 'NEXT'

Setup done. Next steps:
  1. Review backend/.env — it currently has Windows/RTX-tuned values
     (BODYSEG_ENGINE=densepose needs CUDA + detectron2 built from source).
     See backend/.env.mac.example for a lighter Apple-Silicon preset; merge
     whichever knobs you want into backend/.env.
  2. Start the backend:
       cd backend && source ../.venv/bin/activate
       uvicorn app.main:create_app --factory --reload --port 8000
  3. Start the frontend (separate terminal):
       cd dashboard && npm install && npm run dev
  4. (Deliverables live in ../bradford_bulls_deliverables) Rebuild the deck:
       cd ../bradford_bulls_deliverables/artifacts/bradford_review/build && python3 build_deck_v5.py
     This copies the real v5 template and checks it against your current
     slide_data.json (see build_deck_v5.py's docstring for why it works
     this way instead of regenerating every chart from scratch).
NEXT
