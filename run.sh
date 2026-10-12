#!/usr/bin/env bash
# One-shot demo: venv + deps, sample video, CUDA extension build, demo run.
#
# Usage:
#   ./run.sh                          # sample video, defaults
#   ./run.sh -i input.mp4 -o outputs/demo.mp4 -f 300
#
# Flags:
#   -i INPUT      input video path or webcam index (default: data/samples/vtest.avi)
#   -o OUTPUT     annotated output video (default: outputs/annotated_demo.mp4)
#   -s SCORE      detection score threshold (default: 0.5)
#   -f FRAMES     max frames to process, 0 = all (default: 0)
#   -h            show this help
set -euo pipefail

INPUT="data/samples/vtest.avi"
OUTPUT="outputs/annotated_demo.mp4"
SCORE=0.5
MAX_FRAMES=0
VENV_DIR="${VENV_DIR:-venv}"
SAMPLE_URL="https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi"

info() { echo -e "\033[1;34m[INFO]\033[0m $*"; }

while getopts ":i:o:s:f:h" opt; do
  case ${opt} in
    i) INPUT="$OPTARG" ;;
    o) OUTPUT="$OPTARG" ;;
    s) SCORE="$OPTARG" ;;
    f) MAX_FRAMES="$OPTARG" ;;
    h) sed -n '2,14p' "$0"; exit 0 ;;
    *) sed -n '2,14p' "$0"; exit 1 ;;
  esac
done

cd "$(dirname "${BASH_SOURCE[0]}")"

if [ -z "${VIRTUAL_ENV:-}" ]; then
  [ -d "$VENV_DIR" ] || { info "creating venv in $VENV_DIR"; python3 -m venv "$VENV_DIR"; }
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
  info "installing requirements"
  pip install -q -r requirements.txt
fi

if [ "$INPUT" = "data/samples/vtest.avi" ] && [ ! -f "$INPUT" ]; then
  info "downloading OpenCV sample video (vtest.avi, ~8 MB)"
  mkdir -p data/samples
  curl -fsSL -o "$INPUT" "$SAMPLE_URL"
fi

info "building CUDA extension (cached after the first build)"
python -m perception.ext

CMD=(python demo.py --input "$INPUT" --output "$OUTPUT" --score-thresh "$SCORE" --max-frames "$MAX_FRAMES")
info "running: ${CMD[*]}"
"${CMD[@]}"
