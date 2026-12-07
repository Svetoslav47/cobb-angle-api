#!/bin/sh
# Measure one image with curl.
#   ./examples/measure.sh path/to/xray.jpg [http://localhost:8000]
# Prints the JSON response without the two base64 images (needs jq; without jq,
# drop the pipe to get the full response).
set -eu
IMAGE="${1:?usage: measure.sh IMAGE [BASE_URL]}"
BASE_URL="${2:-http://localhost:8000}"

curl -sS --fail-with-body \
  -F "file=@${IMAGE}" \
  "${BASE_URL}/api/measure" \
  | jq 'del(.display_jpeg_base64, .overlay_png_base64)'
