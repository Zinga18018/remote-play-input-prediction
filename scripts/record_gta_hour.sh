#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 6 ]]; then
  echo "Usage: bash scripts/record_gta_hour.sh <left> <top> <width> <height> <mapping.json> <output_folder> [controller_index] [segments] [seconds_per_segment]"
  exit 1
fi

LEFT="$1"
TOP="$2"
WIDTH="$3"
HEIGHT="$4"
MAPPING="$5"
OUTPUT_FOLDER="$6"
CONTROLLER_INDEX="${7:-0}"
SEGMENTS="${8:-12}"
SECONDS_PER_SEGMENT="${9:-300}"

mkdir -p "$OUTPUT_FOLDER"

echo "Starting GTA-style dataset collection..."
echo "Output folder: $OUTPUT_FOLDER"
echo "Segments: $SEGMENTS"
echo "Seconds per segment: $SECONDS_PER_SEGMENT"

for ((i=1; i<=SEGMENTS; i++)); do
  NAME=$(printf "drive%02d.npz" "$i")
  PATHNAME="$OUTPUT_FOLDER/$NAME"

  echo "============================================================"
  echo "Recording segment $i of $SEGMENTS -> $NAME"

  remoteplay record "$PATHNAME" \
    --region "$LEFT" "$TOP" "$WIDTH" "$HEIGHT" \
    --seconds "$SECONDS_PER_SEGMENT" \
    --mapping "$MAPPING" \
    --index "$CONTROLLER_INDEX"

  if [[ "$i" -lt "$SEGMENTS" ]]; then
    echo "Short pause before the next segment..."
    sleep 3
  fi
done

echo "All planned recording segments are complete."
