#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
name=${1:?Usage: run-navigation.sh NEW_RUN_NAME "MISSION INSTRUCTION"}
instruction=${2:?mission instruction required}
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]]
[[ -n "$instruction" ]]
house=${UAV_HOUSE_FILE:?Set UAV_HOUSE_FILE to the absolute path of your house geometry JSON}
[[ "$house" = /* && -f "$house" ]]
scenario=${UAV_SCENE:-house-bookshelf}
[[ "$scenario" = house || "$scenario" = house-bookshelf ]]
image=$(python3 -c 'import json; print(json.load(open("config/runtime.json"))["simulator_image"])')
docker exec uav-nav-scorer /opt/venv/bin/python -c 'import json,urllib.request; h=json.load(urllib.request.urlopen("http://127.0.0.1:18044/health",timeout=5)); assert h["ready"] and not h["busy"] and "navigation_plan" in h["input_modes"]'
mkdir -p runs
out="$PWD/runs/$name"
mkdir -- "$out"
docker run --rm --init --name "uav-nav-$name" --network uav-nav-internal \
  --cpus 4 --memory 8g --memory-swap 8g --user "$(id -u):$(id -g)" \
  -e HOME=/out -e LIBGL_ALWAYS_SOFTWARE=1 -e LP_NUM_THREADS=3 \
  -e PYTHONPATH=/project -e UAV_CAMERA_RESOLUTION=320x240 \
  -e UAV_HOUSE_RECORDING=/assets/house.json -e "HOUSE_WORLD=$scenario" \
  -e "HOUSE_INSTRUCTION=$instruction" -e HOUSE_QWEN_ENDPOINT=http://scorer:18044 \
  -v "$PWD:/project:ro" -v "$house:/assets/house.json:ro" -v "$out:/out" -w /out \
  "$image" /opt/agv-venv/bin/python -m sim.navigation >"$out/runner.log" 2>&1
cat "$out/summary.json"
