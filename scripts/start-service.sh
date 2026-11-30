#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
test "$(uname -m)" = aarch64
image=$(python3 -c 'import json; print(json.load(open("config/runtime.json"))["inference_image"])')
expected_image=$(python3 -c 'import json; print(json.load(open("config/runtime.json"))["inference_image_id"])')
model=${UAV_MODEL_DIR:-$(python3 -c 'import json; print(json.load(open("config/runtime.json"))["model_path"])')}
[[ "$model" = /* && -d "$model" ]]
test "$(docker image inspect "$image" -f '{{.Id}}')" = "$expected_image"
docker network inspect uav-nav-internal >/dev/null 2>&1 || docker network create --internal uav-nav-internal
if docker container inspect uav-nav-scorer >/dev/null 2>&1; then
  echo 'uav-nav-scorer already exists; inspect it or use stop-service.sh first.' >&2
  exit 1
fi
[[ "${UAV_ENABLE_LOCALIZATION_LORA:-0}" =~ ^[01]$ ]]
adapter_mount=(); adapter_args=()
if [[ "${UAV_ENABLE_LOCALIZATION_LORA:-0}" = 1 ]]; then
  adapter_path=$(python3 -c 'from uav_nav.adapter import ADAPTER,verify_adapter; print(verify_adapter(__import__("os").environ.get("UAV_ADAPTER_DIR", ADAPTER["host_path"])))')
  adapter_mount=(-v "$adapter_path:/models/localization-adapter:ro")
  adapter_args=(--localization-adapter /models/localization-adapter)
fi
mkdir -p runs/service
docker run -d --name uav-nav-scorer --init --runtime nvidia \
  --network uav-nav-internal --network-alias scorer \
  --cpus 4 --memory 40g --memory-swap 40g --shm-size 2g \
  --user "$(id -u):$(id -g)" --cap-drop ALL --security-opt no-new-privileges \
  -e HOME=/tmp -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 \
  -e OMP_NUM_THREADS=4 -e OPENBLAS_NUM_THREADS=1 -e VLLM_USE_FLASHINFER_SAMPLER=0 \
  -e VLLM_HOST_IP=127.0.0.1 -e GLOO_SOCKET_IFNAME=lo -e PYTHONPATH=/project \
  -v "$PWD:/project:ro" -v "$model:/models/qwen:ro" \
  "${adapter_mount[@]}" \
  -w /project --entrypoint /opt/venv/bin/python "$image" -m uav_nav.server "${adapter_args[@]}"
git rev-parse HEAD >runs/service/source-commit.txt
docker inspect uav-nav-scorer --format '{{.Image}}' >runs/service/image-id.txt
python3 - <<'PY'
import json,os,pathlib
from uav_nav.adapter import ADAPTER
profile={'localization_adapter':ADAPTER if os.environ.get('UAV_ENABLE_LOCALIZATION_LORA')=='1' else None}
pathlib.Path('runs/service/profile.json').write_text(json.dumps(profile,indent=2)+'\n')
PY
echo 'Loading model. Check: docker logs --tail 30 uav-nav-scorer'
