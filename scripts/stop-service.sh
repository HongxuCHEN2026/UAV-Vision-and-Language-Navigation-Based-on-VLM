#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p runs/service
if docker container inspect uav-nav-scorer >/dev/null 2>&1; then
  docker logs uav-nav-scorer >"runs/service/server-$(date -u +%Y%m%dT%H%M%SZ).log" 2>&1
  docker stop -t 20 uav-nav-scorer
  docker rm uav-nav-scorer
fi
