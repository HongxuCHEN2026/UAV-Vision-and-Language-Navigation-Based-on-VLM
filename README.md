# UAV Vision and Language Navigation Based on VLM

Qwen-guided UAV navigation in a PX4/Gazebo house simulation. The current pipeline
turns a language instruction into ordered requirements, observes RGB-D panoramas,
grounds targets and passages, chooses bounded actions, and verifies progress using
measured geometry. It includes passage binding and crossing recovery.

## Source layout

- `uav_nav/`: model service, language planning, perception, occupancy mapping,
  navigation and the shared runtime helpers they import.
- `sim/`: current mission runner, PX4/Gazebo interface and house scene generator.
- `scripts/`: start/stop the model service, run navigation and check publication files.
- `config/`, `manifests/`: pinned runtime and model/house specifications.
- `tests/`: controller, inference protocol, simulator geometry and safety regressions.

Historical comparison runners, training tools, ablation switches, video renderers,
reports and experiment results are excluded. Runtime-generated recordings stay
under ignored `runs/`. The old `jev_vlm` package is now named `uav_nav`.

## Required environment

The recorded runtime is Linux ARM64 on Jetson with NVIDIA Container Runtime.
`config/runtime.json` identifies the inference and simulator images. These are
locally built images, not public images that Docker can automatically download.
Provision them before running. The simulator image must provide PX4 SITL under
`/opt/px4`, Gazebo Harmonic with Python transport/messages bindings, pymavlink,
NumPy, Pillow and ffmpeg. The inference image provides the pinned Qwen/vLLM stack.
Model weights and house geometry are external assets; see `manifests/model.json`
and `manifests/house.json`. No external assets or images are bundled or relicensed.

## Run the current navigation pipeline

On the prepared Linux host, from this repository:

```bash
export UAV_MODEL_DIR=/absolute/path/to/qwen-checkpoint
export UAV_HOUSE_FILE=/absolute/path/to/upstream-house.json
bash scripts/start-service.sh
docker logs -f uav-nav-scorer
```

Wait for `UAV_VLM_READY`; exit log following with Ctrl+C. Then run:

```bash
bash scripts/run-navigation.sh mission-001 \
  "Fly through the wall opening and stop just inside. Find the red box on the tall stand and approach it."
bash scripts/stop-service.sh
```

Use a new run name each time. The default scene replaces the workshop screen with
a bookshelf; set `UAV_SCENE=house` for the original scene. Set `UAV_SCENE=house-bookshelf`
for the default variant. The launcher mounts source and geometry read-only, uses
an internal Docker network, and mounts no robot devices.

The current mission uses the base Qwen model. Optional localization adapter
inference support remains in the shared model service; it is disabled by default.
It is not a training pipeline. For that optional capability, supply
`UAV_ADAPTER_DIR` and set `UAV_ENABLE_LOCALIZATION_LORA=1` before starting the service.

## Development checks

For CPU unit tests, install NumPy and Pillow in your Python environment, then run:

```bash
python -m unittest discover -s tests
python scripts/check-repository.py
bash -n scripts/start-service.sh scripts/stop-service.sh scripts/run-navigation.sh
```

Unit tests use synthetic observations and a mocked inference engine. They do not
establish flight reliability or replace a fresh PX4/Gazebo simulation validation.
This repository does not provide a validated physical flight system.

## Reference

The house environment originates from [jev-drone](https://github.com/raghavpillai/jev-drone).
Its attribution is retained; the unrelated JEV demo and renderer are not included.
