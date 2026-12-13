# Template scene factory

The pilot uses the native LIBERO collision assets and existing RUA runtime. Run
from the repository root on Thor with the local perception, planning and model
services available. Use a fresh output directory for each pilot.

~~~sh
export PYTHONPATH="$PWD/cap-runtime"
.venv-libero/bin/python -m agentic_cap.scene_factory \
  --relation on --seed 1 --out research/factory-on-1
node scripts/linux/run-libero-pilot.mjs --mode verified_v3 \
  --factory-scene research/factory-on-1/scene_spec.json --seeds 1 \
  --record-dataset --out research/factory-on-1/pilot
.venv-libero/bin/python scripts/linux/build-curation-dataset.py \
  --runs research/factory-on-1/pilot/arm_verified_v3 \
  --out research/factory-on-1/curated.h5
~~~

Use relation inside for the basket. The distractor flag adds a ramekin while
preserving initial clearance. The manifest seed must match the episode seed.
The generated manifest uses absolute asset paths on the generation host.

MuJoCo reset checks contact, settling and tilt. The private goal checker
requires contact with the designated receptacle and checks the task relation.
Keep those outcomes separate from the public verifier. Raw trajectories retain
the existing joint actions and include one measured world-frame translation per
recorded control tick. Curation preserves this field and rejects private
failures even in ablation mode.

## Qwen kitchen pilot

The Thor checkout uses NVIDIA PhysicalAI Robotics Manipulation Objects Kitchen
MJCF (Lightwheel), https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-Manipulation-Objects-Kitchen-MJCF
under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Preserve attribution.
Extract the glass_cup and honey_bottle archives from objects_lightwheel under
third_party/nvidia-kitchen. Keep GlassCup006/008 and HoneyBottle003/007.
The adapter expands geometry defaults, strips region annotations, assigns a
bulk density of 200 kg/m³ to the collision parts and excludes visual mass.
These are distractors. Basket027 was inspected but is not a scoring target.

Run from the repository root with the local Qwen and manipulation services up.

~~~sh
export PATH="$HOME/.local/share/agentic-robotics/tools/node-v24.22.3-linux-arm64/bin:$PATH"
export PYTHONPATH="$PWD/cap-runtime" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv-libero/bin/python -m agentic_cap.scene_factory.pipeline \
  --out research/breakfast-demo --seed 1 \
  --prompt "Set up a breakfast table with honey and a glass. Place the black bowl on a plate."
.venv-libero/bin/python -m agentic_cap.scene_factory.pipeline \
  --out research/breakfast-test --seed 11 --split test --preview \
  --graph research/breakfast-demo/graph.json
~~~

Use a fresh directory per run. Graph replay avoids another generation request.
Only black bowl on plate or inside basket are supported. Review graph.json for
intent before reusing it. The mirrored test family is excluded from automatic
curation. Both splits share object identities. Preflight checks the visible
pixel count and position-only IK for grasp and above-destination waypoints.
It cannot establish path feasibility. Public and offline success must both pass.
Inspect report.json for rejection even when the pilot exits normally. Retain
failed episodes separately. Only curated.h5 is a training input. Keep tasks
separate for the current student, which does not take language as input.
