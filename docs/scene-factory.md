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
third_party/nvidia-kitchen. Keep GlassCup006/007/008/025 and HoneyBottle002/003/007/009.
The adapter expands geometry defaults, strips region annotations, assigns a
bulk density of 200 kg/m³ to the collision parts and excludes visual mass.
These models can be selected as targets or distractors. Basket027 was inspected but is not a scoring target.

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
Use target and destination from pool.py. The legacy bowl graph remains supported. Review graph.json for
intent before reusing it. The mirrored test family is excluded from automatic
curation. Both splits share object identities. Preflight checks the visible
pixel count and position-only IK for grasp and above-destination waypoints.
It cannot establish path feasibility. Public and offline success must both pass.
Inspect report.json for rejection even when the pilot exits normally. Retain
failed episodes separately. Only curated.h5 is a training input. Keep tasks
separate for the current student, which does not take language as input.

## Multi-object collection

Run in the environment above with the repository root as working directory.
Choose an unused path and keep it fixed for all four stages.

~~~sh
root=research/new_rua24
python -m agentic_cap.scene_factory.batch "$root" --workers 2
python -m agentic_cap.scene_factory.audit_pool "$root"
python -m agentic_cap.scene_factory.dataset "$root"
python -m agentic_cap.scene_factory.acceptance "$root"
~~~

Use the .venv-libero Python interpreter. The batch uses fixed scene graphs to
control object coverage. An individual natural-language run uses Qwen to choose
a target and a destination. All pilots use the verified RUA agent. The plan
is frozen before execution. Scenes 0–17 form the training pool. Scenes 18–20
reverse the side of the workspace using planned training task pairs. Scenes
21–23 also change the target instance. The actual training set may be smaller.
Check target_seen in student.json for actual coverage.

The reset pose is sampled with palm clearance. The table height is 0.90 m
as in LIBERO tabletop environments. Preserve each generated scene_spec.json
for replay. The audit uses a two-object test scene per candidate, checks reset,
visibility, position IK and a suspended negative control, and does not assert
that a grasp succeeds. The rigid tray acts as a support. A basket requires
the target collision geometry within its containment region. Large assets
may fail a particular combination even when both assets load independently.

The final train.h5 includes only completed training episodes passing public
and final private verification, one close/reopen cycle, no failed trace
steps and usable RGB streams. Per-scene files are intermediates. The HDF5
records original control ticks including gaps between active segments.
RUA failure and holdout records remain in audit.json. Evaluation uses
a 40-epoch ACT visual baseline without language, 600 control steps and 10
consecutive successful checks. Student success does not measure RUA success.

## Environment-Use Agent (EUA)

Run one offline curriculum round from the project root on Thor. Use Python 3.12
in the LIBERO environment, Node 24 and the same local services as the RUA pilot.
The scene and edit planners use local vLLM (Qwen/Qwen3.8-27B-FP8 on port 8000).

~~~sh
export PATH="$PWD/.venv-libero/bin:$PATH"
export PYTHONPATH="$PWD/cap-runtime" MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
python -m agentic_cap.scene_factory.eua \
  --prompt "Use LIBERO alphabet_soup on plate. Create one green_mug distractor with create_mug, diameter 72 mm, height 85 mm and handle_depth 20 mm." \
  --seed 6139 --dr-level 1 --out research/eua-example-6139 \
  --ckpt research/sim2real_data_factory_v3_20261214/arm_b_full_dr/act_full_dr.pt
~~~

Use a fresh output directory. Omit `--ckpt` for generation and MuJoCo checks
alone. Use only trusted local checkpoints. Pass `--design path/to/proposal.json`
instead of `--prompt` for a saved design. Use `--planner rule` for a deterministic
edit baseline. RUA still uses its own model. Default DR level 0 preserves the
requested object list. Level 1 also requests a red ramekin. Level 2 enables
visual randomization and filler props. The three distractor slots prioritize
explicit LIBERO props and all unused procedural objects. Overfull designs fail.

1. Compile a training scene and reject an initially satisfied goal. Check every
   body exists and settles. Check target and destination pixel counts and
   position-only IK, which cannot guarantee a collision-free grasp.
2. Run RUA r3 with nine decisions and ACT with temporal ensembling for up to
   560 steps on the same scene and seed. ACT requires ten consecutive successful
   ticks. The two policies have different budgets and completion criteria.
3. After both episodes, send only outcome, status, step counts and a heuristic
   phase to the edit planner. It picks a target or destination axis from those
   admitting both 20 mm offsets. No free-form code or arbitrary coordinates
   are executed. A model hypothesis is an unverified prediction.
4. Copy the control manifest twice, change just that coordinate, repeat preflight
   and evaluate each variant. The three siblings share a seed. Use scene hashes
   to distinguish them and keep siblings in the same split. Keep evaluation
   seeds out of development. The CLI always generates a training scene.
5. Inspect `report.json` for all outcomes. `curriculum.json` includes review
   candidates with RUA public and final physical success, ACT failure, a valid
   HDF5 trajectory, one gripper cycle, no failed execution and changing camera
   frames. The run leaves existing training data and weights untouched. Keep
   errors and disagreements separate from task failures. A failed Qwen request
   does not trigger a silent fallback.

### Development smoke test on Thor, 2026-12-14

| Seed | Initial scene | Chosen offset axis | RUA | ACT |
| --- | --- | --- | --- | --- |
| 6131 | Soup can, plate and red ramekin | Target Y | 3/3 | 0/3 |
| 6139 | Qwen design with a procedural green mug, plus L1 ramekin | Target X | 3/3 | 0/3 |

Each row covers control, -20 mm and +20 mm. The first control ran separately
before its feedback was passed to the edit runner. The second used the prompt
CLI. Both used the 24-demo Arm B checkpoint. The six verified demonstrations
provided 2,845 curated steps. Mean teacher wall time was 78.65 s per episode.
The review export is in `research/eua_loop_20261214/deliver/eua_review.h5`
on Thor. It uses the existing curation script, joint actions and delta XYZ.
Group siblings by seed for any downstream split. The two base layouts cover
one task. This pilot measures collection feasibility only. Test learning gains
by comparing equal demonstration budgets against the rule or random baseline
on held-out layouts after retraining.

Reference snapshots on Thor are under `../robotics-reference/eua/`. See
`sources.json` for pinned GitHub revisions and archive checksums. Relevant
designs include [SAGE physics critics](https://github.com/NVlabs/sage/tree/45bdd2575aba591e75a4f92e55b3b5c15c6c976d/server/physics_critics)
and [SceneSmith placement tools](https://github.com/nepfaff/scenesmith/tree/67cc408fd38334b4a926efef45e284302ed5055b/scenesmith/manipuland_agents/tools).
The runner uses the project's existing MuJoCo adapter and introduces no runtime
dependency on the downloaded projects.
