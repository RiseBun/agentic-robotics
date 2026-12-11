#!/usr/bin/env bash
set -euo pipefail

# Install LIBERO / LIBERO-PRO in an isolated .venv-libero on Jetson Thor.
# Leaves .venv (tabletop/SAM3/GraspNet), .venv-curobo, and .venv-vllm untouched.

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_ROOT"

if ! grep -qxF '/.venv-libero/' .gitignore; then
  printf '\n# Isolated Thor LIBERO benchmark environment\n/.venv-libero/\n' >> .gitignore
fi

echo "=== [1/4] Cloning LIBERO-PRO ==="
if [ ! -d third_party/libero-pro ]; then
  git clone --depth 1 https://github.com/uynitsuj/LIBERO-PRO.git third_party/libero-pro
fi

echo "=== [2/4] Creating isolated .venv-libero (Python 3.12) ==="
UV=/home/li/.local/bin/uv
if [ ! -x .venv-libero/bin/python ]; then
  "$UV" venv .venv-libero --python 3.12
fi

echo "=== [3/4] Installing LIBERO + ASPIRE client dependencies into .venv-libero ==="
"$UV" pip install --python .venv-libero/bin/python \
  "numpy==1.26.4" \
  "scipy<1.18" \
  "mujoco==3.3.0" \
  "PyOpenGL==3.1.6" \
  "opencv-python-headless<4.13" \
  "pillow" \
  "pyyaml" \
  "easydict==1.9" \
  "bddl==1.0.1" \
  "gym==0.25.2" \
  "gymnasium>=0.29" \
  "cloudpickle==2.1.0" \
  "future>=0.18.2" \
  "einops==0.4.1" \
  "h5py" \
  "matplotlib>=3.7" \
  "termcolor>=2.4" \
  "imageio>=2.34" \
  "scikit-learn" \
  "requests" \
  "httpx" \
  "pydantic>=2.0" \
  "tqdm" \
  "numba" \
  "torch" \
  --extra-index-url https://download.pytorch.org/whl/cu132 \
  --index-strategy unsafe-best-match

"$UV" pip install --python .venv-libero/bin/python --no-deps \
  -i https://mirrors.aliyun.com/pypi/simple/ \
  "robosuite==1.4.0" \
  -e third_party/libero-pro \
  -e third_party/aspire

# Fix robosuite 1.4.0 PyOpenGL 3.1.9+ ctypes.byref(EGLConfig()) compatibility on Python 3.12
.venv-libero/bin/python - <<'PY'
from pathlib import Path
p = Path(".venv-libero/lib/python3.12/site-packages/robosuite/renderers/context/egl_context.py")
text = p.read_text(encoding="utf-8")
old = "EGL.eglChooseConfig(EGL_DISPLAY, EGL_ATTRIBUTES, ctypes.byref(config), config_size, num_configs)"
new = "EGL.eglChooseConfig(EGL_DISPLAY, EGL_ATTRIBUTES, config, config_size, num_configs)"
if old in text:
    p.write_text(text.replace(old, new, 1), encoding="utf-8")
PY

echo "=== [4/4] Smoke-testing LIBERO-Spatial task 0 via cap_harness.libero.LiberoAdapter ==="
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl .venv-libero/bin/python - <<'PY'
from pathlib import Path
# Pre-create ~/.libero/config.yaml non-interactively so LIBERO never prompts on stdin
cfg_dir = Path.home() / ".libero"
cfg_dir.mkdir(exist_ok=True)
libero_root = Path("/home/li/projects/agentic-robotics/third_party/libero-pro/libero/libero")
cfg_file = cfg_dir / "config.yaml"
if not cfg_file.exists():
    cfg_file.write_text(
        f"benchmark_root: {libero_root}\n"
        f"bddl_files: {libero_root / 'bddl_files'}\n"
        f"init_states: {libero_root / 'init_files'}\n"
        f"datasets: {libero_root.parent / 'datasets'}\n"
        f"assets: {libero_root / 'assets'}\n",
        encoding="utf-8",
    )

from cap_harness.libero.adapter import LiberoAdapter
from cap_harness.libero.registry import LiberoSuiteRegistry

reg = LiberoSuiteRegistry()
tasks = reg.list_tasks("libero_spatial")
print("libero_spatial task count:", len(tasks))
for i in range(min(5, len(tasks))):
    print(f"  task {i}: {tasks[i].task_ref} | {tasks[i].language}")
adapter = LiberoAdapter(camera_height=240, camera_width=320)
obs = adapter.reset(tasks[0].task_ref, seed=1)
print("cameras:", list(obs.cameras.keys()), "rgb shape:", obs.cameras["agentview"].rgb.shape, "depth shape:", obs.cameras["agentview"].depth.shape)
print("tcp:", obs.robot_state.end_effector_poses["primary"].position.tolist())
print("base_from_world:", adapter._base_from_world().tolist())
print("check_success initial:", adapter.check_success())
adapter.close()
print("LIBERO_SMOKE_OK")
PY
