#!/usr/bin/env bash
# ==============================================================================
# CytoCortex v1.2 — Zero-Waste RunPod GPU Bootstrap & Phase-0 / Phase-1 Runner
# Works seamlessly across RTX 4090 (24G), RTX 5090 (32G), L40S (48G),
# A100/H100 (80G), and RTX PRO 6000 (96G) with auto-resume & auto-stop!
# ==============================================================================
set -euo pipefail
set -a
[ -f /etc/environment ] && . /etc/environment || true
[ -f /etc/rp_environment ] && . /etc/rp_environment || true
set +a

WORKDIR="${WORKDIR:-/workspace}"
REPO_DIR="${WORKDIR}/cytocortex"
SHARD_DIR="${WORKDIR}/shards_fineweb_1b"
HF_REPO="${HF_REPO:-}"             # Optional: e.g. export HF_REPO="luisagreda/cytocortex-v12-scale"
PRESET="${PRESET:-50m}"            # 50m | 150m | 350m | 700m
ARCH="${ARCH:-cytocortex}"         # cytocortex | transformer | deltanet
SEQ_LEN="${SEQ_LEN:-2048}"
TARGET_TOKENS="${TARGET_TOKENS:-1000000000}"
MAX_HOURS="${MAX_HOURS:-0}"        # 0 = run to TARGET_TOKENS, else hard budget cap in hours
AUTO_STOP="${AUTO_STOP:-1}"        # 1 = automatically run `runpodctl stop pod $RUNPOD_POD_ID` on exit

echo "=== [1/4] Environment & GPU Check ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python3 -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| BF16:', torch.cuda.is_bf16_supported())"

echo "=== [2/4] Sync Repo & Lightweight Dependencies ==="
if [ ! -d "${REPO_DIR}" ]; then
  git clone https://github.com/luisagreda-aidev/cytocortex.git "${REPO_DIR}"
else
  git -C "${REPO_DIR}" pull --ff-only || true
fi
pip install --break-system-packages -q --upgrade tiktoken datasets huggingface_hub
cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}"

if [ "${ENABLE_DASHBOARD:-1}" = "1" ]; then
  DASH_PORT="${DASH_PORT:-8080}"
  COST_PER_HR="${COST_PER_HR:-0.69}"
  pkill -f "[l]ive_dashboard.py" || true
  setsid python3 -u gpu/live_dashboard.py --watch-dir "${WORKDIR}" --port "${DASH_PORT}" --cost-per-hr "${COST_PER_HR}" > "${WORKDIR}/dashboard.log" 2>&1 < /dev/null &
  sleep 1
  if [ -n "${RUNPOD_POD_ID:-}" ]; then
    echo "=== LIVE PROXY DASHBOARD: https://${RUNPOD_POD_ID}-${DASH_PORT}.proxy.runpod.net ==="
  fi
fi

echo "=== [3/4] Fast GPU Triton BF16 Audit + Phase-0 Gate-1 Speed Benchmark (~45s) ==="
python3 -u gpu/test_level0_scaling_local.py
python3 -u gpu/runpod_scale_trainer.py --bench-phase0 --preset "${PRESET}" --seq-len "${SEQ_LEN}" --out-dir "${WORKDIR}/bench_phase0"

if [ "${ONLY_BENCH:-0}" = "1" ]; then
  echo "=== ONLY_BENCH=1 -> Stopping after Phase-0 Gate-1 audit ==="
  if [ "${AUTO_STOP}" = "1" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
    runpodctl stop pod "${RUNPOD_POD_ID}"
  fi
  exit 0
fi

echo "=== [4/4] Ensure Pre-Tokenized FineWeb-Edu Shards & Launch Stateless Training ==="
if [ ! -f "${SHARD_DIR}/manifest.json" ]; then
  python3 -u gpu/prep_fineweb_shards.py \
    --source fineweb-edu \
    --subset sample-10BT \
    --target-tokens "${TARGET_TOKENS}" \
    --val-tokens 2000000 \
    --out-dir "${SHARD_DIR}"
fi

EXTRA_ARGS=""
if [ -n "${HF_REPO}" ]; then EXTRA_ARGS="${EXTRA_ARGS} --hf-repo ${HF_REPO}"; fi
if [ "${AUTO_STOP}" = "1" ]; then EXTRA_ARGS="${EXTRA_ARGS} --auto-stop"; fi
if [ "${GRAD_CKPT:-0}" = "1" ]; then EXTRA_ARGS="${EXTRA_ARGS} --grad-ckpt"; fi

python3 -u gpu/runpod_scale_trainer.py \
  --arch "${ARCH}" \
  --preset "${PRESET}" \
  --shards-dir "${SHARD_DIR}" \
  --out-dir "${WORKDIR}/runs/${ARCH}_${PRESET}_ctx${SEQ_LEN}" \
  --seq-len "${SEQ_LEN}" \
  --global-batch-tokens 262144 \
  --target-tokens "${TARGET_TOKENS}" \
  --max-hours "${MAX_HOURS}" \
  --save-every-min 20 \
  --resume auto \
  ${EXTRA_ARGS}
