#!/usr/bin/env bash
# ==============================================================================
# CytoCortex v1.2 — 1.3B Billion-Scale Proof-of-Trainability on 1x H100 (80/94GB)
#   - 1.30B parameters (24 layers: 20 cortical recurrent + 4 QK-SDPA pointers -> 6.0x smaller KV!)
#   - 80M real FineWeb-Edu tokens (305 steps @ 262,144 tok/step, ctx=2048, BF16 + DecoupledMuonAdamW)
#   - Live RunPod Proxy Dashboard on :8080 + 4-Axis Deep Eval + Automatic Stop Guard!
# ==============================================================================
set -euo pipefail
set -a
[ -f /etc/environment ] && . /etc/environment || true
[ -f /etc/rp_environment ] && . /etc/rp_environment || true
set +a

WORKDIR="${WORKDIR:-/workspace}"
REPO_DIR="${WORKDIR}/cytocortex"
SHARD_DIR="${WORKDIR}/shards_fineweb_120m"
RUN_NAME="cytocortex_1.3b_ctx2048"
RUN_DIR="${WORKDIR}/runs/${RUN_NAME}"
TARGET_TOKENS="${TARGET_TOKENS:-80000000}"   # 80M real FineWeb-Edu tokens (~45-55 min on H100, ~$2.50-$3.00!)
SEQ_LEN="${SEQ_LEN:-2048}"
GLOBAL_BATCH="${GLOBAL_BATCH:-262144}"
DASH_PORT="${DASH_PORT:-8080}"
COST_PER_HR="${COST_PER_HR:-3.19}"
MAX_HOURS="${MAX_HOURS:-1.25}"               # Hard cost guard (~$3.50-$4.00 max!)

cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}"

# Launch live proxy dashboard immediately
pkill -f "[l]ive_dashboard.py" || true
setsid python3 -u "${REPO_DIR}/gpu/live_dashboard.py" \
  --watch-dir "${WORKDIR}" --port "${DASH_PORT}" --cost-per-hr "${COST_PER_HR}" \
  > "${WORKDIR}/dashboard.log" 2>&1 < /dev/null &
sleep 1

exec > >(tee "${WORKDIR}/live.log") 2>&1
echo "============================================================================"
echo "=== CYTOCORTEX v1.2 · 1.3B BILLION-SCALE PROOF-OF-TRAINABILITY (H100) ==="
echo "=== Target: ${TARGET_TOKENS} FineWeb-Edu tok | ctx=${SEQ_LEN} | max_hours=${MAX_HOURS} ==="
echo "=== Live Dashboard: https://${RUNPOD_POD_ID:-local}-${DASH_PORT}.proxy.runpod.net ==="
echo "============================================================================"

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
python3 -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| BF16:', torch.cuda.is_bf16_supported())"

echo "=== [1/4] Installing lightweight tokenizer/data deps ==="
pip install --break-system-packages -q tiktoken datasets huggingface_hub

echo "=== [2/4] Fast 1.3B Parameter & VRAM Audit + 120M FineWeb-Edu Shards ==="
python3 - << 'PY'
import torch
from gpu.cytocortex_scaling import make_scaling_config, CytoCortexScalingLM
for arch in ["cytocortex", "transformer", "deltanet"]:
    cfg = make_scaling_config("1.3b", arch)
    with torch.device("meta"):
        m = CytoCortexScalingLM(cfg)
    print(f"  [1.3B AUDIT] {arch:<11s} params={m.param_count():,} ({m.param_count()/1e9:.3f}B) | kv={m.kv_cache_bytes_per_token()} B/tok", flush=True)
PY

if [ ! -f "${SHARD_DIR}/manifest.json" ]; then
  python3 -u gpu/prep_fineweb_shards.py \
    --source fineweb-edu \
    --subset sample-10BT \
    --target-tokens 120000000 \
    --val-tokens 2000000 \
    --shard-size 40000000 \
    --out-dir "${SHARD_DIR}"
fi

echo "=== [3/4] Training CytoCortex-1.3B (1.30B params, BF16 + Triton + DecoupledMuonAdamW + grad_ckpt) ==="
python3 -u gpu/runpod_scale_trainer.py \
  --arch cytocortex \
  --preset 1.3b \
  --shards-dir "${SHARD_DIR}" \
  --out-dir "${RUN_DIR}" \
  --run-name "${RUN_NAME}" \
  --seq-len "${SEQ_LEN}" \
  --global-batch-tokens "${GLOBAL_BATCH}" \
  --micro-batch 8 \
  --target-tokens "${TARGET_TOKENS}" \
  --lr 3.5e-4 \
  --warmup-steps 40 \
  --sp-weight 0.001 \
  --cal-weight 0.05 \
  --grad-ckpt \
  --eval-every 30 \
  --val-batches 6 \
  --save-every-min 15 \
  --save-every-steps 150 \
  --max-hours "${MAX_HOURS}" \
  --resume auto \
  --seed 42

echo "=== [4/4] Running 4-Axis Deep Evaluation on Trained CytoCortex-1.3B ==="
python3 -u gpu/eval_1.3b_poc.py \
  --ckpt "${RUN_DIR}/ckpt_best.pt" \
  --shards-dir "${SHARD_DIR}" \
  --out-json "${RUN_DIR}/deep_eval_1.3b.json"

echo "=== CYTOCORTEX-1.3B PROOF-OF-TRAINABILITY COMPLETE ==="
echo "=== [SAFETY GUARD] Holding 10 min for HF upload before automatic `runpodctl stop pod` ==="
sleep 600
if [ -n "${RUNPOD_POD_ID:-}" ]; then
  runpodctl stop pod "${RUNPOD_POD_ID}" || true
fi
