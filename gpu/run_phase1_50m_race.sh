#!/usr/bin/env bash
# ==============================================================================
# CytoCortex v1.2 — Phase-1 Iso-Parameter 50M FineWeb-Edu 3-Way Scaling Race
#   Arms: CytoCortex v1.2 (54.61M) vs Transformer Flash-SDPA (54.60M) vs DeltaNet (54.45M)
#   Data: Real HuggingFaceFW/fineweb-edu (sample-10BT), GPT-2 tiktoken uint16 shards
#   Budget Guard: ~2.5h on RTX 4090 (~$2.25) with automatic `runpodctl stop pod`!
# ==============================================================================
set -euo pipefail
set -a
[ -f /etc/environment ] && . /etc/environment || true
[ -f /etc/rp_environment ] && . /etc/rp_environment || true
set +a
export RUNPOD_POD_ID="${RUNPOD_POD_ID:-biswv3nvo8kqzx}"

WORKDIR="${WORKDIR:-/workspace}"
REPO_DIR="${WORKDIR}/cytocortex"
SHARD_DIR="${WORKDIR}/shards_fineweb_300m"
TARGET_TOKENS="${TARGET_TOKENS:-250000000}"   # 250M tok per arch (750M total across 3 arms!)
SEQ_LEN="${SEQ_LEN:-2048}"
GLOBAL_BATCH="${GLOBAL_BATCH:-262144}"
DASH_PORT="${DASH_PORT:-8080}"
COST_PER_HR="${COST_PER_HR:-0.89}"
AUTO_STOP="${AUTO_STOP:-1}"

cd "${REPO_DIR}"
export PYTHONPATH="${REPO_DIR}"

# Ensure live proxy dashboard is up
pkill -f "[l]ive_dashboard.py" || true
setsid python3 -u "${REPO_DIR}/gpu/live_dashboard.py" \
  --watch-dir "${WORKDIR}" --port "${DASH_PORT}" --cost-per-hr "${COST_PER_HR}" \
  > "${WORKDIR}/dashboard.log" 2>&1 < /dev/null &
sleep 1

exec > >(tee "${WORKDIR}/live.log") 2>&1
echo ""
echo "============================================================================"
echo "=== PHASE-1 LIVE 50M FINEWEB-EDU 3-WAY SCALING RACE (CytoCortex v1.2) ==="
echo "=== Target: ${TARGET_TOKENS} tok/arm | ctx=${SEQ_LEN} | global_batch=${GLOBAL_BATCH} ==="
echo "=== Live Dashboard: https://${RUNPOD_POD_ID:-local}-${DASH_PORT}.proxy.runpod.net ==="
echo "============================================================================"

echo "=== [1/4] Installing lightweight data dependencies (tiktoken, datasets, huggingface_hub) ==="
pip install --break-system-packages -q tiktoken datasets huggingface_hub

echo "=== [2/4] Preparing 300M-token FineWeb-Edu uint16 shards (cached on /workspace) ==="
if [ ! -f "${SHARD_DIR}/manifest.json" ]; then
  python3 -u gpu/prep_fineweb_shards.py \
    --source fineweb-edu \
    --subset sample-10BT \
    --target-tokens 300000000 \
    --val-tokens 2000000 \
    --shard-size 50000000 \
    --out-dir "${SHARD_DIR}"
else
  echo "[SHARDS CACHED] Using existing ${SHARD_DIR}/manifest.json"
fi

echo "=== [3/4] Running 3-Way Iso-Parameter 50M Scaling Race (CytoCortex -> Transformer -> DeltaNet) ==="
for ARCH in cytocortex transformer deltanet; do
  RUN_DIR="${WORKDIR}/runs/${ARCH}_50m_ctx${SEQ_LEN}"
  echo ""
  echo ">>> STARTING ARM: ${ARCH} (50M @ ctx=${SEQ_LEN}, ${TARGET_TOKENS} tokens) <<<"
  python3 -u gpu/runpod_scale_trainer.py \
    --arch "${ARCH}" \
    --preset 50m \
    --shards-dir "${SHARD_DIR}" \
    --out-dir "${RUN_DIR}" \
    --run-name "${ARCH}_50m_ctx${SEQ_LEN}" \
    --seq-len "${SEQ_LEN}" \
    --global-batch-tokens "${GLOBAL_BATCH}" \
    --micro-batch 8 \
    --target-tokens "${TARGET_TOKENS}" \
    --lr 6e-4 \
    --warmup-steps 80 \
    --eval-every 50 \
    --val-batches 8 \
    --save-every-min 15 \
    --save-every-steps 200 \
    --max-hours 1.8 \
    --resume auto \
    --seed 42
done

echo ""
echo "=== [4/4] ALL 3 ARMS COMPLETE! Summary ==="
python3 - << 'PY'
import json
from pathlib import Path
rows = []
for arch in ["cytocortex", "transformer", "deltanet"]:
    p = Path(f"/workspace/runs/{arch}_50m_ctx2048/run_summary.json")
    if p.exists():
        rows.append(json.loads(p.read_text()))
print(json.dumps(rows, indent=2))
Path("/workspace/runs/phase1_50m_race_summary.json").write_text(json.dumps(rows, indent=2))
PY

if [ "${AUTO_STOP}" = "1" ] && [ -n "${RUNPOD_POD_ID:-}" ]; then
  echo "=== [AUTO-STOP] Stopping pod ${RUNPOD_POD_ID} cleanly to eliminate idle billing ==="
  sleep 5
  runpodctl stop pod "${RUNPOD_POD_ID}" || true
fi
