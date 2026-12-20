#!/usr/bin/env bash
# mi250-opt — Turnkey Wave 16.5 Builder & Launcher for 4x AMD Instinct MI250 (8x gfx90a)
# Serves 748B DeepSeek-V4.1-Flash (552B MXFP4 MoE + 196B Engram + ViT) @ 400W/card
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

# Load user .env if present
if [[ -f "$ROOT_DIR/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT_DIR/.env"
  set +a
fi

VLLM_IMAGE="${VLLM_IMAGE:-rocm-vllm-aiter-gfx90a:latest}"
MODEL_DIR="${MODEL_DIR:-/data/models/DeepSeek-V4.1-Flash}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-dsv41}"
CONTAINER_NAME="${CONTAINER_NAME:-mi250-dsv41-w165}"
HOST="${DSV41_HOST:-127.0.0.1}"
PORT="${DSV41_PORT:-18141}"
SITE_PACKAGES="${VLLM_SITE_PACKAGES:-/usr/local/lib/python3.12/dist-packages}"
BUILD_OPT="$ROOT_DIR/build/opt_v5"
OVERLAYS="$ROOT_DIR/overlays"
PATCHES="$ROOT_DIR/kernels/vllm_patches"

usage() {
  cat <<'EOF'
mi250-opt — Wave 16.5 Bare-Metal CDNA2 (4x MI250) Turnkey CLI

Usage: ./mi250-opt.sh <command>

Commands:
  check         Verify Docker, /dev/kfd, 8x MI250 GCDs, NUMA nodes, image, and MODEL_DIR
  host-tune     Apply host tuning (sudo): DPM high, 400W PPT cap, THP within_size, performance governor
  build         Compile all 22 HIP/C .so libraries + 36 Level-3 AMDGCN .hsaco kernels into ./build/opt_v5/
  serve         Launch the full Wave 16.5 vLLM server (1M context, ViT DP8, 128 GiB CPU KV, VGPR-Markov)
  status        Check container health & /v1/models endpoint
  logs          Follow container logs (docker logs -f)
  stop          Stop and remove the running container
  bench         Run quick single-stream & throughput sanity benchmark against the live server
  afterburner   Run the quiet 36-50% PWM fan & V/F thermal daemon (sudo, foreground)

Quickstart:
  1. cp .env.example .env && $EDITOR .env   # set MODEL_DIR and VLLM_IMAGE
  2. ./mi250-opt.sh check
  3. sudo ./mi250-opt.sh host-tune          # optional but strongly recommended
  4. ./mi250-opt.sh build                   # builds 22 .so + 36 .hsaco inside the vLLM image
  5. ./mi250-opt.sh serve                   # starts Wave 16.5 on http://127.0.0.1:18141
EOF
}

detect_nonempty_numa_mems() {
  local mems=()
  for node_dir in /sys/devices/system/node/node[0-9]*; do
    [[ -f "$node_dir/meminfo" ]] || continue
    local kb
    kb=$(awk '/MemTotal:/ {print $4}' "$node_dir/meminfo" 2>/dev/null || echo 0)
    if (( kb > 1048576 )); then
      mems+=("${node_dir##*node}")
    fi
  done
  if (( ${#mems[@]} > 0 )); then
    (IFS=,; echo "${mems[*]}")
  fi
}

cmd_check() {
  echo "=== [mi250-opt] Host & Environment Check ==="
  local ok=1
  if command -v docker >/dev/null 2>&1; then
    echo "  [OK]   docker ($(docker --version | cut -d' ' -f3 | tr -d ','))"
  else
    echo "  [MISS] docker"; ok=0
  fi
  if [[ -e /dev/kfd ]]; then
    echo "  [OK]   /dev/kfd"
  else
    echo "  [MISS] /dev/kfd (ROCm KFD driver not loaded?)"; ok=0
  fi

  local gcds=0
  for minor in {128..135}; do
    if [[ -e "/dev/dri/renderD$minor" ]]; then gcds=$((gcds + 1)); fi
  done
  echo "  [GPU]  Found $gcds / 8 /dev/dri/renderD128..135 devices"
  (( gcds == 8 )) || { echo "  [WARN] Expected 8 MI250 GCDs (4 cards)"; }

  local numa
  numa="$(detect_nonempty_numa_mems || true)"
  echo "  [NUMA] Populated memory nodes: ${numa:-auto}"

  if docker image inspect "$VLLM_IMAGE" >/dev/null 2>&1; then
    echo "  [OK]   Docker image: $VLLM_IMAGE"
  else
    echo "  [MISS] Docker image not found locally: $VLLM_IMAGE (set VLLM_IMAGE in .env)"; ok=0
  fi

  if [[ -d "$MODEL_DIR" ]]; then
    echo "  [OK]   MODEL_DIR: $MODEL_DIR"
  else
    echo "  [MISS] MODEL_DIR not found: $MODEL_DIR (set MODEL_DIR in .env)"; ok=0
  fi

  local so_cnt=0 hs_cnt=0
  [[ -d "$BUILD_OPT" ]] && so_cnt=$(find "$BUILD_OPT" -maxdepth 1 -name '*.so' | wc -l)
  [[ -d "$BUILD_OPT/hsaco" ]] && hs_cnt=$(find "$BUILD_OPT/hsaco" -maxdepth 1 -name '*.hsaco' | wc -l)
  echo "  [KERN] Built artifacts in ./build/opt_v5: ${so_cnt} .so, ${hs_cnt} .hsaco"
  [ "$ok" -eq 1 ] || { echo "Resolve [MISS] items above before serving."; exit 1; }
}

cmd_host_tune() {
  exec bash "$ROOT_DIR/host/configure_mi250_host.sh"
}

cmd_build() {
  mkdir -p "$BUILD_OPT/hsaco"
  echo "=== [mi250-opt] Compiling 22 HIP/C .so + 36 Level-3 AMDGCN .hsaco inside $VLLM_IMAGE ==="
  docker run --rm --entrypoint bash \
    --mount "type=bind,src=$ROOT_DIR,dst=/src" \
    "$VLLM_IMAGE" \
    /src/kernels/build_all.sh /src/build/opt_v5
  echo "[DONE] Artifacts ready in $BUILD_OPT"
}

cmd_serve() {
  if [[ ! -f "$BUILD_OPT/libmarkov_prob_v16.so" || ! -d "$BUILD_OPT/hsaco" ]]; then
    echo "Kernels not built yet — running ./mi250-opt.sh build first..."
    cmd_build
  fi
  if [[ ! -d "$MODEL_DIR" ]]; then
    echo "ERROR: MODEL_DIR '$MODEL_DIR' does not exist. Copy .env.example to .env and set MODEL_DIR." >&2
    exit 1
  fi
  if command -v ss >/dev/null 2>&1 && [[ -n "$(ss -Hlt "sport = :$PORT")" ]]; then
    echo "ERROR: Port $PORT is already in use." >&2
    exit 1
  fi
  if docker inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
    docker rm -f "$CONTAINER_NAME" >/dev/null
  fi

  mkdir -p "$ROOT_DIR/cache/triton" "$ROOT_DIR/runtime/profiles"
  local sk_cfg="$ROOT_DIR/runtime/sliding_k_cfg.json"
  if [[ ! -f "$sk_cfg" && -f "$OVERLAYS/sliding_k_cfg.json" ]]; then
    cp "$OVERLAYS/sliding_k_cfg.json" "$sk_cfg"
  fi

  local devices=() uuids=()
  for minor in {128..135}; do
    local card="/dev/dri/renderD$minor"
    if [[ ! -e "$card" ]]; then
      echo "ERROR: Missing $card (4x MI250 = 8 GCDs required)." >&2; exit 1
    fi
    local used
    used=$(cat "/sys/class/drm/renderD$minor/device/mem_info_vram_used")
    if (( used > 134217728 )); then
      echo "ERROR: $card is occupied ($used bytes VRAM used)." >&2; exit 1
    fi
    devices+=(--device "$card")
    local props uid
    props=$(grep -l "^drm_render_minor $minor$" /sys/class/kfd/kfd/topology/nodes/*/properties)
    uid=$(awk '$1 == "unique_id" {print $2}' "$props")
    uuids+=("$(printf 'GPU-%016x' "$uid")")
  done
  local visible
  visible=$(IFS=,; echo "${uuids[*]}")

  local numa_flags=()
  local numa_mems="${DSV41_CPUSET_MEMS:-$(detect_nonempty_numa_mems || true)}"
  if [[ -n "$numa_mems" ]]; then
    numa_flags+=(--cpuset-mems "$numa_mems")
  fi

  local mounts=(
    --mount "type=bind,src=$PATCHES/platforms_rocm.py,dst=$SITE_PACKAGES/vllm/platforms/rocm.py,readonly"
    --mount "type=bind,src=$PATCHES/quantization_mxfp4.py,dst=$SITE_PACKAGES/vllm/model_executor/layers/quantization/mxfp4.py,readonly"
    --mount "type=bind,src=$PATCHES/pa_mqa_logits.py,dst=$SITE_PACKAGES/aiter/ops/triton/_triton_kernels/attention/pa_mqa_logits.py,readonly"
    --mount "type=bind,src=$OVERLAYS/overlays5/amd_rocm.py,dst=$SITE_PACKAGES/vllm/models/deepseek_v41/amd/rocm.py,readonly"
    --mount "type=bind,src=$OVERLAYS/sparse_attn_indexer.py,dst=$SITE_PACKAGES/vllm/model_executor/layers/sparse_attn_indexer.py,readonly"
    --mount "type=bind,src=$OVERLAYS/overlays/rocm_aiter_mla_sparse.py,dst=$SITE_PACKAGES/vllm/v1/attention/ops/rocm_aiter_mla_sparse.py,readonly"
    --mount "type=bind,src=$OVERLAYS/overlays6/mhc.py,dst=$SITE_PACKAGES/vllm/model_executor/layers/mhc.py,readonly"
    --mount "type=bind,src=$OVERLAYS/overlays6/mhc_tilelang.py,dst=$SITE_PACKAGES/vllm/model_executor/kernels/mhc/tilelang.py,readonly"
    --mount "type=bind,src=$OVERLAYS/dsv41_moe_fused.py,dst=$SITE_PACKAGES/vllm/model_executor/layers/dsv41_moe_fused.py,readonly"
    --mount "type=bind,src=$OVERLAYS/emulation_mxfp8.py,dst=$SITE_PACKAGES/vllm/model_executor/kernels/linear/mxfp8/emulation.py,readonly"
    --mount "type=bind,src=$OVERLAYS/gate_linear.py,dst=$SITE_PACKAGES/vllm/model_executor/layers/fused_moe/router/gate_linear.py,readonly"
    --mount "type=bind,src=$OVERLAYS/draft_lm_head.py,dst=$SITE_PACKAGES/vllm/models/deepseek_v41/amd/ops/draft_lm_head.py,readonly"
    --mount "type=bind,src=$OVERLAYS/engram.py,dst=$SITE_PACKAGES/vllm/models/deepseek_v41/common/engram.py,readonly"
    --mount "type=bind,src=$OVERLAYS/amd_engram.py,dst=$SITE_PACKAGES/vllm/models/deepseek_v41/amd/engram.py,readonly"
    --mount "type=bind,src=$OVERLAYS/cuda_communicator.py,dst=$SITE_PACKAGES/vllm/distributed/device_communicators/cuda_communicator.py,readonly"
    --mount "type=bind,src=$OVERLAYS/amd_mhc.py,dst=$SITE_PACKAGES/vllm/models/deepseek_v41/amd/mhc.py,readonly"
    --mount "type=bind,src=$OVERLAYS/amd_model.py,dst=$SITE_PACKAGES/vllm/models/deepseek_v41/amd/model.py,readonly"
    --mount "type=bind,src=$OVERLAYS/dspark.py,dst=$SITE_PACKAGES/vllm/models/deepseek_v41/amd/dspark.py,readonly"
    --mount "type=bind,src=$OVERLAYS/ops/swa_decode_meta.py,dst=$SITE_PACKAGES/vllm/models/deepseek_v41/amd/ops/swa_decode_meta.py,readonly"
    --mount "type=bind,src=$OVERLAYS/ops/topk_pack.py,dst=$SITE_PACKAGES/vllm/models/deepseek_v41/amd/ops/topk_pack.py,readonly"
    --mount "type=bind,src=$OVERLAYS/ops/fused_markov.py,dst=$SITE_PACKAGES/vllm/models/deepseek_v41/amd/ops/fused_markov.py,readonly"
    --mount "type=bind,src=$OVERLAYS/fused_topk_bias_router.py,dst=$SITE_PACKAGES/vllm/model_executor/layers/fused_moe/router/fused_topk_bias_router.py,readonly"
    --mount "type=bind,src=$OVERLAYS/moe_runner.py,dst=$SITE_PACKAGES/vllm/model_executor/layers/fused_moe/runner/moe_runner.py,readonly"
    --mount "type=bind,src=$OVERLAYS/model_runner.py,dst=$SITE_PACKAGES/vllm/v1/worker/gpu/model_runner.py,readonly"
    --mount "type=bind,src=$OVERLAYS/scheduler.py,dst=$SITE_PACKAGES/vllm/v1/core/sched/scheduler.py,readonly"
    --mount "type=bind,src=$OVERLAYS/dspark_speculator.py,dst=$SITE_PACKAGES/vllm/v1/worker/gpu/spec_decode/dspark/speculator.py,readonly"
    --mount "type=bind,src=$OVERLAYS/indexer.py,dst=$SITE_PACKAGES/vllm/v1/attention/backends/mla/indexer.py,readonly"
    --mount "type=bind,src=$OVERLAYS/vision.py,dst=$SITE_PACKAGES/vllm/models/deepseek_v4/common/vision.py,readonly"
    --mount "type=bind,src=$OVERLAYS/offloading_config.py,dst=$SITE_PACKAGES/vllm/distributed/kv_transfer/kv_connector/v1/offloading/config.py,readonly"
  )

  local sliding_k="${VLLM_DSV41_SLIDING_K:-1}"
  local spec_tokens="${DSV41_SPEC_TOKENS:-10}"
  local draft_sample="${DSV41_DRAFT_SAMPLE_METHOD:-probabilistic}"
  local reject_sample="${DSV41_REJECTION_SAMPLE_METHOD:-block}"
  local mm_cg="${DSV41_CUDAGRAPH_MM_ENCODER:-true}"
  local mm_tp="${DSV41_MM_ENCODER_TP_MODE:-data}"
  local enc_budgets="${DSV41_ENCODER_CG_BUDGETS:-[256,512,1024,2048,4096]}"
  local cpu_offload_gb="${DSV41_CPU_OFFLOAD_GB:-128}"
  local cpu_offload_bytes=$((cpu_offload_gb * 1073741824))
  local shm_size="${DSV41_SHM_SIZE:-$((cpu_offload_gb + 16))g}"
  local eviction_policy="${DSV41_CPU_OFFLOAD_POLICY:-arc}"
  local pin_shm="${DSV41_CPU_OFFLOAD_PIN_SHM:-false}"
  local bounce_mb="${DSV41_CPU_OFFLOAD_BOUNCE_MB:-32}"
  local num_bounce_bufs="${DSV41_CPU_OFFLOAD_BOUNCE_BUFS:-4}"

  local spec_config capture kv_transfer_config
  spec_config=$(printf '{"method":"dspark","num_speculative_tokens":%d,"draft_sample_method":"%s","rejection_sample_method":"%s","enable_adaptive_verification":false}' "$spec_tokens" "$draft_sample" "$reject_sample")
  capture=$(printf '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_mm_encoder":%s,"encoder_cudagraph_token_budgets":%s,"decode_cudagraph_capture_request_sizes":%s,"max_decode_cudagraph_capture_tokens":%d}' "$mm_cg" "$enc_budgets" "${DSV41_GRAPH_REQUESTS:-[1,2,4,8,16]}" "${DSV41_MAX_DEC_GRAPH_TOKENS:-132}")
  kv_transfer_config=$(printf '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"ROCmSharedCPUOffloadingSpec","spec_module_path":"rocm_cpu_offload","cpu_bytes_to_use":%d,"eviction_policy":"%s","pin_shm":%s,"bounce_mb":%d,"num_bounce_bufs":%d}}' "$cpu_offload_bytes" "$eviction_policy" "$pin_shm" "$bounce_mb" "$num_bounce_bufs")

  local cid
  cid=$(docker run --detach --init --name "$CONTAINER_NAME" \
    --network host --shm-size "$shm_size" --ulimit memlock=-1 \
    "${numa_flags[@]}" --device /dev/kfd "${devices[@]}" \
    -e ROCR_VISIBLE_DEVICES="$visible" -e HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 -e VLLM_HOST_IP=127.0.0.1 \
    -e HSA_ENABLE_IPC_MODE_LEGACY=0 -e GLOO_SOCKET_IFNAME=lo -e NCCL_SOCKET_IFNAME=lo -e NCCL_IB_DISABLE=1 -e NCCL_MIN_NCHANNELS="${NCCL_MIN_NCHANNELS:-24}" \
    -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e VLLM_ENGINE_READY_TIMEOUT_S=1800 \
    -e VLLM_KV_CACHE_LAYOUT=BLHNC \
    -e VLLM_ROCM_USE_AITER=1 -e VLLM_ROCM_USE_AITER_MHA=1 -e VLLM_ROCM_USE_AITER_LINEAR=1 \
    -e VLLM_ROCM_USE_AITER_RMSNORM=0 -e VLLM_DSV41_FUSED_MOE=1 -e VLLM_DSV41_DET_MHC=li \
    -e VLLM_DSV41_HIP_MOE=1 -e VLLM_DSV41_ASM_MOE=1 -e VLLM_DSV41_HIP_MXFP8=1 \
    -e VLLM_DSV41_XGMI_AR=1 -e VLLM_DSV41_DUALLINK_AR=1 \
    -e VLLM_DSV41_XGMI_AR_SO=/experiment/opt_v5/libxgmi_ar_v5.so \
    -e VLLM_DSV41_HIP_IDX=1 -e VLLM_DSV41_HIP_PREFILL_ATTN=1 -e VLLM_DSV41_HIP_DECODE_ATTN=1 \
    -e VLLM_DSV41_FAST_MHC=1 -e VLLM_DSV41_FUSE_SEAM_NORM=1 -e VLLM_DSV41_MHC_OVERLAP=1 \
    -e VLLM_DSV41_FAST_ROUTER=1 -e VLLM_DSV41_SHARD_MARKOV=1 -e VLLM_DSV41_HIP_BF16_MM=1 \
    -e VLLM_DSV41_XGMI_PAIR_PREFILL=1 -e VLLM_DSV41_XGMI_AR_U4=1 \
    -e VLLM_DSV41_HIP_PREFILL_16H_SO=/experiment/opt_v5/libhip_sparse_attn_prefill_16h_v4.so \
    -e VLLM_DSV41_HIP_MOE_SO=/experiment/opt_v5/libhip_moe_etp8_v6.so \
    -e VLLM_DSV41_SHARD_VERIFY=1 -e VLLM_DSV41_FUSED_ROUTER_TOPK=1 -e VLLM_DSV41_HIP_QROPE_KV=1 \
    -e VLLM_DSV41_HIP_TOPK=1 -e VLLM_DSV41_HIP_TOPK90A=1 -e VLLM_DSV41_FUSE_MOE_SHARED_ADD=1 \
    -e VLLM_DSV41_ASM_DEC_MOE=1 -e VLLM_DSV41_ASM_BF16=1 -e VLLM_DSV41_FUSED_AR_MHC=1 \
    -e VLLM_DSV41_XGMI_AG=1 -e VLLM_DSV41_HIP_IDX_DEC=1 -e VLLM_DSV41_TP8_PREFILL_ROUTER=1 \
    -e VLLM_DSV41_HIP_MHC_PRENORM_V5=1 -e VLLM_DSV41_HIP_DECODE_ATTN_V4=1 -e VLLM_DSV41_MARKOV_PERSIST=1 \
    -e VLLM_DSV41_DECODE_SINGLE_STREAM="${VLLM_DSV41_DECODE_SINGLE_STREAM:-0}" \
    -e VLLM_DSV41_SLIDING_K="$sliding_k" -e VLLM_DSV41_DSPARK_MASK_MODE=1 \
    -e VLLM_DSV41_SLIDING_K_CFG=/experiment/runtime/sliding_k_cfg.json \
    -e VLLM_DSV41_SLIDING_K_STATS=/tmp/sliding_k_stats.json \
    -e VLLM_DSV41_ENGRAM_SHARD_GATE=1 -e VLLM_DSV41_ENGRAM_BG_DIV=4 \
    -e VLLM_DSV41_HIP_PREFILL_PAGED=1 -e VLLM_DSV41_HIP_CAND_IDX=1 \
    -e VLLM_DSV41_HIP_CP_GATHER="${VLLM_DSV41_HIP_CP_GATHER:-1}" \
    -e VLLM_DSV41_HIP_PAGED_CAND_PF="${VLLM_DSV41_HIP_PAGED_CAND_PF:-1}" \
    -e VLLM_DSV41_TP8_DEC_IDX="${VLLM_DSV41_TP8_DEC_IDX:-auto}" \
    -e VLLM_DSV41_HIP_VIT="${VLLM_DSV41_HIP_VIT:-1}" \
    -e VLLM_DSV41_HIP_VIT_SO=/experiment/opt_v5/libhip_vit_v14.so \
    -e VLLM_DSV41_SHM_SCATTER_SO=/experiment/opt_v5/libshm_scatter.so \
    -e VLLM_DSV41_MARKOV_PROB_V16="${VLLM_DSV41_MARKOV_PROB_V16:-1}" \
    -e VLLM_DSV41_MARKOV_PROB_V16_SO=/experiment/opt_v5/libmarkov_prob_v16.so \
    -e AMDGCN_ANALYZE_SMALL_TENSOR_RANGE=1 \
    -e OMP_NUM_THREADS=2 -e TRITON_CACHE_DIR=/triton-cache \
    -e PYTHONPATH=/experiment/overlays:/experiment/opt_v5 -e DSV41_PORT="$PORT" \
    --mount "type=bind,src=$BUILD_OPT,dst=/experiment/opt_v5,readonly" \
    --mount "type=bind,src=$OVERLAYS,dst=/experiment/overlays,readonly" \
    --mount "type=bind,src=$ROOT_DIR/runtime,dst=/experiment/runtime" \
    --mount "type=bind,src=$ROOT_DIR/cache/triton,dst=/triton-cache" \
    --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" "${mounts[@]}" \
    --entrypoint vllm "$VLLM_IMAGE" serve /model --served-model-name "$SERVED_MODEL_NAME" --host "$HOST" --port "$PORT" \
    --tokenizer-mode deepseek_v41 --dtype bfloat16 --quantization fp8 \
    --mm-encoder-tp-mode "$mm_tp" \
    --tensor-parallel-size 8 --pipeline-parallel-size 1 --distributed-executor-backend mp \
    --enable-batch-sharded-sampling \
    --engram-config '{"cpu_offload":true}' --attention-backend ROCM_FLASHMLA_SPARSE_DSV41 \
    --max-model-len "${DSV41_MAX_MODEL_LEN:-1048576}" --max-num-seqs "${DSV41_MAX_NUM_SEQS:-16}" --max-num-batched-tokens "${DSV41_MAX_BATCHED_TOKENS:-16384}" \
    --gpu-memory-utilization 0.94 --kv-cache-memory-bytes "${DSV41_KV_CACHE_BYTES:-6442450944}" \
    --enable-prefix-caching --disable-log-requests \
    --enable-auto-tool-choice --tool-call-parser "${DSV41_TOOL_PARSER:-deepseek_v41}" \
    --reasoning-parser "${DSV41_REASONING_PARSER:-deepseek_v41}" \
    --kv-transfer-config "$kv_transfer_config" \
    --compilation-config "$capture" \
    --speculative-config "$spec_config")

  echo "[OK] Launched $CONTAINER_NAME (${cid:0:12}) -> http://$HOST:$PORT/v1"
  echo "     Wave 16.5 active: 36 .hsaco + 22 .so | 1M ctx | ViT DP8 | ${cpu_offload_gb} GiB /dev/shm ARC | VGPR-Markov"
  echo "     Watch startup: ./mi250-opt.sh logs"
}

cmd_status() {
  docker ps --filter "name=^/${CONTAINER_NAME}$" --format "table {{.Names}}\t{{.Status}}\t{{.Image}}"
  if curl -fsS "http://$HOST:$PORT/health" >/dev/null 2>&1; then
    echo "[HEALTH] http://$HOST:$PORT/health -> 200 OK"
    curl -fsS "http://$HOST:$PORT/v1/models" | head -c 300; echo ""
  else
    echo "[HEALTH] Server not ready yet on http://$HOST:$PORT (check ./mi250-opt.sh logs)"
  fi
}

cmd_logs() {
  exec docker logs -f --tail 100 "$CONTAINER_NAME"
}

cmd_stop() {
  docker rm -f "$CONTAINER_NAME" 2>/dev/null || echo "Container $CONTAINER_NAME is not running."
}

cmd_bench() {
  DSV41_PORT="$PORT" exec python3 "$ROOT_DIR/benchmarks/bench.py" "$@"
}

cmd_afterburner() {
  exec python3 "$ROOT_DIR/host/mi250_afterburner.py" "$@"
}

case "${1:-help}" in
  check)       shift; cmd_check "$@" ;;
  host-tune)   shift; cmd_host_tune "$@" ;;
  build)       shift; cmd_build "$@" ;;
  serve)       shift; cmd_serve "$@" ;;
  status)      shift; cmd_status "$@" ;;
  logs)        shift; cmd_logs "$@" ;;
  stop)        shift; cmd_stop "$@" ;;
  bench)       shift; cmd_bench "$@" ;;
  afterburner) shift; cmd_afterburner "$@" ;;
  -h|--help|help) usage ;;
  *) echo "Unknown command: $1"; usage; exit 1 ;;
esac
