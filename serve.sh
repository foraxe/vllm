#!/usr/bin/env bash
# Run from the patched vLLM checkout. Select separate devices in each terminal.
set -euo pipefail
export VLLM_NO_USAGE_STATS=1 VLLM_DO_NOT_TRACK=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_HOST_IP=127.0.0.1
export VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1 OMP_NUM_THREADS=3
common=(serve Qwen/Qwen3-0.6B --host 127.0.0.1 --async-scheduling
        --max-model-len 4096 --no-enable-prefix-caching --attention-backend FLASH_ATTN)
case "${1:-}" in
  d)
    export VLLM_NIXL_SIDE_CHANNEL_PORT=6000
    exec .venv/bin/vllm "${common[@]}" --port 8200 --max-num-seqs 96 \
      --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer"}'
    ;;
  base|candidate)
    export VLLM_NIXL_SIDE_CHANNEL_PORT=5559
    extra=()
    if [[ "$1" == candidate ]]; then
      extra=(--scheduler-cls vllm.v1.core.sched.slot_aware_prefill.SlotAwarePrefillScheduler)
    fi
    exec .venv/bin/vllm "${common[@]}" --port 8100 --distributed-executor-backend mp \
      --max-num-seqs 16 --max-num-active-seqs 8 --max-num-batched-tokens 8192 \
      --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer"}' "${extra[@]}"
    ;;
  *) echo "usage: bash serve.sh d|base|candidate" >&2; exit 2;;
esac
