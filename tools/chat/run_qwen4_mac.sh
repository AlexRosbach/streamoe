#!/bin/sh
# Run the optional Qwen4 comparison server in the foreground on this Mac.
set -eu
root="$HOME/.local/share/qwen4-m2"
runtime="${QWEN4_LLAMA_SERVER:-$root/engine/llama-b13007/llama-server}"
expert_cache=768
ubatch=512
if [ -x "$root/ssd-build/bin/llama-server" ]; then
    runtime="${QWEN4_LLAMA_SERVER:-$root/ssd-build/bin/llama-server}"
fi
if [ "$runtime" = "$root/ssd-build/bin/llama-server" ]; then
    expert_cache=1024
    ubatch=1024
fi
export LLAMA_MAC_SSD_EXPERTS="${LLAMA_MAC_SSD_EXPERTS:-1}"
model="$HOME/models/qwen4-35b-a3b-iq3/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
if [ ! -x "$runtime" ] || [ ! -f "$model" ]; then
    echo "Run setup_qwen4_mac.py before starting the server." >&2
    exit 1
fi
exec "$runtime" --model "$model" --alias qwen4-35b-a3b-iq3 \
    --host 127.0.0.1 --port "${QWEN4_PORT:-18084}" --offline --no-webui \
    --parallel 1 --ctx-size "${QWEN4_CONTEXT:-65536}" --no-context-shift --timeout 5400 \
    --load-mode mmap --lazy-mode on --no-repack --no-warmup \
    --gpu-layers all --cpu-moe --moe-cache-mib "${QWEN4_EXPERT_CACHE_MIB:-$expert_cache}" \
    --override-tensor 'per_layer_token_embd=CPU' --fit off \
    --batch-size 1024 --ubatch-size "${QWEN4_UBATCH:-$ubatch}" --threads 4 \
    --cache-type-k q8_0 --cache-type-v q8_0 \
    --cache-ram 0 --ctx-checkpoints 0 --jinja --reasoning off \
    --chat-template-kwargs '{"reasoning_effort":"off"}' \
    "$@"
