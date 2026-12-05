# Native Qwen4 on the Mac

StreamOE builds a separate Rust executable for each model geometry. The
`qwen4` chat feature uses the Metal QSA, gated DeltaNet, hyper-connection
and MoE implementation in the StreamOE engine. It serves the release
Qwen4-35B-A3B as `qwen4-35b-a3b-3bit`.

Select the ID in the Mac app's Chat model menu or send it to the existing
OpenAI-compatible `/v1/chat/completions` endpoint. `GET /v1/models` lists the
available IDs and their configured context lengths. The adapter serializes
requests, renders Qwen4's text/tool template with reasoning off, and selects
the native executable between turns. The old process replaces its image
before the new model opens. Switching models drops the previous in-memory
prompt cache. Clients should send the conversation history on each request.
The installed launch agent starts the original Qwen3.6 model after login.

## Prepare weights

Use the Python environment already used for StreamOE conversion (Python 3.9+
and NumPy). The converter streams the seven pinned MLX safetensors shards,
checks SHA-256, splits the fused hyper-connection projections and re-encodes
the expert weights at 3 bits with groups of 64. Resident projections use the
MLX checkpoint's 4-bit values. The BF16 router is converted to 8 bits. A
completed shard is checkpointed so an interrupted download can be retried.

The PLE table uses the second shard of the previously verified GGUF release.
Place that shard on the model volume. The native pack hard-links it and reads
only the required rows with StreamOE's n-gram reader. The executable decodes
IQ4_NL rows in Rust. This shares 10.73 GiB of data with an existing GGUF
installation. Allow at least 16 GiB more for native weights and additional
space for macOS swap and the build.

```sh
model="$HOME/models/qwen4-35b-a3b-native"
ple="$HOME/models/qwen4-35b-a3b-iq3/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf"
python3 tools/model_layer/qwen4_35b/convert.py --out "$model" --ple-gguf "$ple"
```

## Build and enable an installed service

Run these commands from the fork root on Apple Silicon. The installer targets
the user's existing loopback StreamOE launch agents and Python environment.
It preserves their bind address, existing aliases, queue preferences and
original Qwen3.6 arguments. It waits for idle connections, saves the previous
plists and checks discovery and model readiness after reloading the agents.

```sh
bin="$HOME/.local/share/streamoe/native-build"
mkdir -p "$bin"
for entry in a3b qwen4; do
  cargo build --manifest-path tools/chat/Cargo.toml --release --no-default-features --features "$entry" || exit 1
  cp tools/chat/target/release/streammoe-chat "$bin/streamoe-$entry" || exit 1
done
python3 tools/mac/install_qwen4.py --bin-dir "$bin" --model "$model"
sh tools/mac/build.sh "$PWD/StreamOE.app"
```

The app build command takes a new destination. Close the previous app and
replace its bundle with the new one. The installed model services operate
independently of the app. For long requests, set the LAN reverse proxy and
the calling client's timeouts to accommodate prompt processing.

## MacBook Air M2 measurements

The 8 GB Mac used a 5.75 GiB engine cap, a 65,536-token window, F32 KV,
256-token prefill chunks and two expert-prefetch workers for Qwen4.
StreamOE reported 4.95 GiB immediately after loading. Both native models
use the same single inference slot. The Qwen3.6 profile uses Turbo4 KV.

| Test | Native Qwen4 result |
| --- | --- |
| Mac app's Swift streaming client | Correct answer `42`, 37 total tokens |
| Short refrigerator explanation, 48 generated tokens | First text in 4.00 s, 27.90 s total, 2.01 generated tokens/s |
| Automatic function selection and tool result over the LAN | 43.45 s for both turns. Correct function, batch argument, call ID and fresh receipt. The final answer wrapped the receipt in JSON. |
| Three markers in 90 synthetic log lines | All three in order, 422 input tokens, 18.44 s total |
| Three markers in 1,000 synthetic log lines over the LAN | All three in order, 4,062 input tokens, first text in 38.26 s, 47.89 s total |
| Three markers in 16,350 synthetic log lines | All three in order, 65,462 input tokens, zero cached, first text in 14 min 36.65 s, 14 min 47.48 s total |

These are individual measurements. The same 48-token prompt ran at
7.57 tokens/s on native Qwen3.6 and 3.32 tokens/s on the separate Qwen4
llama.cpp build. Both use different quantization or cache layouts.
The [earlier report](qwen4-macbook-air-m2.md) describes those settings.
For a reproducible native run, use `tools/chat/bench_qwen_upgrade.py` with
the native API model ID and `--case short`, `--case tool` or `--case log`.
All prompts contain synthetic data.

The long-log test used the same native binary and adapter on an isolated
loopback port after the regular service released its memory. It processed
74.69 input tokens/s and peaked at 5.30 GiB. The same log took 14 min 11 s
on native Qwen3.6 and 22 min 12 s on the separate Qwen4 runtime. After the
test, a Windows client selected each native model through the LAN endpoint
and verified its answer. The original keep-loaded preference was restored.
[Machine-readable native benchmark results](native-qwen4-m2-results.json)

## Sources

- [Published Qwen4-35B-A3B model (Apache-2.0)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Pinned MLX weights and chat template (Apache-2.0)](https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit/tree/8f55c0174eea7d6ee46ccaefdc1b59b219800209)
- [Pinned GGUF PLE shard (Apache-2.0)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ3_XXS)
- [GGML IQ4_NL reference and MIT notice](../tools/chat/patches/LICENSE-llama.cpp)
- [StreamOE license and attribution](../NOTICE)
- [Earlier comparison with a separate llama.cpp process](qwen4-macbook-air-m2.md)
