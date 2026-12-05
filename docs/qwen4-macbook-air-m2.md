# Qwen4 on the 8 GB MacBook Air M2

The comparison uses Qwen4-35B-A3B with IQ3_XXS weights and a separate
llama.cpp server. The published Qwen4 model has 40 decoder layers, 256 experts
per layer and an additional n-gram embedding table. The Qwen3.8 converter in
this fork targets the 48-layer preview architecture. The Qwen4 server uses
the upstream Qwen4 loader, chat template and tool parser.

The original StreamOE schema check against the published MLX text checkpoint
found incompatible tensor names and packing. In particular its expected
`block_inject_weight` and `ngram_embedding.shards.*` names are absent.
The GGUF route reads the released tensors without converting them to the
preview layout. The IQ3 files include 13.63 GiB of routed experts and a
10.73 GiB n-gram table.

## Reproduce the installation

On an Apple Silicon Mac, run from the root of this repository:

```sh
python3 tools/chat/setup_qwen4_mac.py
python3 tools/chat/start_qwen4_mac.py
```

The installer verifies SHA-256 and length before activating each download.
The two GGUF files occupy 28,735,222,048 bytes together (26.76 GiB). Allow
additional disk space for macOS and swap. Downloads resume from partial files.
The runtime and its license live in `~/.local/share/qwen4-m2/engine/`.
Weights live in `~/models/qwen4-35b-a3b-iq3/`.

The launcher binds to `127.0.0.1:18084`. Clients use the base URL
`http://127.0.0.1:18084/v1` and model ID `qwen4-35b-a3b-iq3`.
On a Mac already serving StreamOE, the managed launcher temporarily enables
idle unloading and waits for the existing idle interval to expire. A new
StreamOE request takes priority and ends the comparison session. Ctrl+C
also ends the session. Both paths restore the previous keep-loaded setting
if the owner has not changed it. On a standalone Mac the launcher starts
the server immediately.

The Qwen4 server uses a single text slot, maps
routed expert weights from the GGUF, caches frequently used experts in Metal
memory and reads n-gram rows on demand from the SSD. macOS manages file-backed
pages. The expert-cache setting limits that cache alone. StreamOE's hard
memory cap applies to its own engine.

## Reproduce the requests

```sh
base=http://127.0.0.1:18084/v1
model=qwen4-35b-a3b-iq3
for test in short tool log; do
  python3 tools/chat/bench_qwen_upgrade.py --base "$base" --model "$model" --case "$test" --timeout 5400
done
```

The default window is 65,536 tokens. Set `QWEN4_CONTEXT` before launch to
choose a smaller window. Run the same benchmark script with the reference
URL and model ID to compare both servers. The short case requests up to 48
output tokens. The tool case checks an automatic structured function call
and sends its newly generated receipt back to the model. The log case
requires all three error codes in order, at 10%, 50% and 90% through a
synthetic service log. The program records the input hash, server token
counts, time to first visible text, total time and answer correctness.
The prompt hash lets you compare the same bytes across different tokenizers.
Both tokenizers counted 65,439 tokens in the raw log message. Each chat
template adds its own tokens. The tool report distinguishes a successful
round trip from an exact, receipt-only final answer.

## MacBook Air M2 measurements

The reference was the running Qwen3.6 StreamOE server with packed 3-bit
experts, a 5.75 GiB engine cap, Turbo4 KV storage and 65,536 tokens of
context. Its LAN-compatible model ID still ends in `4bit`. These are single
observations on the dedicated Mac. Part of the Qwen4 weight download overlapped
the reference measurements.

| Qwen3.6 reference | First visible text | Complete | Check |
| --- | ---: | ---: | --- |
| Short explanation | 5.41 s | 11.75 s | 48 output tokens, 7.57 generated tokens/s |
| Automatic tool call and result | — | 26.06 s | Correct function, arguments and fresh receipt |
| 65,451-token log | 846.22 s | 850.70 s | All three codes in order, zero cached input tokens |

| Qwen4 profile | Short request, first / complete | Decode | Tool round trip | 4,062-token log, complete |
| --- | ---: | ---: | ---: | ---: |
| Published llama.cpp, 768 MiB cache, 512-token microbatch | 15.82 / 53.12 s | 1.26 tok/s | 83.58 s | 191.91 s |
| Local build, 1,024 MiB cache, 1,024-token microbatch, SSD reader off | 15.20 / 49.32 s | 1.38 tok/s | — | — |
| Identical local build and settings, SSD reader on | 15.57 / 29.73 s | 3.32 tok/s | 50.58 s | 117.91 s |

All three profiles used Q8_0 KV. Both local short runs returned exactly the
same text. The reader registered 120 expert tensors and completed 5,335
fills totalling 6,969.88 MiB. Decode was 2.41× faster in the single comparison,
with the control run first. Time to first visible text was similar.

Both Qwen4 tool runs selected `lookup_batch`, supplied the correct batch ID
and returned the fresh receipt with an extra sentence and Markdown. Both short
log tests returned all three codes in the requested order. The selected
profile took 112.22 s to first text on this log with zero cached input tokens.

A fourth profile with a 2,048 MiB expert cache, Q4_0 KV and a 1,024-token
microbatch reached the health check. Inference failed with a Metal
out-of-memory error (`kIOGPUCommandBufferCallbackErrorOutOfMemory`).

### Near-full context and deployment decision

| Same synthetic log, 16,350 rows | Prompt tokens (cached) | Prefill | First visible text | Complete |
| --- | ---: | ---: | ---: | ---: |
| Qwen3.6 with StreamOE | 65,451 (0) | 77.38 tok/s | 14 min 6 s | 14 min 11 s |
| Qwen4 with the direct SSD reader | 65,462 (0) | 49.34 tok/s | 22 min 7 s | 22 min 12 s |

Both returned `PINE-18, LIME-63, ELM-29` in order and finished with `stop`.
Qwen4 exceeded the existing LAN adapter's 20-minute engine timeout before
its first token. The production endpoint therefore continues to serve Qwen3.6.
A LAN chat and the restored keep-loaded state were verified after the test.
Qwen4 remains installed for on-demand comparisons on loopback.

The [raw results](qwen4-m2-results.json) retain the original server timings,
token counts, replies and prompt hashes. The earlier release-binary tool
test marked extra text around a correct receipt as `ok: false`. The current
test reports the correct tool round trip and exact output formatting separately.

## Reproduce the SSD read experiment

The optional patch targets llama.cpp commit
`8f50b1db9a53059029f35bb6ae0084c01cee7b0b`. When a single decoding
token misses the Metal expert cache, it can read the missing slices in four
parallel lanes through separate no-cache file handles, then upload them to
Metal. Prompt batches use the usual llama.cpp path. Unmapped tensors and
failed reads fall back to the existing loader. The stock release works
without building this experiment.

With the fork and the reviewed llama.cpp source in separate directories and
CMake available, build from the llama.cpp checkout:

```sh
fork=/absolute/path/to/streamoe
test "$(git rev-parse HEAD)" = 8f50b1db9a53059029f35bb6ae0084c01cee7b0b || exit 1
git apply --check "$fork/tools/chat/patches/llama-b13007-macos-ssd.patch"
git apply "$fork/tools/chat/patches/llama-b13007-macos-ssd.patch"
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF
cmake --build build --config Release --target llama-server -j 4
export QWEN4_LLAMA_SERVER="$PWD/build/bin/llama-server"
export QWEN4_EXPERT_CACHE_MIB=1024 QWEN4_UBATCH=1024
export LLAMA_MAC_SSD_EXPERTS=1
python3 "$fork/tools/chat/start_qwen4_mac.py"
```

Set `LLAMA_MAC_SSD_EXPERTS=0` for the control run on the identical binary.
The experimental process reports the number of registered expert tensors
on load, then the number of expert fills and transferred bytes on shutdown.
The upstream source context in the patch carries the [llama.cpp MIT
notice](../tools/chat/patches/LICENSE-llama.cpp).

On the test Mac the optional build lives in
`~/.local/share/qwen4-m2/ssd-build/bin/`. The installed launcher selects it
when present. A standalone release installation uses the pinned official binary.

## Components and licenses

The installer fetches the macOS ARM64 archive published by the llama.cpp
maintainers. Build b13007 points to verified commit
`8f50b1db9a53059029f35bb6ae0084c01cee7b0b` and contains the merged
Qwen4 loader. It runs locally with network model fetching disabled. The model
download consists solely of the two pinned GGUF data files. The repository
contains neither external binaries nor model weights.

- [llama.cpp release and archive digest (MIT)](https://github.com/ggml-org/llama.cpp/releases/tag/b13007)
- [Upstream Qwen4 implementation and parser changes](https://github.com/ggml-org/llama.cpp/pull/33626)
- [llama.cpp expert-cache behavior](https://github.com/ggml-org/llama.cpp/blob/b13007/docs/moe-cache.md)
- [Official Qwen4 model card (Apache-2.0)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Unsloth GGUF files at the tested revision (Apache-2.0)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ3_XXS)
- [StreamOE fork license and attribution](../NOTICE)
