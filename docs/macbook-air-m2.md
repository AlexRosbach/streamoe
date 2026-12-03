# StreamOE on a MacBook Air M2

## Native app and model server

The SwiftUI app runs on Apple Silicon with macOS 13 or later. Build it on the target Mac with Xcode's Swift compiler. It uses macOS frameworks and calls a separately running StreamOE adapter. The app bundle is signed locally. The repository and app contain no model weights.

```sh
sh tools/mac/build.sh "$HOME/Applications/StreamOE.app"
open "$HOME/Applications/StreamOE.app"
```

In **Modellserver**, enter the OpenAI-compatible base URL, including `/v1`. The app reads the address of an existing `local.streamoe.openwebui` user LaunchAgent when available. Start and stop controls apply to that agent and its companion `local.streamoe.chat` on the same Mac. Closing the app leaves independently managed services available to other clients. Chats are held in memory. Starting a new chat creates a new cache key. The file picker inserts up to 1 MiB of UTF-8 text into the composer, where it can be inspected before sending. The token limit still applies. The app reserves 1,024 tokens for each response.

For a prepared Qwen3.6 model with a 3-bit expert pack, start the engine from `tools/chat`. Set `MODEL_DIR` to the prepared model directory. Use a second terminal at the repository root for the adapter. These commands bind to the local Mac. For an existing LAN deployment, retain the intended bind address in both service configurations.

```sh
STREAMMOE_LAYER_MAJOR_CHUNKS=12 cargo run --release --bin streammoe-chat -- --model "$MODEL_DIR" \
  --listen 127.0.0.1 --port 8077 --precision 3 --cap-gib 5 \
  --n-ctx 65536 --kv turbo4 --prefill-chunk 1024 --prefetch 2 \
  --no-vision --no-web-ui --residency-control
```

```sh
# Use the existing Python environment containing Jinja2.
STREAMOE_CONTEXT=65536 STREAMOE_ENGINE_TIMEOUT=1200 \
STREAMOE_TEMPLATE="$MODEL_DIR/mlx-4bit/chat_template.jinja" \
STREAMOE_ENGINE=http://127.0.0.1:8077/chat \
python3 tools/chat/openai_adapter.py
```

The adapter exposes `/v1/models`, `/v1/chat/completions`, and `/v1/streamoe/status`. The model identifier ending in `-4bit` is retained for existing clients. The status endpoint reports the active expert precision and actual engine configuration. The optional `--no-web-ui` disables the embedded HTML page. The model API and existing external chat clients continue to work.

The commands above reproduce the earlier 5 GiB reference. The deployed December 3 profile sets `--cap-gib 5.75` and the engine LaunchAgent's `ProcessType` to `Interactive`. Its other inference arguments match those shown. Keep the two-expert prefetch and four attention threads for the measured configuration.

Set `STREAMOE_MODEL_ALIASES` to a comma-separated list when existing clients need additional model names. Discovery lists each name and chat responses echo the requested name. The M2 cutover retained `talspulse-qwen36-35b-iq3` as an alias. Both model names route to the same StreamOE process with 3-bit experts. The engine and adapter bind to loopback. A subnet-restricted reverse proxy exposes discovery and chat to LAN clients.

For clients requesting `response_format` of `json_object` or `json_schema`, install `jsonschema` alongside Jinja2 in the adapter's Python environment. The tested versions are 4.26.0 and 3.1.6 respectively. The adapter instructs the model to produce JSON and validates its completed answer locally before delivering the content. Streaming structured content is buffered until validation completes. A schema mismatch returns an error. Ordinary text streams incrementally. External schema references are not retrieved.

For the local single-slot launch agent, enable `--residency-control` to show **Modell geladen lassen** in the Mac app's **Modellserver** view. The default keeps the model's working set and checkpoint ready under the configured engine budget. Routed experts still stream from SSD. With the switch off, the engine releases the working set ten minutes after the last completed chat or draft. Model discovery and status polling remain available during that interval and while unloaded. A chat from any client wakes the model. The client must send its conversation history again after unloading. The preference is stored atomically in the user's `Library/Application Support/StreamOE/residency` file and works while the app is closed. `--idle-seconds` changes the idle interval for tests.

The previous M2 profile used `--n-ctx 32768 --kv f16 --prefetch 6 --prefill-chunk 1024` and the default layer window. To return to it, restore those arguments, remove the layer-window override, set `STREAMOE_CONTEXT=32768` on the adapter and restart the two model services. Removing `--no-web-ui` also restores the optional native-engine web page.

## Reproducible workloads

The benchmark uses synthetic rows with one distinctive error code at one third of the input. The first question requests the code. A second question requests the worker name. A cold control sends that exact follow-up transcript with a fresh conversation key. The runner reports the returned text, first content latency, total latency, exact input and output token counts, reused tokens and server timings. Cold means **no reusable conversation checkpoint**. macOS and SSD caches were left in their normal state.

```sh
python3 tools/chat/bench_log_chat.py --rows 180 --cold-control --verify
python3 tools/chat/bench_log_chat.py --rows 3370 --verify
python3 tools/chat/bench_log_chat.py --rows 3370 --multi-marker --verify
python3 tools/chat/bench_log_chat.py --decode
```

Pass `--base http://HOST:8078/v1` when testing a LAN server. Temperature is zero. Retrieval requests allow 24 output tokens. The two writing prompts allow 48 output tokens. The benchmark includes neither private logs nor tools with side effects.

The multi-marker workload places separate incidents near 10%, 50% and 90% of the input. It checks all three codes in sequence and asks for the worker attached to the middle one. The following test uses the same Swift transport as the native app and checks that streamed text and usage arrive.

```sh
xcrun swiftc -parse-as-library tools/mac/ModelServer.swift tools/mac/CheckClient.swift -o /tmp/streamoe-client-check
/tmp/streamoe-client-check http://127.0.0.1:8078/v1
```

## Measurements on the 8 GB M2 Air

The test host was an Apple Silicon MacBook Air M2 with 8 GiB of unified memory, internal SSD and macOS 27.0. The StreamOE runs were text-only with one request slot, Qwen3.6-35B-A3B 3-bit experts and a 5 GiB engine budget. The experts came from the existing MLX 4-bit checkpoint at revision `38740b847e4cb78f352aba30aa41c76e08e6eb46`. The measurements below used the local OpenAI-compatible API on the Mac. Time to first text excludes role-only streaming events. Decode rates exclude input processing. The [per-request measurements](macbook-air-m2.csv) include token counts, elapsed times and hashes of the synthetic outputs. Empty I/O fields indicate that no corresponding engine counter was exported.

| Synthetic log, 3,370 rows | Input tokens | Reused tokens | First text | Total | Exact answer |
|---|---:|---:|---:|---:|---|
| Initial request | 60,690 | 0 | 802.315 s | 806.407 s | `CEDAR-47` |
| Follow-up | 60,717 | 60,608 | 9.600 s | 10.331 s | `import` |

This run used `--kv turbo4 --prefill-chunk 1024 --prefetch 2` and the default four-chunk layer window. It exercised more than the previous 32,768-token limit. The initial scan read 75.65 input tokens/s. Generation at that context was 1.22 tokens/s on the five-token answer. Near the end of the run the engine reported a peak process footprint of about 4.66 GiB. System memory-pressure samples were normal. The second answer is a different task on the same document. For a like-for-like comparison, the smaller benchmark below repeats the same follow-up with a fresh conversation key.

| Initial profile sweep, same inputs | Cold first text, 3,270 tokens | Warm follow-up / cold control, 3,297 tokens | Decode, 48 tokens | Expert reads per output token |
|---|---:|---:|---:|---:|
| Chunk 1,024 / prefetch 6 | 25.63 s | 7.46 / 26.16 s | 5.03 tok/s | 291.2 MiB |
| Chunk 2,048 / prefetch 6 | 24.83 s | 7.40 / 25.26 s | 5.06 tok/s | 288.7 MiB |
| Chunk 1,024 / prefetch 2 | 25.79 s | 7.48 / 26.08 s | 7.38 tok/s | 156.4 MiB |

This preliminary sweep used the fork's earlier 512-token checkpoint alignment. Each warm follow-up reused 3,072 tokens and returned the same answer as its uncached control. The tighter alignment in the release leaves a 32–95-token suffix before any newly appended messages. Decode and SSD read volume in this table refer to the first writing prompt in `--decode`, issued after the log workload. Expert reads are engine counters, not SSD writes or whole-device I/O. FP16 KV at 65,536 with this 1,024-token chunk requested 5.09 GiB with a checkpoint. The engine dropped the checkpoint to fit 5 GiB, so that configuration was excluded from the reuse comparison.

### SSD prefetch and long-input processing

#### Production service retest, 3 December 2026

Two fixed 48-token writing tasks were repeated on the 8 GB Air with a single slot and a 65,536-token context. Each run processed all 32 input tokens for the explanation or all 28 for the story. The generated text hashes matched the original reference for both tasks. Clock times below are measured by the streaming client. Output speed is reported by the engine.

| Service configuration | Explanation, output tokens/s | Story, output tokens/s |
| --- | ---: | ---: |
| Historical reference, 5 GiB (one run each) | 7.50 | 8.25 |
| Restored login service, 5 GiB (median of three each) | 4.97 | 5.23 |
| Interactive service, 5 GiB (median of two each) | 7.27 | 7.87 |
| Interactive service, 5.75 GiB (final check, median of three each) | **7.95** | **8.26** |

With the final profile, median first text / completion was **3.06 / 9.11 s** for the explanation and **2.77 / 8.58 s** for the story. The original measurements were 3.25 / 9.65 s and 2.85 / 8.67 s. One attention thread or three prefetched experts at 5 GiB did not improve both tasks. The intermediate profiles were selected using separate tuning runs. All final checks went through the subnet-restricted LAN endpoint. Five Talspulse/llama.cpp Metal configurations on this machine peaked at 2.63 tokens/s on the explanation. [Talspulse trial settings and timings](https://github.com/AlexRosbach/Talspulse/blob/67c31fe/docs/benchmarks.md#metal-profiles-compared-with-streamoe)

On a fresh 650-row log (11,743 input tokens), the final service recovered all three markers in order in 79.15 s. Its follow-up identified the correct worker, `queue`, in 10.27 s, reusing 11,648 input tokens. The sampled engine peak reported by the runtime was 5.36 GiB. During 89 system memory-pressure samples, macOS reported both normal and warning levels. Pressure was normal after the request. This retest exercised a partial window. The 60K-token results below used the earlier 5 GiB configuration.

#### Prefetch parameter sweep

The second sweep started a fresh engine for each row and ran the same two 48-token prompts at temperature zero. Both prompts produced identical text across all five settings. The last row repeats the first to show run-to-run variation. The two middle columns measure text generation after input processing.

| Experts read ahead | Chunks per layer window | Explanation, tok/s | Story, tok/s | Explanation, MiB read / output token |
|---:|---:|---:|---:|---:|
| 2 | 4 | 7.25 | 8.15 | 154.8 |
| 0 | 4 | 4.63 | 4.92 | 112.5 |
| 6 | 4 | 4.98 | 5.48 | 292.4 |
| **2** | **12** | **7.50** | **8.25** | **154.7** |
| 2 | 4 | 7.42 | 8.21 | 154.7 |

With no read-ahead, the explanation spent 85.4 ms per output token waiting for expert I/O. With six it spent 90.9 ms and read substantially more data. Two experts reduced the wait to 44.0–45.5 ms in the four-chunk control runs. This selection is specific to the tested M2, SSD, model and budget.

Larger layer windows let multiple input chunks use the same fetched experts. With a 650-row log (11,730 input tokens) and two experts read ahead, four chunks took 83.21 s to first text and 40.62 GiB of expert reads during input processing. Twelve chunks took 73.19 s and 19.35 GiB. Both returned the correct error code. The cached follow-up took 8.73–8.74 s to first text in both settings. The selected profile therefore uses `STREAMMOE_LAYER_MAJOR_CHUNKS=12`, `--prefill-chunk 1024` and `--prefetch 2`. To reproduce the input comparison, run the log benchmark with `--rows 650` after launching each profile. Record the engine's `io.prefill_disk_mib` from its request summary.

Earlier on this same Mac, a 224-token general writing prompt compared the production 32K/F16 StreamOE 3-bit configuration with the separate AiiStream 4-bit runtime. StreamOE returned first text at 4.50 s and finished at 58.47 s. AiiStream returned first text at 15.99 s and finished at 55.42 s. Both reached the same output cap. This was an end-to-end comparison of two deployments with different quantization, not a pure runtime comparison. The exact prompt was `Schreibe einen zusammenhaengenden deutschen Sachtext von mindestens 300 Woertern. Erklaere fuer Einsteiger, wie ein Kuehlschrank Waerme von innen nach aussen befoerdert. Beginne direkt mit der Erklaerung.`

### Final profile with three errors in a long log

With the selected twelve-chunk window, the model retrieved three error codes placed near the beginning, middle and end of 3,370 synthetic log rows. The worker responsible for the middle error was unique in the document. These were fresh requests against the installed launchd services.

| Request | Input tokens | Reused tokens | Output tokens | First text | Total | Exact answer |
|---|---:|---:|---:|---:|---:|---|
| Three codes in file order | 60,703 | 0 | 16 | 834.148 s | 852.081 s | `PINE-18,LIME-63,ELM-29` |
| Worker for the middle code | 60,744 | 60,608 | 1 | 11.827 s | 12.560 s | `queue` |

The first request processed 72.79 input tokens/s and generated 0.89 output tokens/s at this context length. Reuse left 136 input tokens to process on the follow-up. The four-chunk long run above used a different prompt and answer, so these two long runs cannot establish which window is faster at 60K. The direct window comparison used the same 11,730-token input. Both long tests measure exact retrieval from synthetic logs. They do not measure error diagnosis on production logs.

### CPU, GPU and internal SSD during a request

These are device-wide measurements on the same 8 GB M2 Air with its 256 GB internal SSD, on AC power with Low Power Mode off. The twelve-chunk profile was running. The monitor sampled about once per second and excluded intervals crossing the first text event. CPU is the fraction of total capacity across eight cores from Mach host CPU ticks. GPU activity is the Apple GPU driver's `Device Utilization %`. Read bandwidth is the rate of change of `Bytes (Read)` on the physical Apple SSD's `IOBlockStorageDriver`, in decimal GB/s.

| Phase | Samples | Mean system CPU | Mean GPU | Mean SSD reads | Peak sampled SSD reads |
|---|---:|---:|---:|---:|---:|
| Before the request | 5 | 3.7% | 1.2% | 0.006 GB/s | 0.013 GB/s |
| Process a cold 7,230-token log | 47 | 10.5% | 91.7% | 0.415 GB/s | 1.315 GB/s |
| Generate 160 tokens from a short prompt | 31 | 29.1% | 75.2% | 0.780 GB/s | 0.916 GB/s |

Use the first request of `bench_log_chat.py --rows 400 --verify` to reproduce the log workload. First text arrived after 47.78 s and the answer was `CEDAR-47`. The output workload used the prompt `Explain how a refrigerator works in at least 250 words. Begin with the explanation.` at temperature zero with a 160-token output cap. It generated 5.18 tokens/s. During generation the model process used an average of 1.46 cores, equivalent to 18.3% of all eight cores. The engine measured 45.5 ms waiting for expert reads in 191.8 ms of forward time per token. These two workloads each ran once.

For a read-only reference, four passes over the first 4 GiB of an existing local model shard used Darwin `F_NOCACHE` and 4 MiB reads. One reader reached 1.11 and 1.26 GB/s. Four concurrent readers on separate contiguous ranges reached 1.42 and 1.33 GB/s. This measures file throughput on this installation under these test conditions. Physical traffic during inference includes other processes. The GPU activity counter does not measure arithmetic throughput or memory-bandwidth saturation.

In the earlier 60,703-token three-error run, the engine recorded 43.5 s of expert staging during 833.6 s of prompt processing. A sample during the separate 60,690-token run found the engine waiting for a Metal command buffer in batched full attention. That build used CPU attention for compressed Turbo4 during generation. During prompt processing it expanded the attended prefix into temporary buffers for each chunk. The cost of the conversion alone was not measured.

### Turbo4 optimizations and model residency

The [full-attention path](../crates/streammoe/src/riir/attn/full_attn_forward.rs) now reconstructs the prefix once when processing adjacent chunks of one layer in a layer-major window. Later chunks expand only their newly appended rows. Each new layer or window starts with a fresh reconstruction. For a first window of twelve 1,024-token chunks this reduces the rows expanded per full-attention layer from 79,872 to 12,288.

For Qwen3.6-35B-A3B with Turbo4, the [Metal decode path](../crates/streammoe/src/riir/attn/turbo4_decode.rs) starts at 1,024 occupied tokens where the prefill scratch is available. It reads packed keys and values directly, computes partial attention over 64-row tiles, and merges their softmax-weighted outputs. The two passes reuse buffers included in the existing memory budget. Short histories retain the CPU path. Set `STREAMMOE_DECODE_SDPA=cpu` to diagnose the decode change independently.

The before/after workload placed three error codes in 650 synthetic rows, asked for the middle worker, and requested a 48-token explanation. All three returned texts matched between builds. The tests used the same M2, expert pack, 65,536-token window, 5 GiB budget, prefetch and layer settings. Timing figures below are individual runs.

| 650 rows | Prior build | Optimized, isolated service | Optimized, installed service |
|---|---:|---:|---:|
| 11,743 input tokens, first text | 78.224 s | 73.505 s | 82.934 s |
| Three codes in order, total | 82.669 s | 76.884 s | 87.425 s |
| Worker lookup after checkpoint reuse, total | 10.901 s | 10.430 s | 10.398 s |
| 48-token explanation at 11,820 input tokens, generation | 3.75 tok/s | 5.26 tok/s | 3.88 tok/s |
| Same explanation, total including prompt processing | 21.681 s | 17.839 s | 20.885 s |

| 3,370 rows, same three markers | Prior build | Optimized build |
|---|---:|---:|
| 60,703 input tokens, first text | 834.148 s | 887.165 s |
| All three codes, generation over 16 tokens | 0.89 tok/s | 2.63 tok/s |
| All three codes, total | 852.081 s | 893.250 s |
| Correct worker, total with 60,608 cached tokens | 12.560 s | 11.814 s |
| 48-token explanation at 60,780 input tokens | — | 2.91 tok/s |

The measured first pass at 60K was 53 seconds slower, despite the reduction in repeated cache expansion. These timings include the full model and were taken in separate runs. They establish faster generation in the paired examples. They do not establish a general first-turn speedup. The engine reported a 4.65 GiB process footprint near the end of the optimized first pass.

An isolated prefill test compared the existing direct-device Metal kernels on a synthetic 1,024-token query block with 16 query heads, two KV heads and 256 coordinates per head. The median time over three dispatches for the ordinary and two-head grouped variants was 197 / 222 ms at 12,288 KV rows, 620 / 603 ms at 32,768 and 1,173 / 1,121 ms at 60,416. A grouped dispatch at 60,416 also took 1,253 ms. In a separate trial at 12,288 rows the staging variants took 1,328–1,496 ms. The installed profile keeps the ordinary direct-device kernel. These are isolated dispatch timings, and the grouped variant's modest gains at the two longer lengths have not been validated in an end-to-end run.

Reproduce the two log sizes with `python3 tools/chat/bench_log_chat.py --rows 650 --multi-marker --explain-worker --verify` and `--rows 3370`. The Metal numerical check compares every output coordinate against CPU attention with gated queries at 64, 65, 512, 1,024, 1,093 and 4,096 stored rows. The absolute tolerance is 0.00003. Median times for one full-attention layer (seven warm repetitions) were 0.493 ms on four CPU threads versus 0.648 ms on Metal at 512 rows, 0.955 versus 0.816 ms at 1,024, and 3.033 versus 1.293 ms at 4,096. This informed the 1,024-row cutoff. The full-model prefill regression also compared logits and serialized state bit for bit with complete prefix reconstruction across windows, decode and reset.

The model-residency test used a four-second idle interval. On unload the engine process's resident set fell from 3,765 MiB to 275 MiB. Status requests kept the engine unloaded. The first chat request then reloaded the model and correctly returned `42`. Re-enabling residency proactively loaded the engine and kept it ready beyond the idle interval. Production uses 600 seconds with **Modell geladen lassen** enabled.

The managed single-slot server answers `/info` on its HTTP listener during long turns. Its memory reading comes from the one-second sampler. The token position reflects the last completed operation. The regression test holds a chat request on the model worker and verifies a simultaneous status request over a separate TCP connection.

The packed Turbo4 decode kernels and the residency controls are fork additions under PolyForm Noncommercial 1.0.0. Attribution for the inherited engine and Metal code is described below.

## Reusing context

For ordinary API chat, send the complete message history and a random, private `prompt_cache_key` for the lifetime of one conversation. The Mac app does this automatically. The single-slot engine retains one checkpoint. A changed token prefix, a different key or an intervening conversation can cause a cache miss. The server verifies exact token IDs before restoring state. A hit is reported as `usage.prompt_tokens_details.cached_tokens`. Total prompt tokens still include those cached tokens for context budgeting. Tool clients that return the adapter-issued call ID also retain their existing continuation behavior.

The 65,536-token setting covers both input and reserved output. Tool descriptions, chat templates and prior replies count as input. For clients that set their own context window or timeout, configure those independently. The 1,200-second adapter read timeout allows slow first turns on this SSD-backed configuration.

On the installed Mac, reserving 8,000 output tokens against a 60,690-token prompt returned HTTP 400. A synthetic function-call test requested `lookup_event` with integer ID 23 and returned the fixture code `ORCHID-81` in the follow-up. The restored-state regression also checked a changed prompt, a different session and equality with a fresh greedy answer. The native Swift transport returned `42` and streamed usage for the arithmetic smoke test.

## Licenses

The upstream [NOTICE](../NOTICE) defines the historical boundary at commit `7d73350`. The inherited MIT portions, including `crates/streammoe-metal`, keep their notices. The current combined engine and the additions in this fork are subject to the terms described in [LICENSE.md](../LICENSE.md), [LICENSE-MIT](../LICENSE-MIT) and the [Metal notices](../crates/streammoe-metal/NOTICE). The native app bundles these notices and license texts. Commercial use of the combined upstream tree requires separate licensing from the upstream author. The Qwen model and its MLX checkpoint are separate downloads with Apache-2.0 listed on their model cards. [Qwen model card](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) · [MLX checkpoint](https://huggingface.co/mlx-community/Qwen3.6-35B-A3B-4bit)
