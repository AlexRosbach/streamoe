# Qwen3.5 / Qwen3.6 MoE tools

Converter for the `qwen3_5_moe` family: Qwen3.5-397B-A17B
(`model-qwen3-5-a17b`) and Qwen3.6-35B-A3B (`model-qwen3-6-35b-a3b`).
This family's layers are the engine's original code path in
`crates/streammoe/src/riir/`, so the scripts stay where they are and
`convert.sh` runs them in order.

| Step | Script | Output |
| --- | --- | --- |
| Download | `hf download <repo>` | `mlx-4bit/` |
| Non-expert weights | `scripts/extract_weights.py` | `artifacts/model_weights.{bin,json}` |
| Vocabulary | `scripts/export_vocab.py` | `artifacts/vocab.bin` |
| Expert offsets | `tools/gen_expert_index.py` | `expert_index.json` |
| Expert repack | `scripts/repack_experts.py` | `root/packed_experts/layer_XX.bin` |

After activating the Python environment, run the command for your model
from the repository root.

**Qwen3.5-397B-A17B** needs 209 GiB for the download and 208 GiB for the
converted weights.

```bash
tools/model_layer/qwen3_5_moe/convert.sh mlx-community/Qwen3.5-397B-A17B-4bit \
    "/Volumes/External NVMe M2 PCIe 4.0/models/qwen3-5-397b-a17b"
```

**Qwen3.6-35B-A3B** needs 19 GiB each for the download and converted weights.

```bash
tools/model_layer/qwen3_5_moe/convert.sh mlx-community/Qwen3.6-35B-A3B-4bit "$HOME/models/qwen3-6-35b-a3b"
```

Disk usage peaks while both the download and converted weights are present.
After the desired exports finish, you can delete the downloaded
`*.safetensors` shards. Keep `mlx-4bit/tokenizer.json` for chat.
`--no-download` uses an existing complete MLX download.
The [35B quick start](../../../README.md#try-it-yourself) installs the
Python dependencies and the Hugging Face CLI in a local virtual environment.
