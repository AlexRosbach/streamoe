"""Prepare Qwen4 for the native StreamOE engine on a space-constrained Mac.

Stream one pinned MLX shard at a time into native weights and packed 3-bit
experts. The installed IQ4_NL embedding shard supplies the sparse PLE rows.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import urllib.request

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tools/model_layer/qwen3_8_flash_next"))
sys.path.insert(0, str(REPO / "tools"))
import convert as preview
import ngram_layout
import schema
from requant_experts import bf16_to_f32, f32_to_bf16
from pack_experts import pack_weights

MODEL = "mlx-community/Qwen4-35B-A3B-4bit"
REV = "8f55c0174eea7d6ee46ccaefdc1b59b219800209"
HUB = f"https://huggingface.co/{MODEL}/resolve/{REV}/"
GGUF_SHA = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"
ROWS = 160003584
MULTIPLIERS = [23703573157769, 20109073645365, 8052911324071]
SAMPLES = 2048 * 512
W = SAMPLES * 3 // 8
S = SAMPLES // 64 * 2
BLOCK = W + 2*S
STRIDE = 3*BLOCK
TILE = 2 << 20


def small_file(name, entry):
    with urllib.request.urlopen(HUB + name, timeout=90) as response:
        buf = response.read(entry["size"] + 1)
    if "lfs" in entry:
        valid = hashlib.sha256(buf).hexdigest() == entry["lfs"]["sha256"]
    else:
        valid = hashlib.sha1(f"blob {len(buf)}\0".encode() + buf).hexdigest() == entry["blobId"]
    if not valid or len(buf) != entry["size"]:
        raise ValueError(f"{name}: digest mismatch")
    return buf


class Shard:
    def __init__(self, response):
        self.response = response
        self.digest = hashlib.sha256()

    def read(self, n):
        data = self.response.read(n)
        if len(data) != n:
            raise EOFError(f"incomplete safetensors input ({len(data)} of {n} bytes)")
        self.digest.update(data)
        return data

    def copy(self, n, dst=None):
        while n:
            buf = self.read(min(n, TILE))
            if dst is not None:
                dst.write(buf)
            n -= len(buf)


class Weights:
    def __init__(self, root, cfg):
        self.root = root
        self.art = root / "artifacts"
        self.experts = root / "root-3bit/packed_experts"
        self.art.mkdir(exist_ok=True, parents=True)
        self.experts.mkdir(exist_ok=True, parents=True)
        for i in range(40):
            cfg["quantization"][f"language_model.model.layers.{i}.mlp.gate"] = {"bits": 8, "group_size": 64}
        self.plan = preview.Plan(cfg, 0)
        self.entries = {preview.strip(k): v for k, v in self.plan.resident.items()}
        self.weights = self.art / "model_weights.bin"
        with self.weights.open("ab") as f:
            f.truncate(self.plan.weights_size)

    def consume(self, src, head, name, dst):
        shape = head["shape"]
        start, end = head["data_offsets"]
        n = end-start
        if ".ngram_embedding." in name or name.startswith(("model.vision_tower.", "model.mtp.", "mtp.")):
            src.copy(n)
            return
        if ".switch_mlp." in name:
            layer = int(name.split(".")[2])
            projection, component = name.rsplit(".", 2)[1:]
            index = ["gate_proj", "up_proj", "down_proj"].index(projection)
            width = {"weight": SAMPLES//2, "scales": S, "biases": S}[component]
            offset = {"weight": 0, "scales": W, "biases": W+S}[component]
            if n != width*256 or shape[0] != 256:
                raise ValueError(f"unrecognized expert shape for {name}")
            path = self.experts / f"layer_{layer:02}.bin"
            with path.open("r+b" if path.exists() else "w+b") as f:
                f.truncate(256*STRIDE)
                for e in range(256):
                    raw = src.read(width)
                    if component == "weight":
                        # Map the source affine levels 0..15 onto 0..7.
                        v = np.frombuffer(raw, np.uint8)
                        lo = ((v & 15)*7+7)//15
                        hi = ((v >> 4)*7+7)//15
                        raw = pack_weights((lo | hi << 4).reshape(1,-1)).tobytes()
                    elif component == "scales":
                        raw = f32_to_bf16(bf16_to_f32(np.frombuffer(raw,"<u2"))*(15/7)).tobytes()
                    f.seek(e*STRIDE + index*BLOCK + offset)
                    f.write(raw)
            return
        entry = self.entries[name]
        dst.seek(entry["offset"])
        if name.endswith(".mlp.gate.weight"):
            if head["dtype"] != "BF16" or shape != [256,2048]:
                raise ValueError(f"unrecognized router {head}")
            vals = bf16_to_f32(np.frombuffer(src.read(n), "<u2")).reshape(-1,64)
            bias = f32_to_bf16(vals.min(axis=1))
            scale = f32_to_bf16((vals.max(axis=1)-vals.min(axis=1))/255)
            steps = bf16_to_f32(scale)
            q = np.clip(np.rint((vals-bf16_to_f32(bias)[:,None])/np.where(steps==0,1,steps)[:,None]),0,255)
            for suffix, data in [("weight",q.astype(np.uint8)),("scales",scale),("biases",bias)]:
                part = self.entries[name.rsplit(".",1)[0]+"."+suffix]
                dst.seek(part["offset"])
                dst.write(data.tobytes())
        elif ".input_mix_weight_down." in name and shape[0] == 260:
            inject = self.entries[name.replace("input_mix_weight_down","block_inject_weight")]
            if n != entry["size"] + inject["size"]:
                raise ValueError(f"invalid fused HC tensor {name}")
            src.copy(entry["size"], dst)
            dst.seek(inject["offset"])
            src.copy(inject["size"], dst)
        elif name.endswith(".linear_attn.A_log"):
            dst.write(bf16_to_f32(np.frombuffer(src.read(n),"<u2")).tobytes())
        elif name.endswith((".hc_norm.weight",".q_norm.weight",".k_norm.weight",".q_layernorm.weight",
                            ".k_layernorm.weight",".norm_key.weight",".norm_query.weight",".norm_conv.weight")):
            # MLX folded gamma to 1+w. StreamOE applies the +1 in its kernels.
            dst.write(f32_to_bf16(bf16_to_f32(np.frombuffer(src.read(n),"<u2"))-1).tobytes())
        else:
            if head["dtype"] != entry["source_dtype"] or shape != entry["shape"] or n != entry["size"]:
                raise ValueError(f"{name}: unexpected source shape or dtype: {head}")
            src.copy(n, dst)

    def shard(self, name, entry):
        with urllib.request.urlopen(HUB+name+"?download=true",timeout=120) as response, self.weights.open("r+b") as dst:
            src = Shard(response)
            hlen, = struct.unpack("<Q",src.read(8))
            if hlen > 4 << 20:
                raise ValueError("invalid safetensors header")
            tensors = json.loads(src.read(hlen))
            tensors.pop("__metadata__",None)
            pos = 0
            for key, t in sorted(tensors.items(),key=lambda item:item[1]["data_offsets"][0]):
                a,b = t["data_offsets"]
                if a != pos or b < a or b > entry["size"]:
                    raise ValueError(f"invalid tensor offsets for {key}")
                self.consume(src,t,key,dst)
                pos = b
            if 8+hlen+pos != entry["size"] or src.digest.hexdigest() != entry["lfs"]["sha256"]:
                raise ValueError(f"{name}: input failed SHA-256 verification")

    def finish(self, cfg, gguf, entries):
        sizes, offsets, _, rows = schema.ngram_vocab(self.plan.tc, 0)
        if rows != ROWS or gguf.stat().st_size != 192 + rows*72:
            raise ValueError("unexpected GGUF table dimensions")
        header = bytearray(ngram_layout.mfng_header(rows,128,64,3,MULTIPLIERS,sizes,offsets))
        header[:4] = b"MFNQ"
        struct.pack_into("<Q",header,1136,192)
        root = self.experts.parent
        link = root / "ngram.iq4nl.gguf"
        if link.exists() and not link.samefile(gguf):
            raise ValueError("embedding shard link refers to different weights")
        if not link.exists() or link.is_symlink():
            tmp = root / ".ngram-hardlink"
            tmp.unlink(missing_ok=True)
            os.link(gguf, tmp)
            tmp.replace(link)
        for layer in range(40):
            if (self.experts/f"layer_{layer:02}.bin").stat().st_size != STRIDE*256:
                raise ValueError(f"Incomplete expert pack for layer {layer}")
        (root/"ngram.mfng").write_bytes(header)
        (self.experts/"layout.json").write_text(json.dumps(dict(expert_size=STRIDE, expert_stride=STRIDE,
            bits=3, group_size=64, num_layers=40, num_experts=256)))
        with self.weights.open("r+b") as dst:
            for tail, vals in [("layer_multipliers",MULTIPLIERS),("ngram_heads_offsets",offsets),("ngram_heads_vocab_sizes",sizes)]:
                meta = self.entries["model.layers.1.ple.ple_embedding."+tail]
                dst.seek(meta["offset"])
                dst.write(np.asarray(vals, "<i8").tobytes())
        for name in ("tokenizer.json","chat_template.jinja"):
            (self.root/name).write_bytes(small_file(name,entries[name]))
        subprocess.run([sys.executable,str(REPO/"scripts/export_vocab.py"),str(self.root/"tokenizer.json"),
                        str(self.art/"vocab.bin")],check=True)
        meta = preview.manifest_config(cfg,self.plan)
        meta["model_type"] = "qwen4_moe"
        tensors = {k:{x:y for x,y in v.items() if x!="source_dtype"} for k,v in self.entries.items()}
        tmp = self.art/"model_weights.json.tmp"
        tmp.write_text(json.dumps(dict(config=meta, tensors=tensors, num_tensors=len(tensors), model=MODEL)))
        tmp.replace(self.art/"model_weights.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--ple-gguf",type=Path,required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()) and not (a.out / ".qwen4-convert.lock").is_file():
        raise SystemExit("Use an empty output directory or an existing native Qwen4 conversion.")
    with (a.out/".qwen4-convert.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        done = a.out/"verified-shards.json"
        checked = json.loads(done.read_text()) if done.exists() else []
        allocated = sum(f.stat().st_blocks * 512 for f in a.out.rglob("*") if f.is_file() and not f.is_symlink() and f.name != "ngram.iq4nl.gguf")
        if shutil.disk_usage(a.out).free + allocated < (16 << 30):
            raise SystemExit("The native 3-bit pack needs at least 16 GiB of free space.")
        with a.ple_gguf.open("rb") as f:
            digest = hashlib.sha256()
            for buf in iter(lambda: f.read(4 << 20), b""):
                digest.update(buf)
            if digest.hexdigest() != GGUF_SHA:
                raise ValueError("Incorrect PLE GGUF SHA-256")
        api=f"https://huggingface.co/api/models/{MODEL}/revision/{REV}?blobs=true"
        with urllib.request.urlopen(api,timeout=60) as r:
            entries={e["rfilename"]:e for e in json.load(r)["siblings"]}
        cfg=json.loads(small_file("config.json",entries["config.json"]))
        weights=Weights(a.out,cfg)
        for n in range(1,8):
            name=f"model-{n:05}-of-00007.safetensors"
            if name in checked:
                continue
            print("Converting",name,flush=True)
            weights.shard(name,entries[name])
            checked.append(name)
            temp = done.with_suffix(".tmp")
            temp.write_text(json.dumps(checked))
            temp.replace(done)
            print("Verified",name,flush=True)
        weights.finish(cfg,a.ple_gguf,entries)


if __name__=="__main__":
    main()
