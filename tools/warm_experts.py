"""Copy the most-read experts to a faster disk: the engine's warm tier.

The engine reads experts the RAM hot tier misses from
<root>/packed_experts/layer_NN.bin. With a fast dir (chat `--fast-dir`,
OpenConfig::fast_experts_dir) it first looks in
<fast>/warm_experts/: one file of single experts plus an index, built
here from a disk-read profile (chat `--save-disk-profile`, or
Ctx::save_disk_read_profile). Experts are ranked by how often they were
read from disk, so the budget goes to what the hot tier did not catch.

  plan    coverage per budget, per expert vs whole layers
  build   copy the top experts within a budget, then verify
  verify  compare every copied expert with the original, check free
          space, time reads from the copy

  python3 tools/warm_experts.py plan  --profile p.mfhp --experts ROOT
  python3 tools/warm_experts.py build --profile p.mfhp --experts ROOT \\
      --fast FAST --budget-gib 20
  python3 tools/warm_experts.py verify --experts ROOT --fast FAST

ROOT is the model's expert root (e.g. .../qwen3-next-80b-a3b/root-3bit),
FAST the matching copy root (e.g. ~/models-fast/qwen3-next-80b-a3b/root-3bit;
chat `--fast-dir ~/models-fast/qwen3-next-80b-a3b` picks the precision's
subdirectory). `--all` copies every expert, read or not (a whole model
on the fast disk). Reads and writes bypass the page cache (F_NOCACHE),
so the copy does not take the shared host's memory.

The index is written last, after the data is synced: a build that stops
early leaves no index, and the engine ignores the directory.
"""
import argparse
import fcntl
import json
import os
import shutil
import struct
import sys
import time

GIB = 1 << 30
MIB = 1 << 20
F_NOCACHE = 48  # <sys/fcntl.h>
ALIGN = 16384  # slot alignment: the page size, so reads stay aligned
PROFILE_MAGIC = b"MFHP"
INDEX_VERSION = 1
WARM_DIR = "warm_experts"
INDEX_FILE = "index.json"
DATA_FILE = "experts.bin"


def open_nocache(path, flags=os.O_RDONLY, mode=0o644):
    fd = os.open(path, flags, mode)
    fcntl.fcntl(fd, F_NOCACHE, 1)
    return fd


def read_profile(path):
    """(num_layers, num_experts, counts) from an engine profile file."""
    with open(path, "rb") as f:
        b = f.read()
    if len(b) < 12 or b[:4] != PROFILE_MAGIC:
        sys.exit(f"{path}: not a profile file")
    layers, experts = struct.unpack_from("<II", b, 4)
    n = layers * experts
    if len(b) != 12 + 4 * n:
        sys.exit(f"{path}: truncated profile")
    return layers, experts, list(struct.unpack_from(f"<{n}I", b, 12))


def sum_profiles(paths):
    shape, total = None, None
    for p in paths:
        l, e, c = read_profile(p)
        if shape is None:
            shape, total = (l, e), c
        elif shape != (l, e):
            sys.exit(f"{p}: shape {l}x{e}, others {shape[0]}x{shape[1]}")
        else:
            total = [a + b for a, b in zip(total, c)]
    return shape[0], shape[1], total


def expert_geometry(root, num_layers, num_experts):
    """(expert_size, stride, layer_bytes) the way the engine decides
    them: a padded stride declared in layout.json when the file is
    exactly num_experts strides long, else file length / num_experts."""
    sub = os.path.join(root, "packed_experts")
    declared = None
    lp = os.path.join(sub, "layout.json")
    if os.path.exists(lp):
        with open(lp) as f:
            v = json.load(f)
        if v.get("expert_stride", 0) > v.get("expert_size", 0) > 0:
            declared = (v["expert_size"], v["expert_stride"])
    layer_bytes, geo = [], None
    for l in range(num_layers):
        p = os.path.join(sub, f"layer_{l:02d}.bin")
        n = os.path.getsize(p) if os.path.exists(p) else None
        layer_bytes.append(n)
        if n is None:
            continue
        if declared and n == num_experts * declared[1]:
            g = declared
        elif n % num_experts == 0:
            g = (n // num_experts, n // num_experts)
        else:
            sys.exit(f"{p}: {n} bytes is not {num_experts} experts")
        if geo is None:
            geo = g
        elif g != geo:
            sys.exit(f"{p}: expert size/stride {g}, layer 0.. use {geo} (mixed directory?)")
    if geo is None:
        sys.exit(f"no layer files under {sub}")
    return geo[0], geo[1], layer_bytes


def slot_stride(expert_size):
    return (expert_size + ALIGN - 1) // ALIGN * ALIGN


def rank(counts, num_experts, include_unread):
    """Expert ids (layer * num_experts + expert), most read first."""
    ids = [i for i, c in enumerate(counts) if c > 0 or include_unread]
    ids.sort(key=lambda i: (-counts[i], i))
    return ids


def coverage(counts, num_layers, num_experts, expert_bytes, budget):
    """Share of disk reads a budget covers: (per expert, whole layers)."""
    total = sum(counts) or 1
    k = int(budget // expert_bytes)
    per_expert = sum(sorted(counts, reverse=True)[:k]) / total
    per_layer_sums = sorted(
        (sum(counts[l * num_experts:(l + 1) * num_experts]) for l in range(num_layers)), reverse=True)
    n_layers = int(budget // (expert_bytes * num_experts))
    return per_expert, sum(per_layer_sums[:n_layers]) / total


def cmd_plan(a):
    nl, ne, counts = sum_profiles(a.profile)
    es, stride, _ = expert_geometry(a.experts, nl, ne)
    ss = slot_stride(es)
    total_reads = sum(counts)
    read_experts = sum(1 for c in counts if c > 0)
    print(f"model {nl} layers x {ne} experts, expert {es} B (slot {ss} B), "
          f"all experts {nl * ne * ss / GIB:.1f} GiB")
    print(f"profile: {total_reads} disk reads over {read_experts} experts "
          f"({read_experts * ss / GIB:.1f} GiB were read at least once)")
    if total_reads == 0:
        sys.exit("profile has no disk reads: run with --save-disk-profile first")
    print(f"\n{'budget GiB':>10} {'experts':>8} {'per expert':>11} {'whole layers':>13}")
    budgets = sorted(set(a.budgets + ([a.budget_gib] if a.budget_gib else [])))
    for b in budgets:
        pe, pl = coverage(counts, nl, ne, ss, b * GIB)
        print(f"{b:>10g} {int(b * GIB // ss):>8} {pe:>10.0%} {pl:>12.0%}")
    print("\nshare = disk reads (bytes) the fast disk would serve, on this profile's workload")


def free_bytes(path):
    p = path
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free


def cmd_build(a):
    nl, ne, counts = sum_profiles(a.profile) if a.profile else (None, None, None)
    if counts is None:
        if not a.all:
            sys.exit("build needs --profile (or --all to copy every expert)")
        nl, ne = a.layers, a.num_experts
        if not (nl and ne):
            sys.exit("--all without --profile needs --layers and --num-experts")
        counts = [0] * (nl * ne)
    es, stride, layer_bytes = expert_geometry(a.experts, nl, ne)
    ss = slot_stride(es)
    ids = rank(counts, ne, a.all)
    if not a.all:
        ids = ids[:int(a.budget_gib * GIB // ss)]
    ids.sort()  # (layer, expert) order: reads from the original are ascending
    size = len(ids) * ss
    out_dir = os.path.join(a.fast, WARM_DIR)
    if os.path.exists(os.path.join(out_dir, INDEX_FILE)):
        sys.exit(f"{out_dir} already holds a warm tier; remove it first")
    free = free_bytes(a.fast)
    print(f"copying {len(ids)} experts, {size / GIB:.2f} GiB, to {out_dir}; "
          f"free {free / GIB:.1f} GiB, keeping {a.reserve_gib:g} GiB free")
    if free - size < a.reserve_gib * GIB:
        sys.exit(f"not enough space: {free / GIB:.1f} GiB free, need {size / GIB:.2f} + "
                 f"{a.reserve_gib:g} GiB reserve")
    if a.dry_run:
        return
    os.makedirs(out_dir, exist_ok=True)
    data = os.path.join(out_dir, DATA_FILE)
    wfd = open_nocache(data, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    rfds = {}
    t0, done = time.time(), 0
    try:
        for s, i in enumerate(ids):
            l, e = divmod(i, ne)
            if l not in rfds:
                rfds[l] = open_nocache(os.path.join(a.experts, "packed_experts", f"layer_{l:02d}.bin"))
            blob = os.pread(rfds[l], es, e * stride)
            if len(blob) != es:
                sys.exit(f"short read: layer {l} expert {e}")
            os.pwrite(wfd, blob.ljust(ss, b"\0"), s * ss)
            done += ss
            if s % 256 == 0 or s == len(ids) - 1:
                dt = time.time() - t0
                print(f"\r  {done / GIB:6.2f} / {size / GIB:.2f} GiB  {done / MIB / max(dt, 1e-9):6.0f} MiB/s",
                      end="", flush=True)
        os.fsync(wfd)
    finally:
        os.close(wfd)
        for fd in rfds.values():
            os.close(fd)
    print()
    index = {
        "version": INDEX_VERSION,
        "num_layers": nl,
        "num_experts": ne,
        "expert_size": es,
        "slot_stride": ss,
        "layer_bytes": layer_bytes,
        "slots": [list(divmod(i, ne)) for i in ids],
    }
    tmp = os.path.join(out_dir, INDEX_FILE + ".tmp")
    with open(tmp, "w") as f:
        json.dump(index, f)
        f.flush()
        os.fsync(f.fileno())
    os.rename(tmp, os.path.join(out_dir, INDEX_FILE))
    print(f"wrote {len(ids)} experts in {time.time() - t0:.0f} s")
    a.sample = None
    if not cmd_verify(a):
        sys.exit(1)


def cmd_verify(a):
    out_dir = os.path.join(a.fast, WARM_DIR)
    with open(os.path.join(out_dir, INDEX_FILE)) as f:
        idx = json.load(f)
    nl, ne, es, ss = idx["num_layers"], idx["num_experts"], idx["expert_size"], idx["slot_stride"]
    es_now, stride, layer_bytes = expert_geometry(a.experts, nl, ne)
    ok = True

    def bad(msg):
        nonlocal ok
        ok = False
        print(f"  FAIL {msg}")

    slots = idx["slots"]
    data = os.path.join(out_dir, DATA_FILE)
    print(f"verify {out_dir}: {len(slots)} experts, {os.path.getsize(data) / GIB:.2f} GiB")
    if idx["version"] != INDEX_VERSION:
        bad(f"index version {idx['version']}")
    if es_now != es:
        bad(f"expert size {es} in the index, {es_now} in {a.experts}")
    if os.path.getsize(data) != len(slots) * ss:
        bad(f"{DATA_FILE} is {os.path.getsize(data)} bytes, want {len(slots) * ss}")
    for l, (built, now) in enumerate(zip(idx["layer_bytes"], layer_bytes)):
        if built is not None and now is not None and built != now:
            bad(f"layer {l}: {now} bytes now, {built} when copied")
    if not ok:
        return False
    check = range(len(slots))
    if a.sample:
        step = max(1, len(slots) // a.sample)
        check = range(0, len(slots), step)
    wfd = open_nocache(data)
    rfds = {}
    t0, n, warm_s = time.time(), 0, 0.0
    try:
        for s in check:
            l, e = slots[s]
            if layer_bytes[l] is None:
                continue  # original not on disk (unplugged): nothing to compare with
            if l not in rfds:
                rfds[l] = open_nocache(os.path.join(a.experts, "packed_experts", f"layer_{l:02d}.bin"))
            tw = time.time()
            got = os.pread(wfd, es, s * ss)
            warm_s += time.time() - tw
            if got != os.pread(rfds[l], es, e * stride):
                bad(f"slot {s} (layer {l} expert {e}) differs from the original")
            n += 1
            if n % 256 == 0:
                print(f"\r  compared {n} / {len(check)}", end="", flush=True)
    finally:
        os.close(wfd)
        for fd in rfds.values():
            os.close(fd)
    print(f"\r  compared {n} / {len(check)} experts in {time.time() - t0:.0f} s: "
          f"{'all identical' if ok else 'MISMATCHES'}")
    if n:
        print(f"  reads from the copy: {n * es / MIB / max(warm_s, 1e-9):.0f} MiB/s "
              f"(one {es / MIB:.1f} MiB read at a time, page cache bypassed)")
    free = free_bytes(a.fast)
    print(f"  free on the fast disk: {free / GIB:.1f} GiB"
          + ("" if free >= a.reserve_gib * GIB else f"  (below the {a.reserve_gib:g} GiB reserve)"))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="coverage per budget")
    p.add_argument("--profile", action="append", required=True, help="disk-read profile (repeat to sum)")
    p.add_argument("--experts", required=True, help="expert root holding packed_experts/")
    p.add_argument("--budget-gib", type=float)
    p.add_argument("--budgets", type=float, nargs="*", default=[5, 10, 15, 20, 25, 30, 35, 40])
    p.set_defaults(fn=cmd_plan)
    b = sub.add_parser("build", help="copy the top experts, then verify")
    b.add_argument("--profile", action="append", help="disk-read profile (repeat to sum)")
    b.add_argument("--experts", required=True)
    b.add_argument("--fast", required=True, help="copy root on the fast disk")
    b.add_argument("--budget-gib", type=float, default=20, help="internal-disk budget (default 20)")
    b.add_argument("--reserve-gib", type=float, default=20, help="free space to leave (default 20)")
    b.add_argument("--all", action="store_true", help="copy every expert, read or not")
    b.add_argument("--layers", type=int, help="with --all and no profile: model layers")
    b.add_argument("--num-experts", type=int, help="with --all and no profile: experts per layer")
    b.add_argument("--dry-run", action="store_true", help="plan and check space only")
    b.set_defaults(fn=cmd_build)
    v = sub.add_parser("verify", help="compare the copy with the originals")
    v.add_argument("--experts", required=True)
    v.add_argument("--fast", required=True)
    v.add_argument("--reserve-gib", type=float, default=20)
    v.add_argument("--sample", type=int, help="compare only about N experts")
    v.set_defaults(fn=cmd_verify)
    a = ap.parse_args()
    r = a.fn(a)
    if r is False:
        sys.exit(1)


if __name__ == "__main__":
    main()
