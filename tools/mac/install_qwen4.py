"""Install the two native StreamOE builds into an existing macOS user service."""
import argparse
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

HOME = Path.home()
SUPPORT = HOME / "Library/Application Support/StreamOE"
JOBS = ("local.streamoe.chat", "local.streamoe.openwebui")
DOMAIN = f"gui/{os.getuid()}"
Q36 = "qwen3.6-35b-a3b-4bit"
Q4 = "qwen4-35b-a3b-3bit"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ctl(*args, check=True):
    return subprocess.run(["/bin/launchctl", *args], check=check, capture_output=True)


def bootstrap(path):
    # launchd can briefly retain the label after a successful bootout.
    for attempt in range(9):
        result = ctl("bootstrap", DOMAIN, str(path), check=False)
        if result.returncode == 0:
            return
        if attempt < 8:
            time.sleep(0.5)
    raise RuntimeError(f"Could not load {path.name}: {result.stderr.decode(errors='replace').strip()}")


def atomic(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(content)
        name = f.name
    os.replace(name, path)


def get(url):
    with HTTP.open(url, timeout=4) as response:
        return json.load(response)


def wait_ready(url, check, timeout=150):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            if check(get(url)):
                return
        except (OSError, ValueError, KeyError):
            pass
        time.sleep(1)
    raise RuntimeError(f"Readiness deadline exceeded for {url}")


def require_idle(ports):
    # Native and adapter connections both matter, including direct loopback clients.
    deadline = time.monotonic() + 1800
    idle = 0
    while time.monotonic() < deadline:
        busy = False
        for port in ports:
            res = subprocess.run(["/usr/sbin/lsof", "-nP", "-iTCP:"+str(port), "-sTCP:ESTABLISHED", "-t"],
                                 capture_output=True)
            if res.returncode not in (0, 1) or res.stderr:
                raise RuntimeError("Could not check for active inference connections")
            busy |= bool(res.stdout.strip())
        idle = 0 if busy else idle + 1
        if idle >= 3:
            return
        time.sleep(2)
    raise RuntimeError("The live services are still serving requests")


def run(args):
    paths = [HOME/"Library/LaunchAgents"/(j+".plist") for j in JOBS]
    original = [p.read_bytes() for p in paths]
    engine, adapter = [plistlib.loads(b) for b in original]
    ea = engine["ProgramArguments"]
    executable = next(i for i, a in enumerate(ea) if Path(a).name in ("streammoe-chat","streamoe-a3b"))
    original_args = ea[executable+1:]
    native_port = original_args[original_args.index("--port")+1]
    if original_args[original_args.index("--listen")+1] != "127.0.0.1":
        raise ValueError("This installer expects a loopback native engine.")
    env = adapter["EnvironmentVariables"]
    api_port = env["STREAMOE_PORT"]
    base = f"http://{env['STREAMOE_BIND']}:{api_port}/v1"
    weight_manifest = args.model/"artifacts/model_weights.json"
    if json.loads(weight_manifest.read_text())["config"]["model_type"] != "qwen4_moe":
        raise ValueError("Native Qwen4 conversion is incomplete.")
    for binary in ("streamoe-a3b","streamoe-qwen4"):
        if not os.access(args.bin_dir/binary, os.X_OK):
            raise FileNotFoundError(args.bin_dir/binary)
    old_models = get(base+"/models")["data"]
    for j in JOBS:
        ctl("print", DOMAIN+"/"+j)
    dest = SUPPORT / "releases" / datetime.now().strftime("qwen4-%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True)
    backup = dest / "previous"
    backup.mkdir(mode=0o700)
    for p, content in zip(paths, original):
        atomic(backup/p.name, content)
    for binary in ("streamoe-a3b","streamoe-qwen4"):
        shutil.copy2(args.bin_dir/binary, dest/binary)
    shutil.copy2(Path(__file__).resolve().parents[1]/"chat/openai_adapter.py", dest/"openai_adapter.py")
    q4_args = ["--model",str(args.model),"--listen","127.0.0.1","--port",native_port,"--precision","3",
               "--cap-gib",str(args.cap),"--n-ctx",str(args.context),"--kv","f32","--prefill-chunk","256",
               "--prefetch","2","--no-prefill-while-typing","--no-web-ui","--no-vision","--residency-control"]
    models = {
        Q36:dict(program=str(dest/"streamoe-a3b"),args=original_args,context=int(env["STREAMOE_CONTEXT"])),
        Q4:dict(program=str(dest/"streamoe-qwen4"),args=q4_args,context=args.context,timeout=5400,
                template=str(args.model/"chat_template.jinja")),
    }
    registry = dest/"models.json"
    atomic(registry, json.dumps(models, indent=2).encode())
    engine["ProgramArguments"][executable] = str(dest/"streamoe-a3b")
    engine.setdefault("EnvironmentVariables",{}).update(STREAMOE_MODEL_REGISTRY=str(registry),STREAMOE_ACTIVE_MODEL=Q36)
    env["STREAMOE_MODEL_REGISTRY"] = str(registry)
    ai = next(i for i,a in enumerate(adapter["ProgramArguments"]) if Path(a).name == "openai_adapter.py")
    adapter["ProgramArguments"][ai] = str(dest/"openai_adapter.py")
    print("Previous launch agents:", backup, flush=True)
    require_idle((native_port,api_port))
    changed = []
    try:
        for j in reversed(JOBS):
            ctl("bootout", DOMAIN+"/"+j)
            changed.append(j)
        for p, cfg in zip(paths, (engine,adapter)):
            atomic(p, plistlib.dumps(cfg))
        for p in paths:
            bootstrap(p)
        expected = {m["id"] for m in old_models} | {Q4}
        wait_ready(base + "/models", lambda j: expected <= {m["id"] for m in j["data"]})
        wait_ready(base+"/streamoe/status",lambda j:j["info"].get("api_model")==Q36)
    except BaseException:
        for j in reversed(JOBS):
            if j in changed:
                ctl("bootout", DOMAIN+"/"+j, check=False)
        for p, content in zip(paths,original):
            atomic(p,content)
        for j,p in zip(JOBS,paths):
            if j in changed:
                bootstrap(p)
        wait_ready(base+"/models",lambda j:any(m["id"]==Q36 for m in j["data"]))
        raise
    print("Native model registry:",registry,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bin-dir",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--context",type=int,default=65536)
    p.add_argument("--cap",type=float,default=5.75)
    args = p.parse_args()
    if sys.platform != "darwin" or not 1 <= args.context <= 65536 or args.cap <= 0:
        p.error("Expected macOS and a supported memory/context setting.")
    args.model=args.model.resolve()
    SUPPORT.mkdir(parents=True,exist_ok=True)
    with (SUPPORT/".native-install.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
