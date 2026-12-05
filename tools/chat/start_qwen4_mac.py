"""Run Qwen4 in the foreground and give the installed StreamOE service priority."""

import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import urllib.request


POLICY = Path.home() / "Library/Application Support/StreamOE/residency"
AGENT = Path.home() / "Library/LaunchAgents/local.streamoe.chat.plist"
LAUNCHER = Path(__file__).with_name("run_qwen4_mac.sh")
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def streamoe_loaded():
    with HTTP.open("http://127.0.0.1:8077/info", timeout=3) as response:
        info = json.load(response)
    if info.get("residency_control") is not True or not isinstance(info.get("loaded"), bool):
        raise RuntimeError("The installed StreamOE service must support idle unloading.")
    return info["loaded"]


def write_policy(value):
    with tempfile.NamedTemporaryFile(dir=POLICY.parent, delete=False) as handle:
        handle.write(value)
        handle.flush()
        identity = os.fstat(handle.fileno())
    os.replace(handle.name, POLICY)
    return identity


def stop_session(*_):
    raise KeyboardInterrupt


def main():
    if not (POLICY.exists() or AGENT.exists()):
        os.execl("/bin/sh", "sh", str(LAUNCHER), *sys.argv[1:])
    POLICY.parent.mkdir(parents=True, exist_ok=True)
    with (POLICY.parent / ".qwen4-session.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("A managed Qwen4 session is already running.")
        initial = POLICY.read_bytes() if POLICY.exists() else None
        if initial not in (None, b"always\n", b"idle\n"):
            raise SystemExit("Unrecognized StreamOE residency setting.")
        streamoe_loaded()
        ours = process = None
        try:
            if initial != b"idle\n":
                ours = write_policy(b"idle\n")
            print("Waiting for StreamOE to unload after its idle interval.", flush=True)
            while streamoe_loaded():
                time.sleep(2)
            process = subprocess.Popen(["/bin/sh", str(LAUNCHER), *sys.argv[1:]])
            while process.poll() is None:
                if streamoe_loaded():
                    print("StreamOE resumed serving. Stopping Qwen4.", flush=True)
                    return 0
                time.sleep(1)
            return process.returncode
        finally:
            if process and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            if ours and POLICY.exists():
                current = POLICY.stat()
                if (current.st_ino, current.st_mtime_ns) == (ours.st_ino, ours.st_mtime_ns):
                    if initial is None:
                        POLICY.unlink()
                    else:
                        write_policy(initial)
                    print("Restored StreamOE's keep-loaded setting.", flush=True)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stop_session)
    signal.signal(signal.SIGHUP, stop_session)
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
