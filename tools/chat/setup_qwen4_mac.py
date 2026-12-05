"""Install the pinned Qwen4 text-only comparison server alongside StreamOE on an Apple Silicon Mac."""

import fcntl
import filecmp
import hashlib
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import tarfile
import tempfile


ROOT = Path.home() / ".local/share/qwen4-m2"
MODELS = Path.home() / "models/qwen4-35b-a3b-iq3"
BUILD = "b13007"
ENGINE = "llama-" + BUILD
REVISION = "85a51187d937d87d799be9a10fa30732ee31432c"
SHARDS = (
    (17214963808, "5dd9d1b30830d9573649aa1d2d2e5a6533e2f6c8eba27bd6e042c6a2adb50ecb"),
    (11520258240, "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"),
)


def fetch(path, url, size, digest):
    part = path.with_suffix(path.suffix + ".part")
    source = path if path.exists() else part
    if source == part and (not part.exists() or part.stat().st_size != size):
        subprocess.run(["/usr/bin/curl", "--fail", "--silent", "--show-error", "--location",
                        "--proto", "=https", "--proto-redir", "=https", "--retry", "5",
                        "--connect-timeout", "20", "--speed-time", "90", "--speed-limit", "10000",
                        "--continue-at", "-", "--output", str(part), url], check=True)
    sha = hashlib.sha256()
    with source.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            sha.update(chunk)
    if source.stat().st_size != size or sha.hexdigest() != digest:
        raise ValueError(f"Incorrect size or SHA-256 for {source}. Move the damaged file aside and rerun.")
    if source == part:
        os.replace(part, path)
    print("Verified", path.name, flush=True)


def install_engine():
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/llama-{BUILD}-bin-macos-arm64.tar.gz"
    archive = ROOT / (ENGINE + ".tar.gz")
    fetch(archive, url, 17078784, "0b1f700ab0f40d4f147078c601a772503c4b70c02e93bff38b697917c6bbb60d")
    destination = ROOT / "engine" / ENGINE
    destination.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as temp, tarfile.open(archive, "r:gz") as tgz:
        for member in tgz.getmembers():
            path = PurePosixPath(member.name)
            if not path.parts or path.parts[0] != ENGINE or ".." in path.parts:
                raise ValueError(f"Unexpected archive path: {member.name}")
            if member.issym():
                if "/" in member.linkname or member.linkname in ("", ".", ".."):
                    raise ValueError(f"Unexpected link: {member.name}")
            elif not member.isfile() and not member.isdir():
                raise ValueError(f"Unexpected archive entry: {member.name}")
        tgz.extractall(temp)
        staged = Path(temp) / ENGINE
        if destination.exists():
            for entry in staged.rglob("*"):
                installed = destination / entry.relative_to(staged)
                if entry.is_symlink():
                    matches = installed.is_symlink() and os.readlink(entry) == os.readlink(installed)
                elif entry.is_file():
                    matches = installed.is_file() and not installed.is_symlink() and filecmp.cmp(entry, installed, shallow=False)
                else:
                    matches = installed.is_dir() and not installed.is_symlink()
                if not matches:
                    raise ValueError(f"Installed runtime differs from the verified release: {installed}")
        else:
            os.rename(staged, destination)


def main():
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise SystemExit("This build requires Apple Silicon and macOS.")
    ROOT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    with (MODELS / ".fetch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        install_engine()
        for i, (size, digest) in enumerate(SHARDS, 1):
            name = f"Qwen4-35B-A3B-UD-IQ3_XXS-{i:05}-of-00002.gguf"
            target = MODELS / name
            part = target.with_suffix(".gguf.part")
            remaining = 0 if target.exists() else size - (part.stat().st_size if part.exists() else 0)
            if remaining > shutil.disk_usage(MODELS).free:
                raise OSError(f"Insufficient disk space for {name}.")
            url = f"https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/{REVISION}/UD-IQ3_XXS/{name}"
            fetch(target, url, size, digest)


if __name__ == "__main__":
    main()
