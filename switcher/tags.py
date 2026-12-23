from __future__ import annotations

import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from .discovery import resolve_binary
from .engines import default_binary, detect_engine

BACKEND_LIBS = {
    "cuda": "cuda",
    "vulkan": "vulkan",
    "hip": "rocm",
    "rocblas": "rocm",
    "rocm": "rocm",
    "sycl": "sycl",
    "metal": "metal",
    "kompute": "kompute",
    "opencl": "opencl",
    "openvino": "openvino",
    "cann": "cann",
    "musa": "musa",
    "webgpu": "webgpu",
    "rpc": "rpc",
    "blas": "blas",
    "cpu": "cpu",
    "base": "cpu",
}

BACKEND_ORDER = [
    "cuda",
    "rocm",
    "vulkan",
    "sycl",
    "metal",
    "musa",
    "cann",
    "opencl",
    "kompute",
    "webgpu",
    "rpc",
    "openvino",
    "blas",
    "cpu",
]

LIB_SUFFIXES = (".dll", ".so", ".dylib")

_VERSION_RE = re.compile(r"LLAMA_BUILD_NUMBER\s*=\s*(\d+)")
_COMMIT_RE = re.compile(r"LLAMA_(?:BUILD_)?COMMIT\s*=\s*\"([0-9a-zA-Z._-]+)\"")
_CACHE_VERSION_RE = re.compile(r"LLAMA_BUILD_NUMBER:INTERNAL=(\d+)")
_CACHE_COMMIT_RE = re.compile(r"LLAMA_BUILD_COMMIT(?::INTERNAL)?=([0-9a-zA-Z._-]+)")
_CLI_VERSION_RE = re.compile(r"version:\s*(\d+)\s*\(([0-9a-zA-Z._-]+)\)")


@dataclass
class BuildInfo:
    engine: str | None = None
    fork: str | None = None
    os: str | None = None
    backends: list[str] = field(default_factory=list)
    version: str | None = None
    commit: str | None = None

    def tags(self) -> list[str]:
        out: list[str] = []
        for tag in [
            self.engine,
            self.fork,
            self.os,
            *self.backends,
            f"b{self.version}" if self.version else None,
            self.commit,
        ]:
            if tag and tag not in out:
                out.append(tag)
        return out


def _os_tag(binary: Path) -> str | None:
    suffix = binary.suffix.lower()
    if suffix in (".exe", ".dll"):
        return "win"
    if suffix in (".so", ".dylib"):
        return "linux" if suffix == ".so" and sys.platform != "darwin" else "mac"
    if suffix == "":
        return "mac" if sys.platform == "darwin" else None
    return None


def _engine_tag(binary: Path, root: Path) -> str | None:
    start = root if root.is_dir() else root.parent
    # Only trust the binary *name* when the file is really there; otherwise an
    # empty folder would be tagged after a binary we merely guessed at.
    name = binary.name if binary.is_file() else None
    spec = detect_engine(str(start), name)
    if spec is not None:
        return spec.label
    return None


def _backend_tags(directory: Path) -> list[str]:
    found: set[str] = set()
    for candidate in directory.glob("ggml-*"):
        if not candidate.is_file():
            continue
        name = candidate.name
        if not name.lower().endswith(LIB_SUFFIXES):
            continue
        backend = name[len("ggml-") :].split(".")[0].lower()
        mapped = BACKEND_LIBS.get(backend)
        if mapped:
            found.add(mapped)
    if not found:
        return []
    ordered = [b for b in BACKEND_ORDER if b in found]
    ordered += sorted(found - set(ordered))
    return ordered


def _version_from_files(directories: list[Path]) -> tuple[str | None, str | None]:
    for directory in directories:
        for name in ("build-info.cpp", "build-info.h", "build-info.json"):
            path = directory / name
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            version = _VERSION_RE.search(text)
            commit = _COMMIT_RE.search(text)
            if version or commit:
                return (
                    version.group(1) if version else None,
                    commit.group(1) if commit else None,
                )

    for directory in directories:
        for name in ("CMakeCache.txt", "cmakecache.txt"):
            path = directory / name
            if not path.is_file():
                continue
            try:
                with open(path, "rb") as handle:
                    text = handle.read(256_000).decode("utf-8", "replace")
            except OSError:
                continue
            version = _CACHE_VERSION_RE.search(text)
            commit = _CACHE_COMMIT_RE.search(text)
            if version or commit:
                return (
                    version.group(1) if version else None,
                    commit.group(1) if commit else None,
                )
    return None, None


def _version_from_binary(binary: Path, workdir: Path) -> tuple[str | None, str | None]:
    try:
        result = subprocess.run(
            [str(binary), "--version"],
            cwd=workdir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    output = f"{result.stdout}\n{result.stderr}"
    match = _CLI_VERSION_RE.search(output)
    if match:
        return match.group(1), match.group(2)
    return None, None


def _checkout_root(start: Path) -> Path | None:
    for directory in [start, *start.parents][:8]:
        if (directory / ".git").exists():
            return directory
    return None


def _git_dir(root: Path) -> Path | None:
    marker = root / ".git"
    if marker.is_dir():
        return marker
    if marker.is_file():
        try:
            line = marker.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return None
        if line.startswith("gitdir:"):
            target = Path(line.split(":", 1)[1].strip())
            return target if target.is_absolute() else (root / target).resolve()
    return None


def _remote_url(root: Path) -> str | None:
    gitdir = _git_dir(root)
    if gitdir is None:
        return None
    try:
        text = (gitdir / "config").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    in_origin = False
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("["):
            in_origin = bool(re.match(r'\[remote\s+"origin"\]', line))
            continue
        if in_origin and "=" in line:
            key, value = line.split("=", 1)
            if key.strip().lower() == "url":
                return value.strip() or None
    return None


def _head_commit(root: Path) -> str | None:
    gitdir = _git_dir(root)
    if gitdir is None:
        return None
    try:
        head = (gitdir / "HEAD").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not head:
        return None
    if head.startswith("ref:"):
        ref = head.split(":", 1)[1].strip()
        try:
            sha = (gitdir / ref).read_text(encoding="utf-8", errors="replace").strip()
            if sha:
                return sha[:7]
        except OSError:
            pass
        try:
            packed = (gitdir / "packed-refs").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        for line in packed.splitlines():
            line = line.strip()
            if not line or line.startswith(("#", "^")):
                continue
            parts = line.split(" ", 1)
            if len(parts) == 2 and parts[1].strip() == ref:
                return parts[0].strip()[:7]
        return None
    return head[:7] if re.fullmatch(r"[0-9a-fA-F]{7,}", head) else None


def _fork_tag(root: Path | None) -> str | None:
    if root is None:
        return None
    remote = _remote_url(root)
    if not remote:
        return None
    remote = remote.rstrip("/")
    if remote.endswith(".git"):
        remote = remote[:-4]
    if "://" in remote or remote.startswith("git@"):
        remote = re.split(r"[/:]", remote)[-2:]
        if len(remote) == 2:
            owner, repo = remote
            if repo.lower() in ("llama.cpp", "llama"):
                return None
            return f"{owner}/{repo}"
    return None


#: `detect_info` runs git/config work, version-file reads and sometimes
#: `--version`. Keep the result briefly so repeated UI updates are free; a manual
#: tag refresh passes force=True.
_INFO_CACHE: dict[tuple, tuple[float, BuildInfo]] = {}
_INFO_TTL = 30.0


def detect_info(
    path: str | Path,
    binary: str | None = None,
    allow_run: bool = True,
    *,
    force: bool = False,
) -> BuildInfo:
    cache_key = (str(Path(path).expanduser()), binary, allow_run)
    now = time.monotonic()
    cached = _INFO_CACHE.get(cache_key)
    if not force and cached is not None and now - cached[0] < _INFO_TTL:
        return cached[1]
    info = _detect_info(Path(path).expanduser(), binary, allow_run)
    _INFO_CACHE[cache_key] = (time.monotonic(), info)
    return info


def _detect_info(root: Path, binary: str | None, allow_run: bool) -> BuildInfo:
    if root.is_dir():
        names = [binary] if binary else []
        names.append(default_binary())
        resolved = None
        for name in names:
            resolved = resolve_binary(str(root), name)
            if resolved is not None:
                break
        binary_path = resolved or (root / (binary or default_binary()))
    else:
        binary_path = root
    binary_dir = binary_path.parent
    checkout = _checkout_root(binary_dir)

    directories = [binary_dir]
    if checkout is not None:
        directories += [checkout, checkout / "build"]
    directories += [binary_dir.parent]

    info = BuildInfo(
        engine=_engine_tag(binary_path, checkout or root),
        fork=_fork_tag(checkout),
        os=_os_tag(binary_path),
        backends=_backend_tags(binary_dir),
    )
    info.version, info.commit = _version_from_files(directories)
    if info.commit is None and checkout is not None:
        info.commit = _head_commit(checkout)
    if info.version is None and allow_run and binary_path.is_file():
        info.version, commit = _version_from_binary(binary_path, binary_dir)
        info.commit = info.commit or commit
    return info
