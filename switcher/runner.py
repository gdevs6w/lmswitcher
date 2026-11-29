from __future__ import annotations

import asyncio
import os
import queue
import shlex
import subprocess
import sys
import threading
import urllib.request
from pathlib import Path

from .config import Build, Profile
from .discovery import resolve_binary


class ServerProcess:
    def __init__(self, build: Build, profile: Profile) -> None:
        self.build = build
        self.profile = profile
        self.proc: subprocess.Popen | None = None
        self.lines: queue.Queue[str | None] = queue.Queue()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def pid(self) -> int | None:
        return self.proc.pid if self.proc is not None else None

    def command(self) -> list[str]:
        binary = resolve_binary(self.build.path, self.build.binary)
        if binary is None:
            raise FileNotFoundError(f"{self.build.binary} not found under {self.build.path}")
        args = [str(binary), *self.profile.args]
        if not any(a in ("-p", "--port") or a.startswith("--port=") for a in args):
            args += ["--port", str(self.profile.port)]
        if not any(a in ("-H", "--host") or a.startswith("--host=") for a in args):
            args += ["--host", "127.0.0.1"]
        return args

    def workdir(self) -> str:
        root = Path(self.build.path).expanduser()
        return str(root.parent if root.is_file() else root)

    def start(self) -> list[str]:
        cmd = self.command()
        env = dict(os.environ)
        env.update(self.build.env)
        env.update(self.profile.env)
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        self.proc = subprocess.Popen(
            cmd,
            cwd=self.workdir(),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=flags,
        )
        threading.Thread(target=self._pump, daemon=True).start()
        return cmd

    def _pump(self) -> None:
        proc = self.proc
        if proc is None or proc.stdout is None:
            return
        for line in proc.stdout:
            self.lines.put(line.rstrip("\r\n"))
        code = proc.wait()
        self.lines.put(f"[process exited with code {code}]")
        self.lines.put(None)

    def drain(self) -> list[str]:
        out = []
        while True:
            try:
                line = self.lines.get_nowait()
            except queue.Empty:
                return out
            if line is not None:
                out.append(line)

    def stop(self, timeout: float = 5.0) -> None:
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)
        self.proc = None

    def health(self) -> bool:
        url = f"http://127.0.0.1:{self.profile.port}/health"
        try:
            with urllib.request.urlopen(url, timeout=0.5) as response:
                return 200 <= response.status < 300
        except Exception:
            return False

    async def health_async(self) -> bool:
        return await asyncio.to_thread(self.health)


def describe_command(cmd: list[str]) -> str:
    return shlex.join(cmd)
