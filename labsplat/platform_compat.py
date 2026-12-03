"""Portable replacements for Linux-only tools (flock, setsid/nohup, choom, /proc).

Linux keeps the original behaviour. macOS uses the POSIX equivalents (no ``setsid``/``choom``
binaries ship there). Windows uses ``msvcrt`` locks and detached process flags; WSL is Linux.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

IS_WINDOWS = sys.platform.startswith("win")
IS_LINUX = sys.platform.startswith("linux")

try:
    import fcntl  # type: ignore
except ImportError:  # Windows
    fcntl = None
try:
    import msvcrt  # type: ignore
except ImportError:
    msvcrt = None


class FileLock:
    """Exclusive, non-blocking lock on a file, released when the holder exits.

    flock (Linux/macOS) -> msvcrt.locking (Windows) -> O_EXCL lock file with a PID check
    (last resort, e.g. network file systems without flock)."""

    def __init__(self, path: Path, method: Optional[str] = None):
        self.path = Path(path)
        self.method = method or ("flock" if fcntl else "msvcrt" if msvcrt else "pidfile")
        self.fd = -1

    def acquire(self) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.method == "flock":
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                os.close(fd)
                return False
        elif self.method == "msvcrt":
            fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
            try:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            except OSError:
                os.close(fd)
                return False
        else:
            pidf = self.path.with_suffix(self.path.suffix + ".pid")
            try:
                fd = os.open(pidf, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                try:
                    holder = int(pidf.read_text().strip() or 0)
                except (OSError, ValueError):
                    holder = 0
                if holder and pid_alive(holder):
                    return False
                pidf.unlink(missing_ok=True)          # stale lock from a dead process
                return self.acquire()
            self.path = pidf
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        self.fd = fd
        return True

    def release(self) -> None:
        if self.fd < 0:
            return
        if self.method == "flock":
            fcntl.flock(self.fd, fcntl.LOCK_UN)
        elif self.method == "msvcrt":
            try:
                os.lseek(self.fd, 0, 0)
                msvcrt.locking(self.fd, msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        os.close(self.fd)
        if self.method == "pidfile":
            self.path.unlink(missing_ok=True)
        self.fd = -1


def detach_popen(cmd: list[str], log, cwd=None) -> subprocess.Popen:
    """Start ``cmd`` so that closing the terminal / SSH session does not kill it."""
    if IS_WINDOWS:
        flags = getattr(subprocess, "DETACHED_PROCESS", 0x8) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
        return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                creationflags=flags, close_fds=True, cwd=cwd)
    if shutil.which("setsid") and shutil.which("nohup"):
        cmd = ["setsid", "nohup", *cmd]
    elif shutil.which("nohup"):
        cmd = ["nohup", *cmd]          # macOS: no setsid binary; start_new_session does the same
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True, close_fds=True, cwd=cwd)


def oom_wrap(cmd: list[str], score: int = 1000) -> list[str]:
    """Linux: ``choom -n score --`` so the OOM killer picks this job first. Elsewhere: unchanged."""
    if IS_LINUX and shutil.which("choom"):
        return ["choom", "-n", str(score), "--", *cmd]
    return cmd


def pid_alive(pid: int) -> bool:
    if IS_WINDOWS:   # os.kill(pid, 0) would TERMINATE the process on Windows
        try:
            import psutil
            return psutil.pid_exists(pid)
        except ImportError:
            r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
            return str(pid) in r.stdout
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.split(")")[-1].split()[0] != "Z"
    except OSError:
        return True


def list_processes() -> list[tuple[int, list[str]]]:
    """(pid, exact argv) of all processes: /proc, else psutil, else ``ps`` (whitespace split)."""
    proc = Path("/proc")
    if IS_LINUX and proc.exists():
        out = []
        for d in proc.iterdir():
            if not d.name.isdigit():
                continue
            try:
                raw = (d / "cmdline").read_bytes()
            except OSError:
                continue
            if raw:
                out.append((int(d.name), [a.decode(errors="replace") for a in raw.rstrip(b"\0").split(b"\0")]))
        return out
    try:
        import psutil
        out = []
        for p in psutil.process_iter(["pid", "cmdline"]):
            if p.info.get("cmdline"):
                out.append((p.info["pid"], list(p.info["cmdline"])))
        return out
    except ImportError:
        pass
    if shutil.which("ps"):
        res = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True)
        out = []
        for line in res.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0].isdigit():
                out.append((int(parts[0]), parts[1:]))
        return out
    raise RuntimeError("cannot list processes on this platform; install psutil")


def ram_available_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    try:
        import psutil
        return psutil.virtual_memory().available / 1024 ** 3
    except ImportError:
        pass
    if sys.platform == "darwin":
        try:
            vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
            page = 4096
            free = 0
            for line in vm.splitlines():
                if line.startswith(("Pages free", "Pages inactive", "Pages speculative")):
                    free += int(line.split(":")[1].strip().rstrip("."))
                if "page size of" in line:
                    page = int(line.split("page size of")[1].split()[0])
            return free * page / 1024 ** 3
        except (OSError, ValueError):
            pass
    return float("inf")
