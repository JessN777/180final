"""Fallbacks for Linux-only tools on macOS / Windows (simulated)."""
import os
import subprocess
import sys
import time

from labsplat import platform_compat as pc


def test_pidfile_lock_fallback(tmp_path):
    a = pc.FileLock(tmp_path / "gpu0.lock", method="pidfile")
    b = pc.FileLock(tmp_path / "gpu0.lock", method="pidfile")
    assert a.acquire() and not b.acquire()
    a.release()
    assert b.acquire()
    b.release()
    # a stale lock left by a dead process is taken over
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    (tmp_path / "gpu1.lock.pid").write_text(str(p.pid))
    c = pc.FileLock(tmp_path / "gpu1.lock", method="pidfile")
    assert c.acquire()
    c.release()


def test_flock_is_default_on_posix(tmp_path):
    a = pc.FileLock(tmp_path / "x.lock")
    assert a.method == "flock" and a.acquire()
    assert not pc.FileLock(tmp_path / "x.lock").acquire()
    a.release()


def test_detach_without_setsid(tmp_path, monkeypatch):
    """macOS has no setsid binary: fall back to nohup + start_new_session."""
    real = pc.shutil.which
    monkeypatch.setattr(pc.shutil, "which", lambda n: None if n == "setsid" else real(n))
    log = open(tmp_path / "log", "w")
    proc = pc.detach_popen([sys.executable, "-c", "import os; print(os.getsid(0) == os.getpid())"], log)
    proc.wait(10)
    log.close()
    assert (tmp_path / "log").read_text().strip().endswith("True")   # its own session


def test_choom_only_on_linux(monkeypatch):
    monkeypatch.setattr(pc, "IS_LINUX", False)
    assert pc.oom_wrap(["x"]) == ["x"]


def test_process_listing_without_proc(monkeypatch):
    monkeypatch.setattr(pc, "IS_LINUX", False)          # forces psutil (or ps)
    me = [argv for pid, argv in pc.list_processes() if pid == os.getpid()]
    assert me and "pytest" in " ".join(me[0])


def test_ram_fallback_positive():
    assert pc.ram_available_gb() > 0
