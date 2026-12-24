"""Exercise Windows root checks with real pipes and process handles."""

import json
import os
import subprocess
import sys
import time

import pytest

from lanky import cli

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows process and pipe APIs")


def _pid(path):
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if path.exists() and (text := path.read_text()):
            return int(text)
        time.sleep(0.05)
    pytest.fail(f"child never recorded its pid at {path}")


@pytest.mark.parametrize("mode", ["cancel", "parent exit"])
def test_active_check_and_its_lean_process_tree_end(tmp_path, mode):
    import _winapi

    root = tmp_path / "a"
    root.mkdir()
    slow = root / "slow.py"
    other = tmp_path / "b" / "other.py"
    other.parent.mkdir()
    other.write_text("pass\n")
    root_pid, wrapper_pid, repl_pid = (tmp_path / name for name in ("root", "wrapper", "repl"))
    wrapper = (
        "import subprocess, sys, time\nfrom pathlib import Path\n"
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(90)'])\n"
        f"Path({str(repl_pid)!r}).write_text(str(p.pid))\ntime.sleep(90)\n"
    )
    slow.write_text(
        "import os, subprocess, sys, time\nfrom pathlib import Path\n"
        "from types import SimpleNamespace\nfrom lanky.oracles import lean\n"
        f"server = subprocess.Popen([sys.executable, '-c', {wrapper!r}])\n"
        "session = lean.LeanSession()\nsession.server = SimpleNamespace(_proc=server)\n"
        "lean._OPENED.add(session)\n"
        f"Path({str(wrapper_pid)!r}).write_text(str(server.pid))\n"
        f"Path({str(root_pid)!r}).write_text(str(os.getpid()))\ntime.sleep(90)\n"
    )
    if mode == "parent exit":
        command = subprocess.Popen(
            [sys.executable, "-m", "lanky.cli", "check", "--table", str(slow), str(other)],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
    else:
        spec = tmp_path / "spec.json"
        spec.write_text(json.dumps({
            "parent": os.getpid(), "path": sys.path, "argv": sys.argv,
            "files": [str(slow)], "verbose": False, "table": True, "facts": False,
            "results": str(tmp_path / "result.json"),
        }))
        command = cli._start_child(spec)
    handles = []
    try:
        for path in (root_pid, wrapper_pid, repl_pid):
            # SYNCHRONIZE | PROCESS_TERMINATE, to observe and clean up the same process.
            handles.append(_winapi.OpenProcess(0x100001, False, _pid(path)))
        if mode == "parent exit":
            command.kill()
        else:
            cli._stop(command)
        command.wait(timeout=10)
        for handle in handles:
            assert _winapi.WaitForSingleObject(handle, 10000) == _winapi.WAIT_OBJECT_0
    finally:
        command.kill()
        command.wait(timeout=10)
        for handle in handles:
            if _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT:
                _winapi.TerminateProcess(handle, 1)
            _winapi.CloseHandle(handle)


def test_background_writer_does_not_hold_up_the_next_root(tmp_path, capsys):
    import _winapi

    publisher = tmp_path / "a" / "publisher.py"
    next_root = tmp_path / "b" / "next_root.py"
    publisher.parent.mkdir()
    next_root.parent.mkdir()
    pidfile = tmp_path / "writer.pid"
    script = "import time\nfor i in range(600):\n print('background', flush=True); time.sleep(.1)"
    publisher.write_text(
        "import subprocess, sys\nfrom pathlib import Path\n"
        f"p = subprocess.Popen([sys.executable, '-c', {script!r}])\n"
        f"Path({str(pidfile)!r}).write_text(str(p.pid))\n"
        "print('root wrote ' + 'x' * 90000)\nprint('end of root')\n"
    )
    next_root.write_text("print('next root reached')\n")
    started = time.monotonic()
    try:
        assert cli.main(["check", "--table", str(publisher), str(next_root)]) == 0
        assert time.monotonic() - started < 30
        before, after = capsys.readouterr().out.split(f"==> {next_root} <==")
        assert "root wrote " + "x" * 90000 in before
        assert "end of root" in before
        assert "next root reached" in after and "background" not in after
    finally:
        if pidfile.exists():
            try:
                handle = _winapi.OpenProcess(1, False, int(pidfile.read_text()))
            except OSError:
                pass
            else:
                _winapi.TerminateProcess(handle, 1)
                _winapi.CloseHandle(handle)
