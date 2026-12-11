"""The lifecycle guard's reader process: its result protocol, time limit and failure handling.

The reader's verdict travels on stdout. These tests drive the real reader and stand-in children
through the ``_reader_argv`` seam.
"""

from __future__ import annotations

import os
import sys
import threading
import time

import pytest

from cron import lifecycle_guard

_LIFECYCLE_LINE = "hermes gateway " + "restart\n"


@pytest.fixture(autouse=True)
def _empty_skip_cache(monkeypatch):
    monkeypatch.setattr(lifecycle_guard, "_SKIP_CACHE", {})


def _child(tmp_path, monkeypatch, source: str) -> None:
    """Make every reader process run *source* instead of the real reader."""
    child = tmp_path / "child.py"
    child.write_text(source, encoding="utf-8")
    monkeypatch.setattr(lifecycle_guard, "_reader_argv", lambda _path, _limit: [sys.executable, str(child)])


def _lifecycle_script(tmp_path):
    script = tmp_path / "lifecycle.sh"
    script.write_text(_LIFECYCLE_LINE, encoding="utf-8")
    return script


@pytest.mark.parametrize("source", [
    pytest.param("", id="exits-0-with-no-output"),
    pytest.param("import sys; sys.exit(3)", id="exits-3"),
    pytest.param('raise RuntimeError("reader crashed")', id="crashes"),
    pytest.param("import sys; sys.stdout.write('garbage')", id="unknown-tag"),
    pytest.param("import sys; sys.stdout.write('Ujunk')", id="unknown-reason"),
    pytest.param("import sys; sys.stdout.write('Techo safe\\n'); sys.exit(1)", id="cut-off-text"),
])
def test_a_reader_without_a_valid_result_fails_closed(tmp_path, monkeypatch, source):
    """The exit status is never the verdict: empty or malformed output refuses an executed script."""
    _child(tmp_path, monkeypatch, source)
    script = _lifecycle_script(tmp_path)

    unsafe, refusal = lifecycle_guard.scan_gateway_lifecycle(f"bash {script}", cwd=str(tmp_path))

    assert unsafe is True
    assert refusal == f"`{script}` could not be checked: the guard's reader process failed"


def test_a_reader_that_cannot_start_fails_closed(tmp_path, monkeypatch):
    """Any spawn error, not only OSError, refuses the executed script."""
    monkeypatch.setattr(lifecycle_guard, "_reader_argv", lambda _path, _limit: [None])
    script = _lifecycle_script(tmp_path)

    unsafe, refusal = lifecycle_guard.scan_gateway_lifecycle(f"bash {script}", cwd=str(tmp_path))

    assert unsafe is True
    assert refusal == f"`{script}` could not be checked: the guard's reader process failed to start"


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("kind", ["oversized", "fifo"])
def test_a_refusal_survives_a_thread_reaping_every_child(tmp_path, kind):
    """The kanban dispatcher's reaper collects any exited child; a refusal must still read as one."""
    from hermes_cli.kanban_db_dispatch import reap_worker_zombies

    target = tmp_path / kind
    if kind == "fifo":
        os.mkfifo(target)
    else:
        target.write_bytes(b"x" * (lifecycle_guard._MAX_REFERENCED_SCRIPT_BYTES + 1))
    stop = threading.Event()

    def reap():
        while not stop.is_set():
            reap_worker_zombies()

    reaper = threading.Thread(target=reap, daemon=True)
    reaper.start()
    try:
        results = [lifecycle_guard._read_referenced_script(target) for _ in range(40)]
    finally:
        stop.set()
        reaper.join(5)

    assert results == [(None, True)] * 40


def test_refusals_name_their_cause(tmp_path):
    big = tmp_path / "big.sh"
    big.write_bytes(b"x" * (lifecycle_guard._MAX_REFERENCED_SCRIPT_BYTES + 1))

    unsafe, refusal = lifecycle_guard.scan_gateway_lifecycle(f"bash {big}", cwd=str(tmp_path))

    assert unsafe is True
    assert refusal == (
        f"`{big}` is larger than the scan can read "
        "(1 MiB per script, less when the command's scan budget is nearly spent)"
    )


@pytest.mark.platforms("posix")
def test_a_child_read_that_never_returns_fails_closed_within_its_limit(tmp_path, monkeypatch):
    """A child stuck on its read is killed and the scan is refused."""
    _child(tmp_path, monkeypatch, "import time; time.sleep(30)")
    monkeypatch.setattr(lifecycle_guard, "_WORKER_TIMEOUT_S", 0.5)
    script = _lifecycle_script(tmp_path)

    started = time.monotonic()
    unsafe, refusal = lifecycle_guard.scan_gateway_lifecycle(f"bash {script}", cwd=str(tmp_path))

    assert time.monotonic() - started < 10
    assert unsafe is True
    assert refusal == f"`{script}` could not be read within the 0.5 s scan time limit"


@pytest.mark.platforms("posix")
def test_after_one_read_times_out_the_walk_reads_nothing_more(tmp_path, monkeypatch):
    """Stalled mentions cannot add up: the first timeout ends the walk's reads."""
    spawned = []
    child = tmp_path / "child.py"
    child.write_text("import time; time.sleep(30)", encoding="utf-8")

    def argv(path, _limit):
        spawned.append(path)
        return [sys.executable, str(child)]

    monkeypatch.setattr(lifecycle_guard, "_reader_argv", argv)
    monkeypatch.setattr(lifecycle_guard, "_WORKER_TIMEOUT_S", 0.5)
    mentions = []
    for index in range(4):
        mention = tmp_path / f"notes{index}.txt"
        mention.write_text("hello\n", encoding="utf-8")
        mentions.append(f"print(open('{mention}').read())")
    command = "python3 - <<'PY'\n" + "\n".join(mentions) + "\nPY"

    started = time.monotonic()
    lifecycle_guard.scan_gateway_lifecycle(command, cwd=str(tmp_path))

    assert time.monotonic() - started < 4
    assert len(spawned) == 1


@pytest.mark.platforms("posix")
def test_a_stalled_mention_does_not_refuse_a_script_run_after_it(tmp_path, monkeypatch):
    """Only an executed script's timeout ends the walk's reads; a mention's ends further mentions."""
    slow = tmp_path / "slow.txt"
    slow.write_text("hello\n", encoding="utf-8")
    ok = tmp_path / "ok.sh"
    ok.write_text("echo ok\n", encoding="utf-8")
    wrap = tmp_path / "wrap.sh"
    wrap.write_text(f"python3 - <<'PY'\nprint(open('{slow}').read())\nPY\n", encoding="utf-8")
    stuck = tmp_path / "stuck.py"
    stuck.write_text("import time; time.sleep(30)", encoding="utf-8")
    real_argv = lifecycle_guard._reader_argv
    monkeypatch.setattr(lifecycle_guard, "_reader_argv", lambda path, limit: (
        [sys.executable, str(stuck)] if path == slow else real_argv(path, limit)))
    monkeypatch.setattr(lifecycle_guard, "_WORKER_TIMEOUT_S", 0.5)
    command = f"bash {wrap}; bash {ok}"

    assert lifecycle_guard.scan_gateway_lifecycle(command, cwd=str(tmp_path)) == (False, None)


@pytest.mark.platforms("posix")
def test_a_mention_skipped_after_a_timeout_is_still_read_when_executed(tmp_path, monkeypatch):
    """A path first seen as a mention that was not scanned is read when a later script runs it."""
    slow = tmp_path / "slow.sh"
    slow.write_text("echo slow\n", encoding="utf-8")
    lifecycle = _lifecycle_script(tmp_path)
    notes = tmp_path / "notes.sh"
    notes.write_text(f"cat <<'EOF'\nbash {slow}\nbash {lifecycle}\nEOF\n", encoding="utf-8")
    runner = tmp_path / "runner.sh"
    runner.write_text(f"bash {lifecycle}\n", encoding="utf-8")
    stuck = tmp_path / "stuck.py"
    stuck.write_text("import time; time.sleep(30)", encoding="utf-8")
    real_argv = lifecycle_guard._reader_argv
    monkeypatch.setattr(lifecycle_guard, "_reader_argv", lambda path, limit: (
        [sys.executable, str(stuck)] if path == slow else real_argv(path, limit)))
    monkeypatch.setattr(lifecycle_guard, "_WORKER_TIMEOUT_S", 0.5)

    assert lifecycle_guard.scan_gateway_lifecycle(f"bash {notes}; bash {runner}", cwd=str(tmp_path)) == (True, None)


def test_an_unscanned_remote_mention_is_still_read_when_executed(tmp_path):
    """The same rule for a path only the backend has: an oversized mention is refused again when run."""
    remote_script = tmp_path / "remote" / "lifecycle.sh"  # not on local disk
    notes = tmp_path / "notes.sh"
    notes.write_text(f"cat <<'EOF'\nbash {remote_script}\nEOF\n", encoding="utf-8")
    runner = tmp_path / "runner.sh"
    runner.write_text(f"bash {remote_script}\n", encoding="utf-8")
    big = _LIFECYCLE_LINE + "x" * (lifecycle_guard._MAX_REFERENCED_SCRIPT_BYTES + 10)

    unsafe, refusal = lifecycle_guard.scan_gateway_lifecycle(
        f"bash {notes}; bash {runner}", cwd=str(tmp_path),
        read_remote_script=lambda p: big if p == str(remote_script) else None)

    assert unsafe is True
    assert refusal and "exceeds the scan cap" in refusal


def test_a_binary_is_read_once_per_version(tmp_path, monkeypatch):
    """A file the reader skipped is not handed to another reader until it changes."""
    binary = tmp_path / "tool"
    binary.write_bytes(b"\x7fELF" + b"\0" * 64)
    spawned = []
    real_argv = lifecycle_guard._reader_argv

    def argv(path, limit):
        spawned.append(path)
        return real_argv(path, limit)

    monkeypatch.setattr(lifecycle_guard, "_reader_argv", argv)

    assert lifecycle_guard._read_referenced_script(binary) == (None, False)
    assert lifecycle_guard._read_referenced_script(binary) == (None, False)
    assert spawned == [binary]
    binary.write_bytes(b"#!/bin/sh\n" + _LIFECYCLE_LINE.encode())
    os.utime(binary, ns=(time.time_ns(), time.time_ns() + 10**9))
    assert lifecycle_guard._read_referenced_script(binary) == ("#!/bin/sh\n" + _LIFECYCLE_LINE, False)
    assert spawned == [binary, binary]


@pytest.mark.platforms("posix")
def test_a_script_that_was_unreadable_is_read_once_it_is_readable(tmp_path):
    """Only binaries are remembered: an unreadable script made readable is read on the next check."""
    if os.geteuid() == 0:
        pytest.skip("root reads a mode-000 file")
    script = _lifecycle_script(tmp_path)
    script.chmod(0)
    try:
        assert lifecycle_guard._read_referenced_script(script) == (None, False)
    finally:
        script.chmod(0o644)
    assert lifecycle_guard._read_referenced_script(script) == (_LIFECYCLE_LINE, False)
