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
def test_a_second_stalled_read_refuses_the_command(tmp_path, monkeypatch):
    """Stalled mentions cannot add up: one is tolerated, and the second refuses the command."""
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
    unsafe, refusal = lifecycle_guard.scan_gateway_lifecycle(command, cwd=str(tmp_path))

    assert time.monotonic() - started < 4
    assert len(spawned) == 2
    assert unsafe is True
    assert refusal == f"`{tmp_path / 'notes1.txt'}` could not be read within the 0.5 s scan time limit"


@pytest.mark.platforms("posix")
def test_a_stalled_mention_does_not_refuse_a_script_run_after_it(tmp_path, monkeypatch):
    """A stalled mention does not refuse a script the command runs after it."""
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
def test_the_mention_after_a_stalled_one_is_still_read(tmp_path, monkeypatch):
    """After the tolerated stalled mention, the next mention in the same body is still read."""
    slow = tmp_path / "slow.sh"
    slow.write_text("echo slow\n", encoding="utf-8")
    lifecycle = _lifecycle_script(tmp_path)
    notes = tmp_path / "notes.sh"
    notes.write_text(f"cat <<'EOF'\nbash {slow}\nbash {lifecycle}\nEOF\n", encoding="utf-8")
    stuck = tmp_path / "stuck.py"
    stuck.write_text("import time; time.sleep(30)", encoding="utf-8")
    real_argv = lifecycle_guard._reader_argv
    monkeypatch.setattr(lifecycle_guard, "_reader_argv", lambda path, limit: (
        [sys.executable, str(stuck)] if path == slow else real_argv(path, limit)))
    monkeypatch.setattr(lifecycle_guard, "_WORKER_TIMEOUT_S", 0.5)

    assert lifecycle_guard.scan_gateway_lifecycle(f"bash {notes}", cwd=str(tmp_path)) == (True, None)


@pytest.mark.platforms("posix")
def test_an_interpreter_run_script_is_read_after_a_stalled_mention(tmp_path, monkeypatch):
    """A tolerated stalled mention does not stop later mentions that an interpreter runs."""
    slow = tmp_path / "slow.txt"
    slow.write_text("hello\n", encoding="utf-8")
    lifecycle = _lifecycle_script(tmp_path)
    notes = tmp_path / "notes.sh"
    notes.write_text(f"python3 - <<'PY'\nprint(open('{slow}').read())\nPY\n", encoding="utf-8")
    runner = tmp_path / "runner.sh"
    runner.write_text(f"python3 - <<'PY'\nimport os\nos.system('{lifecycle}')\nPY\n", encoding="utf-8")
    stuck = tmp_path / "stuck.py"
    stuck.write_text("import time; time.sleep(30)", encoding="utf-8")
    real_argv = lifecycle_guard._reader_argv
    monkeypatch.setattr(lifecycle_guard, "_reader_argv", lambda path, limit: (
        [sys.executable, str(stuck)] if path == slow else real_argv(path, limit)))
    monkeypatch.setattr(lifecycle_guard, "_WORKER_TIMEOUT_S", 0.5)

    assert lifecycle_guard.scan_gateway_lifecycle(f"bash {notes}; bash {runner}", cwd=str(tmp_path)) == (True, None)


@pytest.mark.platforms("posix")
def test_running_a_path_whose_mention_stalled_refuses_the_command(tmp_path, monkeypatch):
    """The tolerated stalled mention does not let a later run of the same file go unread."""
    stalled = _lifecycle_script(tmp_path)
    notes = tmp_path / "notes.sh"
    notes.write_text(f"python3 - <<'PY'\nimport os\nos.system('{stalled}')\nPY\n", encoding="utf-8")
    stuck = tmp_path / "stuck.py"
    stuck.write_text("import time; time.sleep(30)", encoding="utf-8")
    real_argv = lifecycle_guard._reader_argv
    monkeypatch.setattr(lifecycle_guard, "_reader_argv", lambda path, limit: (
        [sys.executable, str(stuck)] if path == stalled else real_argv(path, limit)))
    monkeypatch.setattr(lifecycle_guard, "_WORKER_TIMEOUT_S", 0.5)

    unsafe, refusal = lifecycle_guard.scan_gateway_lifecycle(f"bash {notes}; bash {stalled}", cwd=str(tmp_path))

    assert unsafe is True
    assert refusal == f"`{stalled}` could not be read within the 0.5 s scan time limit"


def test_repeated_unscanned_mentions_do_not_use_up_the_path_budget(tmp_path, monkeypatch):
    """A mention repeated many times is read once, so the paths after it are still read."""
    big = tmp_path / "big.sh"
    big.write_bytes(b"x" * (lifecycle_guard._MAX_REFERENCED_SCRIPT_BYTES + 1))
    lifecycle = _lifecycle_script(tmp_path)
    monkeypatch.setattr(lifecycle_guard, "_MAX_LIFECYCLE_SCAN_PATHS", 6)
    body = "\n".join([f"bash {big}"] * 8 + [f"bash {lifecycle}"])
    command = f"python3 -c 'import os,sys; os.system(sys.stdin.read())' <<'EOF'\n{body}\nEOF"

    assert lifecycle_guard.scan_gateway_lifecycle(command, cwd=str(tmp_path)) == (True, None)


def _padding(size):
    line = "# " + "x" * 1000 + "\n"
    return line * (size // len(line))


def test_a_large_script_mentioned_before_it_runs_is_allowed(tmp_path):
    """A healthy 600 KiB script mentioned before it runs is not refused for its size."""
    big = tmp_path / "big.sh"
    big.write_text(_padding(600 * 1024) + "echo ok\n", encoding="utf-8")
    notes = tmp_path / "notes.sh"
    notes.write_text(f"python3 - <<'PY'\nprint(open('{big}').read())\nPY\n", encoding="utf-8")

    assert lifecycle_guard.scan_gateway_lifecycle(f"bash {notes}; bash {big}", cwd=str(tmp_path)) == (False, None)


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
