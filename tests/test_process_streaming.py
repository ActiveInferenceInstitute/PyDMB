import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from textwrap import dedent
import time

import pytest

from Methods.config import SimulationConfig
from Methods.utilities import run_script


def test_real_child_backpressure_on_both_streams_with_current_receipt(tmp_path):
    child = tmp_path / "child.py"
    child.write_text(
        "import json, os, sys\n"
        "from Methods.execution import run_stage\n"
        "for index in range(128):\n"
        "    sys.stderr.write('stderr-' + str(index) + ':' + 'e' * 4096 + '\\n')\n"
        "    sys.stderr.flush()\n"
        "    sys.stdout.write('stdout-' + str(index) + ':' + 'o' * 4096 + '\\n')\n"
        "    sys.stdout.flush()\n"
        "def operation(value, directory):\n"
        "    output = directory / 'value.json'\n"
        "    output.write_text('{\"value\": 17}')\n"
        "    return [output]\n"
        "result = run_stage('child', lambda: [('value', 17)], operation)\n"
        "print(json.dumps(result.as_dict()), flush=True)\n"
        "sys.exit(result.exit_code)\n",
        encoding="utf-8",
    )
    success, elapsed = run_script(child, tmp_path / "logs", SimulationConfig(),
                                  output_root=tmp_path / "runs", timeout=45)
    assert success is True
    assert 0 <= elapsed < 45
    logs = list((tmp_path / "logs").glob("*.log"))
    assert len(logs) == 1
    content = logs[0].read_text(encoding="utf-8")
    assert "stderr-127:" in content and "stdout-127:" in content


def test_exit_zero_without_current_receipt_and_nonzero_exit_fail(tmp_path):
    old = tmp_path / "runs" / "simulation_results_old.json"
    old.parent.mkdir()
    old.write_text("{}", encoding="utf-8")
    for code in (0, 7):
        child = tmp_path / f"child_{code}.py"
        child.write_text(f"print('no receipt')\nraise SystemExit({code})\n", encoding="utf-8")
        success, _ = run_script(child, tmp_path / "logs", SimulationConfig(),
                                output_root=old.parent, timeout=10)
        assert success is False
    assert old.read_text() == "{}"


def test_timeout_reaps_child_and_reports_failure(tmp_path):
    child = tmp_path / "sleeping.py"
    child.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
    success, elapsed = run_script(child, tmp_path / "logs", SimulationConfig(),
                                  output_root=tmp_path / "runs", timeout=0.2)
    assert success is False
    assert elapsed < 10


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group custody regression")
@pytest.mark.parametrize("leader_exits", [False, True])
def test_timeout_terminates_descendants_holding_both_pipes(tmp_path, leader_exits):
    child = tmp_path / "spawning.py"
    custody = tmp_path / "process-group.json"
    child.write_text(
        "import json, os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "descendant = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        f"Path({str(custody)!r}).write_text(json.dumps({{'group': os.getpgrp(), 'descendant': descendant.pid}}))\n"
        f"{'sys.exit(0)' if leader_exits else 'time.sleep(60)'}\n",
        encoding="utf-8",
    )
    observer_code = dedent("""\
        import json
        import os
        import sys
        import threading
        import time
        from pathlib import Path

        from Methods.config import SimulationConfig
        from Methods.utilities import run_script

        subreaper_enabled = False
        if sys.platform == "linux":
            import ctypes

            # Adopt this test's orphaned descendant when the host permits it.
            libc = ctypes.CDLL(None)
            pr_set_child_subreaper = 36
            enabled = ctypes.c_ulong(1)
            unused = ctypes.c_ulong(0)
            subreaper_enabled = libc.prctl(pr_set_child_subreaper, enabled, unused, unused, unused) == 0

        before = {thread.ident for thread in threading.enumerate()}
        started = time.monotonic()
        root = Path(sys.argv[2])
        success, elapsed = run_script(
            Path(sys.argv[1]), root / "logs", SimulationConfig(),
            output_root=root / "runs", timeout=3,
        )
        result = {
            "success": success,
            "elapsed": elapsed,
            "wall": time.monotonic() - started,
            "surviving_readers": [
                thread.name for thread in threading.enumerate() if thread.ident not in before
            ],
        }
        custody = root / "process-group.json"
        if subreaper_enabled and custody.is_file():
            descendant = json.loads(custody.read_text())["descendant"]
            deadline = time.monotonic() + 5
            while True:
                reaped, status = os.waitpid(descendant, os.WNOHANG)
                if reaped:
                    assert os.WIFSIGNALED(status), "Expected the owned descendant to be killed"
                    break
                assert time.monotonic() < deadline, "Owned descendant survived process-group cleanup"
                time.sleep(0.05)
        print(json.dumps(result), flush=True)
    """)
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg",
               MPLCONFIGDIR=str(tmp_path / "matplotlib"))
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH"))))
    observer = subprocess.Popen(
        [sys.executable, "-B", "-c", observer_code, str(child), str(tmp_path)],
        cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, start_new_session=True,
    )
    try:
        # Bound the regression itself: the old implementation hangs in join().
        stdout, stderr = observer.communicate(timeout=30)
        assert observer.returncode == 0, stderr
        result = json.loads(stdout)
        assert custody.is_file(), "The real descendant must exist before the timeout"
        descendant = json.loads(custody.read_text())["descendant"]
        assert descendant > 0
        assert result["success"] is False
        assert 0 <= result["elapsed"] <= result["wall"] < 12
        if not leader_exits:
            assert result["elapsed"] >= 3
        assert result["surviving_readers"] == []
        deadline = time.monotonic() + 5
        while True:
            try:
                os.kill(descendant, 0)
            except ProcessLookupError:
                break
            assert time.monotonic() < deadline, "Owned descendant survived process-group cleanup"
            time.sleep(0.05)
    finally:
        groups = {observer.pid}
        if custody.is_file():
            groups.add(json.loads(custody.read_text())["group"])
        for group in groups:
            if group == os.getpgrp():
                continue
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
        observer.wait(timeout=5)
        observer.stdout.close()
        observer.stderr.close()


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group custody regression")
def test_timeout_reaches_a_descendant_that_left_the_process_group(tmp_path):
    """A setsid() descendant escapes killpg; teardown must still reach it.

    It inherits both pipe ends, so while it lives any reader of those pipes
    blocks. The gate previously reported only "Inherited pipes remained open
    after the teardown deadline" and returned with the process still running.
    """
    child = tmp_path / "escaping.py"
    custody = tmp_path / "process-group.json"
    child.write_text(
        "import json, os, subprocess, sys, time\n"
        "from pathlib import Path\n"
        "descendant = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'],\n"
        "                              start_new_session=True)\n"
        f"Path({str(custody)!r}).write_text(json.dumps({{'descendant': descendant.pid}}))\n"
        "time.sleep(60)\n",
        encoding="utf-8",
    )
    success, elapsed = run_script(child, tmp_path / "logs", SimulationConfig(),
                                  output_root=tmp_path / "runs", timeout=3)
    assert success is False
    assert elapsed < 20
    assert custody.is_file(), "The real descendant must exist before the timeout"
    descendant = json.loads(custody.read_text())["descendant"]
    deadline = time.monotonic() + 5
    while True:
        try:
            os.kill(descendant, 0)
        except ProcessLookupError:
            break
        assert time.monotonic() < deadline, "Escaped descendant survived teardown"
        time.sleep(0.05)
