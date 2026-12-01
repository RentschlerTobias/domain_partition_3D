"""cancel(): the job's process group stops and the status says 'cancelled'; an unreaped child is not 'running'."""
import json
import subprocess
import sys
import time

from hexdp.pipeline.jobs import cancel
from hexdp.pipeline.runner import status


def _job(tmp_path, code):
    p = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    (tmp_path / "status.json").write_text(json.dumps({"state": "running", "pid": p.pid, "start": time.time()}))
    return p


def test_cancel_stops_the_job_and_its_children(tmp_path):
    p = _job(tmp_path, "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']);"
                       " time.sleep(60)")
    time.sleep(0.5)
    st = cancel(tmp_path, grace_s=5)
    assert st["state"] == "cancelled"
    assert p.poll() is not None


def test_a_zombie_child_is_not_running(tmp_path):
    p = _job(tmp_path, "pass")
    time.sleep(1.0)                      # finished, not reaped (no wait/poll here)
    assert status(tmp_path)["state"] == "died"
    p.wait()
