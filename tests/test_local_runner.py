"""The local runner: progress from the GPU job, failures, and cancelling mid-job."""

import json
import os
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from kinesia import cli, pipeline
from kinesia.pipeline import LocalRunner, Status

FAKE_JOB = textwrap.dedent('''
    """Stands in for kinesia.inference.job: prints the same events."""
    import json, os, sys, time
    from pathlib import Path

    def emit(event, **fields):
        print("KINESIA " + json.dumps({"event": event, **fields}), flush=True)

    run = Path(sys.argv[sys.argv.index("--run-dir") + 1])
    mode = os.environ["FAKE_MODE"]
    Path(os.environ["FAKE_PID_FILE"]).write_text(str(os.getpid()))
    print("loading models...", flush=True)
    emit("stage", stage="tracking", state="running", total=10)
    if mode == "slow":
        for i in range(600):
            emit("progress", stage="tracking", done=i, total=600)
            time.sleep(0.05)
    if mode == "fail":
        emit("error", message="RuntimeError: SAM 3.1 video tracking needs a CUDA GPU")
        sys.exit(1)
    emit("progress", stage="tracking", done=10, total=10)
    emit("stage", stage="tracking", state="done")
    (run / "raw").mkdir(exist_ok=True)
    (run / "raw" / "receipts.json").write_text(json.dumps({"gpu": "Fake GPU"}))
    (run / "raw" / "bodies.npz").write_bytes(b"")
    emit("done")
''')


class LocalRunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        (self.tmp / "fake_gpu_job.py").write_text(FAKE_JOB)
        self.pid_file = self.tmp / "job.pid"
        env = {
            "KINESIA_RUNS_ROOT": str(self.tmp / "runs"),
            "PYTHONPATH": os.pathsep.join([str(self.tmp), *sys.path]),
            "FAKE_PID_FILE": str(self.pid_file),
        }
        patch = mock.patch.dict(os.environ, env)
        patch.start()
        self.addCleanup(patch.stop)
        ready = {"ok": True, "label": "Fake GPU", "detail": ""}
        for target, value, result in ((pipeline, "prepare", None), (pipeline.Runner, "build_scene", None), (LocalRunner, "check", ready)):
            p = mock.patch.object(target, value, return_value=result)
            p.start()
            self.addCleanup(p.stop)
        self.folder = self.tmp / "runs" / "clip-20260101-120000"
        self.folder.mkdir(parents=True)
        (self.folder / "status.json").write_text(json.dumps({"state": "new", "history": []}))

    def runner(self, mode: str) -> LocalRunner:
        os.environ["FAKE_MODE"] = mode
        runner = LocalRunner(self.folder.name)
        runner.job_module = "fake_gpu_job"
        return runner

    def state(self) -> dict:
        return json.loads((self.folder / "status.json").read_text())

    def test_a_finished_job_leaves_a_done_run_with_its_receipts(self):
        self.runner("ok").process()
        status = self.state()
        self.assertEqual(status["state"], "done")
        self.assertEqual(status["receipts"], {"gpu": "Fake GPU"})
        self.assertEqual([s["key"] for s in status["steps"]][0], "preparing")
        self.assertIn("running", [h["state"] for h in status["history"]])
        self.assertIn("loading models...", (self.folder / "gpu.log").read_text())

    def test_a_failing_job_reports_its_own_error(self):
        with self.assertRaises(RuntimeError):
            self.runner("fail").process()
        status = self.state()
        self.assertEqual(status["state"], "failed")
        self.assertIn("needs a CUDA GPU", status["error"])

    def test_a_cancel_stops_the_gpu_job(self):
        runner = self.runner("slow")
        worker = threading.Thread(target=runner.process)
        worker.start()
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline and (self.state().get("progress") or {}).get("done", 0) < 3:
            time.sleep(0.05)
        Status(self.folder / "status.json").update("cancelled", "Cancelled")
        worker.join(timeout=20)
        self.assertFalse(worker.is_alive())
        self.assertEqual(self.state()["state"], "cancelled")
        pid = int(self.pid_file.read_text())
        time.sleep(0.2)
        self.assertFalse(pipeline.is_process(pid))

    def test_a_report_written_over_a_cancel_does_not_undo_it(self):
        path = self.folder / "status.json"
        worker = Status(path)
        worker.update("running", "Tracking")
        stale = dict(worker.data)  # what the worker held when the cancel arrived
        time.sleep(0.01)
        Status(path).update("cancelled", "Cancelled")
        path.write_text(json.dumps(stale))  # its report lands just after the cancel
        self.assertTrue(worker.cancelled)
        worker.update(None, progress={"done": 4, "total": 10})
        self.assertEqual(self.state()["state"], "cancelled")
        self.assertEqual(self.state()["progress"], {"done": 4, "total": 10})  # fields still land
        worker.update(None, job_pid=4321)
        self.assertEqual(self.state()["job_pid"], 4321)
        time.sleep(0.05)  # Windows' clock ticks every 15.6 ms
        self.assertFalse(Status(path).cancelled)  # a new run of the same clip starts afresh

    def test_a_computer_without_an_nvidia_gpu_refuses_with_the_reason(self):
        refusal = {"ok": False, "label": "Apple M4 Max (MPS)", "detail": pipeline.VIEWER_ONLY}
        with mock.patch.object(LocalRunner, "check", return_value=refusal), self.assertRaisesRegex(RuntimeError, "NVIDIA GPU"):
            self.runner("ok").process()
        status = self.state()
        self.assertEqual(status["state"], "failed")
        self.assertTrue(status["message"].startswith("Apple M4 Max (MPS)"))
        self.assertFalse(self.pid_file.exists())

    def test_a_second_process_is_refused_while_a_worker_runs(self):
        folder = self.tmp / "runs" / "busy"
        folder.mkdir(parents=True)
        (folder / "run.json").write_text("{}")
        worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "kinesia", "process", "busy"])
        self.addCleanup(worker.wait)
        self.addCleanup(worker.kill)
        (folder / "status.json").write_text(json.dumps({"state": "running", "pid": worker.pid}))
        self.assertEqual(cli.main(["process", "busy"]), 1)
        self.assertEqual(json.loads((folder / "status.json").read_text())["pid"], worker.pid)



class FolderAndProgressTest(unittest.TestCase):
    def test_a_folder_gives_one_analysis_per_video_with_its_progress(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.dict(os.environ, {"KINESIA_RUNS_ROOT": f"{root}/output"}):
            clips = Path(root) / "clips"
            clips.mkdir()
            for name in ("take.mp4", "take.mov", "notes.txt", "._take.mp4"):
                (clips / name).write_bytes(b"x")
            with mock.patch("builtins.print") as printed:
                self.assertEqual(cli.main(["new", str(clips)]), 0)
            ids = [call.args[0] for call in printed.call_args_list]
            self.assertEqual(len(set(ids)), 2)
            self.assertIn("0% | new |", cli.progress_line(ids[0]))
            Status(pipeline.run_dir(ids[0]) / "status.json").update(
                "running", stage="bodies", progress={"done": 5, "total": 10}, steps=pipeline.LOCAL_STEPS,
                started_at="2026-01-01T00:00:00+00:00",
            )
            self.assertIn("58% | Bodies 5/10 |", cli.progress_line(ids[0]))


if __name__ == "__main__":
    unittest.main()
