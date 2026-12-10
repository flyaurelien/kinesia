"""What changes from one computer to the next: the device, processes, setup and the app."""

import os
import subprocess
import sys
import unittest
from unittest import mock

import torch

from kinesia import pipeline, setup, webapp
from kinesia.inference import device
from kinesia.paths import run_dir
from kinesia.pipeline import LocalRunner


def accelerators(cuda: bool, mps: bool):
    return (
        mock.patch.object(torch.cuda, "is_available", return_value=cuda),
        mock.patch.object(torch.backends.mps, "is_available", return_value=mps),
    )


class DeviceTest(unittest.TestCase):
    def test_cuda_comes_first_then_metal(self):
        for cuda, mps, expected in ((True, True, "cuda"), (True, False, "cuda"), (False, True, "mps")):
            first, second = accelerators(cuda, mps)
            with first, second:
                self.assertEqual(device.pick_device(), expected)

    def test_no_accelerator_fails_with_the_reason(self):
        first, second = accelerators(False, False)
        with first, second, self.assertRaisesRegex(RuntimeError, "NVIDIA GPU"):
            device.pick_device()

    def test_names_say_which_device(self):
        with mock.patch.object(torch.cuda, "get_device_name", return_value="NVIDIA GeForce RTX 4090"):
            self.assertEqual(device.device_name("cuda"), "NVIDIA GeForce RTX 4090")
        with mock.patch.object(device, "_apple_chip", return_value="Apple M4 Max"):
            self.assertEqual(device.device_name("mps"), "Apple M4 Max (MPS)")


class DoctorTest(unittest.TestCase):
    def check(self, chosen: str, name: str) -> dict:
        with mock.patch.object(device, "pick_device", return_value=chosen), \
             mock.patch.object(device, "device_name", return_value=name), \
             mock.patch.object(device, "device_memory_gb", return_value=24.0):  # fmt: skip
            return LocalRunner.check()

    def test_a_mac_without_the_packages_is_sent_to_setup(self):
        with mock.patch.object(pipeline.importlib.util, "find_spec", return_value=None):
            report = self.check("mps", "Apple M4 Max (MPS)")
        self.assertEqual((report["ok"], report["label"], report["device"]), (False, "Setup needed", "mps"))
        self.assertIn("mlx_vlm", report["detail"])

    def test_no_accelerator_is_not_an_error(self):
        with mock.patch.object(device, "pick_device", side_effect=RuntimeError(device.NO_DEVICE)):
            report = LocalRunner.check()
        self.assertEqual((report["ok"], report["label"]), (False, "No GPU"))

    def test_an_nvidia_gpu_without_the_packages_is_sent_to_setup(self):
        with mock.patch.object(pipeline.importlib.util, "find_spec", return_value=None):
            report = self.check("cuda", "NVIDIA GeForce RTX 4090")
        self.assertEqual((report["ok"], report["label"]), (False, "Setup needed"))
        self.assertIn("kinesia setup", report["detail"])

    def test_a_ready_nvidia_gpu_is_named(self):
        here = mock.Mock(exists=mock.Mock(return_value=True))
        with mock.patch.object(pipeline.importlib.util, "find_spec", return_value=object()), \
             mock.patch.object(pipeline, "model_files", return_value={"SAM31_CHECKPOINT": here}), \
             mock.patch.object(pipeline.shutil, "which", return_value="ffmpeg"):  # fmt: skip
            report = self.check("cuda", "NVIDIA GeForce RTX 4090")
        self.assertEqual(report, {"ok": True, "device": "cuda", "label": "GeForce RTX 4090", "detail": "NVIDIA GeForce RTX 4090, 24 GB"})


class ProcessTest(unittest.TestCase):
    def setUp(self):
        self.child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "kinesia-test-marker"])
        self.addCleanup(self.child.wait)
        self.addCleanup(self.child.kill)

    def test_a_process_is_recognised_by_its_command_line(self):
        self.assertTrue(pipeline.is_process(self.child.pid, "kinesia-test-marker"))
        self.assertFalse(pipeline.is_process(self.child.pid, "another-run"))
        self.assertFalse(pipeline.is_process(0))

    def test_only_the_expected_process_is_stopped(self):
        pipeline.stop_process(self.child.pid, "another-run", timeout=5)
        self.assertIsNone(self.child.poll())
        pipeline.stop_process(self.child.pid, "kinesia-test-marker", timeout=20)
        self.assertIsNotNone(self.child.wait(timeout=5))
        self.assertFalse(pipeline.is_process(self.child.pid, "kinesia-test-marker"))


class SetupTest(unittest.TestCase):
    def test_gpu_stages_are_installed_where_they_can_run(self):
        self.assertTrue(setup.wants_gpu_stages("cuda"))
        self.assertTrue(setup.wants_gpu_stages("mps"))
        self.assertFalse(setup.wants_gpu_stages(None))
        self.assertFalse(setup.wants_gpu_stages("cuda", scene_only=True))

    def test_a_mac_gets_mlx_and_neither_sam3_nor_triton(self):
        with_dependencies, without_dependencies = setup.gpu_packages("Darwin")
        self.assertTrue(any(name.startswith("mlx-vlm") for name in without_dependencies))
        self.assertTrue(any(name.startswith("anycalib @") for name in without_dependencies))
        self.assertFalse(any(name.startswith(("sam3", "torch=")) for name in with_dependencies + without_dependencies))

    def test_windows_gets_triton_and_torch_is_never_replaced(self):
        with_dependencies, without_dependencies = setup.gpu_packages("Windows")
        self.assertTrue(any(name.startswith("triton-windows") for name in with_dependencies))
        self.assertFalse(any("triton" in name for name in setup.gpu_packages("Linux")[0]))
        self.assertTrue(any(name.startswith("sam3 @ git+") for name in without_dependencies))
        self.assertFalse(any(name.split("=")[0].split(" ")[0] in {"torch", "torchvision"} for name in with_dependencies))

    def test_setup_reports_a_failed_step_without_a_traceback(self):
        with mock.patch.object(setup, "accelerator", return_value="cuda"), \
             mock.patch.object(setup, "install_packages", side_effect=RuntimeError("git is required")):  # fmt: skip
            self.assertEqual(setup.run_setup(), 1)


class AppTest(unittest.TestCase):
    def test_the_app_runs_kinesia_with_this_python(self):
        with mock.patch.dict(os.environ, {"KINESIA_ROOT": os.getcwd()}):
            os.environ.pop("KINESIA_PYTHON", None)
            env = webapp.app_environment()
        self.assertEqual(env["KINESIA_PYTHON"], sys.executable)
        self.assertEqual(env["KINESIA_ROOT"], os.getcwd())

    def test_a_missing_node_is_explained(self):
        with mock.patch.object(webapp.shutil, "which", return_value=None), \
             mock.patch.object(webapp, "install_node_modules", side_effect=webapp.npm):  # fmt: skip
            self.assertEqual(webapp.serve(4999), 1)


class RunIdTest(unittest.TestCase):
    def test_run_ids_cannot_leave_the_runs_folder(self):
        for bad in ("", "../x", "a/b", "a\\b", ".hidden"):
            with self.assertRaises(ValueError):
                run_dir(bad)


if __name__ == "__main__":
    unittest.main()
