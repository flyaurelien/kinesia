"""``kinesia setup``: everything a fresh checkout needs, on Linux, macOS and Windows.

    uv sync --frozen        # the virtual environment (.venv), from the lock file
    uv run kinesia setup

It looks at the computer and installs what it can run:

* everywhere: the body model the 3D scenes are built with, and the web app's
  packages;
* on an Apple silicon Mac: the same, except SAM 3.1, which comes as
  ``mlx-vlm`` and the ``mlx-community/sam3.1-bf16`` conversion, and MoGe-2;
* with an NVIDIA GPU: the Python packages of the GPU stages (SAM 3.1, SAM 3D
  Body, AnyCalib, MoGe-2) and their model files, in ``models/``:

  - SAM 3.1 (``facebook/sam3.1``, ``sam3.1_multiplex.pt``): video tracking;
  - SAM 3D Body (``facebook/sam-3d-body-dinov3``): the 3D bodies, and the
    Momentum Human Rig body model the 3D scene is built with;
  - the DINOv3 source (Torch Hub), where SAM 3D Body loads its backbone code from;
  - DINOv3 ViT-H+ (``timm/vit_huge_plus_patch16_dinov3.lvd1689m``, under the
    DINOv3 License): what each person looks like, to tell people apart;
  - AnyCalib (``javrtg/AnyCalib``, ``anycalib_pinhole.pt``): the lens's focal length;
  - MoGe-2 (``Ruicheng/moge-2-vitl-normal``): the other focal-length estimator
    (``kinesia new --focal-model moge-2``).

SAM 3.1 and SAM 3D Body are gated on Hugging Face: accept their licenses on
the model pages, then log in (``uv run hf auth login``) before running this.
It ends with the doctor's check and says what this computer can do. Running
it again only adds what is missing.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .paths import models_root, project_root
from .settings import inference_environment

# Packages that do not depend on torch, installed within the lock file's versions.
PACKAGES = [
    "ftfy==6.1.1", "regex", "iopath==0.1.10", "portalocker", "safetensors", "pyyaml", "psutil", "yacs",
    "omegaconf", "braceexpand", "einops", "lightning-utilities", "fsspec", "tqdm", "termcolor",
    "typing_extensions", "scipy",
]  # fmt: skip
# Triton, which SAM 3.1 imports, comes with torch on Linux only.
WINDOWS_PACKAGES = ["triton-windows>=3.6,<3.7"]
# Packages that depend on torch, installed without their dependencies so the
# torch build of the lock file is never replaced.
TORCH_PACKAGES = [
    "timm==1.0.29", "roma", "pytorch-lightning==2.6.1", "torchmetrics==1.9.0",
    "sam3 @ git+https://github.com/facebookresearch/sam3.git@2345a4ad109ac29c569da749c91d84f10dc08c40",
    "anycalib @ git+https://github.com/javrtg/AnyCalib.git@027a8497d893f4b2596f23d6324c05e4b81064ed",
    "moge @ git+https://github.com/microsoft/MoGe.git@b942f00bdc2a2a23ebb474fbe034d487e6dcceec",
    "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@3fab839f0be9931dac7c8488eb0e1600c236e183",
]  # fmt: skip
GPU_IMPORTS = "import sam3.model_builder, sam_3d_body, anycalib, moge.model.v2, kinesia.inference.job"
# Apple silicon runs SAM 3.1 through mlx-vlm, and the rest on Metal. mlx-vlm is
# installed without its dependencies: it asks for a newer OpenCV than the lock file's.
MAC_PACKAGES = PACKAGES + ["mlx>=0.32.4", "transformers>=5.14", "jinja2", "sentencepiece", "requests"]
MAC_TORCH_PACKAGES = ["mlx-vlm==0.8.4"] + [
    name for name in TORCH_PACKAGES if not name.startswith(("sam3 ", "moge ", "utils3d "))
]
MAC_IMPORTS = "import mlx_vlm.models.sam3_1.generate, sam_3d_body, anycalib, kinesia.inference.job"

SYSTEMS = {"Darwin": "macOS"}
BODY_FILES = ("model_config.yaml", "model.ckpt", "assets/mhr_model.pt")
DINOV3_HUB = "facebookresearch_dinov3_main"  # the folder name SAM 3D Body loads its backbone code from
# Pinned sources: the code and checkpoint a fresh setup fetches are the ones Kinesia was tested with.
DINOV3_COMMIT = "54694f7627fd815f62a5dcc82944ffa6153bbb76"
BODY_REVISION = "11aaa346c7204874a1cbafe3d39a979080b2c55a"


def accelerator() -> str | None:
    """``"cuda"``, ``"mps"`` or None: what torch can compute on here."""
    from .inference.device import pick_device

    try:
        return pick_device()
    except RuntimeError:
        return None


def wants_gpu_stages(device: str | None, *, scene_only: bool = False) -> bool:
    """Whether to install the GPU stages: with an NVIDIA GPU or Apple silicon, unless told otherwise."""
    return device in ("cuda", "mps") and not scene_only


def gpu_packages(system: str) -> tuple[list[str], list[str]]:
    """The GPU stages' packages on ``system``: those installed with, and without, their dependencies."""
    if system == "Darwin":
        return MAC_PACKAGES, MAC_TORCH_PACKAGES
    return (PACKAGES + WINDOWS_PACKAGES if system == "Windows" else PACKAGES), TORCH_PACKAGES


def _tool(name: str, why: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise RuntimeError(f"{name} is required {why}, and is not on PATH")
    return path


def install_packages() -> None:
    """Install the GPU stages' packages into the environment running this command."""
    uv = _tool("uv", "to install packages (https://docs.astral.sh/uv)")
    _tool("git", "to fetch SAM 3.1, AnyCalib and MoGe-2")
    with_dependencies, without_dependencies = gpu_packages(platform.system())
    install = [uv, "pip", "install", "--python", sys.executable]
    with tempfile.TemporaryDirectory() as folder:
        locked = Path(folder) / "locked.txt"
        export = [uv, "export", "--quiet", "--frozen", "--no-emit-project", "--no-hashes", "--output-file", str(locked)]
        subprocess.run(export, cwd=project_root(), check=True, stdout=subprocess.DEVNULL)
        subprocess.run([*install, "--constraint", str(locked), *with_dependencies], check=True)
    subprocess.run([*install, "--no-deps", *without_dependencies], check=True)
    check = subprocess.run(
        [sys.executable, "-c", MAC_IMPORTS if platform.system() == "Darwin" else GPU_IMPORTS], env=inference_environment(), capture_output=True, text=True, check=False
    )
    if check.returncode != 0:
        raise RuntimeError(f"the GPU stages' packages do not import here ({check.stderr.strip().splitlines()[-1]})")


def install_file(repo_id: str, filename: str, folder: Path, offline: bool, label: str) -> None:
    from huggingface_hub import hf_hub_download

    if (folder / filename).is_file():
        print(f"ready: {label} -> {folder / filename}")
        return
    hf_hub_download(repo_id=repo_id, filename=filename, local_dir=folder, local_files_only=offline)
    print(f"installed: {label} -> {folder / filename}")


def install_body(offline: bool) -> None:
    from huggingface_hub import snapshot_download

    body = models_root() / "sam-3d-body-dinov3"
    if all((body / name).is_file() for name in BODY_FILES):
        print(f"ready: SAM 3D Body -> {body}")
        return
    snapshot_download(
        repo_id="facebook/sam-3d-body-dinov3",
        revision=BODY_REVISION,
        local_dir=body,
        allow_patterns=["model_config.yaml", "model.ckpt", "assets/*"],
        local_files_only=offline,
    )
    missing = [name for name in BODY_FILES if not (body / name).is_file()]
    if missing:
        raise RuntimeError(f"incomplete SAM 3D Body download: {', '.join(missing)}")
    print(f"installed: SAM 3D Body -> {body}")


def install_dinov3_source(offline: bool) -> None:
    target = models_root() / "torch" / "hub" / DINOV3_HUB
    if target.is_dir():
        print(f"ready: DINOv3 source -> {target}")
        return
    torch_home = Path(os.environ.get("TORCH_HOME", Path.home() / ".cache" / "torch"))
    cached = torch_home / "hub" / DINOV3_HUB
    if cached.is_dir():
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(cached, target)
    elif offline:
        raise RuntimeError("the DINOv3 source is not downloaded yet: run setup once without --offline")
    else:
        import tarfile
        import urllib.request

        url = f"https://codeload.github.com/facebookresearch/dinov3/tar.gz/{DINOV3_COMMIT}"
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as folder:
            try:
                with urllib.request.urlopen(url, timeout=120) as response, tarfile.open(fileobj=response, mode="r|gz") as archive:
                    archive.extractall(folder, filter="data")
            except OSError as error:
                raise RuntimeError(f"the DINOv3 source could not be fetched from GitHub ({error})") from error
            (Path(folder) / f"dinov3-{DINOV3_COMMIT}").rename(target)
    print(f"installed: DINOv3 source -> {target}")


def install_models(gpu_stages: bool, offline: bool) -> None:
    """Put the model files in ``models/``: the body model, and with ``gpu_stages`` all the others."""
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    root = models_root()
    root.mkdir(parents=True, exist_ok=True)
    try:
        install_body(offline)
        if gpu_stages:
            if platform.system() == "Darwin":
                from .inference.mlx import SAM31, fetch

                print(f"ready: SAM 3.1 (MLX) -> {fetch(SAM31, offline)}", flush=True)
            else:
                install_file("facebook/sam3.1", "sam3.1_multiplex.pt", root / "sam3.1", offline, "SAM 3.1")
            install_file("javrtg/AnyCalib", "anycalib_pinhole.pt", root / "anycalib", offline, "AnyCalib")
            if platform.system() != "Darwin":  # MoGe-2 is not installed on a Mac: AnyCalib only
                install_file("Ruicheng/moge-2-vitl-normal", "model.pt", root / "moge-2-vitl-normal", offline, "MoGe-2")
            install_dinov3_source(offline)
            install_file(
                "timm/vit_huge_plus_patch16_dinov3.lvd1689m", "model.safetensors", root / "dinov3-vith16plus", offline, "DINOv3 ViT-H+"
            )
    except (HfHubHTTPError, LocalEntryNotFoundError) as error:
        raise RuntimeError(
            f"a model file could not be downloaded ({str(error).splitlines()[0]}). SAM 3.1 and SAM 3D Body are gated: "
            "accept their licenses on https://huggingface.co/facebook/sam3.1 and "
            "https://huggingface.co/facebook/sam-3d-body-dinov3, run `uv run hf auth login`, then run this again"
        ) from error


def summary(device: str | None, web_app: str) -> str:
    """What this computer can do, from the doctor's check."""
    from .inference.device import device_name
    from .pipeline import runner_class

    report = runner_class().check()
    ffmpeg = "found" if shutil.which("ffmpeg") and shutil.which("ffprobe") else "missing: install ffmpeg and put it on PATH"
    lines = [
        "",
        "Kinesia on this computer",
        f"  system        {SYSTEMS.get(platform.system(), platform.system())} {platform.machine()}",
        f"  accelerator   {device_name(device) if device else 'none'}",
        f"  ffmpeg        {ffmpeg}",
        f"  web app       {web_app}",
        "  3D scenes     ready: view analyses and rebuild their scenes",
        f"  new videos    {'ready on ' + report['label'] if report['ok'] else 'not here: ' + report['detail']}",
    ]
    return "\n".join(lines)


def run_setup(*, scene_only: bool = False, offline: bool = False) -> int:
    """Install what this computer can run and say what that is; 0 unless a step failed."""
    from .webapp import install_node_modules

    device = accelerator()
    gpu_stages = wants_gpu_stages(device, scene_only=scene_only)
    try:
        if gpu_stages:
            print("=== Python packages of the GPU stages ===", flush=True)
            install_packages()
        print("=== model files ===", flush=True)
        install_models(gpu_stages, offline)
        print("=== web app ===", flush=True)
        try:
            install_node_modules()
            web_app = "ready: start it with `uv run kinesia app`"
        except RuntimeError as error:
            web_app = f"not ready: {error}"
    except (RuntimeError, subprocess.CalledProcessError) as error:
        print(f"kinesia setup: {error}", file=sys.stderr)
        return 1
    print(summary(device, web_app))
    return 0
