#!/usr/bin/env python3
"""Create .venv and install PyTorch (CUDA -> XPU -> CPU) + requirements.txt across Windows, macOS, and Linux."""

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

VENV_DIR = Path(".venv")
TORCH_PACKAGES = ["torch", "torchvision"]  # Add "torchaudio" if your project needs it
REQUIREMENTS_FILE = Path("requirements.txt")


def venv_python() -> Path:
    if platform.system() == "Windows":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def run(cmd: list[str]) -> None:
    print(f"> {' '.join(cmd)}")
    subprocess.check_call(cmd)


def detect_cuda_index() -> str | None:
    """Return the best matching PyTorch CUDA wheel index if an NVIDIA GPU driver is present."""
    if platform.system() == "Darwin":
        return None
    if not shutil.which("nvidia-smi"):
        return None

    try:
        output = subprocess.check_output(
            ["nvidia-smi"], text=True, stderr=subprocess.DEVNULL
        )
        match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", output)
        if match:
            major, minor = int(match.group(1)), int(match.group(2))
            cuda_ver = (major, minor)
            # PyTorch 2.15 stable selector lists CUDA 13.2 and 12.8
            if cuda_ver >= (13, 2):
                return "https://download.pytorch.org/whl/cu132"
            if cuda_ver >= (12, 8):
                return "https://download.pytorch.org/whl/cu128"
    except Exception:
        pass

    return "https://download.pytorch.org/whl/cu132"


def detect_xpu() -> bool:
    """Return True if an Intel GPU (Arc / Data Center / integrated Xe) is detected."""
    system = platform.system()
    if system == "Darwin":
        return False

    if shutil.which("xpu-smi"):
        try:
            subprocess.check_output(["xpu-smi", "discovery"], stderr=subprocess.DEVNULL)
            return True
        except Exception:
            pass

    if system == "Linux":
        # Check PCI devices via lspci or sysfs vendor ID (0x8086 = Intel)
        if shutil.which("lspci"):
            try:
                out = subprocess.check_output(
                    ["lspci"], text=True, stderr=subprocess.DEVNULL
                ).lower()
                if any(k in out for k in ("vga", "display", "3d")) and "intel" in out:
                    return True
            except Exception:
                pass
        for vendor_file in Path("/sys/class/drm").glob("card*/device/vendor"):
            try:
                if vendor_file.read_text().strip().lower() == "0x8086":
                    return True
            except Exception:
                pass

    elif system == "Windows":
        try:
            out = subprocess.check_output(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name",
                ],
                text=True,
                stderr=subprocess.DEVNULL,
            ).lower()
            if "intel" in out:
                return True
        except Exception:
            pass

    return False


def get_torch_index() -> tuple[str, str | None]:
    """Return (backend_label, index_url). None means default PyPI (used on macOS)."""
    if platform.system() == "Darwin":
        return "macOS (default PyPI / MPS)", None

    cuda_url = detect_cuda_index()
    if cuda_url:
        return f"CUDA ({cuda_url.rsplit('/', 1)[-1]})", cuda_url

    if detect_xpu():
        return "Intel XPU", "https://download.pytorch.org/whl/xpu"

    return "CPU", "https://download.pytorch.org/whl/cpu"


def main() -> None:
    uv_bin = shutil.which("uv")
    backend_name, index_url = get_torch_index()
    print(f"OS: {platform.system()} ({platform.machine()})")
    print(f"Installer: {'uv' if uv_bin else 'venv + pip'}")
    print(f"Selected PyTorch backend: {backend_name}")

    if uv_bin:
        if not VENV_DIR.exists():
            run([uv_bin, "venv", str(VENV_DIR)])

        py = str(venv_python())
        torch_cmd = [uv_bin, "pip", "install", "--python", py, *TORCH_PACKAGES]
        if index_url:
            torch_cmd += ["--index-url", index_url]
        run(torch_cmd)

        if REQUIREMENTS_FILE.exists():
            run(
                [uv_bin, "pip", "install", "--python", py, "-r", str(REQUIREMENTS_FILE)]
            )
    else:
        if not VENV_DIR.exists():
            run([sys.executable, "-m", "venv", str(VENV_DIR)])

        py = str(venv_python())
        run([py, "-m", "pip", "install", "--upgrade", "pip"])

        torch_cmd = [py, "-m", "pip", "install", *TORCH_PACKAGES]
        if index_url:
            torch_cmd += ["--index-url", index_url]
        run(torch_cmd)

        if REQUIREMENTS_FILE.exists():
            run([py, "-m", "pip", "install", "-r", str(REQUIREMENTS_FILE)])

    # Quick verification inside the newly created environment
    verify_code = (
        "import torch; "
        "print('PyTorch:', torch.__version__, "
        "'| CUDA:', torch.cuda.is_available(), "
        "'| XPU:', getattr(torch, 'xpu', None) is not None and torch.xpu.is_available(), "
        "'| MPS:', hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())"
    )
    run([str(venv_python()), "-c", verify_code])


if __name__ == "__main__":
    main()
