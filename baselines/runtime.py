"""Run-time helpers for external baselines: pinned clones (never committed) and minimal pip installs."""

import importlib
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict


def clone_pinned(url: str, sha: str, name: str) -> Path:
    """Clone `url` at commit `sha` into the temp dir once per machine and return its path."""
    root = Path(tempfile.gettempdir()) / f"{name}_{sha}"
    if not (root / ".git").exists():
        subprocess.check_call(["git", "clone", "-q", url, str(root)])
        subprocess.check_call(["git", "-C", str(root), "checkout", "-q", sha])
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if not head.startswith(sha):
        raise RuntimeError(f"{root} is at {head}, expected {sha}")
    print(f"[ext] {name} @ {head[:12]} -> {root}", flush=True)
    return root


def pip_ensure(reqs: Dict[str, str]) -> None:
    """pip-install the missing {import_name: pip_spec} without letting pip touch numpy/torch/transformers."""
    missing = [spec for mod, spec in reqs.items() if importlib.util.find_spec(mod) is None]
    if not missing:
        return
    import numpy
    import torch
    import transformers

    pins = Path(tempfile.mkstemp(suffix="_constraints.txt")[1])
    pins.write_text(
        f"numpy=={numpy.__version__}\ntorch=={torch.__version__}\ntransformers=={transformers.__version__}\n"
    )
    print(f"[ext] pip install {missing} (pinned numpy/torch/transformers)", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "--no-input", "-c", str(pins), *missing])
    importlib.invalidate_caches()
