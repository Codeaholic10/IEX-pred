"""Keep downloads, caches and temporary files inside the project folder.

Hugging Face model weights, torch, matplotlib and CUDA kernel caches, pip's
download cache and temporary files all default to the user's home folder on the
system drive. This points every one of them at .cache/ in the repo (git-ignored)
instead, so the project never fills C:. Cache variables you have set yourself
are kept; temporary files always go to .cache/tmp.

Imported by src/__init__.py, so it applies to every `python -m src...` command
and to the tests, before any library reads these variables.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

CACHE = Path(__file__).resolve().parents[1] / ".cache"

CACHE_VARS = {
    "HF_HOME": "huggingface",
    "TORCH_HOME": "torch",
    "XDG_CACHE_HOME": "xdg",
    "MPLCONFIGDIR": "matplotlib",
    "CUDA_CACHE_PATH": "nvidia",
    "TRITON_CACHE_DIR": "triton",
    "PIP_CACHE_DIR": "pip",
}
TMP = CACHE / "tmp"

for _var, _sub in CACHE_VARS.items():
    os.environ.setdefault(_var, str(CACHE / _sub))

TMP.mkdir(parents=True, exist_ok=True)
for _var in ("TMP", "TEMP", "TMPDIR"):
    os.environ[_var] = str(TMP)
tempfile.tempdir = str(TMP)
