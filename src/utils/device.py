"""Device selection: Apple MPS > CUDA > CPU (or an explicit choice)."""
from __future__ import annotations

import torch


def get_device(preference: str = "auto") -> torch.device:
    if preference not in ("auto", None):
        return torch.device(preference)
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")
