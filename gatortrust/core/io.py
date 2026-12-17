from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch


def content_hash(value):
    """Device-independent digest including tensor shape/dtype and mapping order."""
    digest = hashlib.sha256()

    def update(item):
        if isinstance(item, torch.Tensor):
            tensor = item.detach().cpu().contiguous()
            digest.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
            # NumPy cannot represent bfloat16. Preserve the bits and the dtype tag above.
            raw = tensor.view(torch.int16) if tensor.dtype == torch.bfloat16 else tensor
            digest.update(raw.numpy().tobytes())
        elif isinstance(item, dict):
            for key, child in item.items():
                update(str(key))
                update(child)
        elif isinstance(item, (list, tuple)):
            digest.update(str(len(item)).encode())
            for child in item:
                update(child)
        else:
            digest.update(
                json.dumps(item, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
            )
        digest.update(b"\0")

    update(value)
    return digest.hexdigest()


def atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".writing-")
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def load_tensors(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def write_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
