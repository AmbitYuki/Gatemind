from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch


def save_checkpoint(model, path: str, extra: Optional[Dict[str, Any]] = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"trainable": model.trainable_state_dict(), "extra": extra or {}}, path)


def load_checkpoint(model, path: str, map_location: str = "cpu") -> Dict[str, Any]:
    blob = torch.load(path, map_location=map_location)
    model.load_trainable_state_dict(blob["trainable"])
    return blob.get("extra", {})
