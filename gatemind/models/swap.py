from __future__ import annotations

from contextlib import contextmanager
from typing import Dict

import torch
import torch.nn as nn


@contextmanager
def use_parameters(model: nn.Module, state: Dict[str, torch.Tensor]):
    """Temporarily loads ``state`` (a subset of named parameters) into ``model`` and restores the originals on exit."""
    params = dict(model.named_parameters())
    backup = {k: params[k].data.clone() for k in state}
    try:
        for k, v in state.items():
            params[k].data.copy_(v.to(params[k].device, params[k].dtype))
        yield model
    finally:
        for k, v in backup.items():
            params[k].data.copy_(v)
