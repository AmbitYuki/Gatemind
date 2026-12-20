"""Factory helpers shared by the command-line scripts."""
from __future__ import annotations

from typing import Optional

from gatemind.config import Config
from gatemind.tokenization.text import TextTokenizer, build_text_tokenizer


def resolve_device(name: str = "auto") -> str:
    import torch

    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_tokenizer(cfg: Config) -> TextTokenizer:
    kind = "hf" if cfg.backbone.kind == "hf" else "hash"
    return build_text_tokenizer(kind, cfg.backbone.tokenizer or cfg.backbone.name, cfg.backbone.tiny_vocab)


def build_model(cfg: Config, device: str = "cpu", use_frames: bool = False, train_base: Optional[bool] = None):
    from gatemind.models.gatemind import GateMind
    from gatemind.tokenization.alignment import ConvFrameEncoder

    tok = build_tokenizer(cfg)
    frame_encoder = ConvFrameEncoder(d_out=128) if use_frames else None
    base = cfg.backbone.kind == "tiny" if train_base is None else train_base
    model = GateMind(cfg, tok, frame_encoder=frame_encoder, field_source="frame" if use_frames else "state", train_base=base)
    return model.to(device)
