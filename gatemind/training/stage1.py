"""Stage 1: oracle distillation of the commander."""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from gatemind.config import Config
from gatemind.models.batch import to_torch
from gatemind.models.gatemind import GateMind
from gatemind.tokenization.scene import SceneFeatures, collate
from gatemind.training.losses import stage1_loss
from gatemind.utils.checkpoint import save_checkpoint


@torch.no_grad()
def evaluate_distillation(model: GateMind, items: Sequence[SceneFeatures], cfg: Config, device, batch_size: int = 64) -> Dict[str, float]:
    model.eval()
    hits_obj = hits_mode = total = 0
    for i in range(0, len(items), batch_size):
        batch = to_torch(collate(items[i:i + batch_size]), model.text_tokenizer, cfg.tokenizer, device)
        out = model(batch)
        hits_obj += (out.log_P.argmax(-1) == batch.label_objective).sum().item()
        hits_mode += (out.mode_logits.argmax(-1) == batch.label_mode).sum().item()
        total += batch.label_objective.numel()
    return {"objective_acc": hits_obj / max(total, 1), "mode_acc": hits_mode / max(total, 1)}


def train_stage1(model: GateMind, features: List[SceneFeatures], cfg: Config, device: torch.device | str, out_dir: Optional[str] = None, val_fraction: float = 0.02,
                 log_every: int = 50) -> List[Dict[str, float]]:
    s1 = cfg.stage1
    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(len(features))
    n_val = max(int(len(features) * val_fraction), 1) if len(features) > 50 else 0
    val = [features[i] for i in order[:n_val]]
    train = [features[i] for i in order[n_val:]]
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=s1.lr, weight_decay=s1.weight_decay)
    steps_per_epoch = math.ceil(len(train) / s1.batch_size)
    total_steps = steps_per_epoch * s1.epochs
    warmup = max(int(0.03 * total_steps), 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1.0 + math.cos(math.pi * (s - warmup) / max(total_steps - warmup, 1))))
    history: List[Dict[str, float]] = []
    step = 0
    t0 = time.time()
    for epoch in range(s1.epochs):
        model.train()
        perm = rng.permutation(len(train))
        for b in range(steps_per_epoch):
            items = [train[i] for i in perm[b * s1.batch_size:(b + 1) * s1.batch_size]]
            batch = to_torch(collate(items), model.text_tokenizer, cfg.tokenizer, device)
            out = model(batch)
            loss, stats = stage1_loss(model, out, batch, s1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, s1.grad_clip)
            opt.step()
            sched.step()
            step += 1
            stats.update({"step": step, "epoch": epoch, "lr": sched.get_last_lr()[0], "elapsed": time.time() - t0})
            history.append(stats)
            if step % log_every == 0:
                print(f"[stage1] step {step}/{total_steps} loss {stats['loss']:.4f} dir {stats['dir']:.4f} int {stats['intent']:.4f} bud {stats['budget']:.4f}")
        if val:
            metrics = evaluate_distillation(model, val, cfg, device)
            print(f"[stage1] epoch {epoch} validation {metrics}")
            history[-1].update({f"val_{k}": v for k, v in metrics.items()})
        if out_dir:
            save_checkpoint(model, str(Path(out_dir) / "stage1.pt"), {"epoch": epoch, "step": step})
    return history
