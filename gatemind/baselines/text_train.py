"""Training utilities of the text baselines: oracle-labelled prompt/completion corpora, SFT, and text-level GRPO."""
from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np

from gatemind.baselines.text import SERIALIZERS, directive_to_json, parse_directive
from gatemind.config import Config, arena_preset
from gatemind.models import functional as Fn
from gatemind.oracle.search import SearchOracle
from gatemind.scripted.registry import build_scripted
from gatemind.sim.env import GateContestEnv
from gatemind.training.rollout import BranchContext, BranchEvaluator, BranchJob
from gatemind.utils.seeding import make_rng


def collect_text_pairs(cfg: Config, serializer: str, n_pairs: int, arenas: Sequence[str], opponents: Sequence[str], seed: int = 0, explore: float = 0.15) -> List[Tuple[str, str]]:
    """Oracle-labelled (prompt, completion) pairs collected from matches against scripted rivals."""
    from gatemind.oracle.dataset import _perturb
    from gatemind.sim.observation import Directive

    serialize = SERIALIZERS[serializer]
    oracle = SearchOracle(cfg.tokenizer, cfg.heads, cfg.stage1.oracle_beam, cfg.stage1.oracle_fp_iters)
    rng = make_rng("text-corpus", serializer, seed)
    pairs: List[Tuple[str, str]] = []
    while len(pairs) < n_pairs:
        arena = arenas[int(rng.integers(len(arenas)))]
        rival = build_scripted(opponents[int(rng.integers(len(opponents)))])
        env = GateContestEnv(arena_preset(arena, cfg.arena), cfg.executor)
        env.reset(int(rng.integers(2**31)))
        ego = int(rng.integers(2))
        rival.reset(1 - ego, 0)
        while not env.done and len(pairs) < n_pairs:
            obs = env.observe(ego)
            eta = env.eta(obs)
            res = oracle.label(obs, eta)
            pairs.append((serialize(obs, eta), directive_to_json(res.objective, res.mode, obs.n_gates)))
            d = _perturb(Directive(res.objective, res.mode), obs, rng, explore)
            env.submit(ego, d, 0.1)
            o_obs = env.observe(1 - ego)
            env.submit(1 - ego, rival.act(o_obs, env.eta(o_obs)), 0.005)
            env.advance(cfg.timing.t_c)
    return pairs


class HFGenerator:
    """``generate(prompt) -> completion`` backed by a causal LM and its tokenizer."""

    def __init__(self, model, tokenizer, max_new_tokens: int = 160, temperature: float = 0.0, device: str = "cuda"):
        self.model, self.tok, self.max_new, self.temperature, self.device = model, tokenizer, max_new_tokens, temperature, device

    def __call__(self, prompt: str) -> str:
        import torch

        enc = self.tok(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=self.temperature > 0, temperature=max(self.temperature, 1e-5),
                                      pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def count(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"])


def build_text_model(name: str, lora_rank: int = 16, lora_alpha: int = 32, dtype: str = "bfloat16", device: str = "cuda"):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=getattr(torch, dtype))
    model = get_peft_model(model, LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                                             task_type="CAUSAL_LM"))
    return model.to(device), tok


def train_text_sft(model, tok, pairs: Sequence[Tuple[str, str]], epochs: int = 2, batch_size: int = 8, lr: float = 2e-4, device: str = "cuda",
                   max_len: int = 4096, log_every: int = 25) -> List[float]:
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    total = epochs * math.ceil(len(pairs) / batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1.0 + math.cos(math.pi * s / max(total, 1))))
    rng = np.random.default_rng(0)
    losses: List[float] = []
    step = 0
    model.train()
    for _ in range(epochs):
        order = rng.permutation(len(pairs))
        for s in range(0, len(pairs), batch_size):
            ids, labels = [], []
            for i in order[s:s + batch_size]:
                p = tok(pairs[i][0] + "\n", add_special_tokens=False)["input_ids"]
                c = tok(pairs[i][1], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
                seq = (p + c)[:max_len]
                ids.append(seq)
                labels.append(([-100] * len(p) + c)[:max_len])
            L = max(len(x) for x in ids)
            pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
            x = torch.tensor([a + [pad] * (L - len(a)) for a in ids], device=device)
            y = torch.tensor([a + [-100] * (L - len(a)) for a in labels], device=device)
            att = torch.tensor([[1] * len(a) + [0] * (L - len(a)) for a in ids], device=device)
            loss = model(input_ids=x, attention_mask=att, labels=y).loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            step += 1
            losses.append(loss.item())
            if step % log_every == 0:
                print(f"[text-sft] step {step}/{total} loss {loss.item():.4f}")
    return losses


class TextGRPOTrainer:
    """Group-relative policy optimisation on completions of the compact-text commander.

    ``aggregate='mean'`` uses one opponent (Text-GRPO); ``aggregate='softmin'`` uses the league soft-min (Text-GRPO-League).
    Malformed completions receive ``invalid_return``.
    """

    def __init__(self, model, tok, cfg: Config, serializer: str, league_sampler: Callable[[int], List[Any]], aggregate: str = "mean", device: str = "cuda",
                 invalid_return: float = -50.0, max_new_tokens: int = 160):
        self.model, self.tok, self.cfg, self.device = model, tok, cfg, device
        self.serialize = SERIALIZERS[serializer]
        self.sampler = league_sampler
        self.aggregate = aggregate
        self.invalid_return = invalid_return
        self.max_new = max_new_tokens
        self.opt = __import__("torch").optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg.stage2.lr)
        self.rng = np.random.default_rng(cfg.seed)
        lat = cfg.timing.t0 + cfg.timing.tau_p * 450 + cfg.timing.t_decode_token * 80
        self.evaluators: Dict[str, BranchEvaluator] = {}
        self.latency = lat

    def _evaluator(self, arena: str) -> BranchEvaluator:
        if arena not in self.evaluators:
            ctx = BranchContext(arena_preset(arena, self.cfg.arena), self.cfg.executor, self.cfg.timing, self.cfg.stage2, self.latency)
            self.evaluators[arena] = BranchEvaluator(ctx, 1)
        return self.evaluators[arena]

    def step(self, records: Sequence[Tuple[Any, int, str, str]]) -> Dict[str, float]:
        """``records``: (env snapshot, ego team, arena name, prompt) tuples. Returns training statistics."""
        import torch
        import torch.nn.functional as F

        s2 = self.cfg.stage2
        total_loss, mean_ret, valid = 0.0, 0.0, 0.0
        self.opt.zero_grad(set_to_none=True)
        for snap, ego, arena, prompt in records:
            enc = self.tok(prompt + "\n", return_tensors="pt").to(self.device)
            self.model.eval()
            with torch.no_grad():
                gen = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=True, temperature=1.0, num_return_sequences=s2.group_size,
                                          pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
            comp = gen[:, enc["input_ids"].shape[1]:]
            texts = self.tok.batch_decode(comp, skip_special_tokens=True)
            opponents = self.sampler(s2.opponents_per_group)
            seeds = [int(self.rng.integers(2**31)) for _ in opponents]
            R = np.full((s2.group_size, len(opponents)), self.invalid_return)
            jobs, slots = [], []
            n_veh, n_gates = self.cfg.arena.team_size, self.cfg.arena.n_gates
            for g, text in enumerate(texts):
                d = parse_directive(text, n_veh, n_gates)
                if d is None:
                    continue
                for r, (opp, seed) in enumerate(zip(opponents, seeds)):
                    jobs.append(BranchJob(snap, ego, d, opp, seed))
                    slots.append((g, r))
            if jobs:
                for (g, r), val in zip(slots, self._evaluator(arena).evaluate(jobs)):
                    R[g, r] = val
            valid += len(jobs) / max(R.size, 1)
            agg = Fn.softmin_aggregate(Fn.NumpyOps(), R, s2.softmin_lambda, axis=-1) if self.aggregate == "softmin" else R.mean(axis=-1)
            adv = torch.as_tensor((agg - agg.mean()) / (agg.std() + 1e-6), device=self.device, dtype=torch.float32)
            mean_ret += float(agg.mean())
            self.model.train()
            full = torch.cat([enc["input_ids"].expand(s2.group_size, -1), comp], dim=1)
            mask = torch.ones_like(full)
            mask[:, enc["input_ids"].shape[1]:] = (comp != (self.tok.pad_token_id if self.tok.pad_token_id is not None else -1)).long()
            logits = self.model(input_ids=full, attention_mask=mask).logits[:, enc["input_ids"].shape[1] - 1:-1]
            logp = torch.log_softmax(logits.float(), -1).gather(-1, comp.unsqueeze(-1)).squeeze(-1)
            cmask = mask[:, enc["input_ids"].shape[1]:].float()
            seq_logp = (logp * cmask).sum(-1) / cmask.sum(-1).clamp(min=1)
            loss = -(adv * seq_logp).mean() / len(records)
            loss.backward()
            total_loss += loss.item()
        torch.nn.utils.clip_grad_norm_([p for p in self.model.parameters() if p.requires_grad], self.cfg.stage2.grad_clip)
        self.opt.step()
        return {"loss": total_loss, "mean_return": mean_ret / len(records), "valid_fraction": valid / len(records)}
