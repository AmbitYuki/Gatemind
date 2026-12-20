"""Typed configuration for every module, with YAML loading and recursive overrides."""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml


@dataclass
class TimingConfig:
    t_c: float = 1.0
    t_lat: float = 0.5
    delta_ema: float = 0.9
    t0: float = 0.060
    tau_p: float = 3.0e-4
    t_tokenize: float = 0.008
    t_decode_token: float = 0.024


@dataclass
class ArenaConfig:
    name: str = "open"
    size: Tuple[float, float, float] = (24.0, 16.0, 4.0)
    n_gates: int = 6
    gate_radius: Tuple[float, float] = (0.6, 0.8)
    n_static: int = 8
    n_moving: int = 0
    n_wind: int = 0
    team_size: int = 4
    match_length: float = 90.0
    v_max: float = 5.0
    a_max: float = 6.0
    dt: float = 0.05
    lambda_gate: float = 10.0
    lambda_arrive: float = 25.0
    uav_radius: float = 0.35
    drag: float = 0.4
    accel_noise: float = 0.05
    arrive_radius: float = 1.0
    wind_range: Tuple[float, float] = (1.5, 3.0)
    slide_speed: Tuple[float, float] = (0.8, 1.5)
    symmetric: bool = True


@dataclass
class ExecutorConfig:
    approach_dist: float = 1.6
    exit_dist: float = 1.2
    standoff_dist: float = 2.2
    detour_offset: float = 1.4
    kp: float = 1.6
    kd: float = 2.4
    speed_scale: Tuple[float, float, float, float] = (1.0, 0.4, 0.8, 0.0)
    cbf_alpha1: float = 3.0
    cbf_alpha2: float = 4.0
    cbf_margin_static: float = 0.15
    cbf_margin_pair: float = 0.2
    cbf_range: float = 4.0
    qp_sweeps: int = 12
    qp_dual_cap: float = 1.0e3
    intervention_threshold: float = 0.1
    intervention_debounce: float = 0.5


@dataclass
class TokenizerConfig:
    n_freq: int = 8
    freq_min: float = 1.0
    freq_max: float = 64.0
    field_height: int = 24
    field_width: int = 32
    patch: int = 4
    n_field_tokens: int = 16
    kernel_alpha: float = 0.85
    sigma0: float = 1.35
    sigma_kappa: float = 0.3
    sigma_perp: float = 0.9
    tau_c: float = 3.2
    kappa_c: float = 1.0
    budget: int = 20
    event_len: int = 6
    event_tokens: int = 8
    prefix_tokens: int = 25
    tau_m: float = 5.0
    salience_temp: float = 0.5
    pin_objectives: bool = True
    n_attr: int = 16


@dataclass
class HeadConfig:
    sinkhorn_eps: float = 0.2
    sinkhorn_iters: int = 20
    kappa_eta: float = 0.15
    tau_s: float = 0.5
    kappa_w: float = 1.0
    d_head: int = 128
    eta_cap: float = 60.0


@dataclass
class BackboneConfig:
    kind: str = "tiny"
    name: str = "Qwen/Qwen2.5-1.5B"
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    dtype: str = "bfloat16"
    tiny_dim: int = 128
    tiny_layers: int = 4
    tiny_heads: int = 4
    tiny_vocab: int = 4096
    tiny_max_len: int = 256
    tokenizer: Optional[str] = None


@dataclass
class Stage1Config:
    epochs: int = 3
    lr: float = 2.0e-4
    batch_size: int = 64
    weight_decay: float = 0.01
    lambda_int: float = 0.5
    lambda_game: float = 0.1
    lambda_align: float = 0.1
    lambda_budget: float = 1.0
    corpus_size: int = 120_000
    grad_clip: float = 1.0
    oracle_beam: int = 64
    oracle_fp_iters: int = 2000


@dataclass
class Stage2Config:
    iterations: int = 300
    snapshots_per_iter: int = 64
    group_size: int = 8
    opponents_per_group: int = 4
    horizon: float = 8.0
    softmin_lambda: float = 2.0
    clip_eps: float = 0.2
    kl_beta: float = 0.02
    lr: float = 2.0e-5
    ppo_epochs: int = 1
    minibatch: int = 16
    beta_progress: float = 20.0
    beta_safety: float = 0.5
    lambda_int: float = 0.5
    lambda_game: float = 0.1
    grad_clip: float = 1.0
    continuation: str = "hungarian"
    collect_matches_per_iter: int = 4
    snapshot_stride: int = 4
    buffer_size: int = 4096
    workers: int = 1


@dataclass
class LeagueConfig:
    max_size: int = 16
    pfsp_p: float = 2.0
    exploiter_every: int = 50
    exploiter_margin: float = 5.0
    exploiter_steps: int = 50_000
    exploiter_eval_matches: int = 16
    snapshot_every: int = 25
    exploiter_net_dim: int = 128
    wr_ema: float = 0.9
    initial: Tuple[str, ...] = ("greedy", "rush", "flank", "never_yield")


@dataclass
class EvalConfig:
    matches_per_pair: int = 200
    arenas: Tuple[str, ...] = ("open", "dynamic", "windy")
    seen: Tuple[str, ...] = ("greedy", "rush", "flank", "never_yield")
    unseen: Tuple[str, ...] = ("blocker", "lure", "mirror", "indep_rl")
    exploiter_steps: int = 2_000_000
    exploiter_count: int = 3
    indep_rl_checkpoint: Optional[str] = None


@dataclass
class Config:
    timing: TimingConfig = field(default_factory=TimingConfig)
    arena: ArenaConfig = field(default_factory=ArenaConfig)
    executor: ExecutorConfig = field(default_factory=ExecutorConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    heads: HeadConfig = field(default_factory=HeadConfig)
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)
    league: LeagueConfig = field(default_factory=LeagueConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    seed: int = 0
    output_dir: str = "runs/default"


def _coerce(template: Any, value: Any) -> Any:
    if isinstance(template, tuple) and isinstance(value, (list, tuple)):
        return tuple(value)
    return value


def _merge(obj: Any, overrides: Dict[str, Any]) -> Any:
    for key, value in overrides.items():
        if not hasattr(obj, key):
            raise KeyError(f"unknown configuration key '{key}' for {type(obj).__name__}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(obj, key, _coerce(current, value))
    return obj


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Config:
    cfg = Config()
    if path is not None:
        data = yaml.safe_load(Path(path).read_text()) or {}
        _merge(cfg, data)
    if overrides:
        _merge(cfg, overrides)
    return cfg


def arena_preset(name: str, base: Optional[ArenaConfig] = None) -> ArenaConfig:
    cfg = dataclasses.replace(base) if base is not None else ArenaConfig()
    presets = {
        "open": dict(n_moving=0, n_wind=0),
        "dynamic": dict(n_moving=4, n_wind=0),
        "windy": dict(n_moving=4, n_wind=3),
    }
    if name not in presets:
        raise KeyError(f"unknown arena preset '{name}'")
    for key, value in presets[name].items():
        setattr(cfg, key, value)
    cfg.name = name
    return cfg


def dump_config(cfg: Config, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(dataclasses.asdict(cfg), sort_keys=False))
