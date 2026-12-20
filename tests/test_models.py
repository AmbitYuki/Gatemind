import unittest

import numpy as np

try:
    import torch
except ImportError:
    torch = None

from gatemind.config import arena_preset, load_config
from gatemind.models import functional as Fn
from gatemind.sim.env import GateContestEnv
from gatemind.sim.observation import Directive
from gatemind.tokenization.scene import SceneEncoder, collate


def _need_torch():
    if torch is None:
        raise unittest.SkipTest("torch is not installed")


def _need_autograd():
    _need_torch()
    if getattr(torch, "_IS_FAKE", False):
        raise unittest.SkipTest("autograd required")


def _cfg():
    cfg = load_config()
    cfg.backbone.kind = "tiny"
    cfg.backbone.tiny_dim, cfg.backbone.tiny_layers, cfg.backbone.tiny_heads = 64, 2, 4
    return cfg


def _batch(model, cfg, n=3, with_labels=False):
    from gatemind.models.batch import to_torch
    from gatemind.oracle.dataset import collect_episode

    if with_labels:
        feats = collect_episode(cfg, "dynamic", "greedy", 1, 0, 0.1)[:n]
    else:
        feats = []
        for team, name in zip(range(n), ("open", "dynamic", "windy")):
            env = GateContestEnv(arena_preset(name))
            env.reset(team)
            for t in range(2):
                env.submit(t, Directive(np.array([0, 1, 2, 3]), np.zeros(4, dtype=np.int64)), 0.0)
            env.advance(3.0)
            obs = env.observe(0)
            feats.append(SceneEncoder(cfg.tokenizer).encode(obs, env.eta(obs)))
    return to_torch(collate(feats), model.text_tokenizer, cfg.tokenizer, "cpu")


def test_torch_functional_matches_numpy_reference():
    _need_torch()
    rng = np.random.default_rng(0)
    A, valid = rng.normal(size=(2, 4, 7)).astype(np.float32), np.ones((2, 4, 7), np.float32)
    valid[:, :, 3] = 0.0
    log_nu = Fn.masked_log_softmax(Fn.NumpyOps(), rng.normal(size=(2, 7)).astype(np.float32), valid.max(1))
    ref = Fn.sinkhorn_log_plan(Fn.NumpyOps(), A, valid, log_nu, 0.2, 20)
    got = Fn.sinkhorn_log_plan(Fn.torch_ops(), torch.as_tensor(A), torch.as_tensor(valid), torch.as_tensor(log_nu), 0.2, 20)
    assert np.allclose(ref, got.numpy(), atol=1e-4)
    eta = rng.uniform(1, 30, size=(2, 4, 7)).astype(np.float32)
    w = rng.uniform(0, 1, size=eta.shape).astype(np.float32)
    ref = Fn.soft_arrival(Fn.NumpyOps(), w, eta, 0.5, 60.0)
    got = Fn.soft_arrival(Fn.torch_ops(), torch.as_tensor(w), torch.as_tensor(eta), 0.5, 60.0)
    assert np.allclose(ref, got.numpy(), atol=1e-4)


def test_forward_shapes_token_budget_and_row_stochastic_plan():
    _need_torch()
    from gatemind.builders import build_model

    cfg = _cfg()
    model = build_model(cfg, "cpu")
    batch = _batch(model, cfg)
    out = model(batch)
    assert out.n_tokens == model.n_tokens(4, 4) == 118
    P = out.log_P.exp().detach().numpy()
    assert P.shape == (3, 4, 7) and np.allclose(P.sum(-1), 1.0, atol=1e-5)
    assert np.all(P[batch.mask_own.numpy() == 0] < 1e-6)
    assert np.allclose(out.log_Q.exp().detach().numpy().sum(-1), 1.0, atol=1e-5)
    assert out.heads.value.shape == (3,) and out.pooled.shape == (3, model.hidden_size)


def test_salience_keeps_pinned_entities_and_respects_budget():
    _need_torch()
    from gatemind.builders import build_model

    cfg = _cfg()
    model = build_model(cfg, "cpu")
    batch = _batch(model, cfg)
    ent = model.entity(batch.attrs, batch.attr_mask, batch.types, batch.ids)
    idx, sel_valid, gate, soft_count, _ = model.salience(ent, batch.entity_mask, batch.pinned, cfg.tokenizer.budget)
    assert idx.shape[1] == cfg.tokenizer.budget
    for b in range(idx.shape[0]):
        kept = set(idx[b].numpy().tolist())
        assert set(np.nonzero(batch.pinned[b].numpy())[0].tolist()) <= kept
    assert np.all(gate.numpy() > 0.0) and np.all(gate.numpy() <= 1.0 + 1e-6)


def test_log_prob_matches_manual_sum_and_kl_properties():
    _need_torch()
    from gatemind.builders import build_model
    from gatemind.models.policy import entropy, kl_to_reference, log_prob, sample_directives

    cfg = _cfg()
    model = build_model(cfg, "cpu")
    out = model(_batch(model, cfg, n=2))
    obj, mode = sample_directives(out, 6, torch.Generator().manual_seed(0))
    lp = log_prob(out, obj, mode).detach().numpy()
    P, M = out.log_P.detach().numpy(), torch.log_softmax(out.mode_logits, -1).detach().numpy()
    o, m = obj.numpy(), mode.numpy()
    manual = np.array([[sum(P[b, i, o[b, g, i]] + M[b, i, m[b, g, i]] for i in range(4)) for g in range(6)] for b in range(2)])
    assert np.allclose(lp, manual, atol=1e-4)
    assert np.allclose(kl_to_reference(out, out).detach().numpy(), 0.0, atol=1e-6)
    assert np.all(entropy(out).detach().numpy() >= 0.0)


def test_checkpoint_roundtrip_and_parameter_swap(tmp_path=None):
    _need_torch()
    import tempfile, os
    from gatemind.builders import build_model
    from gatemind.models.swap import use_parameters
    from gatemind.utils.checkpoint import load_checkpoint, save_checkpoint

    cfg = _cfg()
    model = build_model(cfg, "cpu")
    batch = _batch(model, cfg, n=2)
    before = model(batch).log_P.detach().numpy().copy()
    state = model.trainable_state_dict()
    path = os.path.join(tempfile.mkdtemp(), "m.pt")
    save_checkpoint(model, path)
    name = next(iter(state))
    other = {k: v.clone() * 0.0 + 0.1 for k, v in state.items()}
    with use_parameters(model, other):
        swapped = model(batch).log_P.detach().numpy()
    after = model(batch).log_P.detach().numpy()
    assert np.allclose(before, after) and not np.allclose(before, swapped)
    load_checkpoint(model, path)
    assert np.allclose(before, model(batch).log_P.detach().numpy())


def test_mappo_policy_net_forward_and_action_evaluation():
    _need_torch()
    from gatemind.builders import build_model
    from gatemind.models.policy_net import DirectivePolicyNet

    cfg = _cfg()
    model = build_model(cfg, "cpu")
    batch = _batch(model, cfg, n=2)
    net = DirectivePolicyNet(cfg.tokenizer, d_model=32, layers=1)
    out = net(batch)
    assert np.allclose(out.log_pi.exp().detach().numpy().sum(-1), 1.0, atol=1e-5)
    obj = out.log_pi.argmax(-1)
    mode = out.mode_logits.argmax(-1)
    lp, ent, val = net.evaluate_actions(batch, obj, mode)
    assert lp.shape == (2,) and ent.shape == (2,) and val.shape == (2,)


def test_gradients_reach_salience_scorer_lora_and_heads():
    _need_autograd()
    from gatemind.builders import build_model
    from gatemind.training.losses import stage1_loss

    cfg = _cfg()
    cfg.backbone.tiny_dim = 64
    model = build_model(cfg, "cpu", train_base=False)
    batch = _batch(model, cfg, n=4, with_labels=True)
    out = model(batch)
    loss, _ = stage1_loss(model, out, batch, cfg.stage1)
    loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if p.requires_grad}
    assert any("salience" in n and g is not None and g.abs().sum() > 0 for n, g in grads.items())
    assert any("lora_b" in n and g is not None and g.abs().sum() > 0 for n, g in grads.items())
    assert any("heads" in n and g is not None for n, g in grads.items())
    assert all(p.grad is None for n, p in model.named_parameters() if not p.requires_grad)


def test_stage1_overfits_a_small_batch():
    _need_autograd()
    from gatemind.builders import build_model
    from gatemind.training.losses import stage1_loss

    cfg = _cfg()
    torch.manual_seed(0)
    model = build_model(cfg, "cpu", train_base=True)
    batch = _batch(model, cfg, n=8, with_labels=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-3)
    first = last = None
    for step in range(80):
        out = model(batch)
        loss, stats = stage1_loss(model, out, batch, cfg.stage1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        first = stats["dir"] if first is None else first
        last = stats["dir"]
    assert last < 0.5 * first


def test_cgro_loss_with_zero_advantage_reduces_to_kl_and_auxiliary_terms():
    _need_torch()
    from gatemind.builders import build_model
    from gatemind.models.policy import log_prob, sample_directives
    from gatemind.training.losses import cgro_loss

    cfg = _cfg()
    model = build_model(cfg, "cpu")
    batch = _batch(model, cfg, n=3, with_labels=True)
    out = model(batch)
    obj, mode = sample_directives(out, 4, torch.Generator().manual_seed(1))
    old = log_prob(out, obj, mode)
    adv = torch.zeros_like(old)
    _, stats = cgro_loss(out, out, obj, mode, old, adv, batch, cfg.stage2)
    assert abs(stats["pg"]) < 1e-6 and abs(stats["kl"]) < 1e-6 and abs(stats["ratio"] - 1.0) < 1e-5
