import pytest
import torch
from torch.nn import functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from spinloop.rose_loop import CoreSpinQwen, PromptFoldedSpinQwen, kv_cache_bytes


@pytest.fixture(autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def tiny_config():
    return Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, pad_token_id=0, eos_token_id=2,
    )


def test_core_spin_parity_kv_budget_and_incremental_cache():
    torch.manual_seed(11)
    base = Qwen3ForCausalLM(tiny_config())
    base.eval()
    ids = torch.tensor([[3, 9, 12, 5, 7], [0, 0, 4, 8, 11]])
    mask = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]])
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    with torch.no_grad():
        raw_logits = base(ids, attention_mask=mask, position_ids=pos).logits

    model = CoreSpinQwen(base, core_start=1, core_end=3, mode="spin", block=8, init_gate=0.1)
    model.eval()
    with torch.no_grad():
        d1 = model(ids, depth=1, attention_mask=mask, use_cache=True)
    torch.testing.assert_close(d1.logits, raw_logits, atol=1e-5, rtol=1e-5)

    # Perturb rotations so d=2 and d=4 exercise non-identity Cayley powers.
    with torch.no_grad():
        for p in model.trainable_parameters():
            p.add_(torch.randn_like(p) * 0.08)

    bytes_d1 = kv_cache_bytes(d1.caches)
    for depth in (1, 2, 4):
        with torch.no_grad():
            full = model(ids, depth=depth, attention_mask=mask, use_cache=False).logits
            prefill = model(ids[:, :-1], depth=depth, attention_mask=mask[:, :-1], use_cache=True)
            step = model(ids[:, -1:], depth=depth, attention_mask=mask, use_cache=True, caches=prefill.caches)
        torch.testing.assert_close(step.logits[:, -1], full[:, -1], atol=1e-5, rtol=1e-5)
        assert kv_cache_bytes(step.caches) == bytes_d1 * (5 / 5)
        assert len(step.caches) == 4  # strictly 1x layers, never Kx


def test_core_spin_gradients_only_hit_adapters():
    torch.manual_seed(3)
    base = Qwen3ForCausalLM(tiny_config())
    model = CoreSpinQwen(base, core_start=1, core_end=3, mode="spin", block=8, init_gate=0.1)
    with torch.no_grad():
        for p in model.adapters.parameters():
            p.normal_(std=0.05)
    model.train()
    ids = torch.tensor([[3, 9, 12, 5, 7]])
    out = model(ids[:, :-1], depth=3)
    loss = F.cross_entropy(out.logits.view(-1, 64), ids[:, 1:].reshape(-1))
    loss.backward()
    for p in model.backbone.parameters():
        assert p.grad is None
    for p in model.trainable_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0


def test_prompt_folded_spin_identity_orthogonality_cache_and_grad():
    torch.manual_seed(17)
    base = Qwen3ForCausalLM(tiny_config())
    base.eval()
    prompt_ids = torch.tensor([[3, 9, 12], [0, 4, 8]])
    prompt_mask = torch.tensor([[1, 1, 1], [0, 1, 1]])
    full_ids = torch.tensor([[3, 9, 12, 15, 19], [0, 4, 8, 13, 21]])
    full_mask = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 1, 1]])
    pos = (full_mask.cumsum(-1) - 1).clamp_min(0)
    with torch.no_grad():
        raw_logits = base(full_ids, attention_mask=full_mask, position_ids=pos).logits

    model = PromptFoldedSpinQwen(base, block=8, q_dim=16, num_heads=2, num_latents=4, latent_steps=1)
    model.eval()
    with torch.no_grad():
        init_out = model(full_ids, attention_mask=full_mask, position_ids=pos,
                         prompt_ids=prompt_ids, prompt_mask=prompt_mask)
    torch.testing.assert_close(init_out.logits, raw_logits, atol=1e-5, rtol=1e-5)

    # Activate to_skew so prompt-conditioned rotations become non-identity and prompt-dependent.
    with torch.no_grad():
        model.rmg.to_skew.weight.normal_(std=0.1)
        rots = model.encode_prompt(prompt_ids, prompt_mask)
    eye = torch.eye(8).expand_as(rots)
    torch.testing.assert_close(rots.transpose(-1, -2) @ rots, eye, atol=1e-5, rtol=1e-5)
    assert (rots[0] - rots[1]).abs().max() > 1e-4

    # Verify 1-pass incremental KV decode matches full forward.
    with torch.no_grad():
        full = model(full_ids, attention_mask=full_mask, position_ids=pos, rotations=rots).logits
        pre = model(full_ids[:, :-1], attention_mask=full_mask[:, :-1],
                    position_ids=pos[:, :-1], use_cache=True, rotations=rots)
        dec = model(full_ids[:, -1:], attention_mask=full_mask,
                    position_ids=pos[:, -1:], use_cache=True, caches=pre.caches, rotations=rots)
    torch.testing.assert_close(dec.logits[:, -1], full[:, -1], atol=1e-5, rtol=1e-5)

    # Verify gradients flow through LoopRMG while backbone stays frozen.
    model.train()
    out = model(full_ids[:, :-1], attention_mask=full_mask[:, :-1],
                position_ids=pos[:, :-1], prompt_ids=prompt_ids, prompt_mask=prompt_mask)
    loss = F.cross_entropy(out.logits.reshape(-1, 64), full_ids[:, 1:].reshape(-1))
    loss.backward()
    for p in model.backbone.parameters():
        assert p.grad is None
    assert model.rmg.to_skew.weight.grad is not None
    assert model.rmg.to_skew.weight.grad.abs().sum() > 0


def test_core_spin_rot_targets_and_pf_vonly():
    torch.manual_seed(23)
    base = Qwen3ForCausalLM(tiny_config())
    base.eval()
    ids = torch.tensor([[3, 9, 12, 5, 7]])
    # CoreSpin v-only keeps q/k adapters absent and uses 1x KV
    core_v = CoreSpinQwen(base, core_start=1, core_end=3, mode="spin", block=8,
                          init_gate=0.1, rot_targets="v")
    assert "q" not in core_v.adapters and "v" in core_v.adapters
    with torch.no_grad():
        for p in core_v.trainable_parameters():
            p.add_(torch.randn_like(p) * 0.05)
        full = core_v(ids, depth=3, use_cache=False).logits
        pre = core_v(ids[:, :-1], depth=3, use_cache=True)
        dec = core_v(ids[:, -1:], depth=3, use_cache=True, caches=pre.caches)
    torch.testing.assert_close(dec.logits[:, -1], full[:, -1], atol=1e-5, rtol=1e-5)
    assert len(dec.caches) == 4

    # CoreSpin qkv with fresh core KV (share_kv=False)
    core_qkv = CoreSpinQwen(base, core_start=1, core_end=3, mode="spin", block=8,
                            init_gate=0.1, share_kv=False, rot_targets="qkv")
    with torch.no_grad():
        for p in core_qkv.trainable_parameters():
            p.add_(torch.randn_like(p) * 0.05)
        full_f = core_qkv(ids, depth=2, use_cache=False).logits
        pre_f = core_qkv(ids[:, :-1], depth=2, use_cache=True)
        dec_f = core_qkv(ids[:, -1:], depth=2, use_cache=True, caches=pre_f.caches)
    torch.testing.assert_close(dec_f.logits[:, -1], full_f[:, -1], atol=1e-5, rtol=1e-5)
    assert len(dec_f.caches) == 6  # 1 prelude + 2*2 core + 1 coda

    # PromptFolded v-only has num_targets == num_layers
    pf_v = PromptFoldedSpinQwen(base, block=8, q_dim=16, num_heads=2,
                                num_latents=4, latent_steps=1, rot_targets="v")
    assert pf_v.rmg.num_targets == 4


def test_run_rose_exp_selfgen_cli_args():
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_rose_exp.py"
    p = subprocess.run([sys.executable, str(script), "selfgen", "--help"],
                       capture_output=True, text=True, check=True)
    assert "--device" in p.stdout and "--dtype" in p.stdout and "--samples" in p.stdout


