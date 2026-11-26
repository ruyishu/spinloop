"""ROSE-inspired SpinLoop variants reducing KV cache and inference latency.

1. ``CoreSpinQwen``: Shares a single 1x Base-KV cache across passes and loops only a
   contiguous middle core of layers inside the residual stream with Cayley rotations.
2. ``PromptFoldedSpinQwen``: Folds prompt thinking into per-sequence block-diagonal
   Cayley rotations via ``LoopRMG`` (ROSE paradigm), then decodes in 1 pass with 1x KV.
"""
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

from .model import Cayley


def _build_masks(length, prefix_len, attention_mask, device):
    if attention_mask is None:
        positions = torch.arange(prefix_len, prefix_len + length, device=device).unsqueeze(0)
        causal = torch.arange(prefix_len + length, device=device)[None, :] <= positions[0, :, None]
        causal = causal[None, None, :, :]
        eye = torch.eye(length, dtype=torch.bool, device=device)[None, None, :, :]
        return positions, causal, torch.cat((causal, eye), dim=-1)
    mask_dev = attention_mask.to(device=device, dtype=torch.bool)
    positions = (mask_dev.long().cumsum(dim=-1) - 1).clamp_min(0)[:, prefix_len:]
    causal_2d = (
        torch.arange(prefix_len + length, device=device)[None, :]
        <= torch.arange(prefix_len, prefix_len + length, device=device)[:, None]
    )
    key_valid = mask_dev[:, None, None, :]
    q_valid = mask_dev[:, None, prefix_len:, None]
    causal = (causal_2d[None, None, :, :] & key_valid) | (~q_valid & causal_2d[None, None, :, :])
    eye = torch.eye(length, dtype=torch.bool, device=device)[None, None, :, :].expand(
        mask_dev.size(0), -1, -1, -1
    )
    return positions, causal, torch.cat((causal, eye), dim=-1)


def _rotate_fast(x, rotation, blocks, block):
    grouped = x.unflatten(-1, (blocks, block))
    return torch.einsum("...bi,bji->...bj", grouped, rotation.to(x.dtype)).flatten(-2)


def _decoder_layer(layer, hidden, rotary, mask, prefix=None, rot_q=None, rot_v=None,
                   cayley_q=None, cayley_v=None, store_kv=True, rot_k=None, cayley_k=None):
    attn = layer.self_attn
    norm = layer.input_layernorm(hidden)
    q_in = _rotate_fast(norm, rot_q, cayley_q.blocks, cayley_q.block) if (cayley_q is not None and rot_q is not None) else norm
    k_in = _rotate_fast(norm, rot_k, cayley_k.blocks, cayley_k.block) if (cayley_k is not None and rot_k is not None) else norm
    v_in = _rotate_fast(norm, rot_v, cayley_v.blocks, cayley_v.block) if (cayley_v is not None and rot_v is not None) else norm
    head_shape = (*norm.shape[:-1], -1, attn.head_dim)
    query = attn.q_norm(attn.q_proj(q_in).view(head_shape)).transpose(1, 2)
    key = attn.k_norm(attn.k_proj(k_in).view(head_shape)).transpose(1, 2)
    value = attn.v_proj(v_in).view(head_shape).transpose(1, 2)
    query, key = apply_rotary_pos_emb(query, key, *rotary)
    if prefix is not None:
        key = torch.cat((prefix[0], key), dim=-2)
        value = torch.cat((prefix[1], value), dim=-2)
    next_kv = (key, value) if store_kv else None
    groups = query.size(1) // key.size(1)
    context = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=mask,
        scale=attn.scaling,
        enable_gqa=(groups > 1),
    )
    hidden = hidden + attn.o_proj(context.transpose(1, 2).reshape(*norm.shape[:-1], -1))
    hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
    return hidden, next_kv


def kv_cache_bytes(caches):
    if not caches:
        return 0
    if hasattr(caches, "layers"):
        return sum(
            layer.keys.numel() * layer.keys.element_size()
            + layer.values.numel() * layer.values.element_size()
            for layer in caches.layers
        )
    total = 0
    for item in caches:
        if item is None:
            continue
        k, v = item
        total += k.numel() * k.element_size() + v.numel() * v.element_size()
    return total


@dataclass
class RoseOutput:
    logits: torch.Tensor
    caches: tuple | None


class CoreSpinQwen(nn.Module):
    """Middle-core residual rotation loop with 1x shared Base-KV cache."""

    def __init__(self, backbone, *, core_start=None, core_end=None, mode="spin",
                 block=16, init_gate=0.05, checkpoint_passes=False, share_kv=True,
                 rot_targets="qv"):
        super().__init__()
        if backbone.config.model_type != "qwen3":
            raise ValueError("CoreSpinQwen requires a dense Qwen3 checkpoint")
        if mode not in {"none", "spin", "fixed-spin"}:
            raise ValueError(f"Unknown CoreSpin mode: {mode}")
        if rot_targets not in {"qv", "v", "qkv"}:
            raise ValueError(f"Unknown rot_targets: {rot_targets}")
        n_layers = len(backbone.model.layers)
        if core_start is None or core_end is None:
            m = max(1, n_layers // 4)
            core_start = (n_layers - m) // 2
            core_end = core_start + m
        if not (0 <= core_start < core_end <= n_layers):
            raise ValueError(f"Invalid core span [{core_start}, {core_end}) for {n_layers} layers")
        self.backbone = backbone.requires_grad_(False)
        self.backbone.eval()
        self.core_start = core_start
        self.core_end = core_end
        self.mode = mode
        self.block = block
        self.init_gate = float(init_gate)
        self.checkpoint_passes = checkpoint_passes
        self.share_kv = share_kv
        self.rot_targets = rot_targets
        hidden_size = backbone.config.hidden_size
        self.adapters = nn.ModuleDict()
        if mode in {"spin", "fixed-spin"}:
            if rot_targets in {"qv", "qkv"}:
                self.adapters["q"] = nn.ModuleList([
                    Cayley(hidden_size, block) for _ in range(core_start, core_end)
                ])
            self.adapters["v"] = nn.ModuleList([
                Cayley(hidden_size, block) for _ in range(core_start, core_end)
            ])
        self.mix = nn.Parameter(torch.full((hidden_size,), float(init_gate)))

    def trainable_parameters(self):
        params = [self.mix]
        if len(self.adapters) > 0:
            params.extend(self.adapters.parameters())
        return params

    def adapter_state_dict(self):
        state = {"mix": self.mix.detach().cpu().contiguous()}
        for key, value in self.adapters.state_dict().items():
            state[f"adapters.{key}"] = value.detach().cpu().contiguous()
        return state

    def load_adapter_state_dict(self, state):
        with torch.no_grad():
            self.mix.copy_(state["mix"].to(self.mix.device, self.mix.dtype))
        adapter_state = {k[len("adapters."):]: v for k, v in state.items() if k.startswith("adapters.")}
        if adapter_state:
            self.adapters.load_state_dict(adapter_state)

    def adapter_config(self):
        return {
            "arch": "core-spin",
            "core_start": self.core_start,
            "core_end": self.core_end,
            "mode": self.mode,
            "block": self.block,
            "init_gate": self.init_gate,
            "share_kv": self.share_kv,
            "rot_targets": self.rot_targets,
        }

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def depth_factors(self, depth, constant=False):
        if depth < 1:
            raise ValueError("depth must be >= 1")
        if self.mode == "none":
            return (0,) * depth
        if self.mode == "fixed-spin" or constant:
            return tuple(int(i > 0) for i in range(depth))
        return tuple(range(depth))

    def prepare_rotations(self, factors):
        if not self.adapters or max(factors) == 0:
            return {}
        max_f = max(factors)
        q_powers = [c.powers(max_f) for c in self.adapters["q"]] if "q" in self.adapters else None
        v_powers = [c.powers(max_f) for c in self.adapters["v"]] if "v" in self.adapters else None
        return {
            f: (
                tuple(t[f] for t in q_powers) if q_powers is not None else None,
                tuple(t[f] for t in v_powers) if v_powers is not None else None,
            )
            for f in set(factors) if f
        }

    def _run_layer(self, layer, hidden, rotary, mask, prefix, rot_q, rot_v, cayley_q, cayley_v, store_kv,
                   rot_k=None, cayley_k=None):
        if self.training and self.checkpoint_passes and torch.is_grad_enabled():
            return checkpoint(
                _decoder_layer, layer, hidden, rotary, mask, prefix,
                rot_q, rot_v, cayley_q, cayley_v, store_kv, rot_k, cayley_k, use_reentrant=False,
            )
        return _decoder_layer(
            layer, hidden, rotary, mask, prefix, rot_q, rot_v, cayley_q, cayley_v, store_kv,
            rot_k, cayley_k,
        )

    def forward(self, input_ids, *, depth=2, attention_mask=None, position_ids=None,
                use_cache=False, caches=None, logit_mask=None, last_logits=False,
                factors=None, rotations=None):
        factors = self.depth_factors(depth) if factors is None else factors
        if len(factors) != depth:
            raise ValueError("Need one factor per pass")
        rotations = self.prepare_rotations(factors) if rotations is None else rotations
        model = self.backbone.model
        layers = model.layers
        n_layers = len(layers)
        if not self.share_kv and depth > 1:
            expected_len = self.core_start + depth * (self.core_end - self.core_start) + (n_layers - self.core_end)
        else:
            expected_len = n_layers
        if caches is not None and (not use_cache or len(caches) != expected_len):
            raise ValueError(f"Expected {expected_len} cache tensors, got {len(caches) if caches else 0}")

        hidden = model.embed_tokens(input_ids)
        prefix_len = 0 if caches is None else caches[0][0].size(-2)
        positions, causal, recurrent = _build_masks(input_ids.size(1), prefix_len, attention_mask, hidden.device)
        if position_ids is not None:
            positions = position_ids
        rotary = model.rotary_emb(hidden, positions)

        out_caches = [] if use_cache else None
        cache_idx = 0

        # 1. Prelude (layers 0 .. core_start - 1)
        for idx in range(0, self.core_start):
            past_kv = None if caches is None else caches[cache_idx]
            cache_idx += 1
            hidden, next_kv = self._run_layer(
                layers[idx], hidden, rotary, causal, past_kv, None, None, None, None, use_cache,
            )
            if use_cache:
                out_caches.append(next_kv)

        # 2. Recurrent middle core (layers core_start .. core_end - 1)
        core_base_kvs = []
        for pass_idx, factor in enumerate(factors):
            pass_in = hidden
            rot_q_tuple, rot_v_tuple = rotations.get(factor, (None, None))
            for local_i, layer_idx in enumerate(range(self.core_start, self.core_end)):
                cayley_q = self.adapters["q"][local_i] if (factor and "q" in self.adapters) else None
                cayley_v = self.adapters["v"][local_i] if (factor and "v" in self.adapters) else None
                rq = rot_q_tuple[local_i] if rot_q_tuple is not None else None
                rv = rot_v_tuple[local_i] if rot_v_tuple is not None else None
                cayley_k = cayley_q if self.rot_targets == "qkv" else None
                rk = rq if self.rot_targets == "qkv" else None

                if pass_idx == 0:
                    past_kv = None if caches is None else caches[cache_idx]
                    cache_idx += 1
                    hidden, next_kv = self._run_layer(
                        layers[layer_idx], hidden, rotary, causal, past_kv,
                        rq, rv, cayley_q, cayley_v, store_kv=True, rot_k=rk, cayley_k=cayley_k,
                    )
                    core_base_kvs.append(next_kv)
                    if use_cache:
                        out_caches.append(next_kv)
                elif self.share_kv:
                    # Attend to Pass 0's 1x Base-KV + current token's self KV; never save pass k>0 KV.
                    base_kv = core_base_kvs[local_i]
                    hidden, _ = self._run_layer(
                        layers[layer_idx], hidden, rotary, recurrent, base_kv,
                        rq, rv, cayley_q, cayley_v, store_kv=False, rot_k=rk, cayley_k=cayley_k,
                    )
                else:
                    past_kv = None if caches is None else caches[cache_idx]
                    cache_idx += 1
                    hidden, next_kv = self._run_layer(
                        layers[layer_idx], hidden, rotary, causal, past_kv,
                        rq, rv, cayley_q, cayley_v, store_kv=use_cache, rot_k=rk, cayley_k=cayley_k,
                    )
                    if use_cache:
                        out_caches.append(next_kv)
            if pass_idx > 0:
                hidden = pass_in + self.mix.to(hidden.dtype) * (hidden - pass_in)

        # 3. Coda (layers core_end .. n_layers - 1)
        for idx in range(self.core_end, n_layers):
            past_kv = None if caches is None else caches[cache_idx]
            cache_idx += 1
            hidden, next_kv = self._run_layer(
                layers[idx], hidden, rotary, causal, past_kv, None, None, None, None, use_cache,
            )
            if use_cache:
                out_caches.append(next_kv)

        hidden = model.norm(hidden)
        if logit_mask is not None:
            hidden = hidden[logit_mask]
        elif last_logits:
            hidden = hidden[:, -1:, :]
        return RoseOutput(self.backbone.lm_head(hidden), tuple(out_caches) if use_cache else None)


class _LatentBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True, bias=False)
        self.norm2 = nn.RMSNorm(dim)
        self.gate = nn.Linear(dim, dim * 2, bias=False)
        self.up = nn.Linear(dim, dim * 2, bias=False)
        self.down = nn.Linear(dim * 2, dim, bias=False)

    def forward(self, x):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        h2 = self.norm2(x)
        return x + self.down(F.silu(self.gate(h2)) * self.up(h2))


class LoopRMG(nn.Module):
    """ROSE-style Rotation Matrix Generator conditioned on prompt hidden states."""

    def __init__(self, hidden_size, num_layers, *, block=16, q_dim=64, num_heads=4,
                 num_latents=16, latent_steps=2, layer_stride=1, rot_targets="qv"):
        super().__init__()
        if hidden_size % block != 0:
            raise ValueError(f"hidden_size {hidden_size} not divisible by block {block}")
        if rot_targets not in {"qv", "v"}:
            raise ValueError(f"Unknown PromptFolded rot_targets: {rot_targets}")
        self.hidden_size = hidden_size
        self.target_layers = list(range(0, num_layers, layer_stride))
        self.target_names = ("q_proj", "v_proj") if rot_targets == "qv" else ("v_proj",)
        self.num_targets = len(self.target_layers) * len(self.target_names)
        self.block = block
        self.n_blocks = hidden_size // block
        self.tri = block * (block - 1) // 2
        upper = torch.triu_indices(block, block, offset=1)
        self.register_buffer("rows", upper[0], persistent=False)
        self.register_buffer("cols", upper[1], persistent=False)

        self.kv_norm = nn.RMSNorm(hidden_size)
        self.kv_proj = nn.Linear(hidden_size, q_dim, bias=False)
        self.latents = nn.Parameter(torch.randn(1, num_latents, q_dim) * 0.02)
        self.cross = nn.MultiheadAttention(q_dim, num_heads, batch_first=True, bias=False)
        self.cross_norm = nn.RMSNorm(q_dim)
        self.latent_blocks = nn.ModuleList([_LatentBlock(q_dim, num_heads) for _ in range(latent_steps)])

        self.target_queries = nn.Parameter(torch.randn(1, self.num_targets, q_dim) * 0.02)
        self.target_cross = nn.MultiheadAttention(q_dim, num_heads, batch_first=True, bias=False)
        self.target_norm = nn.RMSNorm(q_dim)
        # Zero-init so step 0 generates P=0 -> Cayley(0)=I (exact frozen model).
        self.to_skew = nn.Linear(q_dim, self.n_blocks * self.tri, bias=False)
        nn.init.zeros_(self.to_skew.weight)

    def forward(self, prompt_hidden, prompt_mask=None):
        with torch.autocast(prompt_hidden.device.type, enabled=False):
            h = self.kv_proj(self.kv_norm(prompt_hidden.float()))
            bsz = h.size(0)
            kpm = (~prompt_mask.bool()) if prompt_mask is not None else None
            q = self.latents.float().expand(bsz, -1, -1)
            lat = q + self.cross(self.cross_norm(q), h, h, key_padding_mask=kpm, need_weights=False)[0]
            for blk in self.latent_blocks:
                lat = blk(lat)
            tq = self.target_queries.float().expand(bsz, -1, -1)
            t_out = self.target_norm(
                tq + self.target_cross(tq, lat, lat, need_weights=False)[0]
            )
            entries = self.to_skew(t_out).view(bsz, self.num_targets, self.n_blocks, self.tri)
            upper = entries.new_zeros(bsz, self.num_targets, self.n_blocks, self.block, self.block)
            upper[..., self.rows, self.cols] = entries
            skew = upper - upper.transpose(-1, -2)
            eye = torch.eye(self.block, device=skew.device, dtype=skew.dtype)
            return torch.linalg.solve(eye - skew, eye + skew)


class PromptFoldedSpinQwen(nn.Module):
    """ROSE-paradigm SpinLoop: fold prompt reasoning into Cayley R(x), decode in 1 pass (1x KV)."""

    def __init__(self, backbone, *, block=16, q_dim=64, num_heads=4, num_latents=16,
                 latent_steps=2, layer_stride=1, rot_targets="qv"):
        super().__init__()
        if backbone.config.model_type != "qwen3":
            raise ValueError("PromptFoldedSpinQwen requires a dense Qwen3 checkpoint")
        self.backbone = backbone.requires_grad_(False)
        self.backbone.eval()
        self.block = block
        self.q_dim = q_dim
        self.num_heads = num_heads
        self.num_latents = num_latents
        self.latent_steps = latent_steps
        self.layer_stride = layer_stride
        self.rot_targets = rot_targets
        self.rmg = LoopRMG(
            backbone.config.hidden_size,
            len(backbone.model.layers),
            block=block,
            q_dim=q_dim,
            num_heads=num_heads,
            num_latents=num_latents,
            latent_steps=latent_steps,
            layer_stride=layer_stride,
            rot_targets=rot_targets,
        )
        self._active_rotations = ContextVar("prompt_folded_rotations", default=None)
        self._install_hooks()

    def _install_hooks(self):
        target_idx = 0
        for layer_idx in self.rmg.target_layers:
            layer = self.backbone.model.layers[layer_idx]
            for name in self.rmg.target_names:
                proj = getattr(layer.self_attn, name)
                proj.register_forward_pre_hook(partial(self._rotate_input, target_idx))
                target_idx += 1

    def _rotate_input(self, target_idx, module, inputs):
        rotations = self._active_rotations.get()
        if rotations is None:
            return None
        x = inputs[0]
        rot = rotations[:, target_idx]  # (B, n_blocks, block, block)
        if self.training:
            with torch.autocast(x.device.type, enabled=False):
                grouped = x.float().unflatten(-1, (self.rmg.n_blocks, self.block))
                rotated = torch.einsum("b...ki,bkji->b...kj", grouped, rot.float())
            return (rotated.flatten(-2).to(x.dtype),)
        grouped = x.unflatten(-1, (self.rmg.n_blocks, self.block))
        rotated = torch.einsum("b...ki,bkji->b...kj", grouped, rot.to(x.dtype))
        return (rotated.flatten(-2),)

    def trainable_parameters(self):
        return list(self.rmg.parameters())

    def adapter_state_dict(self):
        return {k: v.detach().cpu().contiguous() for k, v in self.rmg.state_dict().items()}

    def load_adapter_state_dict(self, state):
        self.rmg.load_state_dict(state)

    def adapter_config(self):
        return {
            "arch": "prompt-folded",
            "block": self.block,
            "q_dim": self.q_dim,
            "num_heads": self.num_heads,
            "num_latents": self.num_latents,
            "latent_steps": self.latent_steps,
            "layer_stride": self.layer_stride,
            "rot_targets": self.rot_targets,
        }

    def train(self, mode=True):
        super().train(mode)
        self.backbone.eval()
        return self

    def encode_prompt(self, prompt_ids, prompt_mask=None, position_ids=None):
        with torch.no_grad():
            token = self._active_rotations.set(None)
            try:
                if position_ids is None and prompt_mask is not None:
                    position_ids = (prompt_mask.long().cumsum(dim=-1) - 1).clamp_min(0)
                out = self.backbone.model(
                    input_ids=prompt_ids,
                    attention_mask=prompt_mask,
                    position_ids=position_ids,
                    use_cache=False,
                )
            finally:
                self._active_rotations.reset(token)
        rots = self.rmg(out.last_hidden_state, prompt_mask)
        if not self.training:
            return rots.to(self.backbone.dtype)
        return rots

    def forward(self, input_ids, *, attention_mask=None, position_ids=None,
                use_cache=False, caches=None, logit_mask=None, last_logits=False,
                rotations=None, prompt_ids=None, prompt_mask=None):
        if rotations is None:
            p_ids = input_ids if prompt_ids is None else prompt_ids
            p_mask = attention_mask if prompt_mask is None else prompt_mask
            rotations = self.encode_prompt(p_ids, p_mask)
        token = self._active_rotations.set(rotations)
        try:
            result = self.backbone.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=caches,
                use_cache=use_cache,
            )
        finally:
            self._active_rotations.reset(token)
        hidden = result.last_hidden_state
        if logit_mask is not None:
            hidden = hidden[logit_mask]
        elif last_logits:
            hidden = hidden[:, -1:, :]
        return RoseOutput(self.backbone.lm_head(hidden), result.past_key_values if use_cache else None)
