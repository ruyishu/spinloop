"""H20 SpinLoop controls. Run train/eval through this entry point for custom adapters."""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import run_rose_exp as exp
from safetensors.torch import load_file


class StaticValue(exp.CoreSpinQwen):
    """One learned V-input rotation per core layer in a single forward pass."""

    def depth_factors(self, depth, constant=False):
        if depth != 1:
            raise ValueError("The static adapter is a one-pass control")
        # The inherited trainer does the frozen anchor forward under no_grad.
        return (0,) if self.training and not torch.is_grad_enabled() else (1,)

    def trainable_parameters(self):
        self.mix.requires_grad_(False)
        return list(self.adapters.parameters())

    def adapter_config(self):
        return dict(super().adapter_config(), budget_variant="static")


class AttentionRefinement(exp.CoreSpinQwen):
    """Keep the original pass; omit the MLP on shared-cache refinement passes."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not self.share_kv:
            raise ValueError("Use the shared-cache attention-refinement path")
        self.attention_layers = {
            id(layer): SimpleNamespace(self_attn=layer.self_attn,
                                       input_layernorm=layer.input_layernorm,
                                       post_attention_layernorm=lambda x: x,
                                       mlp=lambda x: 0.0)
            for layer in self.backbone.model.layers[self.core_start:self.core_end]
        }

    def _run_layer(self, layer, hidden, rotary, mask, prefix, rot_q, rot_v,
                   cayley_q, cayley_v, store_kv, rot_k=None, cayley_k=None):
        if prefix is not None and not store_kv:
            layer = self.attention_layers[id(layer)]
        return super()._run_layer(layer, hidden, rotary, mask, prefix, rot_q, rot_v,
                                  cayley_q, cayley_v, store_kv, rot_k, cayley_k)

    def adapter_config(self):
        return dict(super().adapter_config(), budget_variant="attention")


class FullLoRA(exp.SpinLoop):
    """Original full-stack fresh-KV loop with Q/V LoRA and a trained residual bridge."""

    def __init__(self, backbone, checkpoint_passes=False, **kwargs):
        super().__init__(backbone, mode="lora", rank_q=3, rank_v=6, bridge_rank=16,
                         checkpoint_passes=checkpoint_passes)

    def trainable_parameters(self):
        return list(self.adapters.parameters())

    def adapter_state_dict(self):
        return {k:v.detach().cpu().contiguous() for k,v in self.adapters.state_dict().items()}

    def load_adapter_state_dict(self, state):
        self.adapters.load_state_dict(state)

    def adapter_config(self):
        return dict(arch="core-spin",budget_variant="full_lora",
                    rank_q=3,rank_v=6,bridge_rank=16,share_kv=False)


def cache_bytes(caches):
    if isinstance(caches,tuple) and caches and hasattr(caches[0],"layers"):
        return sum(core_cache_bytes(cache) for cache in caches)
    return core_cache_bytes(caches)


core_cache_bytes = exp.kv_cache_bytes
exp.kv_cache_bytes = cache_bytes
MODELS = {"classic": exp.CoreSpinQwen, "static": StaticValue,
          "attention": AttentionRefinement, "full_lora": FullLoRA}


@torch.inference_mode()
def benchmark(args, meta):
    device = torch.device("cuda")
    torch.manual_seed(2026)
    base, _ = exp.load_backbone(meta["model"], torch.bfloat16, meta.get("init_ckpt"), device)
    cfg = dict(meta["adapter"])
    cfg.pop("arch")
    variant = cfg.pop("budget_variant", "classic")
    model = MODELS[variant](base, **cfg).to(device).eval()
    if args.adapter:
        model.load_adapter_state_dict(load_file(str(Path(args.adapter) / "adapter.safetensors")))
    prompt = torch.randint(0, base.config.vocab_size, (args.batch, args.prompt), device=device)
    samples = []
    for trial in range(args.repeats + 1):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        factors = model.depth_factors(args.depth)
        rots = model.prepare_rotations(factors)
        opts = dict(depth=args.depth, factors=factors, rotations=rots, use_cache=True, last_logits=True)
        out = model(prompt, **opts)
        token = out.logits[:, -1:].argmax(-1)
        past = out.caches
        del out
        torch.cuda.synchronize()
        first = time.perf_counter()
        for _ in range(args.new - 1):
            out = model(token, caches=past, **opts)
            token = out.logits[:, -1:].argmax(-1)
            past = out.caches
            del out
        torch.cuda.synchronize()
        end = time.perf_counter()
        row = dict(prefill_ms=(first-start)*1000, decode_ms=(end-first)*1000,
                   total_ms=(end-start)*1000, kv_bytes=exp.kv_cache_bytes(past),
                   peak_bytes=torch.cuda.max_memory_allocated(),
                   decode_tokens_per_s=args.batch*(args.new-1)/(end-first))
        del past, token, opts, rots
        if trial:
            samples.append(row)
    result = dict(adapter=args.adapter, config=cfg, variant=variant, depth=args.depth,
                  batch=args.batch, prompt=args.prompt, new=args.new, samples=samples,
                  device=torch.cuda.get_device_name(), torch_version=str(torch.__version__),
                  median={key:statistics.median(r[key] for r in samples) for key in samples[0]})
    exp.write_json(args.out, result)


def main():
    if sys.argv[1] == "measure":
        parser = argparse.ArgumentParser()
        parser.add_argument("--adapter")
        parser.add_argument("--model", required=True)
        parser.add_argument("--depth", type=int, required=True)
        parser.add_argument("--batch", type=int, required=True)
        parser.add_argument("--prompt", type=int, default=256)
        parser.add_argument("--new", type=int, default=128)
        parser.add_argument("--repeats", type=int, default=5)
        parser.add_argument("--out", required=True)
        args = parser.parse_args(sys.argv[2:])
        meta = (json.loads((Path(args.adapter) / "adapter.json").read_text()) if args.adapter
                else {"model":args.model, "adapter":{"arch":"core-spin", "mode":"none"}})
        benchmark(args, meta)
        return
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--budget-variant", choices=MODELS)
    options, remaining = parser.parse_known_args()
    variant = options.budget_variant or "classic"
    if "--adapter" in remaining:
        adapter = Path(remaining[remaining.index("--adapter")+1])
        variant = json.loads((adapter / "adapter.json").read_text())["adapter"].get("budget_variant", "classic")
    exp.CoreSpinQwen = MODELS[variant]
    sys.argv = [sys.argv[0], *remaining]
    exp.main()


if __name__ == "__main__":
    main()
