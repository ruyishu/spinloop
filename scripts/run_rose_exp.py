"""Unified gate, benchmark, train, and eval driver for ROSE-inspired SpinLoop."""
import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from transformers import AutoTokenizer, Qwen3ForCausalLM

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from spinloop.data import parse_answer, prompt_ids as spin_prompt_ids, read_rows, write_rows  # noqa: E402
from spinloop.model import SpinLoop  # noqa: E402
from spinloop.rose_loop import CoreSpinQwen, PromptFoldedSpinQwen, kv_cache_bytes  # noqa: E402


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def d2l_prompt_ids(tokenizer, prompt):
    suffix = "" if "\\boxed" in prompt else "\nPut your final answer in \\boxed{} ."
    messages = [{"role": "user", "content": prompt + suffix}]
    result = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_dict=False,
    )
    return list(result)


def load_backbone(model_path, dtype, init_ckpt=None, device="cuda", attention="sdpa"):
    base = Qwen3ForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=dtype, attn_implementation=attention,
    )
    if init_ckpt:
        ck = torch.load(init_ckpt, map_location="cpu", weights_only=False)
        sd = ck.get("model", ck.get("state_dict", ck))
        cleaned = {}
        for k, v in sd.items():
            if k.startswith("backbone."):
                cleaned[k[len("backbone."):]] = v
        missing, unexpected = base.load_state_dict(cleaned, strict=False)
        if missing:
            raise RuntimeError(f"Missing backbone keys from {init_ckpt}: {missing[:5]}")
        del ck, sd, cleaned
        gc.collect()
    base = base.to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    return base, tokenizer


def build_model(arch, base, args):
    if arch == "core-spin":
        return CoreSpinQwen(
            base,
            core_start=args.core_start,
            core_end=args.core_end,
            mode=args.mode,
            block=args.block,
            init_gate=args.init_gate,
            checkpoint_passes=args.checkpoint_passes,
            share_kv=not args.no_share_kv,
            rot_targets=args.rot_targets,
        )
    if arch == "prompt-folded":
        pf_rot = "v" if args.rot_targets == "v" else "qv"
        return PromptFoldedSpinQwen(
            base,
            block=args.block,
            q_dim=args.q_dim,
            num_heads=args.num_heads,
            num_latents=args.num_latents,
            latent_steps=args.latent_steps,
            layer_stride=args.layer_stride,
            rot_targets=pf_rot,
        )
    raise ValueError(f"Unknown arch: {arch}")


def build_examples(tokenizer, rows, max_length):
    items = []
    eos = tokenizer.eos_token_id
    for idx, row in enumerate(rows):
        if "question" in row and "solution" in row:
            p_ids = spin_prompt_ids(tokenizer, row)
            a_ids = tokenizer.encode(row["solution"].strip(), add_special_tokens=False) + [eos]
            rid = row["id"]
        elif "prompt" in row and "response" in row:
            p_ids = d2l_prompt_ids(tokenizer, row["prompt"])
            a_ids = tokenizer.encode(row["response"].strip(), add_special_tokens=False) + [eos]
            rid = row.get("id", f"row-{idx}")
        else:
            continue
        seq = p_ids + a_ids
        if len(seq) <= max_length and len(p_ids) < max_length - 4:
            items.append((p_ids, a_ids, [-100] * len(p_ids) + a_ids, rid))
    if not items:
        raise ValueError("No training examples fit within max_length")
    return items


def collate_right(batch_items, pad_id, device):
    max_seq = max(len(x[0]) + len(x[1]) for x in batch_items)
    max_p = max(len(x[0]) for x in batch_items)
    ids, labels, mask = [], [], []
    p_ids, p_mask = [], []
    for pr, ans, lab, _ in batch_items:
        seq = pr + ans
        pad = max_seq - len(seq)
        ids.append(seq + [pad_id] * pad)
        labels.append(lab + [-100] * pad)
        mask.append([1] * len(seq) + [0] * pad)
        ppad = max_p - len(pr)
        p_ids.append(pr + [pad_id] * ppad)
        p_mask.append([1] * len(pr) + [0] * ppad)
    to_t = lambda v: torch.tensor(v, dtype=torch.long, device=device)
    return to_t(ids), to_t(labels), to_t(mask), to_t(p_ids), to_t(p_mask)


def load_res_loop_teacher(ckpt_path, model_path, dtype, device):
    """Load a dense-to-loop FixedDepthQwen checkpoint as a frozen local teacher."""
    d2l_repo = Path("/data/ibu-bi-ai-share-disk/zk/project/dense-to-loop/repo/src")
    if str(d2l_repo) not in sys.path:
        sys.path.insert(0, str(d2l_repo))
    from dense_to_loop.model import FixedDepthQwen  # noqa: E402

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck.get("config", {})
    sd = ck["model"]
    base = Qwen3ForCausalLM.from_pretrained(model_path, local_files_only=True, dtype=dtype)
    teacher = FixedDepthQwen(
        base,
        loop=bool(cfg.get("loop", True)),
        devices=[str(device)],
        recompute=False,
        residual_updater=bool(cfg.get("residual_updater", False)),
    )
    teacher.load_state_dict(sd, strict=True)
    teacher.eval()
    teacher.requires_grad_(False)
    del ck, sd
    gc.collect()
    return teacher


def load_core_teacher(adapter_dir, dtype, device):
    meta = json.loads((Path(adapter_dir) / "adapter.json").read_text(encoding="utf-8"))
    acfg = meta["adapter"]
    base, _ = load_backbone(meta["model"], dtype, meta.get("init_ckpt"), device=device)
    teacher = CoreSpinQwen(
        base,
        core_start=acfg["core_start"],
        core_end=acfg["core_end"],
        mode=acfg["mode"],
        block=acfg["block"],
        init_gate=acfg["init_gate"],
        share_kv=acfg.get("share_kv", True),
        rot_targets=acfg.get("rot_targets", "qv"),
    ).to(device)
    teacher.load_adapter_state_dict(load_file(str(Path(adapter_dir) / "adapter.safetensors")))
    teacher.eval()
    teacher.requires_grad_(False)
    return teacher


def cmd_gate(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    base, tokenizer = load_backbone(args.model, dtype, args.init_ckpt, device=device)
    pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    prompts = [
        "Janet has 16 eggs and eats 3. How many left?",
        "Compute (17 * 24) + 19 step by step.",
    ]
    seqs = [d2l_prompt_ids(tokenizer, p) for p in prompts]
    width = max(len(s) for s in seqs)
    ids = torch.tensor([[pad_id] * (width - len(s)) + s for s in seqs], device=device)
    mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs], device=device)
    pos = (mask.cumsum(-1) - 1).clamp_min(0)
    with torch.no_grad():
        raw_logits = base(ids, attention_mask=mask, position_ids=pos).logits

    report = {"model": args.model, "dtype": args.dtype}

    # 1. CoreSpin gate
    core = CoreSpinQwen(base, core_start=args.core_start, core_end=args.core_end,
                        mode="spin", block=args.block, init_gate=args.init_gate, share_kv=True).to(device)
    core.eval()
    with torch.no_grad():
        d1 = core(ids, depth=1, attention_mask=mask, use_cache=True)
        real_mask = mask.bool()
        d1_err = (d1.logits[real_mask] - raw_logits[real_mask]).abs().max().item()
        for p in core.trainable_parameters():
            p.add_(torch.randn_like(p) * 0.02)
        kv_d1 = kv_cache_bytes(d1.caches)
        core_checks = {}
        for d in (1, 2, 4):
            full = core(ids, depth=d, attention_mask=mask, use_cache=False).logits
            split = ids.size(1) - 8
            pre = core(ids[:, :split], depth=d, attention_mask=mask[:, :split], use_cache=True)
            step_logits = []
            past = pre.caches
            for t in range(split, ids.size(1)):
                dec = core(ids[:, t:t+1], depth=d, attention_mask=mask[:, :t+1], use_cache=True, caches=past)
                past = dec.caches
                step_logits.append(dec.logits[:, -1:])
            step_cat = torch.cat(step_logits, dim=1)
            max_diff = (step_cat - full[:, split:]).abs().max().item()
            top1_eq = (step_cat.argmax(-1) == full[:, split:].argmax(-1)).float().mean().item()
            core_checks[f"d{d}"] = {
                "max_diff": round(max_diff, 5),
                "top1_agree": round(top1_eq, 4),
                "kv_ratio_vs_d1": round(kv_cache_bytes(past) / kv_d1, 4),
            }
    # Gradient check on CoreSpin
    core.train()
    opt = torch.optim.AdamW(core.trainable_parameters(), lr=1e-3)
    def probe():
        out = core(ids[:, :-1], depth=3, attention_mask=mask[:, :-1])
        valid = mask[:, 1:].bool()
        return F.cross_entropy(out.logits[valid].float(), ids[:, 1:][valid])
    l0 = probe().item()
    for _ in range(4):
        opt.zero_grad(set_to_none=True)
        loss = probe()
        loss.backward()
        opt.step()
    l1 = probe().item()
    report["core_spin"] = {
        "trainable_params": sum(p.numel() for p in core.trainable_parameters()),
        "d1_raw_max_diff": round(d1_err, 6),
        "cache_checks": core_checks,
        "probe_loss": [round(l0, 4), round(l1, 4)],
    }

    # Reload clean base for PromptFolded gate
    del core
    if device.type == "cuda":
        torch.cuda.empty_cache()
    pf = PromptFoldedSpinQwen(base, block=args.block, q_dim=args.q_dim, num_heads=args.num_heads,
                              num_latents=args.num_latents, latent_steps=args.latent_steps,
                              layer_stride=args.layer_stride).to(device)
    pf.eval()
    with torch.no_grad():
        init_out = pf(ids, attention_mask=mask, position_ids=pos, prompt_ids=ids, prompt_mask=mask)
        init_err = (init_out.logits[real_mask] - raw_logits[real_mask]).abs().max().item()
        pf.rmg.to_skew.weight.normal_(std=0.01)
        rots = pf.encode_prompt(ids, mask)
        ortho_err = (rots.transpose(-1, -2) @ rots - torch.eye(args.block, device=device)).abs().max().item()
        full = pf(ids, attention_mask=mask, position_ids=pos, rotations=rots).logits
        split = ids.size(1) - 8
        pre = pf(ids[:, :split], attention_mask=mask[:, :split], position_ids=pos[:, :split],
                 use_cache=True, rotations=rots)
        step_logits = []
        past = pre.caches
        for t in range(split, ids.size(1)):
            dec = pf(ids[:, t:t+1], attention_mask=mask[:, :t+1], position_ids=pos[:, t:t+1],
                     use_cache=True, caches=past, rotations=rots)
            past = dec.caches
            step_logits.append(dec.logits[:, -1:])
        step_cat = torch.cat(step_logits, dim=1)
        pf_diff = (step_cat - full[:, split:]).abs().max().item()
        pf_top1 = (step_cat.argmax(-1) == full[:, split:].argmax(-1)).float().mean().item()
        pf_kv_ratio = kv_cache_bytes(past) / kv_d1
        pf.rmg.to_skew.weight.zero_()
    pf.train()
    opt2 = torch.optim.AdamW(pf.trainable_parameters(), lr=1e-3)
    def probe_pf():
        out = pf(ids[:, :-1], attention_mask=mask[:, :-1], position_ids=pos[:, :-1],
                 prompt_ids=ids[:, :-2], prompt_mask=mask[:, :-2])
        valid = mask[:, 1:].bool()
        return F.cross_entropy(out.logits[valid].float(), ids[:, 1:][valid])
    pl0 = probe_pf().item()
    for _ in range(4):
        opt2.zero_grad(set_to_none=True)
        loss = probe_pf()
        loss.backward()
        opt2.step()
    pl1 = probe_pf().item()
    report["prompt_folded"] = {
        "trainable_params": sum(p.numel() for p in pf.trainable_parameters()),
        "init_raw_max_diff": round(init_err, 6),
        "ortho_max_err": round(ortho_err, 6),
        "cache_max_diff": round(pf_diff, 5),
        "cache_top1_agree": pf_top1,
        "kv_ratio_vs_d1": round(pf_kv_ratio, 4),
        "probe_loss": [round(pl0, 4), round(pl1, 4)],
    }
    if args.out:
        write_json(args.out, report)
    print(json.dumps(report, indent=2))


@torch.inference_mode()
def _bench_core(model, prompt_ids, depth, new_tokens, repeats, device):
    results = []
    kv_b = 0
    for r in range(repeats + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sync(device)
        t0 = time.perf_counter()
        out = model(prompt_ids, depth=depth, use_cache=True, last_logits=True)
        sync(device)
        prefill_s = time.perf_counter() - t0
        past = out.caches
        next_tok = out.logits[:, -1:].argmax(-1)
        t1 = time.perf_counter()
        for _ in range(new_tokens - 1):
            out = model(next_tok, depth=depth, use_cache=True, caches=past, last_logits=True)
            past = out.caches
            next_tok = out.logits[:, -1:].argmax(-1)
        sync(device)
        decode_s = time.perf_counter() - t1
        kv_b = kv_cache_bytes(past)
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        if r > 0:
            results.append((prefill_s, decode_s, peak))
    results.sort(key=lambda x: x[1])
    mid = results[len(results) // 2]
    return {
        "prefill_ms": round(mid[0] * 1000, 1),
        "decode_ms": round(mid[1] * 1000, 1),
        "total_s": round(mid[0] + mid[1], 4),
        "decode_tok_s": round(prompt_ids.size(0) * (new_tokens - 1) / mid[1], 1),
        "kv_mb": round(kv_b / (1024 ** 2), 2),
        "peak_gb": round(mid[2] / (1024 ** 3), 3),
    }


@torch.inference_mode()
def _bench_pf(model, prompt_ids, new_tokens, repeats, device):
    results = []
    kv_b = 0
    for r in range(repeats + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sync(device)
        t0 = time.perf_counter()
        rots = model.encode_prompt(prompt_ids)
        out = model(prompt_ids, use_cache=True, rotations=rots, last_logits=True)
        sync(device)
        prefill_s = time.perf_counter() - t0
        past = out.caches
        next_tok = out.logits[:, -1:].argmax(-1)
        t1 = time.perf_counter()
        for _ in range(new_tokens - 1):
            out = model(next_tok, use_cache=True, caches=past, rotations=rots, last_logits=True)
            past = out.caches
            next_tok = out.logits[:, -1:].argmax(-1)
        sync(device)
        decode_s = time.perf_counter() - t1
        # HF DynamicCache or tuple
        if hasattr(past, "layers"):
            kv_b = sum(
                l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size()
                for l in past.layers
            )
        else:
            kv_b = kv_cache_bytes(past)
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        if r > 0:
            results.append((prefill_s, decode_s, peak))
    results.sort(key=lambda x: x[1])
    mid = results[len(results) // 2]
    return {
        "prefill_ms": round(mid[0] * 1000, 1),
        "decode_ms": round(mid[1] * 1000, 1),
        "total_s": round(mid[0] + mid[1], 4),
        "decode_tok_s": round(prompt_ids.size(0) * (new_tokens - 1) / mid[1], 1),
        "kv_mb": round(kv_b / (1024 ** 2), 2),
        "peak_gb": round(mid[2] / (1024 ** 3), 3),
    }


@torch.inference_mode()
def _bench_v1(base, prompt_ids, depth, new_tokens, repeats, device):
    v1 = SpinLoop(base, mode="spin", block=16).to(device)
    v1.eval()
    factors = v1.depth_factors(depth)
    rots = v1.prepare_rotations(factors)
    results = []
    kv_b = 0
    for r in range(repeats + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sync(device)
        t0 = time.perf_counter()
        out = v1(prompt_ids, depth=depth, use_cache=True, factors=factors, rotations=rots, last_logits=True)
        sync(device)
        prefill_s = time.perf_counter() - t0
        past = out.caches
        next_tok = out.logits[:, -1:].argmax(-1)
        t1 = time.perf_counter()
        for _ in range(new_tokens - 1):
            out = v1(next_tok, depth=depth, use_cache=True, caches=past,
                     factors=factors, rotations=rots, last_logits=True)
            past = out.caches
            next_tok = out.logits[:, -1:].argmax(-1)
        sync(device)
        decode_s = time.perf_counter() - t1
        kv_b = sum(
            l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size()
            for cache in past for l in cache.layers
        )
        peak = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
        if r > 0:
            results.append((prefill_s, decode_s, peak))
    results.sort(key=lambda x: x[1])
    mid = results[len(results) // 2]
    return {
        "prefill_ms": round(mid[0] * 1000, 1),
        "decode_ms": round(mid[1] * 1000, 1),
        "total_s": round(mid[0] + mid[1], 4),
        "decode_tok_s": round(prompt_ids.size(0) * (new_tokens - 1) / mid[1], 1),
        "kv_mb": round(kv_b / (1024 ** 2), 2),
        "peak_gb": round(mid[2] / (1024 ** 3), 3),
    }


def cmd_bench(args):
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    prompt_ids = torch.randint(10, 1000, (args.batch, args.prompt_tokens), device=device)
    out = {"model": args.model, "dtype": args.dtype, "batch": args.batch,
           "prompt_tokens": args.prompt_tokens, "new_tokens": args.new_tokens, "rows": {}}

    base, _ = load_backbone(args.model, dtype, device=device)
    n_layers = len(base.model.layers)
    for d in (1, 2, 4):
        out["rows"][f"v1_full_d{d}"] = _bench_v1(base, prompt_ids, d, args.new_tokens, args.repeats, device)
    del base

    base, _ = load_backbone(args.model, dtype, device=device)
    for m in (7, 14):
        cs = (n_layers - m) // 2
        ce = cs + m
        core = CoreSpinQwen(base, core_start=cs, core_end=ce, mode="spin", block=16, share_kv=True).to(device)
        core.eval()
        for d in (1, 2, 4):
            out["rows"][f"core_m{m}_d{d}"] = _bench_core(core, prompt_ids, d, args.new_tokens, args.repeats, device)
        del core
    del base

    base, _ = load_backbone(args.model, dtype, device=device)
    pf = PromptFoldedSpinQwen(base, block=16, q_dim=args.q_dim, num_heads=args.num_heads,
                              num_latents=args.num_latents, latent_steps=args.latent_steps,
                              layer_stride=1, rot_targets="qv").to(device)
    pf.eval()
    out["rows"]["prompt_folded_d1"] = _bench_pf(pf, prompt_ids, args.new_tokens, args.repeats, device)
    del pf, base

    base, _ = load_backbone(args.model, dtype, device=device)
    pf_s2 = PromptFoldedSpinQwen(base, block=16, q_dim=args.q_dim, num_heads=args.num_heads,
                                 num_latents=args.num_latents, latent_steps=args.latent_steps,
                                 layer_stride=2, rot_targets="qv").to(device)
    pf_s2.eval()
    out["rows"]["pf_stride2_d1"] = _bench_pf(pf_s2, prompt_ids, args.new_tokens, args.repeats, device)
    del pf_s2, base

    base, _ = load_backbone(args.model, dtype, device=device)
    pf_v = PromptFoldedSpinQwen(base, block=16, q_dim=args.q_dim, num_heads=args.num_heads,
                                num_latents=args.num_latents, latent_steps=args.latent_steps,
                                layer_stride=1, rot_targets="v").to(device)
    pf_v.eval()
    out["rows"]["pf_vonly_d1"] = _bench_pf(pf_v, prompt_ids, args.new_tokens, args.repeats, device)
    write_json(args.out, out)
    print(json.dumps(out, indent=2))


def cmd_train(args):
    out_dir = Path(args.out)
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output directory exists: {out_dir}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    torch.manual_seed(args.seed)
    base, tokenizer = load_backbone(args.model, dtype, args.init_ckpt, device=device)
    model = build_model(args.arch, base, args).to(device)
    model.train()

    teacher = None
    teacher_kind = None
    if args.teacher_ckpt:
        teacher = load_res_loop_teacher(args.teacher_ckpt, args.model, dtype, device)
        teacher_kind = "d2l"
    elif args.teacher_core:
        teacher = load_core_teacher(args.teacher_core, dtype, device)
        teacher_kind = "core"

    rows = read_rows(args.data)
    examples = build_examples(tokenizer, rows, args.max_length)
    if args.max_examples and len(examples) > args.max_examples:
        examples = examples[:args.max_examples]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    params = model.trainable_parameters()
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    rng = random.Random(args.seed)
    depth_rng = random.Random(args.seed + 1)
    total_updates = math.ceil(len(examples) / args.batch_size) * args.epochs
    if args.max_steps:
        total_updates = min(total_updates, args.max_steps)
    warmup = max(1, math.ceil(total_updates * args.warmup))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sync(device)
    started = time.perf_counter()
    logs = []
    step = 0
    for epoch in range(args.epochs):
        rng.shuffle(examples)
        for start in range(0, len(examples), args.batch_size):
            if args.max_steps and step >= args.max_steps:
                break
            window = examples[start:start + args.batch_size]
            step += 1
            depth = depth_rng.randint(args.min_depth, args.max_depth) if args.arch == "core-spin" else 1
            # Cosine decay after linear warmup
            if step <= warmup:
                lr_scale = step / warmup
            else:
                prog = (step - warmup) / max(1, total_updates - warmup)
                lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
            for g in optimizer.param_groups:
                g["lr"] = args.lr * lr_scale

            total_targets = sum(sum(x != -100 for x in item[2][1:]) for item in window)
            optimizer.zero_grad(set_to_none=True)
            loss_val, ce_val, kl_val = 0.0, 0.0, 0.0

            for off in range(0, len(window), args.microbatch):
                ids, labels, attn, p_ids, p_mask = collate_right(
                    window[off:off + args.microbatch], pad_id, device,
                )
                targets = labels[:, 1:]
                valid = targets.ne(-100)
                logit_mask = torch.cat((valid, torch.zeros_like(valid[:, :1])), dim=1)
                if args.arch == "core-spin":
                    logits = model(ids, depth=depth, attention_mask=attn, logit_mask=logit_mask).logits.float()
                else:
                    logits = model(ids, attention_mask=attn, logit_mask=logit_mask,
                                   prompt_ids=p_ids, prompt_mask=p_mask).logits.float()
                target_toks = targets[valid]
                ce = F.cross_entropy(logits, target_toks, reduction="sum")
                loss = ce
                kl_sum = 0.0
                if teacher is not None and args.kl_weight > 0:
                    with torch.no_grad():
                        if teacher_kind == "d2l":
                            states, _ = teacher.states(ids, depth=args.teacher_depth, attention_mask=attn)
                            t_logits = teacher.head(states[-1][logit_mask]).float()
                        else:
                            t_logits = teacher(ids, depth=args.teacher_depth, attention_mask=attn,
                                               logit_mask=logit_mask).logits.float()
                    t_logp = F.log_softmax(t_logits, dim=-1)
                    s_logp = F.log_softmax(logits, dim=-1)
                    kl = F.kl_div(s_logp, t_logp, log_target=True, reduction="sum")
                    loss = (1.0 - args.kl_weight) * ce + args.kl_weight * kl
                    kl_sum += kl.detach().item()
                if args.anchor_kl > 0:
                    with torch.no_grad():
                        if args.arch == "core-spin":
                            a_logits = model(ids, depth=1, attention_mask=attn, logit_mask=logit_mask).logits.float()
                        else:
                            tok = model._active_rotations.set(None)
                            try:
                                a_pos = (attn.long().cumsum(dim=-1) - 1).clamp_min(0)
                                a_hid = model.backbone.model(
                                    input_ids=ids, attention_mask=attn, position_ids=a_pos, use_cache=False,
                                ).last_hidden_state[logit_mask]
                                a_logits = model.backbone.lm_head(a_hid).float()
                            finally:
                                model._active_rotations.reset(tok)
                    a_logp = F.log_softmax(a_logits, dim=-1)
                    s_logp = F.log_softmax(logits, dim=-1)
                    akl = F.kl_div(s_logp, a_logp, log_target=True, reduction="sum")
                    if teacher is None:
                        loss = (1.0 - args.anchor_kl) * ce + args.anchor_kl * akl
                    else:
                        loss = loss + args.anchor_kl * akl
                    kl_sum += akl.detach().item()
                (loss / total_targets).backward()
                loss_val += loss.detach().item()
                ce_val += ce.detach().item()
                kl_val += kl_sum

            norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            optimizer.step()
            rec = {
                "step": step,
                "epoch": epoch + 1,
                "depth": depth,
                "loss": round(loss_val / total_targets, 5),
                "ce": round(ce_val / total_targets, 5),
                "kl": round(kl_val / total_targets, 5),
                "grad_norm": round(norm, 4),
                "lr": round(args.lr * lr_scale, 7),
            }
            logs.append(rec)
            if step == 1 or step == total_updates or step % 25 == 0:
                print(json.dumps(rec), flush=True)
        if args.max_steps and step >= args.max_steps:
            break

    sync(device)
    train_s = time.perf_counter() - started
    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(model.adapter_state_dict(), str(out_dir / "adapter.safetensors"))
    write_json(out_dir / "adapter.json", {
        "model": args.model,
        "init_ckpt": args.init_ckpt,
        "adapter": model.adapter_config(),
    })
    write_rows(out_dir / "training.jsonl", logs)
    write_json(out_dir / "train_summary.json", {
        "args": {k: v for k, v in vars(args).items() if k != "func"},
        "trainable_parameters": sum(p.numel() for p in params),
        "examples": len(examples),
        "steps": step,
        "train_seconds": round(train_s, 2),
        "peak_cuda_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        if device.type == "cuda" else 0.0,
    })


def score_math_verify(text, gold_answer):
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify

    extraction = (LatexExtractionConfig(), ExprExtractionConfig())
    text = text.rsplit("</think>", 1)[-1]
    gold = parse(f"${gold_answer}$", extraction_config=extraction)
    pred = parse(text, extraction_config=extraction)
    return bool(gold and pred and verify(gold, pred))


@torch.inference_mode()
def generate_batch(model, arch, ids, mask, *, depth, max_new, eos_ids, pad_id):
    device = ids.device
    rows = ids.size(0)
    finished = [False] * rows
    outputs = [[] for _ in range(rows)]
    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
    next_pos = mask.long().sum(-1, keepdim=True)
    if arch == "prompt-folded":
        rots = model.encode_prompt(ids, mask, position_ids=positions)
    else:
        factors = model.depth_factors(depth)
        rots = model.prepare_rotations(factors)

    current, attn, past = ids, mask, None
    pos = positions
    sync(device)
    t0 = time.perf_counter()
    prefill_s = 0.0
    kv_b = 0
    for step in range(max_new):
        if arch == "prompt-folded":
            out = model(current, attention_mask=attn, position_ids=pos,
                        use_cache=True, caches=past, rotations=rots, last_logits=True)
        else:
            out = model(current, depth=depth, attention_mask=attn, position_ids=pos,
                        use_cache=True, caches=past, factors=factors, rotations=rots, last_logits=True)
        next_tok = out.logits[:, -1].float().argmax(-1)
        if step == 0:
            sync(device)
            prefill_s = time.perf_counter() - t0
        chosen = next_tok.tolist()
        for i, tok in enumerate(chosen):
            if finished[i]:
                continue
            if tok in eos_ids:
                finished[i] = True
            else:
                outputs[i].append(tok)
        past = out.caches
        if all(finished) or step + 1 == max_new:
            break
        current = next_tok.reshape(rows, 1)
        pos = next_pos
        next_pos = next_pos + 1
        attn = torch.cat((attn, torch.ones((rows, 1), dtype=attn.dtype, device=device)), dim=1)
    sync(device)
    total_s = time.perf_counter() - t0
    if arch == "prompt-folded" and hasattr(past, "layers"):
        kv_b = sum(
            l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size()
            for l in past.layers
        )
    else:
        kv_b = kv_cache_bytes(past)
    return outputs, finished, prefill_s, total_s, kv_b


def cmd_eval(args):
    out_dir = Path(args.out)
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"Output directory exists: {out_dir}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]

    meta = None
    if args.adapter:
        meta = json.loads((Path(args.adapter) / "adapter.json").read_text(encoding="utf-8"))
        model_path = args.model or meta["model"]
        init_ckpt = args.init_ckpt if args.init_ckpt is not None else meta.get("init_ckpt")
        acfg = meta["adapter"]
        arch = acfg["arch"]
    else:
        model_path = args.model
        init_ckpt = args.init_ckpt
        arch = args.arch
        acfg = {}

    base, tokenizer = load_backbone(model_path, dtype, init_ckpt, device=device)
    if arch == "core-spin":
        model = CoreSpinQwen(
            base,
            core_start=acfg.get("core_start", args.core_start),
            core_end=acfg.get("core_end", args.core_end),
            mode=acfg.get("mode", args.mode),
            block=acfg.get("block", args.block),
            init_gate=acfg.get("init_gate", args.init_gate),
            share_kv=acfg.get("share_kv", True),
            rot_targets=acfg.get("rot_targets", args.rot_targets),
        ).to(device)
    else:
        pf_rot = acfg.get("rot_targets", "v" if args.rot_targets == "v" else "qv")
        model = PromptFoldedSpinQwen(
            base,
            block=acfg.get("block", args.block),
            q_dim=acfg.get("q_dim", args.q_dim),
            num_heads=acfg.get("num_heads", args.num_heads),
            num_latents=acfg.get("num_latents", args.num_latents),
            latent_steps=acfg.get("latent_steps", args.latent_steps),
            layer_stride=acfg.get("layer_stride", args.layer_stride),
            rot_targets=pf_rot,
        ).to(device)
    if args.adapter:
        model.load_adapter_state_dict(load_file(str(Path(args.adapter) / "adapter.safetensors")))
    model.eval()

    rows = read_rows(args.data)
    if args.limit:
        rows = rows[:args.limit]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos = model.backbone.generation_config.eos_token_id
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    eos_ids.add(tokenizer.eos_token_id)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    predictions = []
    total_prefill, total_wall, total_tokens, max_kv_b = 0.0, 0.0, 0, 0
    started = time.perf_counter()

    for start in range(0, len(rows), args.batch):
        batch_rows = rows[start:start + args.batch]
        is_spinloop = "question" in batch_rows[0]
        seqs = [
            spin_prompt_ids(tokenizer, r) if is_spinloop else d2l_prompt_ids(tokenizer, r["prompt"])
            for r in batch_rows
        ]
        width = max(len(s) for s in seqs)
        ids = torch.tensor([[pad_id] * (width - len(s)) + s for s in seqs], device=device)
        mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs], device=device)
        outs, finished, prefill_s, batch_s, kv_b = generate_batch(
            model, arch, ids, mask, depth=args.depth, max_new=args.max_new,
            eos_ids=eos_ids, pad_id=pad_id,
        )
        total_prefill += prefill_s
        total_wall += batch_s
        max_kv_b = max(max_kv_b, kv_b)
        for row, gen_ids, done in zip(batch_rows, outs, finished):
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            total_tokens += len(gen_ids)
            if "question" in row:
                target = parse_answer("#### " + str(row["target"]), row["task"])
                strict = parse_answer(text, row["task"])
                relaxed = parse_answer(text, row["task"], strict=False)
                correct = (strict == target)
                relaxed_correct = (relaxed == target)
                formatted = strict is not None
                gold_str = str(target)
                pred_str = str(strict) if strict is not None else None
            else:
                gold_str = str(row["answer"])
                correct = score_math_verify(text, gold_str)
                relaxed_correct = correct
                formatted = ("\\boxed" in text)
                pred_str = None
            predictions.append({
                "id": row.get("id"),
                "task": row.get("task", "number"),
                "hops": row.get("hops"),
                "correct": bool(correct),
                "relaxed_correct": bool(relaxed_correct),
                "formatted": bool(formatted),
                "truncated": not bool(done),
                "completion_tokens": len(gen_ids),
                "target": gold_str,
                "answer": pred_str,
                "text": text,
            })

    wall_s = time.perf_counter() - started
    n = len(predictions)
    by_hop = {}
    if any(p.get("hops") is not None for p in predictions):
        for hop in sorted({p["hops"] for p in predictions if p.get("hops") is not None}):
            sub = [p for p in predictions if p.get("hops") == hop]
            by_hop[str(hop)] = round(sum(p["correct"] for p in sub) / len(sub), 4)
    summary = {
        "n": n,
        "arch": arch,
        "depth": args.depth,
        "dtype": args.dtype,
        "accuracy": round(sum(p["correct"] for p in predictions) / n, 4),
        "relaxed_accuracy": round(sum(p.get("relaxed_correct", p["correct"]) for p in predictions) / n, 4),
        "format_rate": round(sum(p["formatted"] for p in predictions) / n, 4),
        "truncation_rate": round(sum(p["truncated"] for p in predictions) / n, 4),
        "mean_tokens": round(total_tokens / n, 1),
        "wall_seconds": round(wall_s, 2),
        "gen_seconds": round(total_wall, 2),
        "prefill_seconds": round(total_prefill, 2),
        "tokens_per_second": round(total_tokens / max(1e-6, total_wall), 1),
        "max_batch_kv_mb": round(max_kv_b / (1024 ** 2), 2),
        "peak_cuda_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        if device.type == "cuda" else 0.0,
    }
    if by_hop:
        summary["by_hop"] = by_hop
    out_dir.mkdir(parents=True, exist_ok=True)
    write_rows(out_dir / "predictions.jsonl", predictions)
    write_json(out_dir / "eval_summary.json", summary)
    print(json.dumps(summary, indent=2))


@torch.inference_mode()
def cmd_selfgen(args):
    """Generate verified on-policy CoTs from the frozen backbone (greedy + temperature fallback)."""
    out_path = Path(args.out)
    if out_path.exists() and not args.overwrite:
        raise FileExistsError(f"Output exists: {out_path}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    torch.manual_seed(args.seed)
    base, tokenizer = load_backbone(args.model, dtype, device=device)
    base.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos = base.generation_config.eos_token_id
    eos_ids = list(eos if isinstance(eos, list) else [eos])
    if tokenizer.eos_token_id not in eos_ids:
        eos_ids.append(tokenizer.eos_token_id)

    rows = read_rows(args.data)
    if args.limit:
        rows = rows[:args.limit]

    kept = {}
    remaining = list(rows)
    attempts = [(0.0, "greedy")] + [(args.temp, f"sample-{i+1}") for i in range(args.samples)]
    started = time.perf_counter()

    for temp, tag in attempts:
        if not remaining:
            break
        next_rem = []
        for start in range(0, len(remaining), args.batch):
            batch_rows = remaining[start:start + args.batch]
            seqs = [spin_prompt_ids(tokenizer, r) for r in batch_rows]
            width = max(len(s) for s in seqs)
            ids = torch.tensor([[pad_id] * (width - len(s)) + s for s in seqs], device=device)
            mask = torch.tensor([[0] * (width - len(s)) + [1] * len(s) for s in seqs], device=device)
            gen_kwargs = {
                "input_ids": ids,
                "attention_mask": mask,
                "max_new_tokens": args.max_new,
                "eos_token_id": eos_ids,
                "pad_token_id": pad_id,
                "use_cache": True,
            }
            if temp > 0:
                gen_kwargs.update({"do_sample": True, "temperature": temp, "top_p": 0.95})
            else:
                gen_kwargs.update({"do_sample": False})
            gen = base.generate(**gen_kwargs)
            prompt_w = ids.size(1)
            for row, full_ids in zip(batch_rows, gen):
                text = tokenizer.decode(full_ids[prompt_w:].tolist(), skip_special_tokens=True)
                target = parse_answer("#### " + str(row["target"]), row["task"])
                pred = parse_answer(text, row["task"], strict=False)
                if pred == target:
                    body = text.split("####", 1)[0].strip()
                    sol = (body + "\n#### " + str(row["target"]).strip()).strip()
                    kept[row["id"]] = {
                        "id": row["id"],
                        "question": row["question"],
                        "solution": sol,
                        "target": str(row["target"]),
                        "task": row["task"],
                    }
                else:
                    next_rem.append(row)
        print(f"selfgen {tag}: kept={len(kept)}/{len(rows)}", flush=True)
        remaining = next_rem

    ordered = [kept[r["id"]] for r in rows if r["id"] in kept]
    write_rows(out_path, ordered)
    summary_path = out_path.with_suffix(".summary.json")
    write_json(summary_path, {
        "model": args.model,
        "total": len(rows),
        "kept": len(ordered),
        "coverage": round(len(ordered) / max(1, len(rows)), 4),
        "wall_seconds": round(time.perf_counter() - started, 2),
    })


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--model", required=False)
        p.add_argument("--init-ckpt")
        p.add_argument("--device")
        p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
        p.add_argument("--block", type=int, default=16)
        p.add_argument("--core-start", type=int)
        p.add_argument("--core-end", type=int)
        p.add_argument("--mode", choices=["spin", "fixed-spin", "none"], default="spin")
        p.add_argument("--init-gate", type=float, default=0.05)
        p.add_argument("--no-share-kv", action="store_true")
        p.add_argument("--rot-targets", choices=["qv", "v", "qkv"], default="qv")
        p.add_argument("--q-dim", type=int, default=64)
        p.add_argument("--num-heads", type=int, default=4)
        p.add_argument("--num-latents", type=int, default=16)
        p.add_argument("--latent-steps", type=int, default=2)
        p.add_argument("--layer-stride", type=int, default=1)

    p_gate = sub.add_parser("gate")
    add_common(p_gate)
    p_gate.add_argument("--out")
    p_gate.set_defaults(func=cmd_gate)

    p_bench = sub.add_parser("bench")
    add_common(p_bench)
    p_bench.add_argument("--batch", type=int, default=1)
    p_bench.add_argument("--prompt-tokens", type=int, default=256)
    p_bench.add_argument("--new-tokens", type=int, default=128)
    p_bench.add_argument("--repeats", type=int, default=5)
    p_bench.add_argument("--out", required=True)
    p_bench.set_defaults(func=cmd_bench)

    p_train = sub.add_parser("train")
    add_common(p_train)
    p_train.add_argument("--arch", choices=["core-spin", "prompt-folded"], required=True)
    p_train.add_argument("--data", required=True)
    p_train.add_argument("--out", required=True)
    p_train.add_argument("--epochs", type=int, default=1)
    p_train.add_argument("--max-steps", type=int)
    p_train.add_argument("--max-examples", type=int)
    p_train.add_argument("--batch-size", type=int, default=16)
    p_train.add_argument("--microbatch", type=int, default=2)
    p_train.add_argument("--max-length", type=int, default=1024)
    p_train.add_argument("--lr", type=float, default=5e-4)
    p_train.add_argument("--weight-decay", type=float, default=0.0)
    p_train.add_argument("--warmup", type=float, default=0.05)
    p_train.add_argument("--min-depth", type=int, default=2)
    p_train.add_argument("--max-depth", type=int, default=4)
    p_train.add_argument("--checkpoint-passes", action="store_true")
    p_train.add_argument("--teacher-ckpt")
    p_train.add_argument("--teacher-core")
    p_train.add_argument("--teacher-depth", type=int, default=2)
    p_train.add_argument("--kl-weight", type=float, default=0.5)
    p_train.add_argument("--anchor-kl", type=float, default=0.0)
    p_train.add_argument("--seed", type=int, default=2026)
    p_train.add_argument("--overwrite", action="store_true")
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser("eval")
    add_common(p_eval)
    p_eval.add_argument("--arch", choices=["core-spin", "prompt-folded"], default="core-spin")
    p_eval.add_argument("--adapter")
    p_eval.add_argument("--data", required=True)
    p_eval.add_argument("--out", required=True)
    p_eval.add_argument("--depth", type=int, default=2)
    p_eval.add_argument("--max-new", type=int, default=512)
    p_eval.add_argument("--batch", type=int, default=16)
    p_eval.add_argument("--limit", type=int)
    p_eval.add_argument("--overwrite", action="store_true")
    p_eval.set_defaults(func=cmd_eval)

    p_sg = sub.add_parser("selfgen")
    add_common(p_sg)
    p_sg.add_argument("--data", required=True)
    p_sg.add_argument("--out", required=True)
    p_sg.add_argument("--limit", type=int)
    p_sg.add_argument("--batch", type=int, default=64)
    p_sg.add_argument("--max-new", type=int, default=256)
    p_sg.add_argument("--samples", type=int, default=4)
    p_sg.add_argument("--temp", type=float, default=0.7)
    p_sg.add_argument("--seed", type=int, default=2026)
    p_sg.add_argument("--overwrite", action="store_true")
    p_sg.set_defaults(func=cmd_selfgen)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
