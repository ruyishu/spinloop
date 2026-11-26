"""Batched greedy/sampled evaluation producing the same artifacts as ``spinloop eval``.

The upstream evaluator decodes one question at a time, which leaves a single GPU idle
for most of the run. This driver keeps a batch of prompts in flight together and writes
``predictions.jsonl`` / ``eval_summary.json`` with the same schema, so ``spinloop compare``
and the aggregation script read either source unchanged.
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F

from common import DTYPE, REPO

sys.path.insert(0, str(REPO / "src"))

from spinloop.data import collate, parse_answer, prompt_ids, read_rows, training_examples  # noqa: E402
from spinloop.experiment import environment, runtime, sha256, supervised_logits, write_json  # noqa: E402


def pad_left(sequences, pad_id):
    width = max(len(item) for item in sequences)
    ids = [[pad_id] * (width - len(item)) + item for item in sequences]
    mask = [[0] * (width - len(item)) + [1] * len(item) for item in sequences]
    return torch.tensor(ids, dtype=torch.long), torch.tensor(mask, dtype=torch.long)


def prefill_positions(mask):
    """Position of each real token counted from the first real token, as in unpadded decoding."""
    return (mask.long().cumsum(-1) - 1).clamp_min(0)


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def batched_generate(model, ids, mask, *, depth, max_new, eos_ids, temperature, generator,
                     factors, rotations=None, alpha=None, cache=True):
    device = ids.device
    rows = ids.shape[0]
    finished = [False] * rows
    outputs = [[] for _ in range(rows)]
    current, attention, past = ids, mask, None
    positions = prefill_positions(mask)
    next_position = mask.long().sum(-1, keepdim=True)
    synchronize(device)
    started = time.perf_counter()
    prefill = 0.0
    steps = 0
    for step in range(max_new):
        result = model(current, depth=depth, attention_mask=attention, position_ids=positions,
                       use_cache=cache, caches=past, factors=factors, rotations=rotations,
                       alpha=alpha, last_logits=True)
        logits = result.logits[:, -1].float()
        if temperature > 0:
            next_token = torch.multinomial((logits / temperature).softmax(-1), 1,
                                           generator=generator).squeeze(1)
        else:
            next_token = logits.argmax(-1)
        chosen = next_token.tolist()
        if step == 0:
            prefill = time.perf_counter() - started
        steps += 1
        for index, token in enumerate(chosen):
            if finished[index]:
                continue
            if token in eos_ids:
                finished[index] = True
            else:
                outputs[index].append(token)
        if all(finished) or step + 1 == max_new:
            break
        if cache:
            past = result.caches
            current = next_token.reshape(rows, 1)
            positions = next_position
        else:
            current = torch.cat((current, next_token.reshape(rows, 1)), 1)
            positions = torch.cat((positions, next_position), 1)
        next_position = next_position + 1
        attention = torch.cat((attention, torch.ones(rows, 1, dtype=attention.dtype, device=device)), 1)
    synchronize(device)
    done = torch.tensor(finished, dtype=torch.bool)
    return outputs, steps, done, prefill, time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model")
    parser.add_argument("--revision")
    parser.add_argument("--device")
    parser.add_argument("--dtype", choices=["fp32", "bf16"], default=DTYPE)
    parser.add_argument("--attention", choices=["sdpa", "eager"], default="sdpa")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--adapter")
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--clamp", type=int)
    parser.add_argument("--constant", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--max-new", type=int, default=256)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--score-prefix", action="store_true")
    parser.add_argument("--batch", type=int, default=16)
    args = parser.parse_args()
    if Path(args.out).exists():
        raise SystemExit(f"Choose a new run directory: {args.out}")
    if args.samples < 1 or (args.samples > 1 and args.temperature <= 0):
        raise SystemExit("Multiple samples require a positive temperature")

    model, tokenizer, device, model_id, revision = runtime(
        args, adapter_options={"mode": "none"}, checkpoint_path=args.adapter)
    model.eval()
    rows = read_rows(args.data)[:args.limit]
    factors = model.depth_factors(args.depth, clamp=args.clamp, constant=args.constant, reverse=args.reverse)
    with torch.inference_mode():
        rotations = model.prepare_rotations(factors)
    rng = torch.Generator(device=device).manual_seed(args.seed)
    eos = model.backbone.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    eos.add(tokenizer.eos_token_id)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    predictions = []
    started = time.perf_counter()
    for start in range(0, len(rows), args.batch):
        window = rows[start:start + args.batch]
        sequences = [prompt_ids(tokenizer, row) for row in window]
        ids, mask = pad_left(sequences, pad_id)
        ids, mask = ids.to(device), mask.to(device)
        attempts = [[] for _ in window]
        steps = decode_steps = 0
        prefill = decode = 0.0
        for _ in range(args.samples):
            outputs, steps, done, one_prefill, one_total = batched_generate(
                model, ids, mask, depth=args.depth, max_new=args.max_new, eos_ids=eos,
                temperature=args.temperature, generator=rng, factors=factors, rotations=rotations,
                alpha=args.alpha, cache=not args.no_cache)
            decode_steps += steps - 1
            prefill += one_prefill
            decode += one_total - one_prefill
            for index, row in enumerate(window):
                text = tokenizer.decode(outputs[index], skip_special_tokens=True)
                attempts[index].append({
                    "text": text,
                    "strict": parse_answer(text, row["task"]),
                    "loose": parse_answer(text, row["task"], strict=False),
                    "truncated": not bool(done[index]),
                    "tokens": len(outputs[index]),
                })
        share = len(window)
        for index, row in enumerate(window):
            candidate = attempts[index]
            votes = Counter(item["strict"] for item in candidate if item["strict"] is not None)
            winner = votes.most_common(1)[0][0] if votes else None
            selected = next(item for item in candidate if item["strict"] == winner)
            target = parse_answer("#### " + str(row["target"]), row["task"])
            prediction = {
                "id": row["id"], "task": row["task"], "hops": row.get("hops"),
                "target": str(target), "answer": str(winner) if winner is not None else None,
                "correct": winner == target, "loose_correct": selected["loose"] == target,
                "formatted": winner is not None, "truncated": selected["truncated"],
                "prompt_tokens": len(sequences[index]),
                "completion_tokens": sum(item["tokens"] for item in candidate),
                "decode_steps": decode_steps,
                "prefill_seconds": prefill / share, "seconds": (prefill + decode) / share,
                "attempts": [{key: (str(value) if key in {"strict", "loose"} and value is not None else value)
                              for key, value in item.items()} for item in candidate],
            }
            if args.score_prefix and "solution" in row:
                example = training_examples(tokenizer, [row], model.backbone.config.max_position_embeddings)
                with torch.inference_mode():
                    batch = collate(example, tokenizer.eos_token_id, device)
                    logits, targets = supervised_logits(model, batch, args.depth, factors=factors,
                                                        alpha=args.alpha)
                    prediction["prefix_nll_sum"] = F.cross_entropy(logits, targets, reduction="sum").item()
                    prediction["prefix_top1_count"] = (logits.argmax(-1) == targets).sum().item()
                prediction["prefix_tokens"] = targets.numel()
            predictions.append(prediction)
        print(f"{min(start + args.batch, len(rows))}/{len(rows)} elapsed={time.perf_counter()-started:.0f}s",
              flush=True)

    out = Path(args.out)
    out.mkdir(parents=True)
    with (out / "predictions.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
        for row in predictions:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    n = len(predictions)
    completion = sum(row["completion_tokens"] for row in predictions)
    seconds = sum(row["seconds"] for row in predictions)
    prefill = sum(row["prefill_seconds"] for row in predictions)
    groups = sorted({row["hops"] for row in predictions if row["hops"] is not None})
    summary = {
        "args": {key: value for key, value in vars(args).items()}, "runtime": environment(device, args), "n": n,
        "model": model_id, "revision": revision, "dataset_sha256": sha256(args.data),
        "adapter_sha256": sha256(Path(args.adapter) / "adapter.safetensors") if args.adapter else None,
        "depth_factors": factors,
        "accuracy": sum(row["correct"] for row in predictions) / n,
        "loose_accuracy": sum(row["loose_correct"] for row in predictions) / n,
        "format_rate": sum(row["formatted"] for row in predictions) / n,
        "truncation_rate": sum(row["truncated"] for row in predictions) / n,
        "mean_completion_tokens_per_attempt": completion / (n * args.samples),
        "total_seconds": seconds, "prefill_seconds": prefill, "decode_seconds": seconds - prefill,
        "completion_tokens_per_second": completion / seconds,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "accuracy_by_hop": {hop: sum(row["correct"] for row in predictions if row["hops"] == hop)
                            / sum(row["hops"] == hop for row in predictions) for hop in groups},
    }
    scored = sum(row.get("prefix_tokens", 0) for row in predictions)
    if scored:
        summary["prefix_tokens"] = scored
        summary["prefix_nll"] = sum(row.get("prefix_nll_sum", 0) for row in predictions) / scored
        summary["prefix_top1"] = sum(row.get("prefix_top1_count", 0) for row in predictions) / scored
    write_json(out / "eval_summary.json", summary)
    print(json.dumps({key: summary[key] for key in
                      ("n", "accuracy", "format_rate", "truncation_rate",
                       "completion_tokens_per_second", "peak_cuda_bytes")}))


if __name__ == "__main__":
    main()
