"""Engineering gate for a SpinLoop run: parity, rotation algebra, gradients, decoding parity.

Failure here means the numbers downstream cannot be attributed to the method, so the
driver refuses to start a training phase until every check reports PASS.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, Qwen3ForCausalLM

from common import DATA, MODEL_06, PYTHON, REPO, RUNS, evaluate, run

sys.path.insert(0, str(REPO / "src"))
from spinloop.data import collate, prompt_ids, read_rows, training_examples  # noqa: E402
from spinloop.model import SpinLoop  # noqa: E402

from eval_batched import pad_left, prefill_positions  # noqa: E402

EXPECTED_PARAMS = {1024: 430080, 2048: 860160}
PADDING_TOLERANCE = 1e-2
TEXT_AGREEMENT = 0.9


def randomize(model, std=0.05):
    with torch.no_grad():
        for parameter in model.adapters.parameters():
            parameter.normal_(0, std)


def padding_parity(model, sequences, pad_id, depth, device):
    """Next-token logits of a left-padded batch must equal those of each prompt run alone."""
    ids, mask = pad_left(sequences, pad_id)
    ids, mask = ids.to(device), mask.to(device)
    with torch.inference_mode():
        batched = model(ids, depth=depth, attention_mask=mask, position_ids=prefill_positions(mask),
                        last_logits=True).logits[:, -1].float()
        alone = torch.cat([model(torch.tensor([item], device=device), depth=depth,
                                 last_logits=True).logits[:, -1].float() for item in sequences])
    return {"max_error": float((batched - alone).abs().max()),
            "finite": bool(torch.isfinite(batched).all()),
            "top1_agreement": float((batched.argmax(-1) == alone.argmax(-1)).float().mean())}


def text_agreement(left, right):
    """Fraction of questions whose first attempt text is identical, plus formatting counts."""
    rows = {row["id"]: row for row in left}
    matched = [(rows[row["id"]], row) for row in right if row["id"] in rows]
    same = sum(a["attempts"][0]["text"] == b["attempts"][0]["text"] for a, b in matched)
    return {"questions": len(matched), "same_text": same,
            "agreement": same / len(matched) if matched else 0.0,
            "formatted": [sum(a["formatted"] for a, _ in matched), sum(b["formatted"] for _, b in matched)]}


def digest(model):
    value = hashlib.sha256()
    for name, param in sorted(model.backbone.state_dict().items()):
        value.update(name.encode())
        value.update(param.detach().cpu().float().numpy().tobytes())
    return value.hexdigest()[:32]


def load(model_path, dtype, mode="none", **options):
    base = Qwen3ForCausalLM.from_pretrained(str(model_path), local_files_only=True, dtype=dtype)
    return SpinLoop(base, mode=mode, **options).cuda()


def parity(model, depth, ids, mask=None):
    with torch.inference_mode():
        full = model(ids, depth=depth, attention_mask=mask).logits
        chunks, caches = [], None
        for index in range(ids.shape[1]):
            step = model(ids[:, index:index + 1], depth=depth, attention_mask=mask[:, :index + 1] if mask is not None else None,
                         use_cache=True, caches=caches)
            caches = step.caches
            chunks.append(step.logits)
        incremental = torch.cat(chunks, 1)
    return {"max_error": float((full - incremental).abs().max()),
            "top1_agreement": float((full.argmax(-1) == incremental.argmax(-1)).float().mean())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(MODEL_06))
    parser.add_argument("--cases", type=int, default=8)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--out", default=str(RUNS / "gate" / "gate_report.json"))
    parser.add_argument("--skip-eval-parity", action="store_true")
    args = parser.parse_args()
    model_path = Path(args.model)

    torch.manual_seed(2026)
    device = torch.device("cuda")
    checks, report = {}, {}

    none_model = load(model_path, torch.float32, "none")
    spin_model = load(model_path, torch.float32, "spin", block=16)
    _, base = none_model, none_model.backbone
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
    rows = read_rows(DATA / "gsm8k" / "dev.jsonl")[:args.cases]
    sequences = [prompt_ids(tokenizer, row)[:64] for row in rows]
    width = max(len(item) for item in sequences)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids = torch.tensor([item + [pad] * (width - len(item)) for item in sequences], device=device)
    mask = torch.tensor([[1] * len(item) + [0] * (width - len(item)) for item in sequences], device=device)

    with torch.inference_mode():
        reference = base(ids, attention_mask=mask, use_cache=False).logits
        first = none_model(ids, depth=1, attention_mask=mask).logits
        report["first_pass"] = {"max_error": float((reference - first).abs().max()),
                                "top1_agreement": float((reference.argmax(-1) == first.argmax(-1)).float().mean()),
                                "exact": bool(torch.equal(reference, first))}
        checks["first_pass_exact"] = report["first_pass"]["exact"]

        zero = none_model(ids, depth=2, attention_mask=mask).logits
        spun = spin_model(ids, depth=2, attention_mask=mask).logits
        report["zero_rotation"] = {"max_error": float((zero - spun).abs().max()),
                                   "exact": bool(torch.equal(zero, spun))}
        checks["zero_rotation_exact"] = report["zero_rotation"]["exact"]

        entry = {}
        for depth in (1, 2, 4):
            entry[f"d{depth}"] = parity(none_model, depth, ids[:, :32], mask[:, :32])
        report["cache_parity"] = entry
        checks["cache_parity"] = all(value["top1_agreement"] == 1.0 for value in entry.values())

        adapter = spin_model.adapters[0]
        with torch.no_grad():
            adapter.entries.normal_(0, 0.3)
        powers = adapter.powers(3)
        eye = torch.eye(adapter.block, device=device)
        report["rotation"] = {
            "orthogonality": float((powers[1] @ powers[1].transpose(-1, -2) - eye).abs().max()),
            "power2": float((powers[2] - powers[1] @ powers[1]).abs().max()),
            "power3": float((powers[3] - powers[1] @ powers[1] @ powers[1]).abs().max()),
        }
        checks["rotation_algebra"] = max(report["rotation"].values()) < 1e-5

        randomize(spin_model)
        report["padding_parity"] = {
            "none_d1": padding_parity(none_model, sequences, pad, 1, device),
            "none_d2": padding_parity(none_model, sequences, pad, 2, device),
            "spin_d2": padding_parity(spin_model, sequences, pad, 2, device),
        }
        checks["padding_parity"] = all(
            value["finite"] and value["max_error"] < PADDING_TOLERANCE and value["top1_agreement"] == 1.0
            for value in report["padding_parity"].values())

    # gradient flow, parameter budget and frozen backbone
    base = Qwen3ForCausalLM.from_pretrained(str(model_path), local_files_only=True,
                                            dtype=torch.float32).cuda()
    model = SpinLoop(base, mode="spin", block=16).cuda().train()
    digest_start = digest(model)
    examples = training_examples(tokenizer, read_rows(DATA / "gsm8k" / "dev.jsonl")[:16], 512)
    train_batches = examples[:-2]
    probe = collate(examples[-2:], tokenizer.eos_token_id, device)

    def probe_loss():
        """Loss on a batch held out of the updates, so the same inputs are compared before and after."""
        ids_p, labels_p, attention_p = probe
        targets_p = labels_p[:, 1:]
        valid_p = targets_p.ne(-100)
        logit_mask_p = torch.cat((valid_p, torch.zeros_like(valid_p[:, :1])), 1)
        with torch.no_grad():
            logits_p = model(ids_p, depth=2, attention_mask=attention_p, logit_mask=logit_mask_p).logits
        return round(float(torch.nn.functional.cross_entropy(logits_p.float(), targets_p[valid_p])), 4)

    params = list(model.adapters.parameters())
    optimizer = torch.optim.AdamW(params, lr=3e-4)
    norms = []
    steps = max(1, min(args.steps, len(train_batches) // 2))
    losses = [probe_loss()]
    for step in range(steps):
        batch = collate(train_batches[step * 2:(step + 1) * 2], tokenizer.eos_token_id, device)
        ids_b, labels, attention = batch
        targets = labels[:, 1:]
        valid = targets.ne(-100)
        logit_mask = torch.cat((valid, torch.zeros_like(valid[:, :1])), 1)
        logits = model(ids_b, depth=2, attention_mask=attention, logit_mask=logit_mask).logits
        loss = torch.nn.functional.cross_entropy(logits.float(), targets[valid])
        loss.backward()
        norms.append(float(sum(param.grad.norm() ** 2 for param in params).sqrt()))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(probe_loss())
    report["training"] = {
        "losses": [round(value, 4) for value in losses],
        "gradient_norms": [round(value, 5) for value in norms],
        "trainable_parameters": int(sum(param.numel() for param in params)),
        "backbone_unchanged": digest_start == digest(model),
        "peak_gib": round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2),
    }
    checks["gradient_flow"] = all(value > 0 and torch.isfinite(torch.tensor(value)) for value in norms)
    checks["loss_decreases"] = losses[-1] < losses[0]
    checks["backbone_frozen"] = report["training"]["backbone_unchanged"]
    hidden = model.backbone.config.hidden_size
    expected = EXPECTED_PARAMS.get(hidden)
    if expected is not None and model.bridge is not None:
        expected += 2 * model.bridge_rank * hidden
    checks["parameter_budget"] = expected is None or report["training"]["trainable_parameters"] == expected

    # batched evaluator must reproduce the single-question evaluator
    if not args.skip_eval_parity:
        limit = "32"
        single = RUNS / "gate" / "eval-single"
        batched = RUNS / "gate" / "eval-batched"
        for target in (single, batched):
            shutil.rmtree(target, ignore_errors=True)
        run([PYTHON, "-m", "spinloop.cli", "eval", "--model", str(model_path), "--local-files-only",
             "--dtype", "fp32", "--data", str(DATA / "gsm8k" / "dev.jsonl"), "--out", str(single),
             "--depth", "1", "--limit", limit, "--max-new", "256"], RUNS / "gate" / "eval.log")
        evaluate(DATA / "gsm8k" / "dev.jsonl", batched, model=model_path, depth=1, limit=limit, batch=16)
        left = [json.loads(line) for line in (single / "predictions.jsonl").read_text().splitlines()]
        right = [json.loads(line) for line in (batched / "predictions.jsonl").read_text().splitlines()]
        report["eval_parity"] = text_agreement(left, right)
        checks["eval_parity"] = report["eval_parity"]["agreement"] >= TEXT_AGREEMENT

    passed = all(checks.values())
    report["checks"] = checks
    report["passed"] = passed
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print("GATE_PASS" if passed else "GATE_FAIL")
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
