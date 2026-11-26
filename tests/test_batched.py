import pytest
import torch
from transformers import Qwen3ForCausalLM

from spinloop.decode import generate
from spinloop.model import SpinLoop

from eval_batched import batched_generate, pad_left, prefill_positions
from test_model import tiny_config

PROMPTS = [[1, 4, 7], [1, 5, 6, 9, 3], [1, 8]]


def make_model(mode="none", seed=11):
    torch.manual_seed(seed)
    model = SpinLoop(Qwen3ForCausalLM(tiny_config()), mode=mode, block=8).eval()
    if mode != "none":
        with torch.no_grad():
            for parameter in model.adapters.parameters():
                parameter.normal_(std=0.08)
    return model


def test_prefill_positions_count_from_first_real_token():
    _, mask = pad_left(PROMPTS, 0)
    positions = prefill_positions(mask)
    assert positions.tolist() == [[0, 0, 0, 1, 2], [0, 1, 2, 3, 4], [0, 0, 0, 0, 1]]


@pytest.mark.parametrize("mode,depth", [("none", 1), ("none", 2), ("spin", 2), ("lora", 3)])
def test_left_padding_leaves_next_token_logits_unchanged(mode, depth):
    model = make_model(mode)
    ids, mask = pad_left(PROMPTS, 0)
    with torch.inference_mode():
        batched = model(ids, depth=depth, attention_mask=mask, position_ids=prefill_positions(mask),
                        last_logits=True).logits[:, -1]
        for index, prompt in enumerate(PROMPTS):
            alone = model(torch.tensor([prompt]), depth=depth, last_logits=True).logits[0, -1]
            torch.testing.assert_close(batched[index], alone, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mode,depth", [("none", 2), ("spin", 3)])
def test_batched_generation_matches_single_rows(mode, depth):
    model = make_model(mode)
    ids, mask = pad_left(PROMPTS, 0)
    generator = torch.Generator().manual_seed(3)
    factors = model.depth_factors(depth)
    with torch.inference_mode():
        outputs, steps, done, _, _ = batched_generate(
            model, ids, mask, depth=depth, max_new=5, eos_ids=set(), temperature=0.0,
            generator=generator, factors=factors, rotations=model.prepare_rotations(factors))
        assert steps == 5 and not done.any()
        for index, prompt in enumerate(PROMPTS):
            single, *_ = generate(model, torch.tensor([prompt]), depth=depth, max_new=5, eos_ids=set())
            assert outputs[index] == single


def test_cacheless_decoding_matches_cached_decoding():
    model = make_model("spin")
    ids, mask = pad_left(PROMPTS, 0)
    factors = model.depth_factors(2)
    generator = torch.Generator().manual_seed(3)
    with torch.inference_mode():
        cached = batched_generate(model, ids, mask, depth=2, max_new=4, eos_ids=set(), temperature=0.0,
                                  generator=generator, factors=factors)[0]
        plain = batched_generate(model, ids, mask, depth=2, max_new=4, eos_ids=set(), temperature=0.0,
                                 generator=generator, factors=factors, cache=False)[0]
    assert cached == plain


def test_rows_stop_independently_at_their_own_eos():
    model = make_model("none", seed=5)
    ids, mask = pad_left(PROMPTS[:2], 0)
    factors = model.depth_factors(1)
    generator = torch.Generator().manual_seed(1)
    with torch.inference_mode():
        free, *_ = batched_generate(model, ids, mask, depth=1, max_new=4, eos_ids=set(), temperature=0.0,
                                    generator=generator, factors=factors)
    if free[0][0] == free[1][0]:
        pytest.skip("both rows open with the same token; cannot separate their stopping points")
    with torch.inference_mode():
        outputs, steps, done, _, _ = batched_generate(
            model, ids, mask, depth=1, max_new=4, eos_ids={free[0][0]}, temperature=0.0,
            generator=generator, factors=factors)
    assert outputs[0] == [] and done[0]
    assert outputs[1][:1] == free[1][:1]
