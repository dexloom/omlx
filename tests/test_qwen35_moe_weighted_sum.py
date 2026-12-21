# SPDX-License-Identifier: Apache-2.0
"""Tests for the Qwen3.5/3.6 MoE weighted-sum prefill patch."""

from __future__ import annotations

import concurrent.futures
import types

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.custom_kernels.gpu_class import is_m3_ultra
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig


class _Switch:
    up_proj = object()
    gate_proj = object()
    down_proj = object()


class _Block:
    top_k = 8
    sharding_group = None
    switch_mlp = _Switch()


@pytest.fixture(autouse=True)
def _fresh_moe_patch(monkeypatch):
    import omlx.patches.qwen35_moe_weighted_sum as patch

    monkeypatch.setattr(patch, "_PATCHED", False, raising=False)

    originals = []
    try:
        import mlx_lm.models.qwen3_moe as qwen3_moe

        originals.append(
            (
                qwen3_moe.Qwen3MoeSparseMoeBlock,
                qwen3_moe.Qwen3MoeSparseMoeBlock.__call__,
            )
        )
    except Exception:
        pass
    yield
    monkeypatch.setattr(patch, "_PATCHED", False, raising=False)
    for cls, original in originals:
        cls.__call__ = original
        for name in (
            "_omlx_qwen_moe_weighted_sum_patched",
            "_omlx_qwen_moe_weighted_sum_original_call",
        ):
            if hasattr(cls, name):
                delattr(cls, name)


def test_moe_weighted_sum_route_gate(monkeypatch):
    import omlx.patches.qwen35_moe_weighted_sum as patch

    monkeypatch.setattr(patch.mx.metal, "is_available", lambda: True)
    x = mx.zeros((1, 1024, 128), dtype=mx.bfloat16)
    assert patch._should_route(_Block(), x, False, min_tokens=1024)
    assert not patch._should_route(_Block(), x[:, :1], False, min_tokens=1024)
    assert not patch._should_route(_Block(), x, True, min_tokens=1024)

    bad_topk = _Block()
    bad_topk.top_k = 2
    assert not patch._should_route(bad_topk, x, False, min_tokens=1024)

    sharded = _Block()
    sharded.sharding_group = object()
    assert not patch._should_route(sharded, x, False, min_tokens=1024)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal is required")
def test_external_prefill_evaluates_native_weighted_sum_on_engine_stream():
    """The issue #2170 native op must stay on the per-engine worker stream."""
    from omlx.custom_kernels.quant_matmul import fast

    if not fast.has_symbol("moe_weighted_sum"):
        pytest.skip("moe_weighted_sum native kernel unavailable")

    observed_streams = []

    class NativeWeightedSumModel:
        model_type = "test"
        config = types.SimpleNamespace(model_type="test")

        def parameters(self):
            return {}

        def __call__(self, inputs, cache, **kwargs):
            observed_streams.append(mx.default_stream(mx.gpu))
            tokens = inputs.shape[1]
            topk = 6
            rows = tokens * topk
            x_sorted = mx.ones((rows, 1, 128), dtype=mx.float16)
            inv_order = mx.arange(rows, dtype=mx.uint32)
            scores = mx.ones((tokens, topk), dtype=mx.float32) / topk
            cache[0].state = fast.moe_weighted_sum(
                x_sorted,
                inv_order,
                scores,
            )

    class Tokenizer:
        eos_token_id = 2
        pad_token_id = 0
        bos_token_id = 1

        def encode(self, text, add_special_tokens=True):
            return [1]

        def decode(self, token_ids, skip_special_tokens=True):
            return ""

    stream = mx.new_thread_local_stream(mx.default_device())
    scheduler = Scheduler(
        model=NativeWeightedSumModel(),
        tokenizer=Tokenizer(),
        config=SchedulerConfig(prefill_step_size=2048),
        stream=stream,
    )
    tokens = [1] * 1025
    request = Request(
        request_id="qwen-moe-native-stream",
        prompt=tokens,
        sampling_params=SamplingParams(),
    )
    request.prompt_token_ids = tokens
    request.num_prompt_tokens = len(tokens)
    cache = [types.SimpleNamespace(state=mx.array([0]))]

    def run_prefill():
        with mx.stream(stream):
            expected_engine_stream = mx.default_stream(mx.gpu)
        scheduler._do_external_prefill(request, tokens, cache)
        return expected_engine_stream, cache[0].state[0, 0].item()

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        expected_engine_stream, result = executor.submit(run_prefill).result()

    assert observed_streams == [expected_engine_stream]
    assert result == pytest.approx(1.0)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Metal is required")
@pytest.mark.parametrize("top_k", [8, 10])
def test_qwen3_moe_patch_matches_stock_and_skips_decode(monkeypatch, top_k):
    from mlx_lm.models import qwen3_moe

    from omlx.custom_kernels.quant_matmul import fast
    from omlx.patches.qwen35_moe_weighted_sum import (
        apply_qwen35_moe_weighted_sum_patch,
    )

    if not fast.has_symbol("moe_weighted_sum"):
        pytest.skip("moe_weighted_sum native kernel unavailable")

    monkeypatch.setattr("omlx.patches.qwen35_moe_weighted_sum._MIN_TOKENS", 16)

    args = types.SimpleNamespace(
        hidden_size=128,
        moe_intermediate_size=64,
        num_experts=16,
        num_experts_per_tok=top_k,
        norm_topk_prob=True,
    )
    block = qwen3_moe.Qwen3MoeSparseMoeBlock(args)
    # The native kernel accepts only half-precision expert outputs.
    block.set_dtype(mx.bfloat16)
    x = mx.random.normal((1, 32, 128)).astype(mx.bfloat16)
    orig_call = qwen3_moe.Qwen3MoeSparseMoeBlock.__call__
    y_ref = orig_call(block, x)
    mx.eval(y_ref)

    calls = {"count": 0}
    orig_weighted_sum = fast.moe_weighted_sum

    def spy(*args, **kwargs):
        # Count only native results; a rejected shape falls back to stock.
        out = orig_weighted_sum(*args, **kwargs)
        calls["count"] += 1
        return out

    monkeypatch.setattr(fast, "moe_weighted_sum", spy)
    assert apply_qwen35_moe_weighted_sum_patch() is True
    y = block(x)
    mx.eval(y)
    assert calls["count"] == 1

    diff = mx.abs(y.astype(mx.float32) - y_ref.astype(mx.float32))
    mx.eval(diff)
    assert mx.max(diff).item() <= 2e-2

    calls["count"] = 0
    y_decode = block(x[:, :1])
    mx.eval(y_decode)
    assert calls["count"] == 0


def _quantized_switch(dtype, group_size):
    from mlx_lm.models import qwen3_moe

    from omlx.patches.qwen35_moe_gate_up import _fuse_one

    mx.random.seed(group_size)
    args = types.SimpleNamespace(
        hidden_size=256,
        moe_intermediate_size=128,
        num_experts=37,
        num_experts_per_tok=8,
        norm_topk_prob=True,
    )
    block = qwen3_moe.Qwen3MoeSparseMoeBlock(args)
    block.set_dtype(dtype)
    nn.quantize(block.switch_mlp, group_size=group_size, bits=4)
    _fuse_one(block.switch_mlp)
    block.eval()
    return block.switch_mlp


@pytest.mark.skipif(not is_m3_ultra(), reason="M3 Ultra GPU required")
@pytest.mark.parametrize("group_size", [32, 64, 128])
@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_ragged_tiles_are_bit_identical_to_sorted_gather(
    monkeypatch, dtype, group_size
):
    import omlx.patches.qwen35_moe_weighted_sum as patch
    from omlx.custom_kernels.quant_matmul import fast

    if not fast.has_symbol("moe_weighted_sum"):
        pytest.skip("moe_weighted_sum native kernel unavailable")

    switch = _quantized_switch(dtype, group_size)
    tokens = 1031
    x = mx.random.normal((1, tokens, 256)).astype(dtype)
    # Cubing skews the routes: some experts get no rows and some get hundreds.
    routes = (mx.random.uniform(shape=(1, tokens, 8)) ** 3 * 36).astype(mx.uint32)
    scores = mx.random.uniform(shape=routes.shape).astype(dtype)

    calls = []
    ragged_qmm = patch.ragged_qmm

    def spy(*args):
        calls.append(args)
        return ragged_qmm(*args)

    monkeypatch.setattr(patch, "ragged_qmm", spy)
    got = patch._native_switch_weighted_sum(
        switch, x, routes, scores, fast.moe_weighted_sum
    )
    monkeypatch.setattr(patch, "supports", lambda proj, dtype: False)
    stock = patch._native_switch_weighted_sum(
        switch, x, routes, scores, fast.moe_weighted_sum
    )
    assert len(calls) == 2
    assert got.shape == (1, tokens, 256)
    assert mx.array_equal(got.view(mx.uint16), stock.view(mx.uint16)).item()
