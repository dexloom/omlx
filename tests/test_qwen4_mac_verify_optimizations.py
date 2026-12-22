# SPDX-License-Identifier: Apache-2.0
"""Bit-exact parity tests for Qwen4 Mac (Apple Silicon) verify & decode optimizations."""

from __future__ import annotations

import importlib

import mlx.core as mx
import mlx.nn as nn
import pytest

from omlx.patches import mlx_vlm_qwen4_exp_compat as compat
from omlx.patches import qwen35_gdn_prework as gdn_prework
from omlx.patches import qwen35_gdn_verify_fused as gvf
from omlx.patches import row_exact_qmv as rq

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="requires Metal")


def _bit_equal(a: mx.array, b: mx.array) -> bool:
    view = mx.uint32 if a.dtype == mx.float32 else mx.uint16
    return a.shape == b.shape and a.dtype == b.dtype and mx.array_equal(a.view(view), b.view(view)).item()


def _qlinear(k: int, n: int, bits: int, gs: int = 64, dtype=mx.bfloat16, seed: int = 1):
    mx.random.seed(seed)
    w = (mx.random.normal((n, k)) * 0.05).astype(dtype)
    wq, ws, wb = mx.quantize(w, group_size=gs, bits=bits)
    lin = nn.QuantizedLinear(k, n, bias=False, group_size=gs, bits=bits)
    lin.weight, lin.scales, lin.biases = wq, ws, wb
    mx.eval(lin.weight, lin.scales, lin.biases)
    return lin


def _serial(lin: nn.QuantizedLinear, x: mx.array) -> mx.array:
    return mx.concatenate([lin(x[:, r : r + 1]) for r in range(x.shape[1])], axis=1)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
@pytest.mark.parametrize("length", [4, 8])
def test_gdn_verify_fused_qwen4_sigmoid_parity(dtype, length):
    """Fused GDN verify + sigmoid gated RMSNorm matches stock Qwen4ExpRMSNormGated."""
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen3_5 import language as q35

    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpRMSNormGated

    gvf.apply_arrays_cache_replay_patch()

    B, Hk, Hv, Dk, Dv = 1, 16, 32, 128, 128

    class DummyGDN:
        num_k_heads = Hk
        num_v_heads = Hv
        head_k_dim = Dk
        head_v_dim = Dv

        def __init__(self):
            self.A_log = (mx.random.normal((Hv,)) * 0.2 - 1.0).astype(dtype)
            self.dt_bias = (mx.random.normal((Hv,)) * 0.2).astype(dtype)
            self.norm = Qwen4ExpRMSNormGated(Dv, eps=1e-6, activation="sigmoid")
            self.norm.weight = (mx.ones((Dv,)) + mx.random.normal((Dv,)) * 0.1).astype(dtype)

    layer = DummyGDN()
    mx.random.seed(42)
    q = (mx.random.normal((B, length, Hk, Dk)) * 0.2).astype(dtype)
    k = (mx.random.normal((B, length, Hk, Dk)) * 0.2).astype(dtype)
    v = (mx.random.normal((B, length, Hv, Dv)) * 0.2).astype(dtype)
    a = (mx.random.normal((B, length, Hv)) * 0.2).astype(dtype)
    b = (mx.random.normal((B, length, Hv)) * 0.2).astype(dtype)
    z = (mx.random.normal((B, length, Hv, Dv)) * 0.5).astype(dtype)
    init_state = (mx.random.normal((B, Hv, Dv, Dk)) * 0.05).astype(mx.float32)
    mx.eval(q, k, v, a, b, z, init_state, layer.A_log, layer.dt_bias, layer.norm.weight)

    ref_out, _ = q35.gated_delta_update(
        q, k, v, a, b, layer.A_log, layer.dt_bias, state=init_state, use_kernel=True
    )
    ref_out = layer.norm(ref_out, z).reshape(B, length, Hv * Dv)
    mx.eval(ref_out)

    cache = ArraysCache(size=2)
    cache[1] = init_state
    cache._speculation = {"length": length, "records": {}, "initial_state": [None, init_state]}
    assert gvf.fused_eligible(layer, q, cache, length)
    got_out = gvf.verify_block(layer, cache, q, k, v, a, b, z)
    mx.eval(got_out)

    diff = mx.abs(ref_out.astype(mx.float32) - got_out.astype(mx.float32))
    assert float(mx.max(diff)) <= (2e-2 if dtype == mx.bfloat16 else 5e-3)
    assert float(mx.mean(diff)) <= 5e-4

    # Partial commit (keep=2) followed by second verify_block using in-register replay.
    keep = 2
    gvf._commit_replay(cache, 1, cache._speculation["records"][1], [keep])
    cache._speculation = None
    q2 = (mx.random.normal((B, length, Hk, Dk)) * 0.2).astype(dtype)
    k2 = (mx.random.normal((B, length, Hk, Dk)) * 0.2).astype(dtype)
    v2 = (mx.random.normal((B, length, Hv, Dv)) * 0.2).astype(dtype)
    a2 = (mx.random.normal((B, length, Hv)) * 0.2).astype(dtype)
    b2 = (mx.random.normal((B, length, Hv)) * 0.2).astype(dtype)
    z2 = (mx.random.normal((B, length, Hv, Dv)) * 0.5).astype(dtype)
    mx.eval(q2, k2, v2, a2, b2, z2)

    _, state_after_keep = q35.gated_delta_update(
        q[:, :keep], k[:, :keep], v[:, :keep], a[:, :keep], b[:, :keep],
        layer.A_log, layer.dt_bias, state=init_state, use_kernel=True,
    )
    ref_out2, _ = q35.gated_delta_update(
        q2, k2, v2, a2, b2, layer.A_log, layer.dt_bias, state=state_after_keep, use_kernel=True
    )
    ref_out2 = layer.norm(ref_out2, z2).reshape(B, length, Hv * Dv)
    mx.eval(ref_out2)

    cache._speculation = {"length": length, "records": {}, "initial_state": [None, cache[1]]}
    got_out2 = gvf.verify_block(layer, cache, q2, k2, v2, a2, b2, z2)
    mx.eval(got_out2)

    diff2 = mx.abs(ref_out2.astype(mx.float32) - got_out2.astype(mx.float32))
    assert float(mx.max(diff2)) <= (2e-2 if dtype == mx.bfloat16 else 5e-3)
    assert float(mx.mean(diff2)) <= 5e-4


@pytest.mark.parametrize("rows", [2, 3, 4, 5, 6, 7, 8, 12, 16])
@pytest.mark.parametrize(
    "k, n, bits",
    [
        (2048, 8192, 8),
        (4096, 2048, 8),
        (2048, 4096, 6),
    ],
)
def test_row_exact_shared_rows_bit_equal(rows, k, n, bits, monkeypatch):
    """Shared-row & padded 6/8-bit row_exact_qmv launches match 1-row qmv bit-for-bit."""
    if rows in (5, 7) and bits in (6, 8):
        monkeypatch.setattr(rq, "_PADDED_ROWS_MIN_WEIGHT_BYTES", n * k)
    lin = _qlinear(k, n, bits, 64, mx.bfloat16, seed=rows + n + bits)
    x = (mx.random.normal((1, rows, k)) * 0.5).astype(mx.bfloat16)
    got = rq.quantized_linear(lin, x)
    want = _serial(lin, x)
    mx.eval(got, want)
    assert _bit_equal(got, want)
    if rows == 5 and bits in (6, 8):
        rpg, _ = rq._launch_geometry(bits, True, n, rows, k)
        assert rpg == 3
    if rows == 7 and bits in (6, 8):
        rpg, _ = rq._launch_geometry(bits, True, n, rows, k)
        assert rpg == 4


@pytest.mark.parametrize("rows", [2, 3, 4, 5, 6, 7, 8, 12, 16])
def test_qwen4_fused_tile_and_gdn_8bit_tiles_bit_equal(rows):
    """Qwen4 QSA _fused_tile and 8-bit GDN verify tiles match 1-row qmv bit-for-bit."""
    compat.apply_mlx_vlm_qwen4_exp_compat_patch()
    language = importlib.import_module("mlx_vlm.models.qwen4_exp.language")

    # QSA grouped q/k/v/index (8-bit)
    qsa_projs = [_qlinear(2048, n, 8, 64, mx.bfloat16, seed=10 + i) for i, n in enumerate((4096, 512, 512, 640))]
    x = (mx.random.normal((1, rows, 2048)) * 0.5).astype(mx.bfloat16)
    tile = language._fused_tile(rows)
    outs = rq.quantized_linears_tiled(qsa_projs, x, *tile)
    assert outs is not None
    for lin, got in zip(qsa_projs, outs):
        want = _serial(lin, x)
        mx.eval(got, want)
        assert _bit_equal(got, want)

    # GDN 8-bit verify in_proj & out_proj tiles (including M=8, 12, 16)
    if rows in (4, 8, 12, 16):
        in_lin = _qlinear(2048, 12352, 8, 64, mx.bfloat16, seed=30 + rows)
        in_qmv = rq.rows_qmv(
            in_lin.weight, in_lin.scales, in_lin.biases, 8, 64, "affine",
            mx.bfloat16, gdn_prework._qwen4_verify_in_tile_8bit, unrolled=True,
        )
        got_in = in_qmv(x)
        want_in = _serial(in_lin, x)
        mx.eval(got_in, want_in)
        assert _bit_equal(got_in, want_in)

        out_lin = _qlinear(4096, 2048, 8, 64, mx.bfloat16, seed=50 + rows)
        x_out = (mx.random.normal((1, rows, 4096)) * 0.5).astype(mx.bfloat16)
        out_qmv = rq.rows_qmv(
            out_lin.weight, out_lin.scales, out_lin.biases, 8, 64, "affine",
            mx.bfloat16, gdn_prework._qwen4_verify_out_tile_8bit, unrolled=True,
        )
        got_out = out_qmv(x_out)
        want_out = _serial(out_lin, x_out)
        mx.eval(got_out, want_out)
        assert _bit_equal(got_out, want_out)


@pytest.mark.parametrize("g15d, tile", [(False, (4, 3)), (True, (1, 3))])
def test_gdn_three_row_out_projection_tile_bit_equal(g15d, tile, monkeypatch):
    monkeypatch.setattr(gdn_prework, "is_m3_ultra", lambda: g15d)
    assert gdn_prework._qwen4_verify_out_tile_8bit(3) == tile
    lin = _qlinear(4096, 2048, 8, 64, mx.bfloat16, seed=53)
    x = (mx.random.normal((1, 3, 4096)) * 0.5).astype(mx.bfloat16)
    qmv = rq.rows_qmv(
        lin.weight, lin.scales, lin.biases, 8, 64, "affine",
        mx.bfloat16, gdn_prework._qwen4_verify_out_tile_8bit, unrolled=True,
    )
    assert _bit_equal(qmv(x), _serial(lin, x))
