# SPDX-License-Identifier: Apache-2.0
"""Sorted routed-expert matmul with tiles aligned to the experts (M3 Ultra).

MLX's sorted ``gather_qmm`` cuts the rows into fixed 16-row tiles and runs a
tile that spans several experts once per expert. Here every tile holds rows of
one expert, up to 32 of them, and a short tile multiplies only the 8-row
fragments it has. The rows are read through the route map, without the
replicated ``[T * k, K]`` copy. The k-slices and their accumulation order are
MLX's, so the output is bit-identical.
"""

from __future__ import annotations

import functools

import mlx.core as mx
import mlx.nn as nn

from omlx.custom_kernels.gpu_class import is_m3_ultra

from .m5_gather_qmm_nax import _read_mlx_headers

_TILE = 32
_BITS = 4
_MAX_EXPERTS = 1023

_SCAN_SOURCE = r"""
    // tiles[e] is the first row of expert e, tiles[E + 1 + e] its first tile.
    const int e = int(thread_position_in_threadgroup.x);
    threadgroup int first[E + 1];
    int lo = 0;
    int hi = int(idx_shape[0]);
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (int(idx[mid]) < e) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    if (e <= E) {
      first[e] = lo;
      tiles[e] = lo;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
      int count = 0;
      for (int i = 0; i < E; ++i) {
        tiles[E + 1 + i] = count;
        count += (first[i + 1] - first[i] + TILE - 1) / TILE;
      }
      tiles[2 * E + 1] = count;
    }
"""

_MATMUL_HEADER = r"""
template <int ROWS, typename T, int TILE, int K, int N, int GS>
METAL_FUNC void tile_matmul(
    const device T* x,
    const device uint* row_map,
    const device uint* w,
    const device T* scales,
    const device T* biases,
    device T* out,
    threadgroup T* Xs,
    threadgroup T* Ws,
    const size_t w_row,
    const short rows,
    const ushort sg,
    const ushort lane) {
  constexpr int BK = 32;
  constexpr int LD = BK + 8;
  constexpr short X_PARTS = (ROWS * 4 + 63) / 64;
  constexpr short W_PARTS = TILE * 4 / 64;
  typedef vec<T, 8> T8;
  typedef vec<T, 4> T4;
  const short thread_id = sg * 32 + lane;

  // Each part is eight consecutive values of one row.
  const device T* xp[X_PARTS];
  UNROLL for (short i = 0; i < X_PARTS; ++i) {
    const short part = thread_id + i * 64;
    const short row = min(short(part >> 2), short(rows - 1));
    xp[i] = x + size_t(row_map[row]) * K + (part & 3) * 8;
  }
  const device uint* wp[W_PARTS];
  const device T* sp[W_PARTS];
  const device T* bp[W_PARTS];
  float4 s[W_PARTS], b[W_PARTS];
  UNROLL for (short i = 0; i < W_PARTS; ++i) {
    const short part = thread_id + i * 64;
    const size_t row = w_row + (part >> 2);
    wp[i] = w + row * (K / 8) + (part & 3);
    sp[i] = scales + row * (K / GS);
    bp[i] = biases + row * (K / GS);
  }

  thread mlx::steel::BlockMMA<T, T, ROWS, TILE, BK, 1, 2, false, true, LD, LD>
      op(sg, lane);
  for (int k = 0; k < K; k += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL for (short i = 0; i < X_PARTS; ++i) {
      const short part = thread_id + i * 64;
      if (part < ROWS * 4) {
        *(threadgroup T8*)(Xs + (part >> 2) * LD + (part & 3) * 8) =
            *(const device T8*)(xp[i] + k);
      }
    }
    UNROLL for (short i = 0; i < W_PARTS; ++i) {
      const short part = thread_id + i * 64;
      if (k % GS == 0) {
        s[i] = float(sp[i][k / GS]);
        b[i] = float(bp[i][k / GS]);
      }
      const uchar4 codes = as_type<uchar4>(wp[i][k / 8]);
      const uchar4 lo = codes & 0xf;
      const uchar4 hi = codes >> 4;
      const float4 c0 = float4(uchar4(lo.x, hi.x, lo.y, hi.y));
      const float4 c1 = float4(uchar4(lo.z, hi.z, lo.w, hi.w));
      *(threadgroup T8*)(Ws + (part >> 2) * LD + (part & 3) * 8) =
          T8(T4(fma(c0, s[i], b[i])), T4(fma(c1, s[i], b[i])));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    op.mma(Xs, Ws);
  }
  if (rows == ROWS) {
    op.store_result(out, N);
  } else {
    op.store_result_safe(out, N, short2(TILE, rows));
  }
}
"""

_MATMUL_SOURCE = r"""
    const int col = int(threadgroup_position_in_grid.x) * TILE;
    const int tile = int(threadgroup_position_in_grid.y);
    const device int* first_tile = tiles + E + 1;
    if (tile >= first_tile[E]) {
      return;
    }
    int e = 0;
    int hi = E;
    while (hi - e > 1) {
      const int mid = (e + hi) >> 1;
      if (first_tile[mid] <= tile) {
        e = mid;
      } else {
        hi = mid;
      }
    }
    const int row = tiles[e] + (tile - first_tile[e]) * TILE;
    const short rows = short(min(TILE, tiles[e + 1] - row));
    threadgroup T Xs[TILE * 40];
    threadgroup T Ws[TILE * 40];
#define TILE_MATMUL(ROWS)                                                     \
    tile_matmul<ROWS, T, TILE, K, N, GS>(                                     \
        x, row_map + row, w, scales, biases, out + size_t(row) * N + col, Xs, \
        Ws, size_t(e) * N + col, rows, simdgroup_index_in_threadgroup,        \
        thread_index_in_simdgroup)
    if (rows > 24) {
      TILE_MATMUL(32);
    } else if (rows > 16) {
      TILE_MATMUL(24);
    } else if (rows > 8) {
      TILE_MATMUL(16);
    } else {
      TILE_MATMUL(8);
    }
"""


@functools.cache
def _scan_kernel():
    return mx.fast.metal_kernel(
        name="omlx_moe_ragged_tiles",
        input_names=["idx"],
        output_names=["tiles"],
        source=_SCAN_SOURCE,
    )


@functools.cache
def _matmul_kernel():
    steel = _read_mlx_headers(("mlx/backend/metal/kernels/steel/gemm/mma.h",))
    return mx.fast.metal_kernel(
        name="omlx_moe_ragged_qmm",
        input_names=["x", "row_map", "w", "scales", "biases", "tiles"],
        output_names=["out"],
        header='#define UNROLL _Pragma("clang loop unroll(full)")\n'
        + steel
        + _MATMUL_HEADER,
        source=_MATMUL_SOURCE,
    )


def supports(proj: nn.Module, dtype: mx.Dtype) -> bool:
    """Whether the quantized switch linear ``proj`` can take this kernel."""
    if not is_m3_ultra() or "scales" not in proj or "bias" in proj:
        return False
    experts, out_dims, words = proj.weight.shape
    return (
        proj.mode == "affine"
        and proj.bits == _BITS
        and proj.group_size in (32, 64, 128)
        and words * 32 // _BITS % proj.group_size == 0
        and out_dims % _TILE == 0
        and experts <= _MAX_EXPERTS
        and dtype in (mx.bfloat16, mx.float16)
        and proj.scales.dtype == dtype
    )


def expert_tiles(idx: mx.array, experts: int) -> mx.array:
    """The tile table of the ascending expert indices ``idx``."""
    threads = -(-(experts + 1) // 32) * 32
    return _scan_kernel()(
        inputs=[idx],
        template=[("E", experts), ("TILE", _TILE)],
        grid=(threads, 1, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[(2 * experts + 2,)],
        output_dtypes=[mx.int32],
    )[0]


def ragged_qmm(
    proj: nn.Module, x: mx.array, row_map: mx.array, tiles: mx.array
) -> mx.array:
    """``proj(x[row_map], idx, sorted_indices=True)`` for the ``idx`` of ``tiles``."""
    experts, out_dims, words = proj.weight.shape
    rows = row_map.size
    return _matmul_kernel()(
        inputs=[
            x,
            row_map.astype(mx.uint32),
            proj.weight,
            proj.scales,
            proj.biases,
            tiles,
        ],
        template=[
            ("T", x.dtype),
            ("E", experts),
            ("TILE", _TILE),
            ("K", words * 32 // _BITS),
            ("N", out_dims),
            ("GS", proj.group_size),
        ],
        grid=(out_dims // _TILE * 64, rows // _TILE + experts, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(rows, 1, out_dims)],
        output_dtypes=[x.dtype],
    )[0]
