# SPDX-License-Identifier: Apache-2.0
"""QSA main attention with one simdgroup per (query, KV head) for the M3 Ultra.

The native ``sparse_gqa_attention`` kernel pads the eight query heads of a KV
head to sixteen MMA rows, so half of its matrix units multiply zeros, and it
stages every K/V tile in threadgroup memory. Here the eight heads fill one
8x8 fragment and K/V go from device memory straight into registers. Fragment
products, the 64-key online softmax steps and their reduction order are the
native kernel's, so the output is bit-identical to it.
"""

from __future__ import annotations

import functools

import mlx.core as mx

QUERY_HEADS = 16
_TOPK = 512

_HEADER = r"""
#include <metal_simdgroup_matrix>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")

METAL_FUNC void fragment_mma(thread float2& c, float2 a, float2 b) {
  simdgroup_matrix<float, 8, 8> A, B, C;
  A.thread_elements()[0] = a.x;
  A.thread_elements()[1] = a.y;
  B.thread_elements()[0] = b.x;
  B.thread_elements()[1] = b.y;
  C.thread_elements()[0] = c.x;
  C.thread_elements()[1] = c.y;
  simdgroup_multiply_accumulate(C, A, B, C);
  c = float2(C.thread_elements()[0], C.thread_elements()[1]);
}

// The lane that holds element (row, col) of an 8x8 fragment.
METAL_FUNC ushort fragment_lane(short row, short col) {
  return ushort(
      ((col >> 1) & 1) | ((row & 3) << 1) | ((col >> 2) << 3) | ((row >> 2) << 4));
}
"""

_SOURCE = r"""
    constexpr int D = 256;
    constexpr int HEADS = 8;
    constexpr int DF = D / 8;
    constexpr int KEYS = 64;
    constexpr int KF = KEYS / 8;
    constexpr int BLOCKS = KEYS / 4;
    typedef vec<T, 2> T2;
    typedef vec<T, 8> T8;
    const int row = int(threadgroup_position_in_grid.x);
    const int kv_head = int(threadgroup_position_in_grid.y);
    const ushort lane = thread_index_in_simdgroup;
    const short quad = lane >> 2;
    const short fm = (quad & 4) + ((lane >> 1) & 3);
    const short fn = (quad & 2) * 2 + (lane & 1) * 2;

    const int visible = q_offset + row + 1;
    const int complete = visible >> 2;
    const int selected = min(TOPK, complete);
    const int tail_tokens = visible - (complete << 2);
    const float scale2 = scale * M_LOG2E_F;
    const device int* block_row = blocks + size_t(row) * TOPK;

    // V and O permute head dims so that one 16-byte load feeds four fragments.
    const device T* k_base = k + kv_head * k_strides[1] + fn;
    const device T* v_base = v + kv_head * v_strides[1] + 4 * fn;

    // Q^T fragments: head dims are rows, query heads are columns.
    T2 qt[DF];
    {
      const device T* q_base =
          q + (kv_head * HEADS + fn) * q_strides[1] + row * q_strides[2] + fm;
      UNROLL for (short d = 0; d < DF; ++d) {
        qt[d] = T2(q_base[8 * d], q_base[q_strides[1] + 8 * d]);
      }
    }
    float2 o[DF];
    UNROLL for (short d = 0; d < DF; ++d) {
      o[d] = 0.0f;
    }
    float max_score = -FLT_MAX;
    float sum_score = 0.0f;
    const ushort lane0 = fragment_lane(fn, fm);
    const ushort lane1 = fragment_lane(fn + 1, fm);

    const int body_steps = (selected + BLOCKS - 1) / BLOCKS;
    const int steps = body_steps + (tail_tokens > 0 ? 1 : 0);
    for (int step = 0; step < steps; ++step) {
      const bool tail = step == body_steps;
      const short fragments = tail ? 1 : KF;
      size_t key[KF];
      bool2 valid[KF];
      UNROLL for (short j = 0; j < KF; ++j) {
        const int slot = step * BLOCKS + 2 * j;
        const int key_slot = slot + (fm >> 2);
        const int block =
            tail ? complete : (key_slot < selected ? block_row[key_slot] : 0);
        key[j] = size_t(min(block * 4 + (fm & 3), int(k_shape[2]) - 1));
        valid[j] = tail ? bool2(fn < tail_tokens, fn + 1 < tail_tokens)
                        : bool2(slot + (fn >> 2) < selected);
      }

      // Each S fragment is formed as K Q^T, then transposed across lanes.
      float2 s[KF];
      UNROLL for (short j = 0; j < KF; ++j) {
        s[j] = 0.0f;
        if (j < fragments) {
          const device T* k_row = k_base + key[j] * k_strides[2];
          UNROLL for (short d = 0; d < DF; ++d) {
            fragment_mma(
                s[j], float2(*(const device T2*)(k_row + 8 * d)), float2(qt[d]));
          }
          const float2 a = simd_shuffle(s[j], lane0);
          const float2 b = simd_shuffle(s[j], lane1);
          s[j] = float2(a[fm & 1], b[fm & 1]) * scale2;
        }
        s[j] = select(float2(-INFINITY), s[j], valid[j] && j < fragments);
      }

      float step_max = -INFINITY;
      UNROLL for (short j = 0; j < KF; ++j) {
        step_max = max(step_max, max(s[j].x, s[j].y));
      }
      step_max = max(step_max, simd_shuffle_xor(step_max, ushort(1)));
      step_max = max(step_max, simd_shuffle_xor(step_max, ushort(8)));
      const float new_max = max(max_score, step_max);
      const float factor = fast::exp2(max_score - new_max);
      max_score = new_max;
      float step_sum = 0.0f;
      UNROLL for (short j = 0; j < KF; ++j) {
        s[j] = fast::exp2(s[j] - new_max);
        float part = s[j].x + s[j].y;
        part += simd_shuffle_xor(part, ushort(1));
        part += simd_shuffle_xor(part, ushort(8));
        step_sum += part;
      }
      sum_score = sum_score * factor + step_sum;
      if (simd_any(factor != 1.0f)) {
        UNROLL for (short d = 0; d < DF; ++d) {
          o[d] *= factor;
        }
      }

      UNROLL for (short j = 0; j < KF; ++j) {
        if (j < fragments) {
          const device T* v_row = v_base + key[j] * v_strides[2];
          UNROLL for (short d = 0; d < DF; d += 4) {
            const T8 w = *(const device T8*)(v_row + 8 * d);
            UNROLL for (short i = 0; i < 4; ++i) {
              fragment_mma(o[d + i], s[j], float2(w[2 * i], w[2 * i + 1]));
            }
          }
        }
      }
    }

    device T* out_row =
        out + (size_t(row) * (2 * HEADS) + kv_head * HEADS + fm) * D + 4 * fn;
    UNROLL for (short d = 0; d < DF; d += 4) {
      T8 w;
      UNROLL for (short i = 0; i < 4; ++i) {
        const float2 value = o[d + i] / sum_score;
        w[2 * i] = T(value.x);
        w[2 * i + 1] = T(value.y);
      }
      *(device T8*)(out_row + 8 * d) = w;
    }
"""


@functools.cache
def _kernel():
    return mx.fast.metal_kernel(
        name="omlx_qwen4_qsa_simd_attention",
        input_names=["q", "k", "v", "blocks", "q_offset", "scale"],
        output_names=["out"],
        header=_HEADER,
        source=_SOURCE,
        ensure_row_contiguous=False,
    )


def sparse_gqa_attention(
    queries: mx.array,
    keys: mx.array,
    values: mx.array,
    selected_blocks: mx.array,
    *,
    q_offset: int,
) -> mx.array:
    """QSA main attention of ``queries`` [1, 16, L, 256] at rows ``q_offset ..``.

    ``keys`` and ``values`` are [1, 2, K, 256], ``selected_blocks`` [1, L, 512]
    in ascending order. Returns [1, L, 16, 256]. Q/K/V may be strided views
    whose head dim is contiguous.
    """
    _, heads, rows, head_dim = queries.shape
    return _kernel()(
        inputs=[
            queries,
            keys,
            values,
            mx.contiguous(selected_blocks.reshape(rows, _TOPK).astype(mx.int32)),
            q_offset,
            head_dim**-0.5,
        ],
        template=[("T", queries.dtype), ("TOPK", _TOPK)],
        grid=(rows * 32, keys.shape[1], 1),
        threadgroup=(32, 1, 1),
        output_shapes=[(1, rows, heads, head_dim)],
        output_dtypes=[queries.dtype],
    )[0]
