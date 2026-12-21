# SPDX-License-Identifier: Apache-2.0
"""GPU classes that prefill kernels are tuned for."""

import functools

import mlx.core as mx


@functools.cache
def is_m3_ultra() -> bool:
    """Whether the default GPU is an M3 Ultra."""
    return mx.device_info().get("architecture") == "applegpu_g15d"
