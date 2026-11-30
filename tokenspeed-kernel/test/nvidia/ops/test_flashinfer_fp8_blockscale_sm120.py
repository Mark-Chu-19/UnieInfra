# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""FlashInfer FP8 block-scale GEMM on SM12x: row chunks sized to the L2."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.gemm.flashinfer import (
    fp8_blockscale_row_chunks,
    gemm_fp8_nt_groupwise,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import error_fn

_MIB = 1024 * 1024


@pytest.mark.parametrize(
    "m, k, l2_bytes",
    [
        (1, 5120, 24 * _MIB),
        (2432, 5120, 24 * _MIB),
        (8192, 5120, 24 * _MIB),
        (8192, 17408, 24 * _MIB),
        (2432 + 20, 5120, 24 * _MIB),
        (2432 + 33, 5120, 24 * _MIB),
        (300, 1 << 20, 24 * _MIB),
        (8192, 5120, 128 * _MIB),
    ],
)
def test_row_chunks_cover_rows_within_budget(m: int, k: int, l2_bytes: int) -> None:
    budget = max(128, l2_bytes // 2 // k // 128 * 128)
    chunks = fp8_blockscale_row_chunks(m, k, l2_bytes)

    starts = [start for start, _ in chunks]
    assert starts == sorted(starts)
    assert sum(rows for _, rows in chunks) == m
    assert all(
        start + rows == next_start
        for (start, rows), (next_start, _) in zip(chunks, chunks[1:])
    )
    # Every chunk fits the budget; the last may carry up to 32 extra rows.
    assert all(rows <= budget for _, rows in chunks[:-1])
    assert chunks[-1][1] <= budget + 32
    # FlashInfer rejects 17-32 rows, so a split never leaves such a chunk.
    assert len(chunks) == 1 or all(not 17 <= rows <= 32 for _, rows in chunks)


def test_row_chunks_split_the_measured_gb10_cliff() -> None:
    # GB10: 24 MiB L2. At k=5120 the 8192-row prefill GEMM ran 2x slower than
    # BF16 in one call and fast in 2048-row calls.
    chunks = fp8_blockscale_row_chunks(8192, 5120, 24 * _MIB)
    assert [rows for _, rows in chunks] == [2432, 2432, 2432, 896]


def _sm12x_supported() -> bool:
    return (
        torch.cuda.is_available()
        and gemm_fp8_nt_groupwise is not error_fn
        and current_platform().arch_version.major == 12
    )


def _quantize(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    grouped = x.view(m, k // 128, 128)
    scales = (grouped.abs().amax(-1).clamp(min=1e-6) / 448.0).float()
    quantized = (grouped / scales[..., None]).to(torch.float8_e4m3fn)
    return quantized.view(m, k), scales


@pytest.mark.skipif(
    not _sm12x_supported(), reason="requires SM12x CUDA and FlashInfer FP8 GEMM"
)
@pytest.mark.parametrize("out_kind", ["none", "direct", "strided"])
def test_chunked_gemm_matches_one_call(device: str, out_kind: str) -> None:
    from tokenspeed_kernel.ops.gemm.flashinfer import flashinfer_mm_fp8_blockscale

    n, k = 256, 16384
    l2_bytes = torch.cuda.get_device_properties(device).L2_cache_size
    budget = fp8_blockscale_row_chunks(1 << 20, k, l2_bytes)[0][1]
    # Two full chunks plus a 20-row tail that must join the second one.
    m = 2 * budget + 20
    assert len(fp8_blockscale_row_chunks(m, k, l2_bytes)) == 2

    torch.manual_seed(0)
    quantized, activation_scales = _quantize(
        torch.randn(m, k, device=device, dtype=torch.bfloat16)
    )
    weight = (torch.randn(n, k, device=device) * 0.02).to(torch.float8_e4m3fn)
    weight_scales = (
        torch.rand(n // 128, k // 128, device=device, dtype=torch.float32) * 0.02
        + 0.001
    )
    expected = gemm_fp8_nt_groupwise(
        quantized,
        weight,
        activation_scales,
        weight_scales,
        scale_major_mode="K",
        out_dtype=torch.bfloat16,
    )

    kwargs = {"block_size": [128, 128]}
    if out_kind == "direct":
        kwargs["out"] = torch.empty(m, n, device=device, dtype=torch.bfloat16)
    elif out_kind == "strided":
        kwargs["out"] = torch.empty(m, 2 * n, device=device, dtype=torch.bfloat16)[
            :, :n
        ]
    result = flashinfer_mm_fp8_blockscale(
        quantized, weight, activation_scales, weight_scales, torch.bfloat16, **kwargs
    )

    if out_kind != "none":
        assert result.data_ptr() == kwargs["out"].data_ptr()
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
