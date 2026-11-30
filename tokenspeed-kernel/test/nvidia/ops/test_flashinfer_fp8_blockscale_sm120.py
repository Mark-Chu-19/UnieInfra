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


@pytest.mark.parametrize("k", [5120, 6144, 17408, 1 << 20])
def test_row_chunks_cover_rows_within_budget(k: int) -> None:
    l2_bytes = 24 * _MIB
    budget = max(128, round(l2_bytes / 2 / k / 128) * 128)
    for m in range(1, 20_000):
        chunks = fp8_blockscale_row_chunks(m, k, l2_bytes)
        rows = [r for _, r in chunks]

        assert chunks[0][0] == 0 and sum(rows) == m
        assert all(
            start + r == next_start
            for (start, r), (next_start, _) in zip(chunks, chunks[1:])
        )
        # Equal chunks of whole tiles within the budget; only the last one
        # differs, and it may carry a remainder of up to 32 rows.
        assert len(set(rows[:-1])) <= 1
        assert all(r % 128 == 0 and r <= budget for r in rows[:-1])
        assert rows[-1] <= budget + 32
        # FlashInfer rejects 17-32 rows, so a split never leaves such a chunk.
        assert len(chunks) == 1 or all(not 17 <= r <= 32 for r in rows)


@pytest.mark.parametrize(
    "m, k, rows",
    [
        # GB10, 24 MiB L2. At k=5120 one 8192-row call ran 2x slower than
        # BF16; 1024- to 2432-row chunks ran within 2% of each other.
        (8192, 5120, [2048] * 4),
        (3072, 5120, [1536] * 2),
        # At k=17408, 768-row chunks were the fastest measured.
        (8192, 17408, [768] * 10 + [512]),
        # An activation within the budget stays one call.
        (2432, 5120, [2432]),
    ],
)
def test_row_chunks_on_gb10(m: int, k: int, rows: list[int]) -> None:
    chunks = fp8_blockscale_row_chunks(m, k, 24 * _MIB)
    assert [r for _, r in chunks] == rows


def test_row_chunks_keep_one_call_when_l2_is_large() -> None:
    assert fp8_blockscale_row_chunks(8192, 5120, 128 * _MIB) == [(0, 8192)]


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
    budget = max(128, round(l2_bytes / 2 / k / 128) * 128)
    # Three chunks, the last one shorter than the others.
    m = 2 * budget + 20
    chunks = fp8_blockscale_row_chunks(m, k, l2_bytes)
    assert len(chunks) == 3 and chunks[-1][1] < chunks[0][1]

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
