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

"""A draft's block-FP8 copy of the target's LM head: its logits and limits."""

from __future__ import annotations

import pytest
import torch
from tokenspeed_kernel.ops.quantization import quantize_fp8

from tokenspeed.runtime.layers.fp8_draft_lm_head import Fp8DraftLMHead
from tokenspeed.runtime.layers.logits_processor import (
    should_apply_lm_head_quant_method,
)
from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")


def _target_head(vocab: int, hidden: int) -> ParallelLMHead:
    torch.manual_seed(0)
    head = ParallelLMHead(vocab, hidden, params_dtype=torch.bfloat16).to("cuda")
    head.weight.data.normal_(std=0.02)
    return head


@pytest.mark.parametrize("rows", [1, 3, 64])
def test_logits_match_the_dequantized_head(rows: int) -> None:
    target = _target_head(1024, 512)
    head = Fp8DraftLMHead(target)
    x = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16)

    # The logits processor runs a quantized head through its method.
    assert should_apply_lm_head_quant_method(head, head.quant_method)
    logits = head.quant_method.apply(head, x)

    assert head.weight.dtype == torch.float8_e4m3fn
    assert head.num_embeddings_per_partition == target.num_embeddings_per_partition
    assert logits.shape == (rows, 1024) and logits.dtype == torch.bfloat16
    weight = head.weight.float() * head.weight_scale_inv.repeat_interleave(
        128, dim=0
    ).repeat_interleave(128, dim=1)
    # The GEMM quantizes the activations per 128-value group.
    qx, x_scale = quantize_fp8(x, granularity="token_group", group_size=128)
    activations = qx.float() * x_scale.repeat_interleave(128, dim=1)
    # FP32 sums rounded once to BF16.
    torch.testing.assert_close(
        logits.float(), activations @ weight.t(), atol=1e-2, rtol=1.6e-2
    )
    # The head the verify pass keeps is left untouched.
    assert target.weight.dtype == torch.bfloat16


def test_refuses_a_quantized_target_head() -> None:
    quantized = Fp8DraftLMHead(_target_head(1024, 512))

    with pytest.raises(ValueError, match="already quantized"):
        Fp8DraftLMHead(quantized)


def test_refuses_a_head_of_partial_blocks() -> None:
    # 1088 rows pad to the 64-row vocab padding, not to whole 128-row blocks.
    target = _target_head(1088, 512)

    with pytest.raises(ValueError, match="whole 128x128 blocks"):
        Fp8DraftLMHead(target)
