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

"""A speculative draft's block-FP8 copy of the target's 16-bit LM head."""

from __future__ import annotations

import torch
from tokenspeed_kernel.ops.quantization import quantize_fp8
from torch.nn.parameter import Parameter

from tokenspeed.runtime.layers.dense.fp8 import Fp8LinearMethod
from tokenspeed.runtime.layers.logits_processor import (
    should_apply_lm_head_quant_method,
)
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config

FP8_DRAFT_LM_HEAD_BLOCK = (128, 128)


class Fp8DraftLMHead(torch.nn.Module):
    """The target's 16-bit LM head, quantized once to 128x128 block FP8.

    A draft that shares the target's head reads all of it on every draft step,
    so a chain of ``n`` steps reads the head ``n`` times per verify. On a
    bandwidth-bound decode with a large vocabulary that dominates the draft:
    Qwen3.8's 248k x 5120 BF16 head is 2.5 GB. This copy halves those reads
    and runs through the block-FP8 GEMM the FP8 linear layers use, with the
    activations quantized per 128-value group.

    Only the draft uses the copy; the verify pass keeps the target's 16-bit
    head, so the output distribution stays the target's and only the draft's
    proposals, hence the acceptance rate, see the quantization. The copy is
    taken once when the draft is wired; a later in-place update of the
    target's head weight does not reach it.
    """

    def __init__(self, target_head: torch.nn.Module) -> None:
        """Quantize ``target_head``'s weight.

        Args:
            target_head: The target's vocab-parallel LM head: an unquantized
                BF16 or FP16 ``[vocab shard, hidden]`` weight whose two
                dimensions are multiples of 128.
        """
        super().__init__()
        weight = target_head.weight
        if should_apply_lm_head_quant_method(target_head, target_head.quant_method):
            raise ValueError(
                "An FP8 draft LM head copies a 16-bit target head; the target's "
                f"is already quantized ({type(target_head.quant_method).__name__})."
            )
        if weight.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"An FP8 draft LM head copies a 16-bit target head, got {weight.dtype}."
            )
        block_n, block_k = FP8_DRAFT_LM_HEAD_BLOCK
        if weight.shape[0] % block_n or weight.shape[1] % block_k:
            raise ValueError(
                f"An FP8 draft LM head needs a weight in whole {block_n}x{block_k} "
                f"blocks, got {tuple(weight.shape)}."
            )
        qweight, scale = quantize_fp8(
            weight.data, granularity="block", block_size=FP8_DRAFT_LM_HEAD_BLOCK
        )
        self.weight = Parameter(qweight, requires_grad=False)
        self.weight_scale_inv = Parameter(scale, requires_grad=False)
        self.quant_method = Fp8LinearMethod(
            Fp8Config(
                activation_scheme="dynamic",
                weight_block_size=list(FP8_DRAFT_LM_HEAD_BLOCK),
            )
        )
        # The logits processor sizes its vocab exchange from the shard width.
        self.num_embeddings_per_partition: int = (
            target_head.num_embeddings_per_partition
        )
