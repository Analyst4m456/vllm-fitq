# SPDX-License-Identifier: Apache-2.0
"""FitqEmbeddingMethod for FITQ 2.0 `int8row` and `packedrow` embeddings / LM heads."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import Parameter

from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.utils import set_weight_attrs

from vllm_fitq import ops
from vllm_fitq.codes import CODE_SPECS, packedrow_word_count
from vllm_fitq.manifest import FitqManifestError, FitqTensorRecord

if TYPE_CHECKING:
    from vllm_fitq.config import FitqConfig


class FitqEmbeddingMethod(QuantizeMethodBase):
    """QuantizeMethodBase for FITQ 2.0 `int8row` and `packedrow` VocabParallelEmbedding / ParallelLMHead."""

    def __init__(
        self,
        quant_config: FitqConfig,
        record: FitqTensorRecord,
        prefix: str,
    ) -> None:
        super().__init__()
        self.quant_config = quant_config
        self.record = record
        self.prefix = prefix
        self.kind = record.kind
        if self.kind == "packedrow":
            assert record.code is not None and record.unit is not None
            self.spec = CODE_SPECS[record.code]
            self.unit = float(record.unit)
        elif self.kind == "int8row":
            self.spec = None
            self.unit = 1.0
        else:
            raise FitqManifestError(
                f"FitqEmbeddingMethod does not support kind={self.kind!r} on {prefix!r}"
            )

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del input_size, output_size
        num_rows_part = sum(output_partition_sizes)
        layer._fitq_embed_dim = input_size_per_partition
        layer._fitq_out_dtype = params_dtype
        # Ensure VocabParallelEmbedding calls self.quant_method.embedding() even when TP > 1.
        layer.use_fused_embedding = False

        if self.kind == "int8row":
            q = Parameter(
                torch.empty(num_rows_part, input_size_per_partition, dtype=torch.uint8),
                requires_grad=False,
            )
            set_weight_attrs(q, {"output_dim": 0, "input_dim": 1, **extra_weight_attrs})
            layer.register_parameter("q", q)
        else:  # packedrow
            assert self.spec is not None
            rw = packedrow_word_count(input_size_per_partition, self.spec)
            streams = Parameter(
                torch.empty(num_rows_part, rw, dtype=torch.uint32),
                requires_grad=False,
            )
            set_weight_attrs(streams, {"output_dim": 0, **extra_weight_attrs})
            layer.register_parameter("streams", streams)

        scales = Parameter(
            torch.zeros(num_rows_part, dtype=torch.float16),
            requires_grad=False,
        )
        set_weight_attrs(scales, {"output_dim": 0, **extra_weight_attrs})
        layer.register_parameter("scales", scales)

    def tie_weights(
        self,
        layer: torch.nn.Module,
        embed_tokens: torch.nn.Module,
    ) -> torch.nn.Module:
        # Only alias embed_tokens parameters when lm_head resolved to the same manifest tensor.
        emb_qm = getattr(embed_tokens, "quant_method", None)
        emb_rec = getattr(emb_qm, "record", None)
        if emb_rec is not None and emb_rec.name != self.record.name:
            return layer
        layer.scales = embed_tokens.scales
        if self.kind == "int8row":
            layer.q = embed_tokens.q
        else:
            layer.streams = embed_tokens.streams
        if hasattr(embed_tokens, "_fitq_embed_dim"):
            layer._fitq_embed_dim = embed_tokens._fitq_embed_dim
        if hasattr(embed_tokens, "_fitq_out_dtype"):
            layer._fitq_out_dtype = embed_tokens._fitq_out_dtype
        return layer

    def embedding(
        self, layer: torch.nn.Module, input_: torch.Tensor
    ) -> torch.Tensor:
        out_dtype = getattr(layer, "_fitq_out_dtype", torch.bfloat16)
        if self.kind == "int8row":
            return ops.embedding_int8row(input_, layer.q, layer.scales, out_dtype)
        assert self.spec is not None
        return ops.embedding_packedrow(
            input_,
            layer.streams,
            layer.scales,
            layer._fitq_embed_dim,
            self.spec.code_id,
            self.unit,
            out_dtype,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Used by ParallelLMHead for fused logits projection without full-table dequant.
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        if self.kind == "int8row":
            out = ops.int8row_matmul(x_2d, layer.q, layer.scales, x.dtype)
        else:
            assert self.spec is not None
            out = ops.packedrow_matmul(
                x_2d,
                layer.streams,
                layer.scales,
                layer._fitq_embed_dim,
                self.spec.code_id,
                self.unit,
                x.dtype,
            )
        if bias is not None:
            out = out + bias
        return out.reshape(*orig_shape[:-1], out.shape[-1])
