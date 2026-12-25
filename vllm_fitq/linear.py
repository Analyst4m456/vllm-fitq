# SPDX-License-Identifier: Apache-2.0
"""FitqLinearMethod(LinearMethodBase) for FITQ 2.0 `packed` and `plain8` projections."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import Parameter

from vllm.model_executor.layers.linear import LinearMethodBase, RowParallelLinear
from vllm.model_executor.utils import set_weight_attrs

from vllm_fitq import ops
from vllm_fitq.codes import CODE_SPECS
from vllm_fitq.manifest import FitqManifestError, FitqTensorRecord

if TYPE_CHECKING:
    from vllm_fitq.config import FitqConfig


class FitqLinearMethod(LinearMethodBase):
    """Zero-patch vLLM linear quantization method for FITQ 2.0 `packed` and `plain8`."""

    def __init__(
        self,
        quant_config: FitqConfig,
        records: list[FitqTensorRecord],
        prefix: str,
    ) -> None:
        super().__init__()
        self.quant_config = quant_config
        self.records = records
        self.prefix = prefix

        kinds = {r.kind for r in records}
        if len(kinds) != 1:
            raise FitqManifestError(
                f"Fused linear {prefix!r} cannot mix storage kinds {sorted(kinds)}"
            )
        self.kind = records[0].kind

        # Shared input rotation invariant for fused projections (e.g. QKV or gate_up).
        rot_ins = {r.rot_in for r in records}
        sign_ins = {r.sign_in for r in records}
        if len(rot_ins) != 1 or len(sign_ins) != 1:
            raise FitqManifestError(
                f"Fused linear {prefix!r} sub-projections must share (rot_in, sign_in): "
                f"got rot_ins={rot_ins}, sign_ins={sign_ins}"
            )
        self.rot_in = records[0].rot_in
        self.sign_in_name = records[0].sign_in

        rot_outs = {r.rot_out for r in records}
        if len(rot_outs) != 1:
            raise FitqManifestError(
                f"Fused linear {prefix!r} sub-projections have mismatched rot_out: {rot_outs}"
            )
        self.rot_out = records[0].rot_out

        # Determine whether all sub-shards share a single packed code (fast fused kernel)
        # or have heterogeneous codes (separate per-shard streams sharing Stage 1).
        if self.kind == "packed":
            codes = [r.code for r in records]
            self.is_heterogeneous = len(set(codes)) > 1
            self.base_spec = CODE_SPECS[codes[0]] if not self.is_heterogeneous else None
            self.base_unit = float(records[0].unit) if not self.is_heterogeneous else 1.0
            self.sub_specs = [CODE_SPECS[c] for c in codes]
            self.sub_units = [float(r.unit) for r in records]
        else:
            self.is_heterogeneous = False
            self.base_spec = None
            self.base_unit = 1.0
            self.sub_specs = []
            self.sub_units = []

        self._shard_id_to_idx: dict[object, int] = {}
        if len(records) == 3:
            self._shard_id_to_idx = {"q": 0, "k": 1, "v": 2, 0: 0, 1: 1, 2: 2}
        elif len(records) == 2:
            self._shard_id_to_idx = {0: 0, 1: 1, "gate": 0, "up": 1}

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
        del params_dtype
        total_out_part = sum(output_partition_sizes)
        layer._fitq_input_size = input_size
        layer._fitq_input_size_per_partition = input_size_per_partition
        layer._fitq_output_size = output_size
        layer._fitq_output_partition_sizes = list(output_partition_sizes)

        is_row_parallel = isinstance(layer, RowParallelLinear)
        layer._fitq_is_row_parallel = is_row_parallel

        # Resolve effective A8 block size for this partition's K.
        man = self.quant_config.manifest
        assert man is not None
        a8_block = man.resolve_a8_block_size(input_size_per_partition)
        layer._fitq_a8_block_size = 0 if a8_block is None else int(a8_block)

        # Validate TP divisibility invariants (FORMAT.md §4).
        if self.rot_in > 1 and (input_size_per_partition % self.rot_in) != 0:
            raise FitqManifestError(
                f"{self.prefix}: K_part={input_size_per_partition} not divisible by rot_in={self.rot_in}"
            )
        if self.rot_out > 1 and (total_out_part % self.rot_out) != 0:
            raise FitqManifestError(
                f"{self.prefix}: N_part={total_out_part} not divisible by rot_out={self.rot_out}"
            )

        if self.kind == "packed":
            if (input_size_per_partition % 16) != 0 or (total_out_part % 16) != 0:
                raise FitqManifestError(
                    f"{self.prefix}: packed partition ({total_out_part}, {input_size_per_partition}) "
                    "must be multiples of 16"
                )

            if not self.is_heterogeneous:
                assert self.base_spec is not None
                streams = Parameter(
                    torch.empty(
                        input_size_per_partition // 16,
                        total_out_part // 16,
                        self.base_spec.W,
                        dtype=torch.uint32,
                    ),
                    requires_grad=False,
                )
                set_weight_attrs(
                    streams,
                    {
                        "input_dim": 0,
                        "output_dim": 1,
                        "packed_dim": 1,
                        "packed_factor": 16,
                        "pack_factor": 16,
                        **extra_weight_attrs,
                    },
                )
                layer.register_parameter("streams", streams)
            else:
                # Heterogeneous merged linear: allocate per-shard stream buffers + custom loader.
                for idx, (part_n, spec) in enumerate(
                    zip(output_partition_sizes, self.sub_specs)
                ):
                    buf = Parameter(
                        torch.empty(
                            input_size_per_partition // 16,
                            part_n // 16,
                            spec.W,
                            dtype=torch.uint32,
                        ),
                        requires_grad=False,
                    )
                    layer.register_parameter(f"streams_{idx}", buf)

                # Dispatcher parameter matched by vLLM's `*.streams` weight name.
                streams_proxy = Parameter(torch.empty(0, dtype=torch.uint32), requires_grad=False)
                set_weight_attrs(
                    streams_proxy,
                    {"weight_loader": self._make_hetero_streams_loader(layer)},
                )
                layer.register_parameter("streams", streams_proxy)

        elif self.kind == "plain8":
            q = Parameter(
                torch.empty(total_out_part, input_size_per_partition, dtype=torch.uint8),
                requires_grad=False,
            )
            set_weight_attrs(q, {"input_dim": 1, "output_dim": 0, **extra_weight_attrs})
            layer.register_parameter("q", q)

        # Unconditional FP32 linear row scales (FORMAT.md §1.2).
        s_row = Parameter(torch.empty(total_out_part, dtype=torch.float32), requires_grad=False)
        s_row_attrs = dict(extra_weight_attrs)
        if not is_row_parallel:
            s_row_attrs["output_dim"] = 0
        set_weight_attrs(s_row, s_row_attrs)
        layer.register_parameter("s_row", s_row)

        # Optional output rotation sign bits (iff rot_out > 1).
        if self.rot_out > 1:
            if (total_out_part % 32) != 0:
                raise FitqManifestError(
                    f"{self.prefix}: rot_out={self.rot_out} requires N_part={total_out_part} multiple of 32"
                )
            out_signs = Parameter(
                torch.empty(total_out_part // 32, dtype=torch.uint32),
                requires_grad=False,
            )
            os_attrs = dict(extra_weight_attrs)
            if not is_row_parallel:
                os_attrs.update(
                    {"output_dim": 0, "packed_dim": 0, "packed_factor": 32, "pack_factor": 32}
                )
            set_weight_attrs(out_signs, os_attrs)
            layer.register_parameter("out_signs", out_signs)

    def _make_hetero_streams_loader(self, layer: torch.nn.Module):
        def _loader(
            param: Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: object = None,
        ) -> None:
            del param
            idx = self._shard_id_to_idx[loaded_shard_id]
            target: Parameter = getattr(layer, f"streams_{idx}")
            tp_rank = getattr(layer, "tp_rank", 0)
            tp_size = getattr(layer, "tp_size", 1)
            w = loaded_weight
            if tp_size > 1:
                shard_nt = target.shape[1]
                w = w.narrow(1, tp_rank * shard_nt, shard_nt)
            assert target.shape == w.shape, (
                f"{self.prefix} shard {loaded_shard_id}: shape {w.shape} != {target.shape}"
            )
            target.data.copy_(w)

        return _loader

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        device = layer.s_row.device

        # Fold any per-shard unit deltas into s_row for uniform merged packed layers.
        if (
            self.kind == "packed"
            and not self.is_heterogeneous
            and len(self.records) > 1
        ):
            offset = 0
            for part_n, sub_unit in zip(layer._fitq_output_partition_sizes, self.sub_units):
                if sub_unit != self.base_unit:
                    layer.s_row.data[offset : offset + part_n].mul_(sub_unit / self.base_unit)
                offset += part_n

        # Attach sign_in bit vector (sliced per TP rank for RowParallelLinear).
        if self.rot_in > 1:
            assert self.sign_in_name is not None
            sign_full = self.quant_config.load_sign_tensor(self.sign_in_name, device)
            if layer._fitq_is_row_parallel and getattr(layer, "tp_size", 1) > 1:
                tp_rank = getattr(layer, "tp_rank", 0)
                k_part = layer._fitq_input_size_per_partition
                if (k_part % 32) != 0:
                    raise FitqManifestError(
                        f"{self.prefix}: RowParallel K_part={k_part} must be multiple of 32 for sign_in"
                    )
                words = k_part // 32
                sign_local = sign_full[tp_rank * words : (tp_rank + 1) * words].contiguous()
            else:
                sign_local = sign_full
            layer.register_buffer("fitq_sign_in", sign_local, persistent=False)
        else:
            layer.fitq_sign_in = None

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        out_dtype = x.dtype
        x_2d = x.reshape(-1, orig_shape[-1])
        a8_block = layer._fitq_a8_block_size
        matmul_dtype = torch.float32 if self.rot_out > 1 else out_dtype

        if self.rot_in > 1:
            a_i8, scale, s_tok, _ = ops.rot_a8_quant(
                x_2d, layer.fitq_sign_in, self.rot_in, a8_block
            )
            if self.kind == "packed":
                if not self.is_heterogeneous:
                    assert self.base_spec is not None
                    y = ops.packed_matmul(
                        a_i8,
                        scale,
                        s_tok,
                        layer.streams,
                        layer.s_row,
                        self.base_spec.code_id,
                        self.base_unit,
                        a8_block_size=a8_block,
                        out_dtype=matmul_dtype,
                    )
                else:
                    parts: list[torch.Tensor] = []
                    offset = 0
                    for idx, (part_n, spec, unit) in enumerate(
                        zip(
                            layer._fitq_output_partition_sizes,
                            self.sub_specs,
                            self.sub_units,
                        )
                    ):
                        st = getattr(layer, f"streams_{idx}")
                        sr = layer.s_row[offset : offset + part_n]
                        parts.append(
                            ops.packed_matmul(
                                a_i8,
                                scale,
                                s_tok,
                                st,
                                sr,
                                spec.code_id,
                                unit,
                                a8_block_size=a8_block,
                                out_dtype=matmul_dtype,
                            )
                        )
                        offset += part_n
                    y = torch.cat(parts, dim=1)
            else:  # plain8
                y = ops.plain8_a8_matmul(
                    a_i8, scale, layer.q, layer.s_row, a8_block, matmul_dtype
                )
        else:
            # Unrotated (rot_in == 1): execute in A16 (no dynamic A8).
            if self.kind == "packed":
                if not self.is_heterogeneous:
                    assert self.base_spec is not None
                    y = ops.packed_a16_matmul(
                        x_2d,
                        layer.streams,
                        layer.s_row,
                        self.base_spec.code_id,
                        self.base_unit,
                        matmul_dtype,
                    )
                else:
                    parts = []
                    offset = 0
                    for idx, (part_n, spec, unit) in enumerate(
                        zip(
                            layer._fitq_output_partition_sizes,
                            self.sub_specs,
                            self.sub_units,
                        )
                    ):
                        st = getattr(layer, f"streams_{idx}")
                        sr = layer.s_row[offset : offset + part_n]
                        parts.append(
                            ops.packed_a16_matmul(
                                x_2d, st, sr, spec.code_id, unit, matmul_dtype
                            )
                        )
                        offset += part_n
                    y = torch.cat(parts, dim=1)
            else:
                y = ops.plain8_a16_matmul(x_2d, layer.q, layer.s_row, matmul_dtype)

        if self.rot_out > 1:
            y = ops.inv_rot_out(y, layer.out_signs, self.rot_out, out_dtype)

        if bias is not None:
            y = y + bias

        return y.reshape(*orig_shape[:-1], y.shape[-1])
