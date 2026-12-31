# SPDX-License-Identifier: Apache-2.0
"""FitqLinearMethod(LinearMethodBase) for FITQ 2.0 `packed`, `plain8`, and mixed fused projections."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch.nn import Parameter

from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.utils import set_weight_attrs

from vllm_fitq import ops
from vllm_fitq.codes import CODE_SPECS, FitqCodeSpec
from vllm_fitq.manifest import FitqManifestError, FitqTensorRecord

if TYPE_CHECKING:
    from vllm_fitq.config import FitqConfig


class FitqLinearMethod(LinearMethodBase):
    """Zero-patch vLLM linear quantization method for FITQ 2.0 `packed`, `plain8`, and mixed fused layers."""

    def __init__(
        self,
        quant_config: FitqConfig,
        records: list[FitqTensorRecord],
        prefix: str,
    ) -> None:
        super().__init__()
        if not records:
            raise FitqManifestError(f"FitqLinearMethod on {prefix!r} received empty records")
        for r in records:
            if r.kind not in ("packed", "plain8", "exact"):
                raise FitqManifestError(
                    f"FitqLinearMethod on {prefix!r} does not support record {r.name!r} "
                    f"of kind={r.kind!r}"
                )

        self.quant_config = quant_config
        self.records = records
        self.prefix = prefix

        first = records[0]
        self.is_uniform_fused = first.kind in ("packed", "plain8") and all(
            r.kind == first.kind
            and r.code == first.code
            and r.rot_in == first.rot_in
            and r.rot_out == first.rot_out
            and r.sign_in == first.sign_in
            for r in records[1:]
        )

        self.sub_specs: list[FitqCodeSpec | None] = [
            CODE_SPECS[r.code] if r.kind == "packed" and r.code is not None else None
            for r in records
        ]
        self.sub_units: list[float] = [
            float(r.unit) if r.kind == "packed" and r.unit is not None else 1.0
            for r in records
        ]

        if self.is_uniform_fused:
            self.kind = first.kind
            self.rot_in = first.rot_in
            self.sign_in_name = first.sign_in
            self.rot_out = first.rot_out
            self.base_spec = self.sub_specs[0]
            self.base_unit = self.sub_units[0]
        else:
            self.kind = "hetero"
            self.rot_in = 1
            self.sign_in_name = None
            self.rot_out = 1
            self.base_spec = None
            self.base_unit = 1.0

        self._shard_id_to_idx: dict[object, int] = {}
        if len(records) == 1:
            self._shard_id_to_idx = {None: 0, 0: 0, "0": 0}
        elif len(records) == 2:
            self._shard_id_to_idx = {
                0: 0,
                1: 1,
                "0": 0,
                "1": 1,
                "gate": 0,
                "up": 1,
                "q_a": 0,
                "kv_a": 1,
                "q_a_proj": 0,
                "kv_a_proj_with_mqa": 1,
            }
        elif len(records) == 3:
            self._shard_id_to_idx = {
                "q": 0,
                "k": 1,
                "v": 2,
                0: 0,
                1: 1,
                2: 2,
                "0": 0,
                "1": 1,
                "2": 2,
            }
        elif len(records) == 4:
            self._shard_id_to_idx = {
                "q": 0,
                "k": 1,
                "v": 2,
                0: 0,
                1: 1,
                2: 2,
                3: 3,
                "0": 0,
                "1": 1,
                "2": 2,
                "3": 3,
            }
        else:
            self._shard_id_to_idx = {i: i for i in range(len(records))}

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
        is_row_parallel = isinstance(layer, RowParallelLinear)
        is_replicated = isinstance(layer, ReplicatedLinear)
        is_vocab_parallel = isinstance(layer, VocabParallelEmbedding)
        tp_size = getattr(layer, "tp_size", 1)

        if len(output_partition_sizes) == len(self.records):
            part_sizes = list(output_partition_sizes)
        elif (
            len(output_partition_sizes) == 1
            and is_replicated
            and sum(r.shape[0] for r in self.records) == output_partition_sizes[0]
        ):
            part_sizes = [r.shape[0] for r in self.records]
        elif (
            not is_row_parallel
            and not is_replicated
            and all((r.shape[0] % tp_size) == 0 for r in self.records)
            and sum(r.shape[0] // tp_size for r in self.records)
            == sum(output_partition_sizes)
        ):
            # Multi-partition fused projection where one checkpoint tensor spans
            # several logical output partitions (e.g. GatedDeltaNet in_proj_qkv + in_proj_z).
            part_sizes = [r.shape[0] // tp_size for r in self.records]
        elif self.is_uniform_fused:
            part_sizes = list(output_partition_sizes)
        else:
            raise FitqManifestError(
                f"{self.prefix}: output_partition_sizes={output_partition_sizes} "
                f"does not match {len(self.records)} heterogeneous manifest records"
            )

        total_out_part = sum(part_sizes)
        layer._fitq_input_size = input_size
        layer._fitq_input_size_per_partition = input_size_per_partition
        layer._fitq_output_size = output_size
        layer._fitq_output_partition_sizes = part_sizes
        layer._fitq_is_row_parallel = is_row_parallel
        layer._fitq_is_replicated = is_replicated
        layer._fitq_is_vocab_parallel = is_vocab_parallel
        layer._fitq_params_dtype = params_dtype

        # Resolve effective A8 block size for this partition's K.
        man = self.quant_config.manifest
        assert man is not None
        a8_block = man.resolve_a8_block_size(input_size_per_partition)
        layer._fitq_a8_block_size = 0 if a8_block is None else int(a8_block)

        if self.is_uniform_fused:
            # Validate TP and per-sub-projection divisibility invariants (FORMAT.md §4).
            if self.rot_in > 1 and (input_size_per_partition % self.rot_in) != 0:
                raise FitqManifestError(
                    f"{self.prefix}: K_part={input_size_per_partition} not divisible by rot_in={self.rot_in}"
                )
            if (input_size_per_partition % 16) != 0:
                raise FitqManifestError(
                    f"{self.prefix}: {self.kind} K_part={input_size_per_partition} must be a multiple of 16"
                )
            for idx, part_n in enumerate(part_sizes):
                if (part_n % 16) != 0:
                    raise FitqManifestError(
                        f"{self.prefix}: shard {idx} N_part={part_n} must be a multiple of 16"
                    )
                if self.rot_out > 1 and (part_n % self.rot_out) != 0:
                    raise FitqManifestError(
                        f"{self.prefix}: shard {idx} N_part={part_n} not divisible by rot_out={self.rot_out}"
                    )
                if (
                    self.rot_out > 1
                    and (
                        len(part_sizes) > 1
                        or (not is_row_parallel and not is_replicated and tp_size > 1)
                    )
                    and (part_n % 32) != 0
                ):
                    raise FitqManifestError(
                        f"{self.prefix}: shard {idx} N_part={part_n} must be a multiple of 32 for out_signs"
                    )

            if self.kind == "packed":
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
                if is_vocab_parallel:
                    base_attrs = {
                        k: v
                        for k, v in extra_weight_attrs.items()
                        if k not in ("weight_loader", "weight_loader_v2")
                    }
                    set_weight_attrs(
                        streams,
                        {
                            "input_dim": 0,
                            "output_dim": 1,
                            "packed_dim": 1,
                            "packed_factor": 16,
                            "pack_factor": 16,
                            **base_attrs,
                            "weight_loader": self._make_vocab_streams_loader(layer),
                        },
                    )
                elif is_row_parallel:
                    set_weight_attrs(
                        streams,
                        {
                            "input_dim": 0,
                            "packed_dim": 0,
                            "packed_factor": 16,
                            "pack_factor": 16,
                            **extra_weight_attrs,
                        },
                    )
                else:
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
            else:  # plain8
                q = Parameter(
                    torch.empty(total_out_part, input_size_per_partition, dtype=torch.uint8),
                    requires_grad=False,
                )
                if is_row_parallel:
                    set_weight_attrs(q, {"input_dim": 1, **extra_weight_attrs})
                else:
                    set_weight_attrs(
                        q, {"input_dim": 1, "output_dim": 0, **extra_weight_attrs}
                    )
                layer.register_parameter("q", q)

            # Unconditional FP32 linear row scales (FORMAT.md §1.2).
            s_row = Parameter(
                torch.zeros(total_out_part, dtype=torch.float32)
                if is_vocab_parallel
                else torch.empty(total_out_part, dtype=torch.float32),
                requires_grad=False,
            )
            s_row_attrs = dict(extra_weight_attrs)
            if not is_row_parallel:
                s_row_attrs["output_dim"] = 0
            set_weight_attrs(s_row, s_row_attrs)
            layer.register_parameter("s_row", s_row)

            # Optional output rotation sign bits (iff rot_out > 1).
            if self.rot_out > 1:
                os_words = (total_out_part + 31) // 32
                out_signs = Parameter(
                    torch.zeros(os_words, dtype=torch.uint32)
                    if is_vocab_parallel
                    else torch.empty(os_words, dtype=torch.uint32),
                    requires_grad=False,
                )
                if is_vocab_parallel:
                    base_attrs = {
                        k: v
                        for k, v in extra_weight_attrs.items()
                        if k not in ("weight_loader", "weight_loader_v2")
                    }
                    set_weight_attrs(
                        out_signs,
                        {
                            "output_dim": 0,
                            "packed_dim": 0,
                            "packed_factor": 32,
                            "pack_factor": 32,
                            **base_attrs,
                            "weight_loader": self._make_vocab_out_signs_loader(layer),
                        },
                    )
                else:
                    os_attrs = dict(extra_weight_attrs)
                    if not is_row_parallel:
                        os_attrs.update(
                            {
                                "output_dim": 0,
                                "packed_dim": 0,
                                "packed_factor": 32,
                                "pack_factor": 32,
                            }
                        )
                    set_weight_attrs(out_signs, os_attrs)
                layer.register_parameter("out_signs", out_signs)
        else:
            # Heterogeneous fused linear: mixed codes, mixed packed/plain8/exact,
            # mixed rot_out, or mixed (rot_in, sign_in).
            has_packed = False
            has_plain8 = False
            has_exact = False
            has_s_row = False
            has_out_signs = False

            for idx, (rec, part_n) in enumerate(zip(self.records, part_sizes)):
                if rec.kind in ("packed", "plain8"):
                    if (input_size_per_partition % 16) != 0 or (part_n % 16) != 0:
                        raise FitqManifestError(
                            f"{self.prefix}: shard {idx} ({rec.kind}) partition ({part_n}, "
                            f"{input_size_per_partition}) must be multiples of 16"
                        )
                    if rec.rot_in > 1 and (input_size_per_partition % rec.rot_in) != 0:
                        raise FitqManifestError(
                            f"{self.prefix}: shard {idx} K_part={input_size_per_partition} "
                            f"not divisible by rot_in={rec.rot_in}"
                        )
                    if rec.rot_out > 1 and (part_n % rec.rot_out) != 0:
                        raise FitqManifestError(
                            f"{self.prefix}: shard {idx} N_part={part_n} "
                            f"not divisible by rot_out={rec.rot_out}"
                        )
                    if (
                        rec.rot_out > 1
                        and not is_row_parallel
                        and not is_replicated
                        and tp_size > 1
                        and (part_n % 32) != 0
                    ):
                        raise FitqManifestError(
                            f"{self.prefix}: shard {idx} N_part={part_n} must be a multiple of 32 for out_signs"
                        )

                    if rec.kind == "packed":
                        has_packed = True
                        spec = self.sub_specs[idx]
                        assert spec is not None
                        layer.register_parameter(
                            f"streams_{idx}",
                            Parameter(
                                torch.empty(
                                    input_size_per_partition // 16,
                                    part_n // 16,
                                    spec.W,
                                    dtype=torch.uint32,
                                ),
                                requires_grad=False,
                            ),
                        )
                    else:  # plain8
                        has_plain8 = True
                        layer.register_parameter(
                            f"q_{idx}",
                            Parameter(
                                torch.empty(
                                    part_n, input_size_per_partition, dtype=torch.uint8
                                ),
                                requires_grad=False,
                            ),
                        )

                    has_s_row = True
                    layer.register_parameter(
                        f"s_row_{idx}",
                        Parameter(torch.empty(part_n, dtype=torch.float32), requires_grad=False),
                    )
                    if rec.rot_out > 1:
                        has_out_signs = True
                        layer.register_parameter(
                            f"out_signs_{idx}",
                            Parameter(
                                torch.empty((part_n + 31) // 32, dtype=torch.uint32),
                                requires_grad=False,
                            ),
                        )
                else:  # exact
                    has_exact = True
                    layer.register_parameter(
                        f"weight_{idx}",
                        Parameter(
                            torch.empty(
                                part_n, input_size_per_partition, dtype=params_dtype
                            ),
                            requires_grad=False,
                        ),
                    )

            # Register zero-size dispatcher proxy parameters for each part present.
            if has_packed:
                streams_proxy = Parameter(torch.empty(0, dtype=torch.uint32), requires_grad=False)
                set_weight_attrs(
                    streams_proxy, {"weight_loader": self._make_hetero_loader(layer, "streams")}
                )
                layer.register_parameter("streams", streams_proxy)
            if has_plain8:
                q_proxy = Parameter(torch.empty(0, dtype=torch.uint8), requires_grad=False)
                set_weight_attrs(
                    q_proxy, {"weight_loader": self._make_hetero_loader(layer, "q")}
                )
                layer.register_parameter("q", q_proxy)
            if has_exact:
                weight_proxy = Parameter(torch.empty(0, dtype=params_dtype), requires_grad=False)
                set_weight_attrs(
                    weight_proxy, {"weight_loader": self._make_hetero_loader(layer, "weight")}
                )
                layer.register_parameter("weight", weight_proxy)
            if has_s_row:
                s_row_proxy = Parameter(torch.empty(0, dtype=torch.float32), requires_grad=False)
                set_weight_attrs(
                    s_row_proxy, {"weight_loader": self._make_hetero_loader(layer, "s_row")}
                )
                layer.register_parameter("s_row", s_row_proxy)
            if has_out_signs:
                os_proxy = Parameter(torch.empty(0, dtype=torch.uint32), requires_grad=False)
                set_weight_attrs(
                    os_proxy, {"weight_loader": self._make_hetero_loader(layer, "out_signs")}
                )
                layer.register_parameter("out_signs", os_proxy)

    def _make_vocab_streams_loader(self, layer: torch.nn.Module):
        def _loader(param: Parameter, loaded_weight: torch.Tensor) -> None:
            si = layer.shard_indices
            start = si.org_vocab_start_index
            end = si.org_vocab_end_index
            if (start % 16) != 0 or (end % 16) != 0:
                raise FitqManifestError(
                    f"{self.prefix}: vocab shard [{start}, {end}) not divisible by 16 for packed streams"
                )
            start_t = start // 16
            end_t = end // 16
            shard_nt = end_t - start_t
            w = loaded_weight.narrow(1, start_t, shard_nt)
            if param.shape[0] != w.shape[0] or param.shape[2] != w.shape[2] or shard_nt > param.shape[1]:
                raise FitqManifestError(
                    f"{self.prefix}: vocab packed streams shape mismatch "
                    f"loaded={tuple(w.shape)} vs param={tuple(param.shape)}"
                )
            param.data[:, :shard_nt, :].copy_(w)
            if shard_nt < param.shape[1]:
                param.data[:, shard_nt:, :].zero_()

        return _loader

    def _make_vocab_out_signs_loader(self, layer: torch.nn.Module):
        def _loader(param: Parameter, loaded_weight: torch.Tensor) -> None:
            si = layer.shard_indices
            start = si.org_vocab_start_index
            end = si.org_vocab_end_index
            if (start % 32) != 0 or (end % 32) != 0:
                raise FitqManifestError(
                    f"{self.prefix}: vocab shard [{start}, {end}) not divisible by 32 for out_signs"
                )
            start_w = start // 32
            end_w = end // 32
            shard_w = end_w - start_w
            w = loaded_weight.narrow(0, start_w, shard_w)
            if shard_w > param.shape[0]:
                raise FitqManifestError(
                    f"{self.prefix}: vocab out_signs shape mismatch "
                    f"loaded={tuple(w.shape)} vs param={tuple(param.shape)}"
                )
            param.data[:shard_w].copy_(w)
            if shard_w < param.shape[0]:
                param.data[shard_w:].zero_()

        return _loader

    def _resolve_hetero_shard_idx(
        self, layer: torch.nn.Module, loaded_shard_id: object, part_name: str
    ) -> int:
        # When a MergedColumnParallelLinear uses multi-partition shard IDs (e.g. (0, 1, 2) and 3
        # for in_proj_qkv + in_proj_z), match by logical output offset against self.records.
        out_sizes = getattr(layer, "output_sizes", None)
        if out_sizes is not None and len(out_sizes) != len(self.records):
            if isinstance(loaded_shard_id, tuple) and loaded_shard_id:
                sids = loaded_shard_id
            elif isinstance(loaded_shard_id, int):
                sids = (loaded_shard_id,)
            else:
                sids = ()
            if sids:
                want_off = sum(out_sizes[: sids[0]])
                want_sz = sum(out_sizes[s] for s in sids)
                cur_off = 0
                for idx, rec in enumerate(self.records):
                    if cur_off == want_off and rec.shape[0] == want_sz:
                        return idx
                    cur_off += rec.shape[0]
        if loaded_shard_id in self._shard_id_to_idx:
            return self._shard_id_to_idx[loaded_shard_id]
        raise FitqManifestError(
            f"{self.prefix}: unknown loaded_shard_id={loaded_shard_id!r} for {part_name}"
        )

    def _make_hetero_loader(self, layer: torch.nn.Module, part_name: str):
        def _loader(
            param: Parameter,
            loaded_weight: torch.Tensor,
            loaded_shard_id: object = None,
        ) -> None:
            del param
            idx = self._resolve_hetero_shard_idx(layer, loaded_shard_id, part_name)
            attr_name = f"{part_name}_{idx}"
            if not hasattr(layer, attr_name):
                raise FitqManifestError(
                    f"{self.prefix}: shard {loaded_shard_id!r} (idx={idx}, kind={self.records[idx].kind!r}) "
                    f"does not expect part {part_name!r}"
                )
            target: Parameter = getattr(layer, attr_name)
            w = loaded_weight

            is_replicated = getattr(layer, "_fitq_is_replicated", False)
            is_row_parallel = getattr(layer, "_fitq_is_row_parallel", False)
            tp_size = getattr(layer, "tp_size", 1)
            tp_rank = getattr(layer, "tp_rank", 0)

            if not is_replicated and tp_size > 1 and target.shape != w.shape:
                if is_row_parallel:
                    if part_name == "streams":
                        shard_kt = target.shape[0]
                        w = w.narrow(0, tp_rank * shard_kt, shard_kt)
                    elif part_name in ("q", "weight"):
                        shard_k = target.shape[1]
                        w = w.narrow(1, tp_rank * shard_k, shard_k)
                    # s_row and out_signs are replicated on RowParallelLinear.
                elif (
                    isinstance(loaded_shard_id, tuple)
                    and isinstance(layer, MergedColumnParallelLinear)
                    and hasattr(layer, "output_sizes")
                ):
                    # Mirror MergedColumnParallelLinear.weight_loader: shard each logical
                    # sub-partition independently across TP ranks before concatenating.
                    dim = 1 if part_name == "streams" else 0
                    pack = 16 if part_name == "streams" else (32 if part_name == "out_signs" else 1)
                    pieces: list[torch.Tensor] = []
                    cur = 0
                    for sid in loaded_shard_id:
                        full_sub = layer.output_sizes[sid] // pack
                        part_sub = full_sub // tp_size
                        sub_slice = w.narrow(dim, cur + tp_rank * part_sub, part_sub)
                        pieces.append(sub_slice)
                        cur += full_sub
                    w = torch.cat(pieces, dim=dim)
                else:
                    if (
                        isinstance(layer, QKVParallelLinear)
                        or hasattr(layer, "num_kv_head_replicas")
                    ) and idx in (1, 2):
                        kv_replicas = getattr(layer, "num_kv_head_replicas", 1)
                        shard_rank = tp_rank // kv_replicas
                    else:
                        shard_rank = tp_rank

                    if part_name == "streams":
                        shard_nt = target.shape[1]
                        w = w.narrow(1, shard_rank * shard_nt, shard_nt)
                    else:
                        # q, weight, s_row, out_signs shard along dim 0 (N).
                        shard_n = target.shape[0]
                        w = w.narrow(0, shard_rank * shard_n, shard_n)

            if target.shape != w.shape:
                raise FitqManifestError(
                    f"{self.prefix} shard {loaded_shard_id!r} ({part_name}): "
                    f"shape {tuple(w.shape)} != expected {tuple(target.shape)}"
                )
            target.data.copy_(w)

        return _loader

    def _slice_sign_in(
        self,
        layer: torch.nn.Module,
        sign_name: str,
        device: torch.device,
    ) -> torch.Tensor:
        sign_full = self.quant_config.load_sign_tensor(sign_name, device)
        if layer._fitq_is_row_parallel and getattr(layer, "tp_size", 1) > 1:
            tp_rank = getattr(layer, "tp_rank", 0)
            k_part = layer._fitq_input_size_per_partition
            if (k_part % 32) != 0:
                raise FitqManifestError(
                    f"{self.prefix}: RowParallel K_part={k_part} must be multiple of 32 for sign_in"
                )
            words = k_part // 32
            return sign_full[tp_rank * words : (tp_rank + 1) * words].contiguous()
        return sign_full

    def tie_weights(
        self,
        layer: torch.nn.Module,
        embed_tokens: torch.nn.Module,
    ) -> torch.nn.Module:
        """Keep dedicated packed/plain8 lm_head weights when present in FITQ 2.0 manifest."""
        del embed_tokens
        return layer

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if self.is_uniform_fused:
            device = layer.s_row.device

            # Fold any per-shard unit deltas into s_row for uniform merged packed layers.
            if self.kind == "packed" and len(self.records) > 1:
                offset = 0
                for part_n, sub_unit in zip(
                    layer._fitq_output_partition_sizes, self.sub_units
                ):
                    if sub_unit != self.base_unit:
                        layer.s_row.data[offset : offset + part_n].mul_(
                            sub_unit / self.base_unit
                        )
                    offset += part_n

            # Attach sign_in bit vector (sliced per TP rank for RowParallelLinear).
            if self.rot_in > 1:
                assert self.sign_in_name is not None
                sign_local = self._slice_sign_in(layer, self.sign_in_name, device)
                layer.register_buffer("fitq_sign_in", sign_local, persistent=False)
            else:
                layer.fitq_sign_in = None
        else:
            device = next(p.device for p in layer.parameters())
            for idx, rec in enumerate(self.records):
                if rec.kind in ("packed", "plain8") and rec.rot_in > 1:
                    assert rec.sign_in is not None
                    sign_local = self._slice_sign_in(layer, rec.sign_in, device)
                    layer.register_buffer(f"fitq_sign_in_{idx}", sign_local, persistent=False)
                else:
                    setattr(layer, f"fitq_sign_in_{idx}", None)

    @staticmethod
    def _compute_s_tok_from_a8(
        a_i8: torch.Tensor,
        scale: torch.Tensor,
        a8_block: int,
    ) -> torch.Tensor:
        """Compute factored-centre token sum `sum_b scale[m, b] * sum_{k in b} a_i8[m, k]`."""
        m_rows, k_dim = a_i8.shape
        eff_a8 = k_dim if a8_block <= 0 else a8_block
        if eff_a8 <= 0 or (k_dim % eff_a8) != 0:
            raise ValueError(
                f"a_i8 K={k_dim} must be divisible by effective a8_block={eff_a8}"
            )
        num_blocks = k_dim // eff_a8
        if scale.shape != (m_rows, num_blocks):
            raise ValueError(
                f"x_scale shape {tuple(scale.shape)} != expected {(m_rows, num_blocks)}"
            )
        block_sum = a_i8.view(m_rows, num_blocks, eff_a8).sum(dim=-1, dtype=torch.int32)
        return (scale.to(torch.float32) * block_sum.to(torch.float32)).sum(dim=-1)

    def _apply_uniform_a8(
        self,
        layer: torch.nn.Module,
        a_i8: torch.Tensor,
        scale: torch.Tensor,
        s_tok: torch.Tensor | None,
        a8_block: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        matmul_dtype = torch.float32 if self.rot_out > 1 else out_dtype
        if self.kind == "packed":
            assert self.base_spec is not None
            if s_tok is None:
                s_tok = self._compute_s_tok_from_a8(a_i8, scale, a8_block)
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
        else:  # plain8
            y = ops.plain8_a8_matmul(
                a_i8, scale, layer.q, layer.s_row, a8_block, matmul_dtype
            )
        if self.rot_out > 1:
            y = ops.inv_rot_out(y, layer.out_signs, self.rot_out, out_dtype)
        return y

    def apply_a8(
        self,
        layer: torch.nn.Module,
        x_a8: torch.Tensor,
        x_scale: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        s_tok: torch.Tensor | None = None,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Apply FITQ linear projection directly to pre-rotated dynamic A8 inputs.

        Intended for eager callers that have already fused sign_in + Sylvester
        FWHT + block-A8 quantization (e.g., via ``fitq2_rot_epilogue.cuh``).
        Reuses the exact same ``ops.packed_matmul`` / ``ops.plain8_a8_matmul``
        and ``ops.inv_rot_out`` path as :meth:`apply`.

        Args:
            layer: vLLM linear layer owning FITQ weights.
            x_a8: Pre-rotated ``torch.int8`` activations of shape ``[..., K]``.
            x_scale: Per-block FP32 quantization scales of shape ``[..., K // b_a8]``.
            bias: Optional output bias tensor.
            s_tok: Optional precomputed FP32 token sums ``[...]`` for factored
                centre subtraction; computed from ``(x_a8, x_scale)`` if omitted.
            out_dtype: Target output dtype; inferred from ``bias``,
                ``layer.params_dtype``, or ``torch.bfloat16`` when ``None``.
        """
        if x_a8.dtype != torch.int8:
            raise ValueError(f"{self.prefix}.apply_a8: expected int8 x_a8, got {x_a8.dtype}")

        orig_shape = x_a8.shape
        k_dim = orig_shape[-1]
        a_i8 = x_a8.reshape(-1, k_dim)
        m_rows = a_i8.shape[0]
        a8_block = layer._fitq_a8_block_size
        eff_a8 = k_dim if a8_block <= 0 else a8_block
        if eff_a8 <= 0 or (k_dim % eff_a8) != 0:
            raise ValueError(
                f"{self.prefix}.apply_a8: K={k_dim} not divisible by a8_block={eff_a8}"
            )
        num_blocks = k_dim // eff_a8
        scale = x_scale.reshape(m_rows, num_blocks)
        if scale.dtype != torch.float32:
            scale = scale.to(torch.float32)

        s_tok_1d: torch.Tensor | None = None
        if s_tok is not None:
            s_tok_1d = s_tok.reshape(m_rows)
            if s_tok_1d.dtype != torch.float32:
                s_tok_1d = s_tok_1d.to(torch.float32)

        if out_dtype is None:
            if bias is not None:
                out_dtype = bias.dtype
            elif getattr(layer, "params_dtype", None) is not None:
                out_dtype = layer.params_dtype
            elif getattr(layer, "_fitq_params_dtype", None) is not None:
                out_dtype = layer._fitq_params_dtype
            else:
                out_dtype = torch.bfloat16

        if self.is_uniform_fused:
            if self.rot_in <= 1:
                raise ValueError(
                    f"{self.prefix}.apply_a8: layer has rot_in={self.rot_in} (A16 path); "
                    "pre-rotated A8 input requires rot_in > 1"
                )
            y = self._apply_uniform_a8(layer, a_i8, scale, s_tok_1d, a8_block, out_dtype)
        else:
            ref_rot = self.records[0].rot_in
            ref_sign = self.records[0].sign_in
            if ref_rot <= 1 or any(
                r.kind not in ("packed", "plain8")
                or r.rot_in != ref_rot
                or r.sign_in != ref_sign
                for r in self.records
            ):
                raise ValueError(
                    f"{self.prefix}.apply_a8: heterogeneous layer requires all shards to be "
                    "packed/plain8 sharing a single (rot_in > 1, sign_in)"
                )
            needs_packed = any(r.kind == "packed" for r in self.records)
            if needs_packed and s_tok_1d is None:
                s_tok_1d = self._compute_s_tok_from_a8(a_i8, scale, a8_block)

            parts: list[torch.Tensor] = []
            for idx, rec in enumerate(self.records):
                sub_matmul_dtype = torch.float32 if rec.rot_out > 1 else out_dtype
                sr = getattr(layer, f"s_row_{idx}")
                if rec.kind == "packed":
                    spec = self.sub_specs[idx]
                    assert spec is not None and s_tok_1d is not None
                    st = getattr(layer, f"streams_{idx}")
                    part_y = ops.packed_matmul(
                        a_i8,
                        scale,
                        s_tok_1d,
                        st,
                        sr,
                        spec.code_id,
                        self.sub_units[idx],
                        a8_block_size=a8_block,
                        out_dtype=sub_matmul_dtype,
                    )
                else:  # plain8
                    q = getattr(layer, f"q_{idx}")
                    part_y = ops.plain8_a8_matmul(
                        a_i8, scale, q, sr, a8_block, sub_matmul_dtype
                    )
                if rec.rot_out > 1:
                    out_signs = getattr(layer, f"out_signs_{idx}")
                    part_y = ops.inv_rot_out(
                        part_y, out_signs, rec.rot_out, out_dtype
                    )
                parts.append(part_y)
            y = torch.cat(parts, dim=1)

        if bias is not None:
            y = y + bias

        return y.reshape(*orig_shape[:-1], y.shape[-1])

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

        if self.is_uniform_fused:
            if self.rot_in > 1:
                a_i8, scale, s_tok, _ = ops.rot_a8_quant(
                    x_2d, layer.fitq_sign_in, self.rot_in, a8_block
                )
                y = self._apply_uniform_a8(layer, a_i8, scale, s_tok, a8_block, out_dtype)
            else:
                matmul_dtype = torch.float32 if self.rot_out > 1 else out_dtype
                # Unrotated (rot_in == 1): execute in A16 (no dynamic A8).
                if self.kind == "packed":
                    assert self.base_spec is not None
                    y = ops.packed_a16_matmul(
                        x_2d,
                        layer.streams,
                        layer.s_row,
                        self.base_spec.code_id,
                        self.base_unit,
                        matmul_dtype,
                    )
                else:  # plain8
                    y = ops.plain8_a16_matmul(x_2d, layer.q, layer.s_row, matmul_dtype)

                if self.rot_out > 1:
                    y = ops.inv_rot_out(y, layer.out_signs, self.rot_out, out_dtype)
        else:
            # Heterogeneous fused linear: amortize Stage 1 rot_a8_quant across
            # sub-projections that share identical (rot_in, sign_in).
            a8_cache: dict[
                tuple[int, str | None], tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            ] = {}
            parts: list[torch.Tensor] = []
            for idx, rec in enumerate(self.records):
                if rec.kind == "exact":
                    w = getattr(layer, f"weight_{idx}")
                    part_y = F.linear(x_2d, w)
                else:
                    sub_matmul_dtype = torch.float32 if rec.rot_out > 1 else out_dtype
                    sr = getattr(layer, f"s_row_{idx}")
                    if rec.rot_in > 1:
                        cache_key = (rec.rot_in, rec.sign_in)
                        cached = a8_cache.get(cache_key)
                        if cached is None:
                            sign_in = getattr(layer, f"fitq_sign_in_{idx}")
                            a_i8, scale, s_tok, _ = ops.rot_a8_quant(
                                x_2d, sign_in, rec.rot_in, a8_block
                            )
                            cached = (a_i8, scale, s_tok)
                            a8_cache[cache_key] = cached
                        else:
                            a_i8, scale, s_tok = cached

                        if rec.kind == "packed":
                            spec = self.sub_specs[idx]
                            assert spec is not None
                            st = getattr(layer, f"streams_{idx}")
                            part_y = ops.packed_matmul(
                                a_i8,
                                scale,
                                s_tok,
                                st,
                                sr,
                                spec.code_id,
                                self.sub_units[idx],
                                a8_block_size=a8_block,
                                out_dtype=sub_matmul_dtype,
                            )
                        else:  # plain8
                            q = getattr(layer, f"q_{idx}")
                            part_y = ops.plain8_a8_matmul(
                                a_i8, scale, q, sr, a8_block, sub_matmul_dtype
                            )
                    else:
                        # Unrotated (rot_in == 1): execute in A16.
                        if rec.kind == "packed":
                            spec = self.sub_specs[idx]
                            assert spec is not None
                            st = getattr(layer, f"streams_{idx}")
                            part_y = ops.packed_a16_matmul(
                                x_2d,
                                st,
                                sr,
                                spec.code_id,
                                self.sub_units[idx],
                                sub_matmul_dtype,
                            )
                        else:  # plain8
                            q = getattr(layer, f"q_{idx}")
                            part_y = ops.plain8_a16_matmul(
                                x_2d, q, sr, sub_matmul_dtype
                            )

                    if rec.rot_out > 1:
                        out_signs = getattr(layer, f"out_signs_{idx}")
                        part_y = ops.inv_rot_out(
                            part_y, out_signs, rec.rot_out, out_dtype
                        )
                parts.append(part_y)
            y = torch.cat(parts, dim=1)

        if bias is not None:
            y = y + bias

        return y.reshape(*orig_shape[:-1], y.shape[-1])
