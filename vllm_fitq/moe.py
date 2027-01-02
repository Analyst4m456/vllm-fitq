# SPDX-License-Identifier: Apache-2.0
"""FitqMoEMethod(FusedMoEMethodBase) for FITQ 2.0 routed experts (M1 uniform + M2 mixed codes/plain8)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch.nn import Parameter

from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
    MoEActivation,
    apply_moe_activation,
)
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import (
    FusedMoEMethodBase,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.utils import set_weight_attrs

from vllm_fitq import ops
from vllm_fitq.codes import CODE_ID_TO_SPEC, CODE_SPECS, FitqCodeSpec
from vllm_fitq.manifest import FitqManifestError, FitqTensorRecord

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
    from vllm_fitq.config import FitqConfig


@dataclass(frozen=True, slots=True)
class _ExpertGroupSpec:
    """Analyzed storage & rotation metadata for a routed-expert projection group."""

    label: str
    is_uniform_packed: bool
    is_uniform_plain8: bool
    rot_in: int
    rot_out: int
    unique_packed_codes: tuple[FitqCodeSpec, ...]
    has_plain8: bool
    # Per global expert code_id: 0..14 for packed, -1 for plain8.
    expert_code_ids: tuple[int, ...]
    # Canonical unit per packed code_id (per-expert deltas folded into s_row).
    unit_by_code: dict[int, float]
    uniform_spec: FitqCodeSpec | None
    uniform_unit: float
    sign_in_names: tuple[str | None, ...]
    shared_sign_in: bool


def _analyze_expert_group(recs: list[FitqTensorRecord], label: str) -> _ExpertGroupSpec:
    if not recs:
        raise FitqManifestError(f"{label}: empty expert record list")

    bad_kinds = sorted({r.kind for r in recs if r.kind not in ("packed", "plain8")})
    if bad_kinds:
        raise FitqManifestError(
            f"{label}: FitqMoEMethod supports 'packed' and 'plain8' experts only; found {bad_kinds}"
        )

    rot_ins = {r.rot_in for r in recs}
    rot_outs = {r.rot_out for r in recs}
    if len(rot_ins) != 1 or len(rot_outs) != 1:
        raise FitqManifestError(
            f"{label}: experts must share (rot_in, rot_out); "
            f"got rot_ins={sorted(rot_ins)}, rot_outs={sorted(rot_outs)}"
        )

    rot_in = recs[0].rot_in
    rot_out = recs[0].rot_out

    expert_code_ids: list[int] = []
    seen_specs: dict[int, FitqCodeSpec] = {}
    unit_by_code: dict[int, float] = {}
    has_plain8 = False

    for r in recs:
        if r.kind == "packed":
            if r.code is None or r.unit is None:
                raise FitqManifestError(
                    f"{label}: packed record {r.name!r} missing code or unit"
                )
            spec = CODE_SPECS[r.code]
            cid = spec.code_id
            expert_code_ids.append(cid)
            if cid not in seen_specs:
                seen_specs[cid] = spec
                unit_by_code[cid] = float(r.unit)
        else:  # plain8
            has_plain8 = True
            expert_code_ids.append(-1)

    unique_packed_codes = tuple(seen_specs[cid] for cid in sorted(seen_specs))
    is_uniform_packed = (not has_plain8) and (len(unique_packed_codes) == 1)
    is_uniform_plain8 = has_plain8 and (len(unique_packed_codes) == 0)
    uniform_spec = unique_packed_codes[0] if is_uniform_packed else None
    uniform_unit = unit_by_code[uniform_spec.code_id] if uniform_spec is not None else 1.0
    sign_in_names = tuple(r.sign_in for r in recs)
    shared_sign_in = len(set(sign_in_names)) == 1

    return _ExpertGroupSpec(
        label=label,
        is_uniform_packed=is_uniform_packed,
        is_uniform_plain8=is_uniform_plain8,
        rot_in=rot_in,
        rot_out=rot_out,
        unique_packed_codes=unique_packed_codes,
        has_plain8=has_plain8,
        expert_code_ids=tuple(expert_code_ids),
        unit_by_code=unit_by_code,
        uniform_spec=uniform_spec,
        uniform_unit=uniform_unit,
        sign_in_names=sign_in_names,
        shared_sign_in=shared_sign_in,
    )


def _extract_part_kind(weight_name: str) -> str:
    for part in ("streams", "s_row", "out_signs", "q"):
        if (
            weight_name == part
            or weight_name.endswith(f".{part}")
            or weight_name.endswith(f"_{part}")
        ):
            return part
    raise FitqManifestError(f"Unexpected FITQ MoE weight name: {weight_name!r}")


def _can_use_fused_prep_16(
    *,
    w13_split: bool,
    w13_rot_in: int,
    w13_a8_block: int,
    hidden_size: int,
    block_size: int,
    routed_slots: int,
    num_local_experts: int,
    w13_is_uniform_plain8: bool,
) -> bool:
    """Return True iff single-launch `moe_prep_rot_align_16` + Pigeonhole is eligible.

    All 8 conditions must hold simultaneously:
      1. W13 is fused (`not w13_split`)
      2. W13 input rotation is block-128 (`w13_rot_in == 128`, A8 path active)
      3. W13 A8 quantization block size is 128 (`w13_a8_block == 128`)
      4. `hidden_size > 0` and `(hidden_size % 128) == 0`
      5. Aligned MoE `block_size == 16`
      6. `0 < routed_slots <= 512` (1-CTA shared-memory classify cap)
      7. `1 <= num_local_experts <= 512` (1-CTA shared-memory histogram cap)
      8. W13 is not uniform plain8 (`not w13_is_uniform_plain8`)
    """
    return (
        not w13_split
        and w13_rot_in == 128
        and w13_a8_block == 128
        and hidden_size > 0
        and (hidden_size % 128) == 0
        and block_size == 16
        and 0 < routed_slots <= 512
        and 1 <= num_local_experts <= 512
        and not w13_is_uniform_plain8
    )


class FitqMoEMethod(FusedMoEMethodBase):
    """FITQ 2.0 grouped MoE method (M1 uniform + M2 mixed codes/plain8, CUDA Graph safe)."""

    def __init__(
        self,
        quant_config: FitqConfig,
        moe: FusedMoEConfig,
        *,
        gate_recs: list[FitqTensorRecord],
        up_recs: list[FitqTensorRecord],
        down_recs: list[FitqTensorRecord],
        prefix: str,
    ) -> None:
        super().__init__(moe)
        self.quant_config = quant_config
        self.prefix = prefix
        self.gate_recs = gate_recs
        self.up_recs = up_recs
        self.down_recs = down_recs

        # Determine whether gate (w1) and up (w3) can be fused into a single w13 group.
        if up_recs:
            if len(up_recs) != len(gate_recs):
                raise FitqManifestError(
                    f"{prefix}: gate_recs ({len(gate_recs)}) != up_recs ({len(up_recs)})"
                )
            can_fuse_w13 = all(
                g.kind == u.kind
                and g.code == u.code
                and g.rot_in == u.rot_in
                and g.rot_out == u.rot_out
                and g.sign_in == u.sign_in
                for g, u in zip(gate_recs, up_recs)
            )
        else:
            can_fuse_w13 = True

        self.w13_split = not can_fuse_w13
        if not self.w13_split:
            self.w13_group: _ExpertGroupSpec | None = _analyze_expert_group(
                gate_recs, f"{prefix}.w13"
            )
            self.w1_group: _ExpertGroupSpec | None = None
            self.w3_group: _ExpertGroupSpec | None = None
            if self.w13_group.rot_in > 1 and not self.w13_group.shared_sign_in:
                raise FitqManifestError(
                    f"{prefix}.w13: all routed experts must share a single sign_in vector"
                )
            self.w13_rot_in = self.w13_group.rot_in
            self.w13_rot_out = self.w13_group.rot_out
            self.w13_sign_in_name = self.w13_group.sign_in_names[0]
        else:
            self.w13_group = None
            self.w1_group = _analyze_expert_group(gate_recs, f"{prefix}.w1")
            self.w3_group = _analyze_expert_group(up_recs, f"{prefix}.w3")
            if self.w1_group.rot_in > 1 and not self.w1_group.shared_sign_in:
                raise FitqManifestError(
                    f"{prefix}.w1: all routed experts must share a single sign_in vector"
                )
            if self.w3_group.rot_in > 1 and not self.w3_group.shared_sign_in:
                raise FitqManifestError(
                    f"{prefix}.w3: all routed experts must share a single sign_in vector"
                )
            self.w13_rot_in = max(self.w1_group.rot_in, self.w3_group.rot_in)
            self.w13_rot_out = max(self.w1_group.rot_out, self.w3_group.rot_out)
            self.w13_sign_in_name = self.w1_group.sign_in_names[0]

        self.w2_group = _analyze_expert_group(down_recs, f"{prefix}.w2")
        self.w2_rot_in = self.w2_group.rot_in
        self.w2_rot_out = self.w2_group.rot_out
        self.w2_sign_names = self.w2_group.sign_in_names
        self.w2_shared_sign = self.w2_group.shared_sign_in
        self.w2_sign_in_name = self.w2_group.sign_in_names[0]

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return FusedMoEQuantConfig.make(
            gemm1_alpha=getattr(layer, "swiglu_alpha", None),
            gemm1_beta=getattr(layer, "swiglu_beta", None),
            gemm1_clamp_limit=getattr(layer, "swiglu_limit", None),
        )

    def _allocate_group_weights(
        self,
        layer: RoutedExperts,
        tag: str,
        group: _ExpertGroupSpec,
        num_local_experts: int,
        local_to_global: list[int],
        k_dim: int,
        n_dim: int,
        loader,
        extra_weight_attrs: dict,
        *,
        attach_loader: bool,
    ) -> None:
        param_attrs = (
            {**extra_weight_attrs, "weight_loader": loader} if attach_loader else {}
        )

        if group.is_uniform_packed:
            assert group.uniform_spec is not None
            streams = Parameter(
                torch.empty(
                    num_local_experts,
                    k_dim // 16,
                    n_dim // 16,
                    group.uniform_spec.W,
                    dtype=torch.uint32,
                ),
                requires_grad=False,
            )
            if param_attrs:
                set_weight_attrs(streams, param_attrs)
            layer.register_parameter(f"{tag}_streams", streams)
        elif group.is_uniform_plain8:
            q_u8 = Parameter(
                torch.empty(num_local_experts, n_dim, k_dim, dtype=torch.uint8),
                requires_grad=False,
            )
            if param_attrs:
                set_weight_attrs(q_u8, param_attrs)
            layer.register_parameter(f"{tag}_q", q_u8)
        else:
            # M2 mixed tight flat buffers for local experts on this rank.
            local_code_ids: list[int] = []
            local_stream_offsets: list[int] = []
            local_q_offsets: list[int] = []
            local_packed_cids: set[int] = set()
            local_has_plain8 = False
            total_u32 = 0
            total_u8 = 0
            k_tiles = k_dim // 16
            n_tiles = n_dim // 16

            for local_e in range(num_local_experts):
                g_e = local_to_global[local_e]
                cid = group.expert_code_ids[g_e]
                local_code_ids.append(cid)
                if cid >= 0:
                    spec = CODE_ID_TO_SPEC[cid]
                    local_packed_cids.add(cid)
                    local_stream_offsets.append(total_u32)
                    total_u32 += k_tiles * n_tiles * spec.W
                    local_q_offsets.append(0)
                else:
                    local_has_plain8 = True
                    local_stream_offsets.append(0)
                    local_q_offsets.append(total_u8)
                    total_u8 += n_dim * k_dim

            layer.register_buffer(
                f"_fitq_{tag}_code_ids",
                torch.tensor(local_code_ids, dtype=torch.int32),
                persistent=False,
            )
            local_packed_specs = tuple(
                spec
                for spec in group.unique_packed_codes
                if spec.code_id in local_packed_cids
            )
            local_code_mask = 0
            for spec in local_packed_specs:
                local_code_mask |= 1 << spec.code_id
            local_code_units = [float(group.unit_by_code.get(cid, 1.0)) for cid in range(15)]

            setattr(layer, f"_fitq_{tag}_code_ids_py", local_code_ids)
            setattr(layer, f"_fitq_{tag}_local_packed_codes", local_packed_specs)
            setattr(layer, f"_fitq_{tag}_code_mask", local_code_mask)
            setattr(layer, f"_fitq_{tag}_code_units", local_code_units)
            setattr(layer, f"_fitq_{tag}_local_has_plain8", local_has_plain8)

            if group.unique_packed_codes:
                streams_flat = Parameter(
                    torch.empty(total_u32, dtype=torch.uint32),
                    requires_grad=False,
                )
                if param_attrs:
                    set_weight_attrs(streams_flat, param_attrs)
                layer.register_parameter(f"{tag}_streams", streams_flat)
                layer.register_buffer(
                    f"_fitq_{tag}_stream_offsets",
                    torch.tensor(local_stream_offsets, dtype=torch.int64),
                    persistent=False,
                )
                setattr(layer, f"_fitq_{tag}_stream_offsets_py", local_stream_offsets)

            if group.has_plain8:
                q_flat = Parameter(
                    torch.empty(total_u8, dtype=torch.uint8),
                    requires_grad=False,
                )
                if param_attrs:
                    set_weight_attrs(q_flat, param_attrs)
                layer.register_parameter(f"{tag}_q", q_flat)
                layer.register_buffer(
                    f"_fitq_{tag}_q_offsets",
                    torch.tensor(local_q_offsets, dtype=torch.int64),
                    persistent=False,
                )
                setattr(layer, f"_fitq_{tag}_q_offsets_py", local_q_offsets)

        s_row = Parameter(
            torch.empty(num_local_experts, n_dim, dtype=torch.float32),
            requires_grad=False,
        )
        if param_attrs:
            set_weight_attrs(s_row, param_attrs)
        layer.register_parameter(f"{tag}_s_row", s_row)

        if group.rot_out > 1:
            out_signs = Parameter(
                torch.empty(num_local_experts, (n_dim + 31) // 32, dtype=torch.uint32),
                requires_grad=False,
            )
            if param_attrs:
                set_weight_attrs(out_signs, param_attrs)
            layer.register_parameter(f"{tag}_out_signs", out_signs)

    def create_weights(
        self,
        layer: RoutedExperts,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        del params_dtype
        is_gated = self.moe.is_act_and_mul
        w13_n = (2 if is_gated else 1) * intermediate_size_per_partition
        inter_part = intermediate_size_per_partition

        if (hidden_size % 16) != 0 or (inter_part % 16) != 0:
            raise FitqManifestError(
                f"{self.prefix}: MoE dims ({hidden_size}, {inter_part}) must be multiples of 16"
            )

        # Validate rotation and u32 sign-word divisibility invariants explicitly.
        w13_groups = (
            [self.w1_group, self.w3_group] if self.w13_split else [self.w13_group]
        )
        for grp in w13_groups:
            assert grp is not None
            if grp.rot_in > 1 and (hidden_size % grp.rot_in) != 0:
                raise FitqManifestError(
                    f"{grp.label}: hidden_size={hidden_size} not divisible by rot_in={grp.rot_in}"
                )
            if grp.rot_out > 1:
                if (inter_part % grp.rot_out) != 0:
                    raise FitqManifestError(
                        f"{grp.label}: inter_part={inter_part} not divisible by rot_out={grp.rot_out}"
                    )
                if (inter_part % 32) != 0:
                    raise FitqManifestError(
                        f"{grp.label}: rot_out={grp.rot_out} requires inter_part={inter_part} "
                        "to be a multiple of 32 for out_signs"
                    )

        if self.w2_group.rot_in > 1:
            if (inter_part % self.w2_group.rot_in) != 0:
                raise FitqManifestError(
                    f"{self.w2_group.label}: inter_part={inter_part} not divisible by "
                    f"rot_in={self.w2_group.rot_in}"
                )
            if self.moe.tp_size > 1 and (inter_part % 32) != 0:
                raise FitqManifestError(
                    f"{self.w2_group.label}: TP={self.moe.tp_size} requires inter_part={inter_part} "
                    "to be a multiple of 32 for sign_in sharding"
                )
        if self.w2_group.rot_out > 1 and (hidden_size % self.w2_group.rot_out) != 0:
            raise FitqManifestError(
                f"{self.w2_group.label}: hidden_size={hidden_size} not divisible by "
                f"rot_out={self.w2_group.rot_out}"
            )

        man = self.quant_config.manifest
        assert man is not None
        a8_w13 = man.resolve_a8_block_size(hidden_size)
        a8_w2 = man.resolve_a8_block_size(inter_part)
        layer._fitq_w13_a8_block = 0 if a8_w13 is None else int(a8_w13)
        layer._fitq_w2_a8_block = 0 if a8_w2 is None else int(a8_w2)
        layer._fitq_hidden_size = hidden_size
        layer._fitq_inter_part = inter_part
        layer._fitq_w13_n = w13_n
        layer._fitq_num_local_experts = num_experts

        # Build local_e -> global_e table once at init time (zero forward host sync).
        local_to_global = [-1] * num_experts
        for g_e in range(layer.global_num_experts):
            local_e = layer._map_global_expert_id_to_local_expert_id(g_e)
            if local_e >= 0:
                local_to_global[local_e] = g_e
        if any(g < 0 for g in local_to_global):
            raise FitqManifestError(
                f"{self.prefix}: incomplete local->global expert map for {num_experts} local experts"
            )
        layer._fitq_local_to_global = local_to_global

        loader = self._make_moe_weight_loader(layer)

        # W13 (or split W1 + W3 with W13 proxy dispatchers for vLLM's expert_params_mapping).
        if not self.w13_split:
            assert self.w13_group is not None
            self._allocate_group_weights(
                layer,
                "w13",
                self.w13_group,
                num_experts,
                local_to_global,
                hidden_size,
                w13_n,
                loader,
                extra_weight_attrs,
                attach_loader=True,
            )
        else:
            assert self.w1_group is not None and self.w3_group is not None
            self._allocate_group_weights(
                layer,
                "w1",
                self.w1_group,
                num_experts,
                local_to_global,
                hidden_size,
                inter_part,
                loader,
                extra_weight_attrs,
                attach_loader=False,
            )
            self._allocate_group_weights(
                layer,
                "w3",
                self.w3_group,
                num_experts,
                local_to_global,
                hidden_size,
                inter_part,
                loader,
                extra_weight_attrs,
                attach_loader=False,
            )
            proxy_attrs = {**extra_weight_attrs, "weight_loader": loader}
            if self.w1_group.unique_packed_codes or self.w3_group.unique_packed_codes:
                p = Parameter(torch.empty(0, dtype=torch.uint32), requires_grad=False)
                set_weight_attrs(p, proxy_attrs)
                layer.register_parameter("w13_streams", p)
            if self.w1_group.has_plain8 or self.w3_group.has_plain8:
                p = Parameter(torch.empty(0, dtype=torch.uint8), requires_grad=False)
                set_weight_attrs(p, proxy_attrs)
                layer.register_parameter("w13_q", p)
            p_sr = Parameter(torch.empty(0, dtype=torch.float32), requires_grad=False)
            set_weight_attrs(p_sr, proxy_attrs)
            layer.register_parameter("w13_s_row", p_sr)
            if self.w1_group.rot_out > 1 or self.w3_group.rot_out > 1:
                p_os = Parameter(torch.empty(0, dtype=torch.uint32), requires_grad=False)
                set_weight_attrs(p_os, proxy_attrs)
                layer.register_parameter("w13_out_signs", p_os)

        # W2 (down, row-parallel along K = inter_part).
        self._allocate_group_weights(
            layer,
            "w2",
            self.w2_group,
            num_experts,
            local_to_global,
            inter_part,
            hidden_size,
            loader,
            extra_weight_attrs,
            attach_loader=True,
        )

    def _make_moe_weight_loader(self, layer: RoutedExperts):
        def _loader(
            param: Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int,
            return_success: bool = False,
        ) -> bool:
            del param
            local_e = layer._map_global_expert_id_to_local_expert_id(expert_id)
            if local_e == -1:
                return False

            tp_rank = self.moe.tp_rank
            tp_size = self.moe.tp_size
            inter_part = layer._fitq_inter_part
            hidden_size = layer._fitq_hidden_size
            w13_n = layer._fitq_w13_n
            part_kind = _extract_part_kind(weight_name)

            if shard_id in ("w1", "w3"):
                if self.w13_split:
                    tag = shard_id
                    group = self.w1_group if shard_id == "w1" else self.w3_group
                    is_second_half = False
                    n_dim = inter_part
                else:
                    tag = "w13"
                    group = self.w13_group
                    is_second_half = shard_id == "w3"
                    n_dim = w13_n
                assert group is not None

                if part_kind == "streams":
                    target: Parameter = getattr(layer, f"{tag}_streams")
                    shard_nt = inter_part // 16
                    w = (
                        loaded_weight.narrow(1, tp_rank * shard_nt, shard_nt)
                        if tp_size > 1
                        else loaded_weight
                    )
                    dst_off = shard_nt if is_second_half else 0
                    if group.is_uniform_packed:
                        target.data[local_e, :, dst_off : dst_off + shard_nt, :].copy_(w)
                    else:
                        cid = getattr(layer, f"_fitq_{tag}_code_ids_py")[local_e]
                        if cid < 0:
                            raise FitqManifestError(
                                f"{group.label}: expert {expert_id} is plain8, unexpected streams weight"
                            )
                        spec = CODE_ID_TO_SPEC[cid]
                        off = getattr(layer, f"_fitq_{tag}_stream_offsets_py")[local_e]
                        sz = (hidden_size // 16) * (n_dim // 16) * spec.W
                        dst = target.data[off : off + sz].view(
                            hidden_size // 16, n_dim // 16, spec.W
                        )
                        dst[:, dst_off : dst_off + shard_nt, :].copy_(w)
                elif part_kind == "q":
                    target = getattr(layer, f"{tag}_q")
                    w = (
                        loaded_weight.narrow(0, tp_rank * inter_part, inter_part)
                        if tp_size > 1
                        else loaded_weight
                    )
                    dst_off = inter_part if is_second_half else 0
                    if group.is_uniform_plain8:
                        target.data[local_e, dst_off : dst_off + inter_part, :].copy_(w)
                    else:
                        cid = getattr(layer, f"_fitq_{tag}_code_ids_py")[local_e]
                        if cid != -1:
                            raise FitqManifestError(
                                f"{group.label}: expert {expert_id} is packed, unexpected q weight"
                            )
                        off = getattr(layer, f"_fitq_{tag}_q_offsets_py")[local_e]
                        sz = n_dim * hidden_size
                        dst = target.data[off : off + sz].view(n_dim, hidden_size)
                        dst[dst_off : dst_off + inter_part, :].copy_(w)
                elif part_kind == "s_row":
                    target = getattr(layer, f"{tag}_s_row")
                    w = (
                        loaded_weight.narrow(0, tp_rank * inter_part, inter_part)
                        if tp_size > 1
                        else loaded_weight
                    )
                    dst_off = inter_part if is_second_half else 0
                    target.data[local_e, dst_off : dst_off + inter_part].copy_(w)
                elif part_kind == "out_signs":
                    target = getattr(layer, f"{tag}_out_signs")
                    words = inter_part // 32
                    w = (
                        loaded_weight.narrow(0, tp_rank * words, words)
                        if tp_size > 1
                        else loaded_weight
                    )
                    dst_off = words if is_second_half else 0
                    target.data[local_e, dst_off : dst_off + words].copy_(w)
                else:
                    raise FitqManifestError(f"Unexpected FITQ w13 weight: {weight_name}")

            elif shard_id == "w2":
                group = self.w2_group
                if part_kind == "streams":
                    target = layer.w2_streams
                    shard_kt = inter_part // 16
                    w = (
                        loaded_weight.narrow(0, tp_rank * shard_kt, shard_kt)
                        if tp_size > 1
                        else loaded_weight
                    )
                    if group.is_uniform_packed:
                        target.data[local_e].copy_(w)
                    else:
                        cid = layer._fitq_w2_code_ids_py[local_e]
                        if cid < 0:
                            raise FitqManifestError(
                                f"{group.label}: expert {expert_id} is plain8, unexpected streams weight"
                            )
                        spec = CODE_ID_TO_SPEC[cid]
                        off = layer._fitq_w2_stream_offsets_py[local_e]
                        sz = (inter_part // 16) * (hidden_size // 16) * spec.W
                        dst = target.data[off : off + sz].view(
                            inter_part // 16, hidden_size // 16, spec.W
                        )
                        dst.copy_(w)
                elif part_kind == "q":
                    target = layer.w2_q
                    w = (
                        loaded_weight.narrow(1, tp_rank * inter_part, inter_part)
                        if tp_size > 1
                        else loaded_weight
                    )
                    if group.is_uniform_plain8:
                        target.data[local_e].copy_(w)
                    else:
                        cid = layer._fitq_w2_code_ids_py[local_e]
                        if cid != -1:
                            raise FitqManifestError(
                                f"{group.label}: expert {expert_id} is packed, unexpected q weight"
                            )
                        off = layer._fitq_w2_q_offsets_py[local_e]
                        sz = hidden_size * inter_part
                        dst = target.data[off : off + sz].view(hidden_size, inter_part)
                        dst.copy_(w)
                elif part_kind == "s_row":
                    layer.w2_s_row.data[local_e].copy_(loaded_weight)
                elif part_kind == "out_signs":
                    layer.w2_out_signs.data[local_e].copy_(loaded_weight)
                else:
                    raise FitqManifestError(f"Unexpected FITQ w2 weight: {weight_name}")
            else:
                raise FitqManifestError(
                    f"Unknown MoE shard_id={shard_id!r} for {weight_name}"
                )

            return True if return_success else None  # type: ignore[return-value]

        return _loader

    def _fold_group_units(
        self,
        s_row: torch.Tensor,
        recs: list[FitqTensorRecord],
        group: _ExpertGroupSpec,
        layer: RoutedExperts,
        col_offset: int,
        col_width: int,
    ) -> None:
        num_local = s_row.shape[0]
        if num_local == 0:
            return

        local_to_global = getattr(layer, "_fitq_local_to_global", None)
        factors = [1.0] * num_local
        has_diff = False

        if local_to_global is not None:
            for local_e, g_e in enumerate(local_to_global):
                rec = recs[g_e]
                if rec.kind != "packed":
                    continue
                assert rec.code is not None and rec.unit is not None
                cid = CODE_SPECS[rec.code].code_id
                canon_unit = group.unit_by_code[cid]
                rec_unit = float(rec.unit)
                if rec_unit != canon_unit:
                    factors[local_e] = rec_unit / canon_unit
                    has_diff = True
        else:
            for g_e, rec in enumerate(recs):
                if rec.kind != "packed":
                    continue
                local_e = layer._map_global_expert_id_to_local_expert_id(g_e)
                if local_e == -1:
                    continue
                assert rec.code is not None and rec.unit is not None
                cid = CODE_SPECS[rec.code].code_id
                canon_unit = group.unit_by_code[cid]
                rec_unit = float(rec.unit)
                if rec_unit != canon_unit:
                    factors[local_e] = rec_unit / canon_unit
                    has_diff = True

        if has_diff:
            scale = torch.tensor(
                factors, dtype=s_row.dtype, device=s_row.device
            ).unsqueeze(1)
            s_row.data[:, col_offset : col_offset + col_width].mul_(scale)

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        device = layer.w2_s_row.device
        inter_part = layer._fitq_inter_part
        hidden_size = layer._fitq_hidden_size

        # Ensure mixed-mode index/offset buffers live on the same device as weights.
        for tag in ("w13", "w1", "w3", "w2"):
            for suffix in ("code_ids", "stream_offsets", "q_offsets"):
                buf_name = f"_fitq_{tag}_{suffix}"
                buf = getattr(layer, buf_name, None)
                if isinstance(buf, torch.Tensor) and buf.device != device:
                    layer.register_buffer(
                        buf_name, buf.to(device=device, non_blocking=True), persistent=False
                    )

        # Fold any per-expert unit differences into s_row per code_id.
        if not self.w13_split:
            assert self.w13_group is not None
            if self.up_recs and all(
                g is u for g, u in zip(self.gate_recs, self.up_recs)
            ):
                self._fold_group_units(
                    layer.w13_s_row,
                    self.gate_recs,
                    self.w13_group,
                    layer,
                    0,
                    2 * inter_part,
                )
            else:
                self._fold_group_units(
                    layer.w13_s_row, self.gate_recs, self.w13_group, layer, 0, inter_part
                )
                if self.up_recs:
                    self._fold_group_units(
                        layer.w13_s_row,
                        self.up_recs,
                        self.w13_group,
                        layer,
                        inter_part,
                        inter_part,
                    )
        else:
            assert self.w1_group is not None and self.w3_group is not None
            self._fold_group_units(
                layer.w1_s_row, self.gate_recs, self.w1_group, layer, 0, inter_part
            )
            self._fold_group_units(
                layer.w3_s_row, self.up_recs, self.w3_group, layer, 0, inter_part
            )

        self._fold_group_units(
            layer.w2_s_row, self.down_recs, self.w2_group, layer, 0, hidden_size
        )

        # Load W13 (or W1/W3) sign_in vector(s).
        if not self.w13_split:
            assert self.w13_group is not None
            if self.w13_group.rot_in > 1:
                sign_name = self.w13_group.sign_in_names[0]
                assert sign_name is not None
                sign_w13 = self.quant_config.load_sign_tensor(sign_name, device)
                layer.register_buffer("fitq_w13_sign_in", sign_w13, persistent=False)
            else:
                layer.fitq_w13_sign_in = None
        else:
            assert self.w1_group is not None and self.w3_group is not None
            for tag, grp in (("w1", self.w1_group), ("w3", self.w3_group)):
                if grp.rot_in > 1:
                    sign_name = grp.sign_in_names[0]
                    assert sign_name is not None
                    sign_t = self.quant_config.load_sign_tensor(sign_name, device)
                    layer.register_buffer(f"fitq_{tag}_sign_in", sign_t, persistent=False)
                else:
                    setattr(layer, f"fitq_{tag}_sign_in", None)

        # Load W2 sign_in vector (shared 1D or per-expert 2D [E_local, ceil(inter_part/32)]).
        if self.w2_group.rot_in > 1:
            if self.moe.tp_size > 1 and (inter_part % 32) != 0:
                raise FitqManifestError(
                    f"{self.w2_group.label}: TP={self.moe.tp_size} requires inter_part={inter_part} "
                    "to be a multiple of 32 for sign_in sharding"
                )
            words = inter_part // 32
            tp_rank = self.moe.tp_rank

            if self.w2_shared_sign:
                assert self.w2_sign_in_name is not None
                sign_full = self.quant_config.load_sign_tensor(self.w2_sign_in_name, device)
                if self.moe.tp_size > 1:
                    sign_w2 = sign_full[tp_rank * words : (tp_rank + 1) * words].contiguous()
                else:
                    sign_w2 = sign_full
                layer.register_buffer("fitq_w2_sign_in", sign_w2, persistent=False)
                layer.fitq_w2_sign_in_per_expert = None
            else:
                num_local = layer._fitq_num_local_experts
                local_to_global = getattr(layer, "_fitq_local_to_global", None)
                local_signs_cpu: list[torch.Tensor | None] = [None] * num_local
                start_w = tp_rank * words
                end_w = start_w + words
                if local_to_global is not None:
                    for local_e, g_e in enumerate(local_to_global):
                        sign_name = self.w2_sign_names[g_e]
                        if sign_name is None:
                            continue
                        sign_full_cpu = self.quant_config.load_sign_tensor_cpu(sign_name)
                        local_signs_cpu[local_e] = (
                            sign_full_cpu[start_w:end_w]
                            if self.moe.tp_size > 1
                            else sign_full_cpu
                        )
                else:
                    for g_e, sign_name in enumerate(self.w2_sign_names):
                        local_e = layer._map_global_expert_id_to_local_expert_id(g_e)
                        if local_e == -1 or sign_name is None:
                            continue
                        sign_full_cpu = self.quant_config.load_sign_tensor_cpu(sign_name)
                        local_signs_cpu[local_e] = (
                            sign_full_cpu[start_w:end_w]
                            if self.moe.tp_size > 1
                            else sign_full_cpu
                        )
                if any(s is None for s in local_signs_cpu):
                    raise FitqManifestError(
                        f"{self.w2_group.label}: missing per-expert w2 sign_in for local experts"
                    )
                stacked_cpu = torch.stack(local_signs_cpu, dim=0).contiguous()  # type: ignore[arg-type]
                stacked = stacked_cpu.to(device=device, non_blocking=True)
                layer.register_buffer(
                    "fitq_w2_sign_in_per_expert", stacked, persistent=False
                )
                layer.fitq_w2_sign_in = None
        else:
            layer.fitq_w2_sign_in = None
            layer.fitq_w2_sign_in_per_expert = None

    def _run_expert_group(
        self,
        layer: RoutedExperts,
        group: _ExpertGroupSpec,
        tag: str,
        x_in: torch.Tensor,
        a8_cached: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        sorted_token_ids: torch.Tensor,
        expert_ids: torch.Tensor,
        num_tokens_post_padded: torch.Tensor,
        topk_weights_flat: torch.Tensor | None,
        M: int,
        top_k: int,
        a_row_div: int,
        block_size: int,
        a8_block: int,
        n_dim: int,
        out_dtype: torch.dtype,
        zero_init_for_ep: bool,
        bf16_rot_out: bool = False,
        sparse_bids: torch.Tensor | None = None,
        dense_bids: torch.Tensor | None = None,
        bucket_counts: torch.Tensor | None = None,
        unique_experts_per_token: bool = False,
    ) -> tuple[torch.Tensor, bool]:
        """Run one MoE projection group; returns `(out, may_have_uninit_ep_slots)`."""
        gemm_dtype = (
            torch.bfloat16
            if (group.rot_out == 128 and bf16_rot_out and out_dtype == torch.bfloat16)
            else (torch.float32 if group.rot_out > 1 else out_dtype)
        )
        s_row = getattr(layer, f"{tag}_s_row")

        if group.rot_in > 1:
            assert a8_cached is not None
            a_i8, scale, s_tok = a8_cached
            if group.is_uniform_packed:
                assert group.uniform_spec is not None
                streams = getattr(layer, f"{tag}_streams")
                out = ops.moe_packed_gemm(
                    a_i8,
                    scale,
                    s_tok,
                    streams,
                    s_row,
                    sorted_token_ids,
                    expert_ids,
                    num_tokens_post_padded,
                    topk_weights_flat,
                    M,
                    top_k,
                    a_row_div,
                    block_size,
                    group.uniform_spec.code_id,
                    group.uniform_unit,
                    a8_block,
                    gemm_dtype,
                    sparse_bids=sparse_bids,
                    dense_bids=dense_bids,
                    bucket_counts=bucket_counts,
                    unique_experts_per_token=unique_experts_per_token,
                )
                return out, zero_init_for_ep

            alloc = torch.zeros if zero_init_for_ep else torch.empty
            out = alloc((M * top_k, n_dim), device=x_in.device, dtype=gemm_dtype)

            if group.is_uniform_plain8:
                q_u8 = getattr(layer, f"{tag}_q")
                ops.moe_plain8_gemm_into(
                    out,
                    a_i8,
                    scale,
                    q_u8,
                    None,
                    None,
                    s_row,
                    sorted_token_ids,
                    expert_ids,
                    num_tokens_post_padded,
                    topk_weights_flat,
                    M,
                    top_k,
                    a_row_div,
                    block_size,
                    a8_block,
                    sparse_bids=sparse_bids,
                    dense_bids=dense_bids,
                    bucket_counts=bucket_counts,
                    unique_experts_per_token=unique_experts_per_token,
                )
                return out, False

            # Mixed M2 mode (A8): single-launch fused multi-code GEMV (or C++ loop MMA) + optional plain8.
            expert_code_ids = getattr(layer, f"_fitq_{tag}_code_ids")
            code_mask = getattr(layer, f"_fitq_{tag}_code_mask")
            if code_mask:
                streams_flat = getattr(layer, f"{tag}_streams")
                stream_offsets = getattr(layer, f"_fitq_{tag}_stream_offsets")
                code_units = getattr(layer, f"_fitq_{tag}_code_units")
                ops.moe_packed_gemm_mixed_fused_into(
                    out,
                    a_i8,
                    scale,
                    s_tok,
                    streams_flat,
                    stream_offsets,
                    expert_code_ids,
                    s_row,
                    sorted_token_ids,
                    expert_ids,
                    num_tokens_post_padded,
                    topk_weights_flat,
                    M,
                    top_k,
                    a_row_div,
                    block_size,
                    code_mask,
                    code_units,
                    a8_block,
                    sparse_bids=sparse_bids,
                    dense_bids=dense_bids,
                    bucket_counts=bucket_counts,
                    unique_experts_per_token=unique_experts_per_token,
                )
            if getattr(layer, f"_fitq_{tag}_local_has_plain8"):
                q_flat = getattr(layer, f"{tag}_q")
                q_offsets = getattr(layer, f"_fitq_{tag}_q_offsets")
                ops.moe_plain8_gemm_into(
                    out,
                    a_i8,
                    scale,
                    q_flat,
                    q_offsets,
                    expert_code_ids,
                    s_row,
                    sorted_token_ids,
                    expert_ids,
                    num_tokens_post_padded,
                    topk_weights_flat,
                    M,
                    top_k,
                    a_row_div,
                    block_size,
                    a8_block,
                    sparse_bids=sparse_bids,
                    dense_bids=dense_bids,
                    bucket_counts=bucket_counts,
                    unique_experts_per_token=unique_experts_per_token,
                )
            return out, False

        # Strict FORMAT.md §4 unrotated A16 execution when rot_in == 1 (never calls rot_a8_quant).
        alloc = torch.zeros if zero_init_for_ep else torch.empty
        out = alloc((M * top_k, n_dim), device=x_in.device, dtype=gemm_dtype)

        if group.is_uniform_packed:
            assert group.uniform_spec is not None
            streams = getattr(layer, f"{tag}_streams")
            ops.moe_packed_a16_gemm_into(
                out,
                x_in,
                streams,
                None,
                None,
                s_row,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                topk_weights_flat,
                M,
                top_k,
                a_row_div,
                block_size,
                group.uniform_spec.code_id,
                group.uniform_unit,
            )
            return out, False

        if group.is_uniform_plain8:
            q_u8 = getattr(layer, f"{tag}_q")
            ops.moe_plain8_gemm_into(
                out,
                x_in,
                None,
                q_u8,
                None,
                None,
                s_row,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                topk_weights_flat,
                M,
                top_k,
                a_row_div,
                block_size,
                a8_block,
            )
            return out, False

        # Mixed M2 mode (A16): static loop over packed codes hosted on this rank + optional plain8.
        expert_code_ids = getattr(layer, f"_fitq_{tag}_code_ids")
        local_packed_codes = getattr(layer, f"_fitq_{tag}_local_packed_codes")
        if local_packed_codes:
            streams_flat = getattr(layer, f"{tag}_streams")
            stream_offsets = getattr(layer, f"_fitq_{tag}_stream_offsets")
            for spec in local_packed_codes:
                ops.moe_packed_a16_gemm_into(
                    out,
                    x_in,
                    streams_flat,
                    stream_offsets,
                    expert_code_ids,
                    s_row,
                    sorted_token_ids,
                    expert_ids,
                    num_tokens_post_padded,
                    topk_weights_flat,
                    M,
                    top_k,
                    a_row_div,
                    block_size,
                    spec.code_id,
                    group.unit_by_code[spec.code_id],
                )
        if getattr(layer, f"_fitq_{tag}_local_has_plain8"):
            q_flat = getattr(layer, f"{tag}_q")
            q_offsets = getattr(layer, f"_fitq_{tag}_q_offsets")
            ops.moe_plain8_gemm_into(
                out,
                x_in,
                None,
                q_flat,
                q_offsets,
                expert_code_ids,
                s_row,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                topk_weights_flat,
                M,
                top_k,
                a_row_div,
                block_size,
                a8_block,
            )
        return out, False

    def apply(
        self,
        layer: RoutedExperts,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: SharedExperts | None,
        shared_experts_input: torch.Tensor | None,
    ) -> torch.Tensor:
        M, hidden_size = x.shape
        top_k = topk_ids.shape[1]
        out_dtype = x.dtype
        inter_part = layer._fitq_inter_part
        has_ep = layer.expert_map is not None

        # Align routed token slots by expert without host synchronization (CUDA Graph safe).
        # 2-tier roofline dispatch (validated on sm_80 across E=128..384):
        #   slots <= 24*E : block_size=16 (concurrent sparse16 dp4a || mma16x32_split4/mma16x128 DAG)
        #   slots >  24*E : block_size=64 (8-warp mma64x128 V3.5 + mi_mask + BAND fusion + 64B BF16 epilogue)
        routed_slots = M * top_k
        block_size = 16 if routed_slots <= 24 * layer.global_num_experts else 64
        use_fused_prep = self.w13_group is not None and _can_use_fused_prep_16(
            w13_split=self.w13_split,
            w13_rot_in=self.w13_group.rot_in,
            w13_a8_block=layer._fitq_w13_a8_block,
            hidden_size=hidden_size,
            block_size=block_size,
            routed_slots=routed_slots,
            num_local_experts=layer._fitq_num_local_experts,
            w13_is_uniform_plain8=self.w13_group.is_uniform_plain8,
        )

        a8_w13_prefused: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        sparse_bids: torch.Tensor | None = None
        dense_bids: torch.Tensor | None = None
        bucket_counts: torch.Tensor | None = None
        if use_fused_prep:
            (
                a13_p,
                sc13_p,
                st13_p,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                sparse_bids,
                dense_bids,
                bucket_counts,
            ) = ops.moe_prep_rot_align_16(
                x,
                layer.fitq_w13_sign_in,
                topk_ids,
                layer.expert_map,
                layer.global_num_experts,
                layer._fitq_num_local_experts,
            )
            a8_w13_prefused = (a13_p, sc13_p, st13_p)
        else:
            sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
                topk_ids,
                block_size,
                layer.global_num_experts,
                expert_map=layer.expert_map,
            )

        # Compute flat_local_experts once when needed for EP masking, inv_rot_out, or per-expert w2 sign_in.
        need_flat_local = (
            has_ep
            or self.w13_rot_out > 1
            or self.w2_rot_out > 1
            or (self.w2_rot_in > 1 and not self.w2_shared_sign)
        )
        flat_local_experts: torch.Tensor | None = None
        local_mask_flat: torch.Tensor | None = None
        if need_flat_local:
            flat_e = topk_ids.reshape(-1).to(torch.int32)
            if layer.expert_map is not None:
                flat_local_experts = layer.expert_map[flat_e.long()].to(torch.int32)
                local_mask_flat = (flat_local_experts >= 0).unsqueeze(-1)
            else:
                flat_local_experts = flat_e

        qcfg = self.get_fused_moe_quant_config(layer)
        assert qcfg is not None
        act_cfg = ApplyMoEActivationConfig.from_configs(self.moe, qcfg)
        can_fuse_mid_silu = (
            not self.w13_split
            and self.moe.is_act_and_mul
            and self.w13_group is not None
            and self.w13_group.rot_out == 128
            and self.w2_group.rot_in == 128
            and layer._fitq_w2_a8_block == 128
            and (inter_part % 128) == 0
            and layer.activation == MoEActivation.SILU
            and (
                act_cfg.clamp_limit is None
                or isinstance(act_cfg.clamp_limit, (int, float))
            )
            and (
                (self.w2_shared_sign and layer.fitq_w2_sign_in is not None)
                or (
                    not self.w2_shared_sign
                    and layer.fitq_w2_sign_in_per_expert is not None
                )
            )
        )

        # ---- Stage 1 + W13 GEMM (gate_up, or split w1 + w3 fallback) ----
        a8_w2: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        act_out: torch.Tensor | None = None
        if not self.w13_split:
            assert self.w13_group is not None
            a8_w13: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = a8_w13_prefused
            if a8_w13 is None and self.w13_group.rot_in > 1:
                a13, sc13, st13, _ = ops.rot_a8_quant(
                    x,
                    layer.fitq_w13_sign_in,
                    self.w13_group.rot_in,
                    layer._fitq_w13_a8_block,
                )
                a8_w13 = (a13, sc13, st13)

            w13_out, may_have_uninit = self._run_expert_group(
                layer,
                self.w13_group,
                "w13",
                x,
                a8_w13,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                None,
                M,
                top_k,
                top_k,  # a_row = slot // top_k
                block_size,
                layer._fitq_w13_a8_block,
                layer._fitq_w13_n,
                out_dtype,
                has_ep,
                bf16_rot_out=can_fuse_mid_silu,
                sparse_bids=sparse_bids,
                dense_bids=dense_bids,
                bucket_counts=bucket_counts,
                unique_experts_per_token=False,
            )
            if can_fuse_mid_silu:
                assert flat_local_experts is not None
                w2_sign_t = (
                    layer.fitq_w2_sign_in
                    if self.w2_shared_sign
                    else layer.fitq_w2_sign_in_per_expert
                )
                assert w2_sign_t is not None
                clamp_val = (
                    0.0 if act_cfg.clamp_limit is None else float(act_cfg.clamp_limit)
                )
                a2, sc2, st2, _ = ops.moe_inv_rot_silu_rot_a8(
                    w13_out,
                    layer.w13_out_signs,
                    w2_sign_t,
                    flat_local_experts,
                    self.w2_shared_sign,
                    128,
                    128,
                    128,
                    clamp_val,
                    return_block_sum=False,
                )
                a8_w2 = (a2, sc2, st2)
            else:
                if self.w13_group.rot_out > 1:
                    assert flat_local_experts is not None
                    w13_out = ops.moe_inv_rot_out(
                        w13_out,
                        layer.w13_out_signs,
                        flat_local_experts,
                        self.w13_group.rot_out,
                        out_dtype,
                    )
                elif may_have_uninit:
                    assert local_mask_flat is not None
                    w13_out = torch.where(local_mask_flat, w13_out, 0)
        else:
            assert self.w1_group is not None and self.w3_group is not None
            a8_w1: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            a8_w3: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
            if self.w1_group.rot_in > 1:
                a1, sc1, st1, _ = ops.rot_a8_quant(
                    x,
                    layer.fitq_w1_sign_in,
                    self.w1_group.rot_in,
                    layer._fitq_w13_a8_block,
                )
                a8_w1 = (a1, sc1, st1)
            if self.w3_group.rot_in > 1:
                if (
                    a8_w1 is not None
                    and self.w3_group.rot_in == self.w1_group.rot_in
                    and self.w3_group.sign_in_names[0] == self.w1_group.sign_in_names[0]
                ):
                    a8_w3 = a8_w1
                else:
                    a3, sc3, st3, _ = ops.rot_a8_quant(
                        x,
                        layer.fitq_w3_sign_in,
                        self.w3_group.rot_in,
                        layer._fitq_w13_a8_block,
                    )
                    a8_w3 = (a3, sc3, st3)

            w1_out, w1_uninit = self._run_expert_group(
                layer,
                self.w1_group,
                "w1",
                x,
                a8_w1,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                None,
                M,
                top_k,
                top_k,
                block_size,
                layer._fitq_w13_a8_block,
                inter_part,
                out_dtype,
                has_ep,
            )
            if self.w1_group.rot_out > 1:
                assert flat_local_experts is not None
                w1_out = ops.moe_inv_rot_out(
                    w1_out,
                    layer.w1_out_signs,
                    flat_local_experts,
                    self.w1_group.rot_out,
                    out_dtype,
                )
            elif w1_uninit:
                assert local_mask_flat is not None
                w1_out = torch.where(local_mask_flat, w1_out, 0)

            w3_out, w3_uninit = self._run_expert_group(
                layer,
                self.w3_group,
                "w3",
                x,
                a8_w3,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                None,
                M,
                top_k,
                top_k,
                block_size,
                layer._fitq_w13_a8_block,
                inter_part,
                out_dtype,
                has_ep,
            )
            if self.w3_group.rot_out > 1:
                assert flat_local_experts is not None
                w3_out = ops.moe_inv_rot_out(
                    w3_out,
                    layer.w3_out_signs,
                    flat_local_experts,
                    self.w3_group.rot_out,
                    out_dtype,
                )
            elif w3_uninit:
                assert local_mask_flat is not None
                w3_out = torch.where(local_mask_flat, w3_out, 0)

            w13_out = torch.cat([w1_out, w3_out], dim=1)

        # ---- Activation + W2 Stage 1 (when not already fused above) ----
        if a8_w2 is None:
            act_out = torch.empty(
                (M * top_k, inter_part), device=x.device, dtype=out_dtype
            )
            act_out = apply_moe_activation(
                layer.activation,
                act_out,
                w13_out,
                activation_config=act_cfg,
                topk_ids=topk_ids,
                expert_map=layer.expert_map,
            )
            if self.w2_group.rot_in > 1:
                if self.w2_shared_sign:
                    a2, sc2, st2, _ = ops.rot_a8_quant(
                        act_out,
                        layer.fitq_w2_sign_in,
                        self.w2_group.rot_in,
                        layer._fitq_w2_a8_block,
                    )
                else:
                    assert flat_local_experts is not None
                    a2, sc2, st2, _ = ops.moe_rot_a8_quant(
                        act_out,
                        layer.fitq_w2_sign_in_per_expert,
                        flat_local_experts,
                        self.w2_group.rot_in,
                        layer._fitq_w2_a8_block,
                    )
                a8_w2 = (a2, sc2, st2)

        can_fuse_w2_combine = (
            self.w2_group.rot_out == 128 and (hidden_size % 128) == 0
        )
        w2_weights = None if self.w2_group.rot_out > 1 else topk_weights.reshape(-1)
        w2_x_in = x if act_out is None else act_out
        w2_out, _ = self._run_expert_group(
            layer,
            self.w2_group,
            "w2",
            w2_x_in,
            a8_w2,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            w2_weights,
            M,
            top_k,
            1,  # a_row = slot directly
            block_size,
            layer._fitq_w2_a8_block,
            hidden_size,
            out_dtype,
            has_ep,
            bf16_rot_out=can_fuse_w2_combine,
            sparse_bids=sparse_bids,
            dense_bids=dense_bids,
            bucket_counts=bucket_counts,
            unique_experts_per_token=False,
        )

        if can_fuse_w2_combine:
            assert flat_local_experts is not None
            routed_out = ops.moe_inv_rot_out_combine(
                w2_out,
                layer.w2_out_signs,
                flat_local_experts,
                topk_weights.reshape(-1),
                M,
                top_k,
                128,
                out_dtype,
            )
        else:
            if self.w2_group.rot_out > 1:
                assert flat_local_experts is not None
                w2_out = ops.moe_inv_rot_out(
                    w2_out,
                    layer.w2_out_signs,
                    flat_local_experts,
                    self.w2_group.rot_out,
                    out_dtype,
                )
                w2_out = w2_out * topk_weights.reshape(-1, 1).to(out_dtype)

            # Safe EP combine using torch.where (eliminates NaN * 0 hazard on non-local slots).
            if has_ep:
                assert local_mask_flat is not None
                local_mask = local_mask_flat.view(M, top_k, 1)
                routed_out = torch.where(
                    local_mask, w2_out.view(M, top_k, hidden_size), 0
                ).sum(dim=1)
            else:
                routed_out = w2_out.view(M, top_k, hidden_size).sum(dim=1)

        # vLLM's MoERunner orchestrates shared_experts execution under either
        # NO_OVERLAP or MULTI_STREAM_OVERLAPPED (since mk_can_overlap_shared_experts
        # is False when moe_kernel is None) and returns (shared_experts.output,
        # routed_out) separately. apply() must return only routed_out.
        _ = (shared_experts, shared_experts_input)
        return routed_out
