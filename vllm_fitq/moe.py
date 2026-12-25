# SPDX-License-Identifier: Apache-2.0
"""FitqMoEMethod(FusedMoEMethodBase) for FITQ 2.0 routed experts (M1 uniform code)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.nn import Parameter

from vllm.model_executor.layers.fused_moe.activation import (
    ApplyMoEActivationConfig,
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
from vllm_fitq.codes import CODE_SPECS, FitqCodeSpec
from vllm_fitq.manifest import FitqManifestError, FitqTensorRecord

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts
    from vllm_fitq.config import FitqConfig


def _validate_uniform_group(
    recs: list[FitqTensorRecord], label: str
) -> tuple[FitqCodeSpec, int, int, str | None, float]:
    codes = {r.code for r in recs}
    if len(codes) != 1 or None in codes:
        raise FitqManifestError(
            f"{label}: M1 FitqMoEMethod requires a uniform packed code per MoE layer "
            f"(--max-expert-codes 1); found codes={sorted(str(c) for c in codes)}"
        )
    rot_ins = {r.rot_in for r in recs}
    rot_outs = {r.rot_out for r in recs}
    if len(rot_ins) != 1 or len(rot_outs) != 1:
        raise FitqManifestError(
            f"{label}: experts must share (rot_in, rot_out); got {rot_ins}, {rot_outs}"
        )
    spec = CODE_SPECS[recs[0].code]  # type: ignore[index]
    return spec, recs[0].rot_in, recs[0].rot_out, recs[0].sign_in, float(recs[0].unit or 1.0)


class FitqMoEMethod(FusedMoEMethodBase):
    """FITQ 2.0 grouped MoE method (M1 uniform code per MoE layer, CUDA Graph safe)."""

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

        w13_all = gate_recs + up_recs
        (
            self.w13_spec,
            self.w13_rot_in,
            self.w13_rot_out,
            self.w13_sign_in_name,
            self.w13_unit,
        ) = _validate_uniform_group(w13_all, f"{prefix}.w13")
        if self.w13_rot_in > 1 and len({r.sign_in for r in w13_all}) != 1:
            raise FitqManifestError(
                f"{prefix}.w13: all routed experts must share a single sign_in vector"
            )

        (
            self.w2_spec,
            self.w2_rot_in,
            self.w2_rot_out,
            self.w2_sign_in_name,
            self.w2_unit,
        ) = _validate_uniform_group(down_recs, f"{prefix}.w2")
        self.w2_sign_names = [r.sign_in for r in down_recs]
        self.w2_shared_sign = len(set(self.w2_sign_names)) == 1

    def get_fused_moe_quant_config(
        self, layer: RoutedExperts
    ) -> FusedMoEQuantConfig | None:
        return FusedMoEQuantConfig.make(
            gemm1_alpha=getattr(layer, "swiglu_alpha", None),
            gemm1_beta=getattr(layer, "swiglu_beta", None),
            gemm1_clamp_limit=getattr(layer, "swiglu_limit", None),
        )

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

        if (hidden_size % 16) != 0 or (intermediate_size_per_partition % 16) != 0:
            raise FitqManifestError(
                f"{self.prefix}: MoE dims ({hidden_size}, {intermediate_size_per_partition}) "
                "must be multiples of 16"
            )

        man = self.quant_config.manifest
        assert man is not None
        a8_w13 = man.resolve_a8_block_size(hidden_size)
        a8_w2 = man.resolve_a8_block_size(intermediate_size_per_partition)
        layer._fitq_w13_a8_block = 0 if a8_w13 is None else int(a8_w13)
        layer._fitq_w2_a8_block = 0 if a8_w2 is None else int(a8_w2)
        layer._fitq_hidden_size = hidden_size
        layer._fitq_inter_part = intermediate_size_per_partition

        loader = self._make_moe_weight_loader(layer)

        # W13 (gate + up, column-parallel along N)
        w13_streams = Parameter(
            torch.empty(
                num_experts,
                hidden_size // 16,
                w13_n // 16,
                self.w13_spec.W,
                dtype=torch.uint32,
            ),
            requires_grad=False,
        )
        set_weight_attrs(w13_streams, {**extra_weight_attrs, "weight_loader": loader})
        layer.register_parameter("w13_streams", w13_streams)

        w13_s_row = Parameter(
            torch.empty(num_experts, w13_n, dtype=torch.float32),
            requires_grad=False,
        )
        set_weight_attrs(w13_s_row, {**extra_weight_attrs, "weight_loader": loader})
        layer.register_parameter("w13_s_row", w13_s_row)

        if self.w13_rot_out > 1:
            w13_out_signs = Parameter(
                torch.empty(num_experts, (w13_n + 31) // 32, dtype=torch.uint32),
                requires_grad=False,
            )
            set_weight_attrs(w13_out_signs, {**extra_weight_attrs, "weight_loader": loader})
            layer.register_parameter("w13_out_signs", w13_out_signs)

        # W2 (down, row-parallel along K = intermediate_size_per_partition)
        w2_streams = Parameter(
            torch.empty(
                num_experts,
                intermediate_size_per_partition // 16,
                hidden_size // 16,
                self.w2_spec.W,
                dtype=torch.uint32,
            ),
            requires_grad=False,
        )
        set_weight_attrs(w2_streams, {**extra_weight_attrs, "weight_loader": loader})
        layer.register_parameter("w2_streams", w2_streams)

        w2_s_row = Parameter(
            torch.empty(num_experts, hidden_size, dtype=torch.float32),
            requires_grad=False,
        )
        set_weight_attrs(w2_s_row, {**extra_weight_attrs, "weight_loader": loader})
        layer.register_parameter("w2_s_row", w2_s_row)

        if self.w2_rot_out > 1:
            w2_out_signs = Parameter(
                torch.empty(num_experts, (hidden_size + 31) // 32, dtype=torch.uint32),
                requires_grad=False,
            )
            set_weight_attrs(w2_out_signs, {**extra_weight_attrs, "weight_loader": loader})
            layer.register_parameter("w2_out_signs", w2_out_signs)

    def _make_moe_weight_loader(self, layer: RoutedExperts):
        def _loader(
            param: Parameter,
            loaded_weight: torch.Tensor,
            weight_name: str,
            shard_id: str,
            expert_id: int,
            return_success: bool = False,
        ) -> bool:
            local_e = layer._map_global_expert_id_to_local_expert_id(expert_id)
            if local_e == -1:
                return False

            tp_rank = self.moe.tp_rank
            tp_size = self.moe.tp_size
            inter_part = layer._fitq_inter_part

            if shard_id in ("w1", "w3"):
                is_w3 = shard_id == "w3"
                if weight_name.endswith("streams"):
                    # [K/16, inter_full/16, W] -> narrow N along dim=1 by TP
                    shard_nt = inter_part // 16
                    w = (
                        loaded_weight.narrow(1, tp_rank * shard_nt, shard_nt)
                        if tp_size > 1
                        else loaded_weight
                    )
                    dst_off = shard_nt if is_w3 else 0
                    param.data[local_e, :, dst_off : dst_off + shard_nt, :].copy_(w)
                elif weight_name.endswith("s_row"):
                    w = (
                        loaded_weight.narrow(0, tp_rank * inter_part, inter_part)
                        if tp_size > 1
                        else loaded_weight
                    )
                    dst_off = inter_part if is_w3 else 0
                    param.data[local_e, dst_off : dst_off + inter_part].copy_(w)
                elif weight_name.endswith("out_signs"):
                    words = inter_part // 32
                    w = (
                        loaded_weight.narrow(0, tp_rank * words, words)
                        if tp_size > 1
                        else loaded_weight
                    )
                    dst_off = words if is_w3 else 0
                    param.data[local_e, dst_off : dst_off + words].copy_(w)
                else:
                    raise FitqManifestError(f"Unexpected FITQ w13 weight: {weight_name}")
            elif shard_id == "w2":
                if weight_name.endswith("streams"):
                    # [inter_full/16, hidden/16, W] -> narrow K along dim=0 by TP
                    shard_kt = inter_part // 16
                    w = (
                        loaded_weight.narrow(0, tp_rank * shard_kt, shard_kt)
                        if tp_size > 1
                        else loaded_weight
                    )
                    param.data[local_e].copy_(w)
                elif weight_name.endswith(("s_row", "out_signs")):
                    param.data[local_e].copy_(loaded_weight)
                else:
                    raise FitqManifestError(f"Unexpected FITQ w2 weight: {weight_name}")
            else:
                raise FitqManifestError(f"Unknown MoE shard_id={shard_id!r} for {weight_name}")

            return True if return_success else None  # type: ignore[return-value]

        return _loader

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        device = layer.w13_s_row.device
        inter_part = layer._fitq_inter_part

        # Fold any per-expert unit differences into s_row so one layer-wide unit applies.
        for g_e in range(len(self.gate_recs)):
            local_e = layer._map_global_expert_id_to_local_expert_id(g_e)
            if local_e == -1:
                continue
            gu = float(self.gate_recs[g_e].unit or self.w13_unit)
            if gu != self.w13_unit:
                layer.w13_s_row.data[local_e, :inter_part].mul_(gu / self.w13_unit)
            if self.up_recs:
                uu = float(self.up_recs[g_e].unit or self.w13_unit)
                if uu != self.w13_unit:
                    layer.w13_s_row.data[local_e, inter_part : 2 * inter_part].mul_(
                        uu / self.w13_unit
                    )
            du = float(self.down_recs[g_e].unit or self.w2_unit)
            if du != self.w2_unit:
                layer.w2_s_row.data[local_e].mul_(du / self.w2_unit)

        if self.w13_rot_in > 1:
            assert self.w13_sign_in_name is not None
            sign_w13 = self.quant_config.load_sign_tensor(self.w13_sign_in_name, device)
            layer.register_buffer("fitq_w13_sign_in", sign_w13, persistent=False)
        else:
            layer.fitq_w13_sign_in = None

        if self.w2_rot_in > 1:
            if not self.w2_shared_sign:
                raise FitqManifestError(
                    f"{self.prefix}.w2: per-expert distinct w2 sign_in vectors are not yet supported in M1"
                )
            assert self.w2_sign_in_name is not None
            sign_full = self.quant_config.load_sign_tensor(self.w2_sign_in_name, device)
            if self.moe.tp_size > 1:
                words = inter_part // 32
                tp_rank = self.moe.tp_rank
                sign_w2 = sign_full[tp_rank * words : (tp_rank + 1) * words].contiguous()
            else:
                sign_w2 = sign_full
            layer.register_buffer("fitq_w2_sign_in", sign_w2, persistent=False)
        else:
            layer.fitq_w2_sign_in = None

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

        # Align routed token slots by expert without host synchronization (CUDA Graph safe).
        block_size = 16 if M <= 8 else 64
        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids,
            block_size,
            layer.global_num_experts,
            expert_map=layer.expert_map,
        )

        # ---- Stage 1 + W13 GEMM (gate_up) ----
        w13_out_dtype = torch.float32 if self.w13_rot_out > 1 else out_dtype
        if self.w13_rot_in > 1:
            a13, sc13, st13, _ = ops.rot_a8_quant(
                x, layer.fitq_w13_sign_in, self.w13_rot_in, layer._fitq_w13_a8_block
            )
        else:
            # Unrotated fallback: quantize without rotation (block-128 A8 with rot_in=1)
            a13, sc13, st13, _ = ops.rot_a8_quant(x, None, 1, layer._fitq_w13_a8_block)

        w13_out = ops.moe_packed_gemm(
            a13,
            sc13,
            st13,
            layer.w13_streams,
            layer.w13_s_row,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            None,
            M,
            top_k,
            top_k,  # a_row = slot // top_k
            block_size,
            self.w13_spec.code_id,
            self.w13_unit,
            layer._fitq_w13_a8_block,
            w13_out_dtype,
        )

        flat_local_experts: torch.Tensor | None = None
        if self.w13_rot_out > 1 or self.w2_rot_out > 1:
            flat_e = topk_ids.reshape(-1).to(torch.int32)
            if layer.expert_map is not None:
                flat_local_experts = layer.expert_map[flat_e.long()].to(torch.int32)
            else:
                flat_local_experts = flat_e

        if self.w13_rot_out > 1:
            assert flat_local_experts is not None
            w13_out = ops.moe_inv_rot_out(
                w13_out, layer.w13_out_signs, flat_local_experts, self.w13_rot_out, out_dtype
            )

        # ---- Activation (SiLU-and-mul, GELU-and-mul, SwiGLU, etc.) ----
        act_out = torch.empty(
            (M * top_k, inter_part), device=x.device, dtype=out_dtype
        )
        qcfg = self.get_fused_moe_quant_config(layer)
        assert qcfg is not None
        act_cfg = ApplyMoEActivationConfig.from_configs(self.moe, qcfg)
        act_out = apply_moe_activation(
            layer.activation,
            act_out,
            w13_out,
            activation_config=act_cfg,
            topk_ids=topk_ids,
            expert_map=layer.expert_map,
        )

        # ---- Stage 1 + W2 GEMM (down) ----
        w2_out_dtype = torch.float32 if self.w2_rot_out > 1 else out_dtype
        if self.w2_rot_in > 1:
            a2, sc2, st2, _ = ops.rot_a8_quant(
                act_out, layer.fitq_w2_sign_in, self.w2_rot_in, layer._fitq_w2_a8_block
            )
        else:
            a2, sc2, st2, _ = ops.rot_a8_quant(act_out, None, 1, layer._fitq_w2_a8_block)

        w2_weights = None if self.w2_rot_out > 1 else topk_weights.reshape(-1)
        w2_out = ops.moe_packed_gemm(
            a2,
            sc2,
            st2,
            layer.w2_streams,
            layer.w2_s_row,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            w2_weights,
            M,
            top_k,
            1,  # a_row = slot directly
            block_size,
            self.w2_spec.code_id,
            self.w2_unit,
            layer._fitq_w2_a8_block,
            w2_out_dtype,
        )

        if self.w2_rot_out > 1:
            assert flat_local_experts is not None
            w2_out = ops.moe_inv_rot_out(
                w2_out, layer.w2_out_signs, flat_local_experts, self.w2_rot_out, out_dtype
            )
            w2_out = w2_out * topk_weights.reshape(-1, 1).to(out_dtype)

        # Zero out non-local experts under EP if expert_map is active.
        if layer.expert_map is not None:
            local_mask = (layer.expert_map[topk_ids.long()] >= 0).unsqueeze(-1)
            routed_out = (w2_out.view(M, top_k, hidden_size) * local_mask).sum(dim=1)
        else:
            routed_out = w2_out.view(M, top_k, hidden_size).sum(dim=1)

        if shared_experts is not None:
            s_in = shared_experts_input if shared_experts_input is not None else x
            shared_out = shared_experts(s_in)
            if isinstance(shared_out, tuple):
                shared_out = shared_out[0]
            routed_out = routed_out + shared_out

        return routed_out
