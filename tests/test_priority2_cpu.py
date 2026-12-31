# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU unit and static checks for vllm-fitq Priority 2 upgrades.

Runs with `CUDA_VISIBLE_DEVICES=""` and requires neither a GPU nor an installed
`vllm` runtime.
"""
from __future__ import annotations

import importlib.util
import inspect
import re
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
CSRC_DIR = ROOT / "vllm_fitq" / "csrc"


def _load_vllm_stubbed_modules():
    """Import `vllm_fitq.linear`, `vllm_fitq.moe`, and `vllm_fitq.ops` on CPU without vLLM."""
    if "vllm" in sys.modules:
        from vllm_fitq import linear, moe, ops

        return linear, moe, ops

    created: list[str] = []

    def _ensure_pkg(name: str) -> types.ModuleType:
        mod = sys.modules.get(name)
        if mod is None:
            mod = types.ModuleType(name)
            mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = mod
            created.append(name)
        return mod

    for pkg in (
        "vllm",
        "vllm.model_executor",
        "vllm.model_executor.layers",
        "vllm.model_executor.layers.linear",
        "vllm.model_executor.layers.vocab_parallel_embedding",
        "vllm.model_executor.layers.fused_moe",
        "vllm.model_executor.layers.fused_moe.activation",
        "vllm.model_executor.layers.fused_moe.config",
        "vllm.model_executor.layers.fused_moe.fused_moe_method_base",
        "vllm.model_executor.layers.fused_moe.moe_align_block_size",
        "vllm.model_executor.utils",
    ):
        _ensure_pkg(pkg)

    class _StubLinearMethodBase:
        pass

    class _StubMergedColumnParallelLinear:
        pass

    class _StubQKVParallelLinear:
        pass

    class _StubReplicatedLinear:
        pass

    class _StubRowParallelLinear:
        pass

    class _StubVocabParallelEmbedding:
        pass

    linear_mod = sys.modules["vllm.model_executor.layers.linear"]
    linear_mod.LinearMethodBase = _StubLinearMethodBase  # type: ignore[attr-defined]
    linear_mod.MergedColumnParallelLinear = _StubMergedColumnParallelLinear  # type: ignore[attr-defined]
    linear_mod.QKVParallelLinear = _StubQKVParallelLinear  # type: ignore[attr-defined]
    linear_mod.ReplicatedLinear = _StubReplicatedLinear  # type: ignore[attr-defined]
    linear_mod.RowParallelLinear = _StubRowParallelLinear  # type: ignore[attr-defined]

    vpe_mod = sys.modules["vllm.model_executor.layers.vocab_parallel_embedding"]
    vpe_mod.VocabParallelEmbedding = _StubVocabParallelEmbedding  # type: ignore[attr-defined]

    utils_mod = sys.modules["vllm.model_executor.utils"]
    utils_mod.set_weight_attrs = lambda param, attrs: None  # type: ignore[attr-defined]

    class _StubMoEActivation:
        SILU = "silu"

    class _StubApplyMoEActivationConfig:
        def __init__(self, clamp_limit=None):
            self.clamp_limit = clamp_limit

        @classmethod
        def from_configs(cls, moe_cfg, quant_cfg):
            return cls(clamp_limit=getattr(quant_cfg, "gemm1_clamp_limit", None))

    act_mod = sys.modules["vllm.model_executor.layers.fused_moe.activation"]
    act_mod.MoEActivation = _StubMoEActivation  # type: ignore[attr-defined]
    act_mod.ApplyMoEActivationConfig = _StubApplyMoEActivationConfig  # type: ignore[attr-defined]
    act_mod.apply_moe_activation = lambda act, out, w13, **kw: out.zero_()  # type: ignore[attr-defined]

    class _StubFusedMoEConfig:
        def __init__(self, is_act_and_mul=True, tp_size=1, tp_rank=0):
            self.is_act_and_mul = is_act_and_mul
            self.tp_size = tp_size
            self.tp_rank = tp_rank

    class _StubFusedMoEQuantConfig:
        def __init__(self, gemm1_alpha=None, gemm1_beta=None, gemm1_clamp_limit=None):
            self.gemm1_alpha = gemm1_alpha
            self.gemm1_beta = gemm1_beta
            self.gemm1_clamp_limit = gemm1_clamp_limit

        @classmethod
        def make(cls, **kwargs):
            return cls(**kwargs)

    cfg_mod = sys.modules["vllm.model_executor.layers.fused_moe.config"]
    cfg_mod.FusedMoEConfig = _StubFusedMoEConfig  # type: ignore[attr-defined]
    cfg_mod.FusedMoEQuantConfig = _StubFusedMoEQuantConfig  # type: ignore[attr-defined]

    class _StubFusedMoEMethodBase:
        def __init__(self, moe):
            self.moe = moe

    base_mod = sys.modules["vllm.model_executor.layers.fused_moe.fused_moe_method_base"]
    base_mod.FusedMoEMethodBase = _StubFusedMoEMethodBase  # type: ignore[attr-defined]

    align_mod = sys.modules["vllm.model_executor.layers.fused_moe.moe_align_block_size"]
    align_mod.moe_align_block_size = lambda topk_ids, bs, g_e, expert_map=None: (  # type: ignore[attr-defined]
        torch.zeros((max(1, topk_ids.numel()) * bs,), dtype=torch.int32),
        torch.zeros((max(1, topk_ids.numel()),), dtype=torch.int32),
        torch.tensor([bs], dtype=torch.int32),
    )

    from vllm_fitq import linear, moe, ops

    return linear, moe, ops


def _load_setup_module():
    spec = importlib.util.spec_from_file_location("vllm_fitq_setup", ROOT / "setup.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_record(
    name: str,
    *,
    kind: str = "packed",
    code: str | None = "fq4",
    unit: float | None = 0.05,
    rot_in: int = 128,
    rot_out: int = 128,
    sign_in: str | None = "L0.in",
    shape: tuple[int, int] = (256, 256),
):
    from vllm_fitq.manifest import FitqTensorRecord

    return FitqTensorRecord(
        name=name,
        kind=kind,
        layer=0,
        role="mlp",
        shard=0,
        shape=shape,
        parts={},
        code=code if kind == "packed" else None,
        unit=unit if kind == "packed" else None,
        rot_in=rot_in,
        rot_out=rot_out,
        sign_in=sign_in if rot_in > 1 else None,
    )


# ---------------------------------------------------------------------------
# 1. `_can_use_fused_prep_16` all 8 eligibility conditions + default guard
# ---------------------------------------------------------------------------


def test_can_use_fused_prep_16_all_8_conditions():
    _, moe, _ = _load_vllm_stubbed_modules()
    fn = moe._can_use_fused_prep_16

    base = dict(
        w13_split=False,
        w13_rot_in=128,
        w13_a8_block=128,
        hidden_size=4096,
        block_size=16,
        routed_slots=64,
        num_local_experts=128,
        w13_is_uniform_plain8=False,
    )
    assert fn(**base) is True

    # Boundary positives
    assert fn(**{**base, "routed_slots": 1}) is True
    assert fn(**{**base, "routed_slots": 512}) is True
    assert fn(**{**base, "num_local_experts": 1}) is True
    assert fn(**{**base, "num_local_experts": 512}) is True
    assert fn(**{**base, "hidden_size": 128}) is True

    # Each of the 8 guards individually violated -> False
    negatives = [
        ("cond1_w13_split", {"w13_split": True}),
        ("cond2_rot_in_a16", {"w13_rot_in": 1}),
        ("cond2_rot_in_64", {"w13_rot_in": 64}),
        ("cond3_a8_block_64", {"w13_a8_block": 64}),
        ("cond3_a8_block_0", {"w13_a8_block": 0}),
        ("cond4_hidden_not_mult128", {"hidden_size": 192}),
        ("cond4_hidden_zero", {"hidden_size": 0}),
        ("cond5_block_size_64", {"block_size": 64}),
        ("cond6_routed_slots_0", {"routed_slots": 0}),
        ("cond6_routed_slots_513", {"routed_slots": 513}),
        ("cond7_local_experts_0", {"num_local_experts": 0}),
        ("cond7_local_experts_513", {"num_local_experts": 513}),
        ("cond8_uniform_plain8", {"w13_is_uniform_plain8": True}),
    ]
    for label, override in negatives:
        assert fn(**{**base, **override}) is False, f"Expected False for {label}"


def test_moe_apply_wires_fused_prep_pigeonhole_and_preserves_general_expert_map(monkeypatch):
    _, moe, ops = _load_vllm_stubbed_modules()

    num_global_e = 8
    num_local_e = 4
    hidden_size = 256
    inter_part = 256
    M = 2
    top_k = 2

    # Non-contiguous EPLB-style expert map: global -> local
    expert_map = torch.tensor([3, -1, 0, -1, 2, 1, -1, -1], dtype=torch.int32)

    gate_recs = [_make_record(f"e{i}.gate", code="fq4", shape=(inter_part, hidden_size)) for i in range(num_global_e)]
    up_recs = [_make_record(f"e{i}.up", code="fq4", shape=(inter_part, hidden_size)) for i in range(num_global_e)]
    down_recs = [_make_record(f"e{i}.down", code="fq4", shape=(hidden_size, inter_part)) for i in range(num_global_e)]

    moe_cfg = sys.modules["vllm.model_executor.layers.fused_moe.config"].FusedMoEConfig(
        is_act_and_mul=True, tp_size=1, tp_rank=0
    )
    method = moe.FitqMoEMethod(
        quant_config=None,  # type: ignore[arg-type]
        moe=moe_cfg,
        gate_recs=gate_recs,
        up_recs=up_recs,
        down_recs=down_recs,
        prefix="model.layers.0.mlp.experts",
    )

    layer = types.SimpleNamespace(
        global_num_experts=num_global_e,
        expert_map=expert_map,
        activation=sys.modules["vllm.model_executor.layers.fused_moe.activation"].MoEActivation.SILU,
        _fitq_inter_part=inter_part,
        _fitq_w13_n=2 * inter_part,
        _fitq_w13_a8_block=128,
        _fitq_w2_a8_block=128,
        _fitq_num_local_experts=num_local_e,
        fitq_w13_sign_in=torch.zeros(hidden_size // 32, dtype=torch.int32),
        fitq_w2_sign_in=torch.zeros(inter_part // 32, dtype=torch.int32),
        fitq_w2_sign_in_per_expert=None,
        w13_streams=torch.zeros(num_local_e, hidden_size // 16, (2 * inter_part) // 16, 32, dtype=torch.int32),
        w13_s_row=torch.ones(num_local_e, 2 * inter_part, dtype=torch.float32),
        w13_out_signs=torch.zeros(num_local_e, (2 * inter_part) // 32, dtype=torch.int32),
        w2_streams=torch.zeros(num_local_e, inter_part // 16, hidden_size // 16, 32, dtype=torch.int32),
        w2_s_row=torch.ones(num_local_e, hidden_size, dtype=torch.float32),
        w2_out_signs=torch.zeros(num_local_e, hidden_size // 32, dtype=torch.int32),
    )

    sentinel_sp = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    sentinel_dn = torch.tensor([0], dtype=torch.int32)
    sentinel_bc = torch.tensor([2, 0], dtype=torch.int32)
    calls: dict[str, list] = {
        "prep": [],
        "rot_a8": [],
        "align": [],
        "moe_gemm": [],
        "silu": [],
        "combine": [],
    }

    def fake_prep(x, sign_in, topk_ids, emap, g_e, l_e):
        calls["prep"].append((emap, g_e, l_e))
        return (
            torch.zeros((M, hidden_size), dtype=torch.int8),
            torch.ones((M, hidden_size // 128), dtype=torch.float32),
            torch.zeros((M,), dtype=torch.float32),
            torch.zeros((M * top_k * 16,), dtype=torch.int32),
            torch.zeros((M * top_k,), dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
            sentinel_sp,
            sentinel_dn,
            sentinel_bc,
        )

    def fake_rot_a8(*args, **kwargs):
        calls["rot_a8"].append(args)
        raise AssertionError("rot_a8_quant should not be called when moe_prep_rot_align_16 is active")

    def fake_align(*args, **kwargs):
        calls["align"].append(args)
        raise AssertionError("moe_align_block_size should not be called when moe_prep_rot_align_16 is active")

    def fake_moe_gemm(
        a_i8, scale, s_tok, streams, s_row, sorted_ids, expert_ids, ntp, topk_w,
        num_valid_tokens, tk, a_row_div, block_size, code_id, unit, a8_block, out_dtype,
        sparse_bids=None, dense_bids=None, bucket_counts=None, unique_experts_per_token=False,
    ):
        calls["moe_gemm"].append(
            {
                "sparse_bids": sparse_bids,
                "dense_bids": dense_bids,
                "bucket_counts": bucket_counts,
                "unique_experts_per_token": unique_experts_per_token,
            }
        )
        return torch.zeros((num_valid_tokens * tk, streams.shape[2] * 16), dtype=out_dtype)

    def fake_silu(w13_out, w13_os, w2_si, flat_local, *args, **kwargs):
        calls["silu"].append(flat_local.clone())
        return (
            torch.zeros((M * top_k, inter_part), dtype=torch.int8),
            torch.ones((M * top_k, inter_part // 128), dtype=torch.float32),
            torch.zeros((M * top_k,), dtype=torch.float32),
            torch.empty((0,), dtype=torch.int32),
        )

    def fake_combine(w2_out, w2_os, flat_local, tw, num_tokens, tk, rot_out, out_dtype):
        calls["combine"].append(flat_local.clone())
        return torch.zeros((num_tokens, hidden_size), dtype=out_dtype)

    monkeypatch.setattr(ops, "moe_prep_rot_align_16", fake_prep)
    monkeypatch.setattr(ops, "rot_a8_quant", fake_rot_a8)
    monkeypatch.setattr(moe, "moe_align_block_size", fake_align)
    monkeypatch.setattr(ops, "moe_packed_gemm", fake_moe_gemm)
    monkeypatch.setattr(ops, "moe_inv_rot_silu_rot_a8", fake_silu)
    monkeypatch.setattr(ops, "moe_inv_rot_out_combine", fake_combine)

    x = torch.zeros((M, hidden_size), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 2], [4, 1]], dtype=torch.int32)
    topk_weights = torch.full((M, top_k), 0.5, dtype=torch.float32)

    out = method.apply(layer, x, topk_weights, topk_ids, None, None)
    assert out.shape == (M, hidden_size)
    assert len(calls["prep"]) == 1
    assert calls["prep"][0][0] is expert_map
    assert len(calls["moe_gemm"]) == 2  # W13 and W2
    for rec in calls["moe_gemm"]:
        assert rec["sparse_bids"] is sentinel_sp
        assert rec["dense_bids"] is sentinel_dn
        assert rec["bucket_counts"] is sentinel_bc
        assert rec["unique_experts_per_token"] is False

    # Verify non-contiguous EP expert_map lookup was preserved for mid-MoE and combine!
    expected_local = torch.tensor([3, 0, 2, -1], dtype=torch.int32)
    assert torch.equal(calls["silu"][0], expected_local)
    assert torch.equal(calls["combine"][0], expected_local)


def test_moe_apply_m2_mixed_and_ineligible_fallback(monkeypatch):
    _, moe, ops = _load_vllm_stubbed_modules()

    num_e = 4
    hidden_size = 256
    inter_part = 256
    M = 2
    top_k = 2

    # Mixed M2: alternating fq3 and fq4 experts
    gate_recs = [
        _make_record(f"e{i}.gate", code=("fq3" if i % 2 == 0 else "fq4"), shape=(inter_part, hidden_size))
        for i in range(num_e)
    ]
    up_recs = [
        _make_record(f"e{i}.up", code=("fq3" if i % 2 == 0 else "fq4"), shape=(inter_part, hidden_size))
        for i in range(num_e)
    ]
    down_recs = [
        _make_record(f"e{i}.down", code=("fq3" if i % 2 == 0 else "fq4"), shape=(hidden_size, inter_part))
        for i in range(num_e)
    ]

    moe_cfg = sys.modules["vllm.model_executor.layers.fused_moe.config"].FusedMoEConfig(
        is_act_and_mul=True, tp_size=1, tp_rank=0
    )
    method = moe.FitqMoEMethod(
        quant_config=None,  # type: ignore[arg-type]
        moe=moe_cfg,
        gate_recs=gate_recs,
        up_recs=up_recs,
        down_recs=down_recs,
        prefix="model.layers.0.mlp.experts",
    )

    layer = types.SimpleNamespace(
        global_num_experts=num_e,
        expert_map=None,
        activation=sys.modules["vllm.model_executor.layers.fused_moe.activation"].MoEActivation.SILU,
        _fitq_inter_part=inter_part,
        _fitq_w13_n=2 * inter_part,
        _fitq_w13_a8_block=128,
        _fitq_w2_a8_block=128,
        _fitq_num_local_experts=num_e,
        fitq_w13_sign_in=torch.zeros(hidden_size // 32, dtype=torch.int32),
        fitq_w2_sign_in=torch.zeros(inter_part // 32, dtype=torch.int32),
        fitq_w2_sign_in_per_expert=None,
        _fitq_w13_code_ids=torch.tensor([8, 10, 8, 10], dtype=torch.int32),
        _fitq_w13_code_mask=(1 << 8) | (1 << 10),
        _fitq_w13_stream_offsets=torch.zeros(num_e, dtype=torch.int64),
        _fitq_w13_code_units=[0.05] * 15,
        _fitq_w13_local_has_plain8=False,
        w13_streams=torch.zeros(16, dtype=torch.int32),
        w13_s_row=torch.ones(num_e, 2 * inter_part, dtype=torch.float32),
        w13_out_signs=torch.zeros(num_e, (2 * inter_part) // 32, dtype=torch.int32),
        _fitq_w2_code_ids=torch.tensor([8, 10, 8, 10], dtype=torch.int32),
        _fitq_w2_code_mask=(1 << 8) | (1 << 10),
        _fitq_w2_stream_offsets=torch.zeros(num_e, dtype=torch.int64),
        _fitq_w2_code_units=[0.05] * 15,
        _fitq_w2_local_has_plain8=False,
        w2_streams=torch.zeros(16, dtype=torch.int32),
        w2_s_row=torch.ones(num_e, hidden_size, dtype=torch.float32),
        w2_out_signs=torch.zeros(num_e, hidden_size // 32, dtype=torch.int32),
    )

    sentinel_sp = torch.tensor([0, 1], dtype=torch.int32)
    sentinel_dn = torch.tensor([0], dtype=torch.int32)
    sentinel_bc = torch.tensor([2, 0], dtype=torch.int32)
    fused_calls: list[dict[str, object]] = []
    align_calls: list[int] = []

    def fake_prep(x, sign_in, topk_ids, emap, g_e, l_e):
        return (
            torch.zeros((x.shape[0], hidden_size), dtype=torch.int8),
            torch.ones((x.shape[0], hidden_size // 128), dtype=torch.float32),
            torch.zeros((x.shape[0],), dtype=torch.float32),
            torch.zeros((topk_ids.numel() * 16,), dtype=torch.int32),
            torch.zeros((topk_ids.numel(),), dtype=torch.int32),
            torch.tensor([16], dtype=torch.int32),
            sentinel_sp,
            sentinel_dn,
            sentinel_bc,
        )

    def fake_align(topk_ids, bs, g_e, expert_map=None):
        align_calls.append(bs)
        return (
            torch.zeros((topk_ids.numel() * bs,), dtype=torch.int32),
            torch.zeros((topk_ids.numel(),), dtype=torch.int32),
            torch.tensor([bs], dtype=torch.int32),
        )

    def fake_rot_a8(x, sign_in, rot_in, a8_block):
        return (
            torch.zeros((x.shape[0], x.shape[1]), dtype=torch.int8),
            torch.ones((x.shape[0], x.shape[1] // a8_block), dtype=torch.float32),
            torch.zeros((x.shape[0],), dtype=torch.float32),
            torch.zeros((x.shape[0], x.shape[1] // a8_block), dtype=torch.int32),
        )

    def fake_mixed_fused(
        out, a_i8, scale, s_tok, streams_flat, offsets, cids, s_row,
        sorted_ids, expert_ids, ntp, tw, num_valid_tokens, tk, a_row_div, bs,
        code_mask, code_units, a8_block,
        sparse_bids=None, dense_bids=None, bucket_counts=None, unique_experts_per_token=False,
    ):
        fused_calls.append(
            {
                "sparse_bids": sparse_bids,
                "dense_bids": dense_bids,
                "bucket_counts": bucket_counts,
                "unique_experts_per_token": unique_experts_per_token,
            }
        )
        out.zero_()

    def fake_silu(w13_out, *args, **kwargs):
        R = w13_out.shape[0]
        return (
            torch.zeros((R, inter_part), dtype=torch.int8),
            torch.ones((R, inter_part // 128), dtype=torch.float32),
            torch.zeros((R,), dtype=torch.float32),
            torch.empty((0,), dtype=torch.int32),
        )

    def fake_combine(w2_out, w2_os, flat_local, tw, num_tokens, tk, rot_out, out_dtype):
        return torch.zeros((num_tokens, hidden_size), dtype=out_dtype)

    monkeypatch.setattr(ops, "moe_prep_rot_align_16", fake_prep)
    monkeypatch.setattr(moe, "moe_align_block_size", fake_align)
    monkeypatch.setattr(ops, "rot_a8_quant", fake_rot_a8)
    monkeypatch.setattr(ops, "moe_packed_gemm_mixed_fused_into", fake_mixed_fused)
    monkeypatch.setattr(ops, "moe_inv_rot_silu_rot_a8", fake_silu)
    monkeypatch.setattr(ops, "moe_inv_rot_out_combine", fake_combine)

    # Eligible case: M=2, top_k=2 -> routed_slots=4 <= 512, block_size=16
    method.apply(
        layer,
        torch.zeros((M, hidden_size), dtype=torch.bfloat16),
        torch.full((M, top_k), 0.5, dtype=torch.float32),
        torch.tensor([[0, 1], [2, 3]], dtype=torch.int32),
        None,
        None,
    )
    assert align_calls == []
    assert len(fused_calls) == 2
    for c in fused_calls:
        assert c["sparse_bids"] is sentinel_sp
        assert c["dense_bids"] is sentinel_dn
        assert c["bucket_counts"] is sentinel_bc
        assert c["unique_experts_per_token"] is False

    # Ineligible case: routed_slots=120 > 24*4=96 -> block_size=64 -> must fall back
    fused_calls.clear()
    M_big = 60
    method.apply(
        layer,
        torch.zeros((M_big, hidden_size), dtype=torch.bfloat16),
        torch.full((M_big, top_k), 0.5, dtype=torch.float32),
        torch.zeros((M_big, top_k), dtype=torch.int32),
        None,
        None,
    )
    assert align_calls == [64]
    assert len(fused_calls) == 2
    for c in fused_calls:
        assert c["sparse_bids"] is None
        assert c["dense_bids"] is None
        assert c["bucket_counts"] is None
        assert c["unique_experts_per_token"] is False


# ---------------------------------------------------------------------------
# 2. `ops.py` signatures & CPU-safe device SM tuning
# ---------------------------------------------------------------------------


def test_ops_signatures_and_cpu_device_tuning():
    _, _, ops = _load_vllm_stubbed_modules()

    sig_m1 = inspect.signature(ops.moe_packed_gemm)
    for name, default in (
        ("sparse_bids", None),
        ("dense_bids", None),
        ("bucket_counts", None),
        ("unique_experts_per_token", False),
    ):
        assert name in sig_m1.parameters, f"moe_packed_gemm missing parameter {name}"
        assert sig_m1.parameters[name].default is default

    sig_set = inspect.signature(ops.set_device_tuning)
    assert list(sig_set.parameters.keys()) == ["device", "sm_count"]
    assert sig_set.parameters["device"].default is None
    assert sig_set.parameters["sm_count"].default is None

    sig_get = inspect.signature(ops.get_device_sm_count)
    assert list(sig_get.parameters.keys()) == ["device"]
    assert sig_get.parameters["device"].default is None

    # CPU-safe fallback behavior (CUDA_VISIBLE_DEVICES="" -> no GPU touched)
    try:
        assert ops.set_device_tuning(0, 108) == 108
        assert ops.get_device_sm_count(0) == 108
        assert ops.set_device_tuning(1, 126) == 126
        assert ops.get_device_sm_count(1) == 126
        # Reset via <= 0 and None
        assert ops.set_device_tuning(0, 0) == 0
        assert ops.get_device_sm_count(0) == 0
        assert ops.set_device_tuning(1, None) == 0
        assert ops.get_device_sm_count(1) == 0
    finally:
        ops.set_device_tuning(0, None)
        ops.set_device_tuning(1, None)


def test_ops_moe_packed_gemm_fake_impl_accepts_optional_buckets():
    _, _, ops = _load_vllm_stubbed_modules()

    M, K, N, E, top_k = 2, 128, 256, 4, 2
    a_i8 = torch.empty((M, K), dtype=torch.int8)
    scale = torch.empty((M, 1), dtype=torch.float32)
    s_tok = torch.empty((M,), dtype=torch.float32)
    streams = torch.empty((E, K // 16, N // 16, 32), dtype=torch.int32)
    s_row = torch.empty((E, N), dtype=torch.float32)
    sorted_ids = torch.empty((M * top_k * 16,), dtype=torch.int32)
    expert_ids = torch.empty((M * top_k,), dtype=torch.int32)
    ntp = torch.empty((1,), dtype=torch.int32)
    sp = torch.empty((M * top_k,), dtype=torch.int32)
    dn = torch.empty((1,), dtype=torch.int32)
    bc = torch.empty((2,), dtype=torch.int32)

    out1 = ops._fake_moe_packed_gemm(
        a_i8, scale, s_tok, streams, s_row, sorted_ids, expert_ids, ntp, None,
        M, top_k, top_k, 16, 10, 0.05, 128, 1,
    )
    out2 = ops._fake_moe_packed_gemm(
        a_i8, scale, s_tok, streams, s_row, sorted_ids, expert_ids, ntp, None,
        M, top_k, top_k, 16, 10, 0.05, 128, 1, sp, dn, bc, False,
    )
    assert out1.shape == (M * top_k, N) and out1.dtype == torch.bfloat16
    assert out2.shape == (M * top_k, N) and out2.dtype == torch.bfloat16


# ---------------------------------------------------------------------------
# 3. `FitqLinearMethod.apply_a8` presence, signature & CPU behavior
# ---------------------------------------------------------------------------


def test_linear_apply_a8_signature_and_cpu_behavior(monkeypatch):
    linear, _, ops = _load_vllm_stubbed_modules()

    sig = inspect.signature(linear.FitqLinearMethod.apply_a8)
    params = list(sig.parameters.keys())
    assert params[:5] == ["self", "layer", "x_a8", "x_scale", "bias"]
    assert sig.parameters["bias"].default is None
    assert "s_tok" in sig.parameters and sig.parameters["s_tok"].default is None
    assert "out_dtype" in sig.parameters and sig.parameters["out_dtype"].default is None

    # 3a. Uniform packed layer with rot_in=128, rot_out=128 (computes s_tok when omitted)
    rec = _make_record("proj", kind="packed", code="fq4", unit=0.05, rot_in=128, rot_out=128)
    method = linear.FitqLinearMethod(quant_config=None, records=[rec], prefix="proj")  # type: ignore[arg-type]
    layer = types.SimpleNamespace(
        _fitq_a8_block_size=128,
        params_dtype=torch.bfloat16,
        streams=torch.zeros((256 // 16, 128 // 16, 32), dtype=torch.int32),
        s_row=torch.ones(128, dtype=torch.float32),
        out_signs=torch.zeros(128 // 32, dtype=torch.int32),
    )

    recorded: dict[str, object] = {}

    def fake_packed_matmul(a_i8, scale, s_tok, streams, s_row, code_id, unit, *, a8_block_size, out_dtype):
        recorded["s_tok"] = s_tok.clone()
        recorded["matmul_dtype"] = out_dtype
        recorded["code_id"] = code_id
        return torch.full((a_i8.shape[0], 128), 2.0, dtype=out_dtype)

    def fake_inv_rot_out(y_rot, out_signs, rot_out, out_dtype):
        recorded["inv_rot_out"] = (rot_out, out_dtype)
        return y_rot.to(out_dtype)

    monkeypatch.setattr(ops, "packed_matmul", fake_packed_matmul)
    monkeypatch.setattr(ops, "inv_rot_out", fake_inv_rot_out)

    x_a8 = torch.ones((2, 3, 256), dtype=torch.int8)
    x_a8[:, :, 128:] = 2
    x_scale = torch.tensor([[[0.5, 1.0]] * 3] * 2, dtype=torch.float32)
    bias = torch.ones((128,), dtype=torch.bfloat16)

    y = method.apply_a8(layer, x_a8, x_scale, bias=bias)
    assert y.shape == (2, 3, 128)
    assert y.dtype == torch.bfloat16
    assert torch.allclose(y.float(), torch.full((2, 3, 128), 3.0))
    # Expected s_tok per row = 0.5 * (128 * 1) + 1.0 * (128 * 2) = 64 + 256 = 320.0
    assert torch.allclose(recorded["s_tok"], torch.full((6,), 320.0))  # type: ignore[arg-type]
    assert recorded["matmul_dtype"] == torch.float32
    assert recorded["inv_rot_out"] == (128, torch.bfloat16)

    # Reject non-int8 input
    with pytest.raises(ValueError, match="expected int8"):
        method.apply_a8(layer, torch.zeros((2, 256), dtype=torch.bfloat16), x_scale.reshape(6, 2)[:2])

    # 3b. Uniform plain8 layer (rot_out=1 -> direct out_dtype, no inv_rot_out)
    p8_rec = _make_record("p8", kind="plain8", code=None, unit=None, rot_in=128, rot_out=1)
    p8_method = linear.FitqLinearMethod(quant_config=None, records=[p8_rec], prefix="p8")  # type: ignore[arg-type]
    p8_layer = types.SimpleNamespace(
        _fitq_a8_block_size=128,
        params_dtype=torch.float16,
        q=torch.zeros((128, 256), dtype=torch.uint8),
        s_row=torch.ones(128, dtype=torch.float32),
    )
    p8_called = []

    def fake_plain8(a_i8, scale, q, s_row, a8_block, out_dtype):
        p8_called.append((a8_block, out_dtype))
        return torch.ones((a_i8.shape[0], q.shape[0]), dtype=out_dtype)

    monkeypatch.setattr(ops, "plain8_a8_matmul", fake_plain8)
    y_p8 = p8_method.apply_a8(p8_layer, torch.zeros((4, 256), dtype=torch.int8), torch.ones((4, 2), dtype=torch.float32))
    assert y_p8.shape == (4, 128) and y_p8.dtype == torch.float16
    assert p8_called == [(128, torch.float16)]

    # 3c. Unrotated rot_in == 1 layer must reject apply_a8
    a16_rec = _make_record("a16", kind="packed", code="fq4", unit=0.05, rot_in=1, rot_out=1, sign_in=None)
    a16_method = linear.FitqLinearMethod(quant_config=None, records=[a16_rec], prefix="a16")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="rot_in > 1"):
        a16_method.apply_a8(layer, torch.zeros((2, 256), dtype=torch.int8), torch.ones((2, 2), dtype=torch.float32))

    # 3d. Heterogeneous fused layer sharing (rot_in=128, sign_in) with mixed fq3 + fq4
    h0 = _make_record("h0", kind="packed", code="fq3", unit=0.04, rot_in=128, rot_out=128, sign_in="L0.in", shape=(128, 256))
    h1 = _make_record("h1", kind="packed", code="fq4", unit=0.05, rot_in=128, rot_out=1, sign_in="L0.in", shape=(128, 256))
    h_method = linear.FitqLinearMethod(quant_config=None, records=[h0, h1], prefix="hetero")  # type: ignore[arg-type]
    assert not h_method.is_uniform_fused
    h_layer = types.SimpleNamespace(
        _fitq_a8_block_size=128,
        params_dtype=torch.bfloat16,
        streams_0=torch.zeros((256 // 16, 128 // 16, 24), dtype=torch.int32),
        s_row_0=torch.ones(128, dtype=torch.float32),
        out_signs_0=torch.zeros(128 // 32, dtype=torch.int32),
        streams_1=torch.zeros((256 // 16, 128 // 16, 32), dtype=torch.int32),
        s_row_1=torch.ones(128, dtype=torch.float32),
    )
    h_codes: list[int] = []

    def fake_hetero_packed(a_i8, scale, s_tok, streams, s_row, code_id, unit, *, a8_block_size, out_dtype):
        h_codes.append(code_id)
        return torch.ones((a_i8.shape[0], 128), dtype=out_dtype)

    monkeypatch.setattr(ops, "packed_matmul", fake_hetero_packed)
    y_h = h_method.apply_a8(
        h_layer,
        torch.ones((3, 256), dtype=torch.int8),
        torch.ones((3, 2), dtype=torch.float32),
        s_tok=torch.full((3,), 256.0, dtype=torch.float32),
    )
    assert y_h.shape == (3, 256) and y_h.dtype == torch.bfloat16
    assert h_codes == [8, 10]


# ---------------------------------------------------------------------------
# 4. `setup.py` VLLM_FITQ_CUDA_ARCH parsing
# ---------------------------------------------------------------------------


def test_setup_cuda_arch_parsing():
    setup_mod = _load_setup_module()

    default_flags = setup_mod._parse_cuda_arch_flags("")
    assert default_flags == [
        "-gencode=arch=compute_80,code=sm_80",
        "-gencode=arch=compute_86,code=sm_86",
        "-gencode=arch=compute_89,code=sm_89",
        "-gencode=arch=compute_90,code=sm_90",
        "-gencode=arch=compute_120,code=sm_120",
    ]
    assert setup_mod._parse_cuda_arch_flags("80") == [
        "-gencode=arch=compute_80,code=sm_80",
    ]
    assert setup_mod._parse_cuda_arch_flags("sm_80,8.9;90+PTX") == [
        "-gencode=arch=compute_80,code=sm_80",
        "-gencode=arch=compute_89,code=sm_89",
        "-gencode=arch=compute_90,code=compute_90",
    ]


# ---------------------------------------------------------------------------
# 5. C++ / CUDA & Apache-2.0 clean-room static checks
# ---------------------------------------------------------------------------


def test_csrc_unified_device_tuning_and_no_duplicate_caches():
    cu_files = sorted(CSRC_DIR.glob("*.cu"))
    assert len(cu_files) == 4

    for cu in cu_files:
        text = cu.read_text(encoding="utf-8")
        assert "static int cache[64]" not in text, f"Duplicate SM cache in {cu.name}"
        assert "multiProcessorCount" not in text, f"Direct device prop SM query left in {cu.name}"
        assert '#include "fitq2_device_tuning.cuh"' in text, f"{cu.name} missing shared tuning header"
        assert "fitq2_get_effective_sm_count(" in text, f"{cu.name} not calling fitq2_get_effective_sm_count"

    tuning_hdr = (CSRC_DIR / "fitq2_device_tuning.cuh").read_text(encoding="utf-8")
    assert "fitq2_get_effective_sm_count(" in tuning_hdr
    assert "fitq2_set_device_tuning(" in tuning_hdr

    bindings = (CSRC_DIR / "bindings.cpp").read_text(encoding="utf-8")
    assert "cudaDevAttrMultiProcessorCount" in bindings
    assert "int fitq2_get_effective_sm_count(" in bindings
    assert "int fitq2_set_device_tuning(" in bindings
    assert '"set_device_tuning"' in bindings
    assert '"get_device_sm_count"' in bindings


def test_rot_epilogue_header_is_pure_cuda_and_deduplicated():
    hdr = (CSRC_DIR / "fitq2_rot_epilogue.cuh").read_text(encoding="utf-8")
    for forbidden in ("#include <torch", "#include <ATen", "#include <c10", "pybind11"):
        assert forbidden not in hdr, f"fitq2_rot_epilogue.cuh must not include {forbidden}"
    assert "fwht128_contig4_warp(" in hdr
    assert "a8_quant128_block_warp(" in hdr
    assert "rot128_a8_epilogue_warp(" in hdr

    hadamard = (CSRC_DIR / "fitq2_hadamard.cu").read_text(encoding="utf-8")
    assert '#include "fitq2_rot_epilogue.cuh"' in hadamard
    assert "void fwht128_contig4_warp(" not in hadamard, "Duplicate fwht128_contig4_warp definition"
    assert "struct NeumaierSum" not in hadamard, "Duplicate NeumaierSum definition"


def test_csrc_splitk_scoring_and_hybrid16_fixes():
    mma = (CSRC_DIR / "fitq2_gemm_mma.cu").read_text(encoding="utf-8")
    assert "num_kb % sk" in mma
    assert "wave_eff" in mma

    moe_cu = (CSRC_DIR / "fitq2_moe.cu").read_text(encoding="utf-8")
    assert "n_ctas_k1 * 2 <" not in moe_cu, "Old unreachable splits=2 cutoff still present"
    assert "wave_eff" in moe_cu
    assert "has_compacted ? 512" in moe_cu, "use_moe_hybrid16 missing 512 cap for compacted path"
    assert "unique_experts_per_token" in (CSRC_DIR / "fitq2_ops.h").read_text(encoding="utf-8")
    # Ensure both M1 moe_packed_gemm and M2 moe_packed_gemm_mixed_fused_into accept buckets in ops.h
    ops_h = (CSRC_DIR / "fitq2_ops.h").read_text(encoding="utf-8")
    assert ops_h.count("sparse_bids = std::nullopt") >= 2
    assert ops_h.count("unique_experts_per_token = false") >= 2


def test_spdx_headers_and_clean_room_audit():
    source_files = (
        sorted((ROOT / "vllm_fitq").glob("*.py"))
        + sorted(CSRC_DIR.glob("*.cu"))
        + sorted(CSRC_DIR.glob("*.cuh"))
        + sorted(CSRC_DIR.glob("*.h"))
        + sorted(CSRC_DIR.glob("*.cpp"))
        + [ROOT / "setup.py", Path(__file__)]
    )
    forbidden_ext = "_fitq" + "_C"
    homelab_path_re = re.compile(r"/home/[A-Za-z0-9._-]+/")
    homelab_terms = ("kous" + "agi", "toy" + "box")

    for path in source_files:
        text = path.read_text(encoding="utf-8")
        first_line = text.splitlines()[0] if text else ""
        assert "SPDX-License-Identifier: Apache-2.0" in first_line, (
            f"Missing Apache-2.0 SPDX header on line 1 of {path.relative_to(ROOT)}"
        )
        assert forbidden_ext not in text, f"Forbidden private extension ref in {path.relative_to(ROOT)}"
        assert not homelab_path_re.search(text), f"Homelab path found in {path.relative_to(ROOT)}"
        lower = text.lower()
        for term in homelab_terms:
            assert term not in lower, f"Homelab term {term!r} found in {path.relative_to(ROOT)}"
