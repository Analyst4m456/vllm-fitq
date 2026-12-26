# SPDX-License-Identifier: Apache-2.0
"""Unit tests for real Morrowmake/fitq v2.0.0 checkpoint compatibility paths."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_vllm_smoke import (
    _det_bytes,
    _make_exact_bf16,
    _make_packed_entry,
    _make_plain8_entry,
    _make_sign_entry,
    _write_fitq2_checkpoint,
)
from vllm_fitq.codes import CODE_SPECS
from vllm_fitq.config import FitqConfig
from vllm_fitq.linear import FitqLinearMethod


def test_native_fitq2_fused_moe_gate_up_and_down_transform(tmp_path: Path):
    """Verify real FITQ 2.0 routed expert naming (`experts.<e>.gate_up` & `.down`, no `.weight`)."""
    H, I, E = 256, 256, 2
    ckpt_dir = tmp_path / "native_moe_ckpt"
    hf_cfg = {"model_type": "qwen4_moe", "vocab_size": 256, "hidden_size": H}
    raw = [
        _make_sign_entry("L0.in.experts", 0, H, 128),
        _make_sign_entry("L0.in.experts.0.down", 0, I, 128),
        _make_sign_entry("L0.in.experts.1.down", 0, I, 128),
        # Native FITQ 2.0 fused gate_up [2*I, H] and down [H, I] with M2 mixed codes (fq3 + fq4).
        _make_packed_entry("model.language_model.layers.0.mlp.experts.0.gate_up", 0, "experts", 2 * I, H, "fq3", "L0.in.experts", 128, 128),
        _make_packed_entry("model.language_model.layers.0.mlp.experts.0.down", 0, "experts", H, I, "fq3", "L0.in.experts.0.down", 128, 128),
        _make_packed_entry("model.language_model.layers.0.mlp.experts.1.gate_up", 0, "experts", 2 * I, H, "fq4", "L0.in.experts", 128, 128),
        _make_packed_entry("model.language_model.layers.0.mlp.experts.1.down", 0, "experts", H, I, "fq4", "L0.in.experts.1.down", 128, 128),
    ]
    _write_fitq2_checkpoint(
        ckpt_dir,
        hf_cfg,
        raw,
        {
            "embedding": "model.language_model.embed_tokens.weight",
            "experts": "mlp.experts",
            "head": "lm_head.weight",
            "layers": "model.language_model.layers.",
        },
    )

    cfg = FitqConfig()
    cfg.maybe_update_config(str(ckpt_dir))

    dummy_moe = SimpleNamespace(
        global_num_experts=E,
        ckpt_gate_proj_name="gate_proj",
        ckpt_up_proj_name="up_proj",
        ckpt_down_proj_name="down_proj",
    )
    resolved = cfg._resolve_moe_expert_records(dummy_moe, "language_model.model.layers.0.mlp.experts")
    assert resolved is not None
    gate_recs, up_recs, down_recs = resolved
    assert len(gate_recs) == E and len(up_recs) == E and len(down_recs) == E
    assert gate_recs[0].shape == (I, H) and up_recs[0].shape == (I, H)
    assert gate_recs[0].code == "fq3" and gate_recs[1].code == "fq4"
    assert down_recs[0].code == "fq3" and down_recs[1].code == "fq4"

    # Check zero-copy splitting through _fitq_checkpoint_transform
    w_gu_st = torch.arange((H // 16) * (2 * I // 16) * CODE_SPECS["fq3"].W, dtype=torch.int32).view(
        H // 16, 2 * I // 16, CODE_SPECS["fq3"].W
    ).to(torch.uint32)
    w_gu_sr = torch.arange(2 * I, dtype=torch.float32)
    w_gu_os = torch.arange(2 * I // 32, dtype=torch.int32).to(torch.uint32)
    w_dn_st = torch.ones((I // 16, H // 16, CODE_SPECS["fq3"].W), dtype=torch.uint32)

    stream = [
        ("model.language_model.layers.0.mlp.experts.0.gate_up.streams", w_gu_st),
        ("model.language_model.layers.0.mlp.experts.0.gate_up.s_row", w_gu_sr),
        ("model.language_model.layers.0.mlp.experts.0.gate_up.out_signs", w_gu_os),
        ("model.language_model.layers.0.mlp.experts.0.down.streams", w_dn_st),
    ]
    out = dict(cfg._fitq_checkpoint_transform(stream))
    assert "model.language_model.layers.0.mlp.experts.0.gate_proj.streams" in out
    assert "model.language_model.layers.0.mlp.experts.0.up_proj.streams" in out
    assert "model.language_model.layers.0.mlp.experts.0.down_proj.streams" in out
    half_nt = I // 16
    assert torch.equal(out["model.language_model.layers.0.mlp.experts.0.gate_proj.streams"], w_gu_st[:, :half_nt, :])
    assert torch.equal(out["model.language_model.layers.0.mlp.experts.0.up_proj.streams"], w_gu_st[:, half_nt:, :])
    assert torch.equal(out["model.language_model.layers.0.mlp.experts.0.gate_proj.s_row"], w_gu_sr[:I])
    assert torch.equal(out["model.language_model.layers.0.mlp.experts.0.up_proj.s_row"], w_gu_sr[I:])
    assert torch.equal(out["model.language_model.layers.0.mlp.experts.0.gate_proj.out_signs"], w_gu_os[: I // 32])
    assert torch.equal(out["model.language_model.layers.0.mlp.experts.0.up_proj.out_signs"], w_gu_os[I // 32 :])
    assert torch.equal(out["model.language_model.layers.0.mlp.experts.0.down_proj.streams"], w_dn_st)

    # Second pass must be idempotent
    out2 = dict(cfg._fitq_checkpoint_transform(list(out.items())))
    assert set(out2.keys()) == set(out.keys())


def test_multimodal_prefix_lookup_and_tuple_shard_tp2_loader(tmp_path: Path):
    """Verify multimodal prefix aliases, 4-way QKV+indexer resolution, and tuple shard TP=2 sharding."""
    from vllm.model_executor.layers.linear import MergedColumnParallelLinear

    H = 256
    ckpt_dir = tmp_path / "mm_qkvz_ckpt"
    hf_cfg = {"model_type": "qwen4_moe", "vocab_size": 256, "hidden_size": H}
    raw = [
        _make_sign_entry("L0.in.attn", 0, H, 128),
        _make_sign_entry("L0.in.la", 0, H, 128),
        _make_packed_entry("model.language_model.layers.0.self_attn.q_proj.weight", 0, "attn", 256, H, "fq4", "L0.in.attn", 128, 128),
        _make_packed_entry("model.language_model.layers.0.self_attn.k_proj.weight", 0, "attn", 128, H, "fq4", "L0.in.attn", 128, 128),
        _make_packed_entry("model.language_model.layers.0.self_attn.v_proj.weight", 0, "attn", 128, H, "fq4", "L0.in.attn", 128, 128),
        _make_packed_entry("model.language_model.layers.0.self_attn.indexer.index_qk_proj.weight", 0, "indexer", 128, H, "fq3", "L0.in.attn", 128, 128),
        # GatedDeltaNet in_proj_qkv [256+256+512=1024, H] (fq4) + in_proj_z [512, H] (fq3) -> hetero!
        _make_packed_entry("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", 0, "linear_attn", 1024, H, "fq4", "L0.in.la", 128, 128),
        _make_packed_entry("model.language_model.layers.0.linear_attn.in_proj_z.weight", 0, "linear_attn", 512, H, "fq3", "L0.in.la", 128, 128),
        _make_packed_entry("model.visual.blocks.0.attn.qkv.weight", -1, "vision", 256, H, "fq6", "L0.in.attn", 128, 1),
        _make_packed_entry("lm_head.weight", -1, "head", 256, H, "fq6", "L0.in.attn", 128, 1),
    ]
    _write_fitq2_checkpoint(
        ckpt_dir,
        hf_cfg,
        raw,
        {
            "embedding": "model.language_model.embed_tokens.weight",
            "experts": "mlp.experts",
            "head": "lm_head.weight",
            "layers": "model.language_model.layers.",
        },
    )

    cfg = FitqConfig()
    cfg.maybe_update_config(str(ckpt_dir))

    # Multimodal prefix lookups
    assert cfg._lookup_record("visual.blocks.0.attn.qkv") is not None
    assert cfg._lookup_record("language_model.lm_head") is not None

    # 4-way fused QKV + QSA indexer resolution
    dummy_qsa = SimpleNamespace(output_sizes=[256, 128, 128, 256])
    qsa_recs = cfg.resolve_linear_records("language_model.model.layers.0.self_attn.qkv_proj", layer=dummy_qsa)
    assert qsa_recs is not None and len(qsa_recs) == 4
    assert qsa_recs[3].code == "fq3"

    # Replicated 4th shard (shard_id=3) does NOT narrow when target.shape == loaded_weight.shape
    qsa_method = FitqLinearMethod(cfg, qsa_recs, "language_model.model.layers.0.self_attn.qkv_proj")
    dummy_qsa_layer = torch.nn.Module()
    dummy_qsa_layer.tp_size = 2
    dummy_qsa_layer.tp_rank = 1
    dummy_qsa_layer._fitq_is_replicated = False
    dummy_qsa_layer._fitq_is_row_parallel = False
    dummy_qsa_layer.register_parameter(
        "streams_3",
        torch.nn.Parameter(torch.empty(H // 16, 128 // 16, CODE_SPECS["fq3"].W, dtype=torch.uint32), requires_grad=False),
    )
    full_idx_w = torch.arange((H // 16) * (128 // 16) * CODE_SPECS["fq3"].W, dtype=torch.int32).view(
        H // 16, 128 // 16, CODE_SPECS["fq3"].W
    ).to(torch.uint32)
    qsa_method._make_hetero_loader(dummy_qsa_layer, "streams")(
        torch.nn.Parameter(torch.empty(0), requires_grad=False), full_idx_w, 3
    )
    assert torch.equal(dummy_qsa_layer.streams_3.data, full_idx_w)

    # Multi-partition tuple shard_id=(0, 1, 2) TP=2 sharding (per-sub-partition slicing!)
    qkvz_recs = cfg.resolve_linear_records("language_model.model.layers.0.linear_attn.in_proj_qkvz")
    assert qkvz_recs is not None and len(qkvz_recs) == 2
    qkvz_method = FitqLinearMethod(cfg, qkvz_recs, "language_model.model.layers.0.linear_attn.in_proj_qkvz")
    assert not qkvz_method.is_uniform_fused

    class _DummyMerged(MergedColumnParallelLinear):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.output_sizes = [256, 256, 512, 512]
            self.tp_size = 2
            self.tp_rank = 1
            self._fitq_is_replicated = False
            self._fitq_is_row_parallel = False

    dummy_m = _DummyMerged()
    # Rank 1 must get [q[128:256], k[128:256], v[256:512]] along N tiles!
    dummy_m.register_parameter(
        "streams_0",
        torch.nn.Parameter(torch.empty(H // 16, 512 // 16, CODE_SPECS["fq4"].W, dtype=torch.uint32), requires_grad=False),
    )
    dummy_m.register_parameter(
        "streams_1",
        torch.nn.Parameter(torch.empty(H // 16, 256 // 16, CODE_SPECS["fq3"].W, dtype=torch.uint32), requires_grad=False),
    )
    full_qkv = torch.arange((H // 16) * (1024 // 16) * CODE_SPECS["fq4"].W, dtype=torch.int32).view(
        H // 16, 1024 // 16, CODE_SPECS["fq4"].W
    ).to(torch.uint32)
    full_z = torch.arange((H // 16) * (512 // 16) * CODE_SPECS["fq3"].W, dtype=torch.int32).view(
        H // 16, 512 // 16, CODE_SPECS["fq3"].W
    ).to(torch.uint32)

    loader = qkvz_method._make_hetero_loader(dummy_m, "streams")
    loader(torch.nn.Parameter(torch.empty(0), requires_grad=False), full_qkv, (0, 1, 2))
    loader(torch.nn.Parameter(torch.empty(0), requires_grad=False), full_z, 3)

    expected_qkv_r1 = torch.cat([full_qkv[:, 8:16, :], full_qkv[:, 24:32, :], full_qkv[:, 48:64, :]], dim=1)
    assert torch.equal(dummy_m.streams_0.data, expected_qkv_r1)
    assert torch.equal(dummy_m.streams_1.data, full_z[:, 16:32, :])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_unclaimed_quantized_tensor_on_the_fly_dequant_parity(tmp_path: Path):
    """Verify unclaimed packed + int8row tensors dequantize accurately in _fitq_checkpoint_transform."""
    from safetensors import safe_open
    from vllm_fitq import ops

    N, K, V = 256, 256, 64
    ckpt_dir = tmp_path / "unclaimed_dequant_ckpt"
    hf_cfg = {"model_type": "llama", "vocab_size": V, "hidden_size": K}
    emb_q = np.frombuffer(_det_bytes("unc_emb:q", V * K), dtype=np.uint8).reshape(V, K)
    emb_sc = np.full((V,), 0.004, dtype="<f2")
    raw = [
        _make_sign_entry("L0.in.mix", 0, K, 128),
        _make_packed_entry("model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", 0, "mixer", N, K, "fq4", "L0.in.mix", 128, 128),
        (
            "model.embed_tokens.weight",
            {"kind": "int8row", "layer": -1, "role": "embedding", "shape": [V, K]},
            {
                "u8": ("model.embed_tokens.weight.q", "U8", [V, K], emb_q.tobytes()),
                "scale": ("model.embed_tokens.weight.scales", "F16", [V], emb_sc.tobytes()),
            },
        ),
        _make_exact_bf16("model.norm.weight", -1, "norm", [K], fill=1.0),
    ]
    _write_fitq2_checkpoint(
        ckpt_dir,
        hf_cfg,
        raw,
        {
            "embedding": "model.embed_tokens.weight",
            "experts": "mlp",
            "head": "lm_head.weight",
            "layers": "model.layers.",
        },
    )

    cfg = FitqConfig()
    cfg.maybe_update_config(str(ckpt_dir))
    # Deliberately claim NOTHING (simulates upstream vLLM layers with quant_config=None).
    raw_weights = []
    with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt") as sf:
        for k in sf.keys():
            if not k.startswith("__fitq_") and not k.endswith(".signs"):
                raw_weights.append((k, sf.get_tensor(k)))

    out = dict(cfg._fitq_checkpoint_transform(raw_weights))
    assert "model.embed_tokens.weight" in out
    assert "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight" in out
    assert "model.norm.weight" in out

    # Check int8row dequant accuracy
    ref_emb = ((torch.from_numpy(emb_q.copy()).float() - 128.0) * torch.from_numpy(emb_sc.copy()).float().unsqueeze(1)).to(torch.bfloat16)
    assert torch.equal(out["model.embed_tokens.weight"], ref_emb)

    # Check packed dequant linear equivalence: x @ W_deq^T == inv_rot_out(packed_a16(rot_in(x)))
    w_deq = out["model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"].cuda().float()
    g = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn((4, K), generator=g, device="cuda", dtype=torch.bfloat16)
    y_deq = x.float() @ w_deq.t()

    # Compute reference directly via packed A16 path (forward rot_in -> packed_a16 -> inv_rot_out)
    with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt") as sf:
        st = sf.get_tensor("model.layers.0.attn_hyper_connection.input_mix_weight_down.weight.streams").cuda()
        sr = sf.get_tensor("model.layers.0.attn_hyper_connection.input_mix_weight_down.weight.s_row").cuda()
        osig = sf.get_tensor("model.layers.0.attn_hyper_connection.input_mix_weight_down.weight.out_signs").cuda()
    sign_in = cfg.load_sign_tensor("L0.in.mix", torch.device("cuda"))
    # Forward input rotation: diag(sign_in) then H_128 / sqrt(128)
    bits = (
        (sign_in.to(torch.int64).unsqueeze(1) >> torch.arange(32, device="cuda", dtype=torch.int64))
        & 1
    ).reshape(-1)[:K]
    s_in_f = torch.where(bits.bool(), -1.0, 1.0)
    x_rot = ops.inv_rot_out((x.float() * s_in_f), None, 128, torch.bfloat16)
    rec = cfg.manifest.tensors["model.layers.0.attn_hyper_connection.input_mix_weight_down.weight"]
    y_rot = ops.packed_a16_matmul(x_rot, st, sr, CODE_SPECS["fq4"].code_id, float(rec.unit), torch.float32)
    y_ref = ops.inv_rot_out(y_rot, osig, 128, torch.float32)

    rel_err = (y_deq - y_ref).abs().max().item() / (y_ref.abs().max().item() + 1e-6)
    assert rel_err < 0.015, f"unclaimed packed dequant mismatch: rel_err={rel_err}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_moe_apply_leaves_shared_experts_to_runner(tmp_path: Path):
    """FitqMoEMethod.apply must not invoke vLLM SharedExperts (which requires `order`)."""
    from safetensors import safe_open
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEConfig,
        FusedMoEParallelConfig,
        RoutingMethodType,
    )
    from vllm_fitq.moe import FitqMoEMethod

    H, I, E, top_k = 256, 256, 4, 2
    ckpt_dir = tmp_path / "ckpt_moe_shared"
    raw = [
        _make_sign_entry("L0.in.experts", 0, H, 128),
        _make_exact_bf16("model.embed_tokens.weight", -1, "embedding", [32, H], fill=0.01),
        _make_exact_bf16("lm_head.weight", -1, "head", [32, H], fill=0.01),
    ]
    for e in range(E):
        raw.append(_make_sign_entry(f"L0.in.experts.{e}.down", 0, I, 128))
        raw.append(
            _make_packed_entry(
                f"model.layers.0.mlp.experts.{e}.gate_up",
                0,
                "experts",
                2 * I,
                H,
                "fq4",
                "L0.in.experts",
                128,
                128,
            )
        )
        raw.append(
            _make_packed_entry(
                f"model.layers.0.mlp.experts.{e}.down",
                0,
                "experts",
                H,
                I,
                "fq4",
                f"L0.in.experts.{e}.down",
                128,
                128,
            )
        )
    hf_cfg = {
        "model_type": "qwen3_moe",
        "vocab_size": 32,
        "hidden_size": H,
        "intermediate_size": I,
        "moe_intermediate_size": I,
        "num_experts": E,
        "num_hidden_layers": 1,
        "torch_dtype": "bfloat16",
    }
    _write_fitq2_checkpoint(
        ckpt_dir,
        hf_cfg,
        raw,
        {
            "embedding": "model.embed_tokens.weight",
            "experts": "mlp.experts",
            "head": "lm_head.weight",
            "layers": "model.layers.",
        },
    )

    cfg = FitqConfig()
    cfg.maybe_update_config(str(ckpt_dir))
    moe_cfg = FusedMoEConfig(
        num_experts=E,
        experts_per_token=top_k,
        hidden_dim=H,
        intermediate_size=I,
        num_local_experts=E,
        num_logical_experts=E,
        activation=MoEActivation.SILU,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        in_dtype=torch.bfloat16,
    )
    layer = torch.nn.Module()
    layer.moe_config = moe_cfg
    layer.global_num_experts = E
    layer.ckpt_gate_proj_name = "gate_proj"
    layer.ckpt_up_proj_name = "up_proj"
    layer.ckpt_down_proj_name = "down_proj"
    layer.expert_map = None
    layer.activation = MoEActivation.SILU
    layer._map_global_expert_id_to_local_expert_id = lambda ge: ge

    resolved = cfg._resolve_moe_expert_records(layer, "model.layers.0.mlp.experts")
    assert resolved is not None
    gate_recs, up_recs, down_recs = resolved
    method = FitqMoEMethod(
        cfg,
        moe_cfg,
        gate_recs=gate_recs,
        up_recs=up_recs,
        down_recs=down_recs,
        prefix="model.layers.0.mlp.experts",
    )
    layer.quant_method = method
    assert method.mk_can_overlap_shared_experts is False
    method.create_weights(
        layer=layer,
        num_experts=E,
        hidden_size=H,
        intermediate_size_per_partition=I,
        params_dtype=torch.bfloat16,
    )
    layer.cuda()

    raw_weights = []
    with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt") as sf:
        for k in sf.keys():
            if not k.startswith("__fitq_") and not k.endswith(".signs"):
                raw_weights.append((k, sf.get_tensor(k)))
    transformed = dict(cfg._fitq_checkpoint_transform(raw_weights))
    for e in range(E):
        for pkey, param_suf in (("streams", "streams"), ("s_row", "s_row"), ("out_signs", "out_signs")):
            p13 = getattr(layer, f"w13_{param_suf}")
            p13.weight_loader(
                p13,
                transformed[f"model.layers.0.mlp.experts.{e}.gate_proj.{pkey}"],
                f"model.layers.0.mlp.experts.{e}.gate_proj.{pkey}",
                shard_id="w1",
                expert_id=e,
            )
            p13.weight_loader(
                p13,
                transformed[f"model.layers.0.mlp.experts.{e}.up_proj.{pkey}"],
                f"model.layers.0.mlp.experts.{e}.up_proj.{pkey}",
                shard_id="w3",
                expert_id=e,
            )
            p2 = getattr(layer, f"w2_{param_suf}")
            p2.weight_loader(
                p2,
                transformed[f"model.layers.0.mlp.experts.{e}.down_proj.{pkey}"],
                f"model.layers.0.mlp.experts.{e}.down_proj.{pkey}",
                shard_id="w2",
                expert_id=e,
            )
    method.process_weights_after_loading(layer)

    class _FakeSharedExperts(torch.nn.Module):
        def forward(self, shared_experts_input, order):
            raise AssertionError("apply() must not call SharedExperts.forward")

    x = torch.randn((3, H), device="cuda", dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1], [2, 3], [1, 2]], device="cuda", dtype=torch.int32)
    topk_weights = torch.full((3, top_k), 0.5, device="cuda", dtype=torch.float32)

    out_none = method.apply(layer, x, topk_weights, topk_ids, None, None)
    out_with_shared = method.apply(
        layer, x, topk_weights, topk_ids, _FakeSharedExperts(), x
    )
    assert torch.equal(out_none, out_with_shared)


def test_mtp_draft_sibling_config_and_model_prefix_remap(tmp_path: Path):
    """Target FitqConfig sees draft sibling's MTP claims and handles mtp.->model. remapping."""
    from safetensors import safe_open
    from vllm.model_executor.layers.linear import ReplicatedLinear

    H, I = 256, 256
    ckpt_dir = tmp_path / "ckpt_mtp_remap"
    raw = [
        _make_sign_entry("MTP.in.fc", 0, H, 128),
        _make_sign_entry("MTP.in.hc", 0, H, 128),
        _make_sign_entry("MTP.in.experts", 0, H, 128),
        _make_sign_entry("MTP.in.experts.0.down", 0, I, 128),
        _make_exact_bf16("model.language_model.embed_tokens.weight", -1, "embedding", [32, H], fill=0.01),
        _make_exact_bf16("lm_head.weight", -1, "head", [32, H], fill=0.01),
        _make_packed_entry("mtp.fc_embedding.weight", 0, "mtp", H, H, "fq6", "MTP.in.fc", 128, 128),
        _make_packed_entry(
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
            0,
            "mtp",
            128,
            H,
            "fq6",
            "MTP.in.hc",
            128,
            128,
        ),
        _make_packed_entry("mtp.layers.0.mlp.experts.0.gate_up", 0, "mtp_experts", 2 * I, H, "fq6", "MTP.in.experts", 128, 128),
        _make_packed_entry("mtp.layers.0.mlp.experts.0.down", 0, "mtp_experts", H, I, "fq6", "MTP.in.experts.0.down", 128, 128),
    ]
    hf_cfg = {
        "model_type": "qwen4_moe",
        "vocab_size": 32,
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": 1,
        "torch_dtype": "bfloat16",
    }
    _write_fitq2_checkpoint(
        ckpt_dir,
        hf_cfg,
        raw,
        {
            "embedding": "model.language_model.embed_tokens.weight",
            "experts": "mlp.experts",
            "head": "lm_head.weight",
            "layers": "model.language_model.layers.",
        },
    )

    target_cfg = FitqConfig()
    target_cfg.maybe_update_config(str(ckpt_dir))

    # Draft FitqConfig claims MTP linear and MoE experts (as Qwen4ExpMultiTokenPredictor does).
    draft_cfg = FitqConfig()
    draft_cfg.maybe_update_config(str(ckpt_dir))

    class _DummyReplicated(ReplicatedLinear):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.input_size_per_partition = H
            self.output_partition_sizes = [H]
            self.tp_size = 1

    qm = draft_cfg.get_quant_method(_DummyReplicated(), prefix="mtp.fc_embedding")
    assert isinstance(qm, FitqLinearMethod)
    fake_moe = SimpleNamespace(
        global_num_experts=1,
        ckpt_gate_proj_name="gate_proj",
        ckpt_up_proj_name="up_proj",
        ckpt_down_proj_name="down_proj",
    )
    resolved = draft_cfg._resolve_moe_expert_records(fake_moe, "mtp.layers.1.mlp.experts")
    assert resolved is not None

    # Simulate Qwen4ExpMTP.load_weights: remap mtp.* -> model.* before target_cfg transform.
    remapped_weights = []
    with safe_open(str(ckpt_dir / "model.safetensors"), framework="pt") as sf:
        for k in sf.keys():
            if k.startswith("mtp."):
                remapped_weights.append(("model." + k[len("mtp.") :], sf.get_tensor(k)))

    out = dict(target_cfg._fitq_checkpoint_transform(remapped_weights))
    # Claimed MTP linear stays quantized (parts untouched for suffix mapper).
    assert "model.fc_embedding.weight.streams" in out
    # Claimed MTP fused expert split into gate_proj / up_proj / down_proj under model.* prefix.
    assert "model.layers.0.mlp.experts.0.gate_proj.streams" in out
    assert "model.layers.0.mlp.experts.0.up_proj.streams" in out
    assert "model.layers.0.mlp.experts.0.down_proj.streams" in out
    # Unclaimed MTP hyper_connection tensor dequantized on-the-fly under model.* prefix.
    assert "model.hyper_connection_mixer.input_mix_weight_down.weight" in out
    assert out["model.hyper_connection_mixer.input_mix_weight_down.weight"].shape == (128, H)
    assert out["model.hyper_connection_mixer.input_mix_weight_down.weight"].dtype == torch.bfloat16
    assert "model.hyper_connection_mixer.input_mix_weight_down.weight.out_signs" not in out
