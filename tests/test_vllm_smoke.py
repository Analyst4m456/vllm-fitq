# SPDX-License-Identifier: Apache-2.0
"""End-to-end zero-patch vLLM plugin smoke tests (Dense Llama + MoE Mixtral) with CUDA Graphs."""
from __future__ import annotations

import hashlib
import json
import os
import struct
from pathlib import Path
from typing import Any

os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import numpy as np
import pytest
import torch

from vllm_fitq.codes import CODE_SPECS, packedrow_word_count
from vllm_fitq.manifest import canonical_json, compute_weights_sha256_v2


def _det_bytes(tag: str, nbytes: int) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < nbytes:
        out.extend(hashlib.sha256(f"{tag}:{ctr}".encode("ascii")).digest())
        ctr += 1
    return bytes(out[:nbytes])


def _write_minimal_tokenizer(out_dir: Path, vocab_size: int) -> dict[str, dict[str, Any]]:
    vocab = {
        "<unk>": 0,
        "<s>": 1,
        "</s>": 2,
        "hello": 3,
        "world": 4,
    }
    for i in range(5, vocab_size):
        vocab[f"<tok_{i}>"] = i
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": 0, "content": "<unk>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 1, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
            {"id": 2, "content": "</s>", "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True},
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
    }
    tok_cfg = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "bos_token": "<s>",
        "eos_token": "</s>",
        "unk_token": "<unk>",
        "model_max_length": 512,
    }
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (out_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg), encoding="utf-8")

    src_files: dict[str, dict[str, Any]] = {}
    for fname in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        raw = (out_dir / fname).read_bytes()
        src_files[fname] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    return src_files


def _write_fitq2_checkpoint(
    out_dir: Path,
    hf_config: dict[str, Any],
    raw_tensors: list[tuple[str, dict[str, Any], dict[str, tuple[str, list[int], bytes]]]],
    names_meta: dict[str, str],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_config = dict(hf_config)
    hf_config["quantization_config"] = {
        "quant_method": "fitq",
        "version": "2.0",
        "tile_order": "input_major",
        "manifest": "fitq_manifest.json",
    }
    (out_dir / "config.json").write_text(json.dumps(hf_config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    src_files = _write_minimal_tokenizer(out_dir, int(hf_config["vocab_size"]))

    align = 256
    shard_align = 16384
    aligned_suffixes = (".streams", ".q", ".s_row", ".scales")
    shard_file = "model.safetensors"

    st_items: list[tuple[str, str, list[int], bytes]] = []
    tensor_entries: dict[str, dict[str, Any]] = {}
    tensor_sha256: dict[str, str] = {}
    weight_map: dict[str, str] = {}

    for tname, rec_base, parts_spec in sorted(raw_tensors, key=lambda x: x[0]):
        th = hashlib.sha256()
        parts_map: dict[str, str] = {}
        for pname in sorted(parts_spec):
            st_name, dtype, shape, data = parts_spec[pname]
            th.update(data)
            parts_map[pname] = st_name
            st_items.append((st_name, dtype, list(shape), data))
            weight_map[st_name] = shard_file
        tensor_sha256[tname] = th.hexdigest()
        rec = dict(rec_base)
        rec["parts"] = parts_map
        rec["shard"] = 0
        tensor_entries[tname] = rec

    big = [x for x in st_items if len(x[3]) >= align or x[0].endswith(aligned_suffixes)]
    small = [x for x in st_items if not (len(x[3]) >= align or x[0].endswith(aligned_suffixes))]
    ordered = sorted(big, key=lambda x: x[0]) + sorted(small, key=lambda x: x[0])

    st_hdr: dict[str, Any] = {
        "__metadata__": {
            "format": "fitq",
            "version": "2.0",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        }
    }
    blobs: list[bytes] = []
    pos = 0
    pad_idx = 0
    for st_name, dtype, shape, data in ordered:
        need_align = (len(data) >= align) or st_name.endswith(aligned_suffixes)
        if need_align and (pos % align) != 0:
            gap = align - (pos % align)
            st_hdr[f"__fitq_pad_{pad_idx}"] = {
                "dtype": "U8",
                "shape": [gap],
                "data_offsets": [pos, pos + gap],
            }
            blobs.append(b"\x00" * gap)
            pos += gap
            pad_idx += 1
        st_hdr[st_name] = {"dtype": dtype, "shape": shape, "data_offsets": [pos, pos + len(data)]}
        blobs.append(data)
        pos += len(data)

    def _encode_hdr(hdr: dict[str, Any]) -> bytes:
        raw_h = json.dumps(hdr, sort_keys=True, separators=(",", ":")).encode("utf-8")
        rem = (8 + len(raw_h)) % align
        if rem:
            raw_h += b" " * (align - rem)
        return raw_h

    raw_hdr = _encode_hdr(st_hdr)
    doff = 8 + len(raw_hdr)
    tail_rem = (doff + pos) % shard_align
    if tail_rem:
        tail_pad = shard_align - tail_rem
        st_hdr["__fitq_shard_pad"] = {
            "dtype": "U8",
            "shape": [tail_pad],
            "data_offsets": [pos, pos + tail_pad],
        }
        raw_hdr = _encode_hdr(st_hdr)
        new_doff = 8 + len(raw_hdr)
        if new_doff != doff:
            doff = new_doff
            tail_pad = (shard_align - ((doff + pos) % shard_align)) % shard_align
            if tail_pad == 0:
                st_hdr.pop("__fitq_shard_pad", None)
            else:
                st_hdr["__fitq_shard_pad"] = {
                    "dtype": "U8",
                    "shape": [tail_pad],
                    "data_offsets": [pos, pos + tail_pad],
                }
            raw_hdr = _encode_hdr(st_hdr)
            doff = 8 + len(raw_hdr)
        if "__fitq_shard_pad" in st_hdr:
            blobs.append(b"\x00" * tail_pad)
            pos += tail_pad

    shard_bytes = struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"".join(blobs)
    assert len(shard_bytes) % shard_align == 0
    assert (8 + len(raw_hdr)) % align == 0
    (out_dir / shard_file).write_bytes(shard_bytes)

    idx_doc = {"metadata": {"total_size": pos}, "weight_map": dict(sorted(weight_map.items()))}
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(idx_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    wsha = compute_weights_sha256_v2(tensor_sha256, tensor_entries)
    doc = {
        "format": "FITQ",
        "meta": {
            "a8_block_size": 128,
            "model": {
                "config_sha256": src_files["config.json"]["sha256"],
                "model_type": hf_config["model_type"],
            },
            "names": names_meta,
            "partial": None,
            "shards": [
                {
                    "bytes": len(shard_bytes),
                    "data_offset": doff,
                    "file": shard_file,
                    "sha256": hashlib.sha256(shard_bytes).hexdigest(),
                }
            ],
            "signature": "0" * 64,
            "snapshot": "2.0",
            "source_files": src_files,
            "tensor_sha256": tensor_sha256,
            "weights_sha256": wsha,
        },
        "tensors": tensor_entries,
        "tile_order": "input_major",
        "version": 2,
    }
    raw_man = canonical_json(doc).encode("ascii")
    sig_pat = b'"signature":"'
    s_idx = raw_man.index(sig_pat) + len(sig_pat)
    sig_hex = hashlib.sha256(raw_man).hexdigest().encode("ascii")
    (out_dir / "fitq_manifest.json").write_bytes(raw_man[:s_idx] + sig_hex + raw_man[s_idx + 64 :])


def _make_packed_entry(
    name: str,
    layer: int,
    role: str,
    N: int,
    K: int,
    code: str,
    sign_in: str | None,
    rot_in: int = 128,
    rot_out: int = 128,
) -> tuple[str, dict[str, Any], dict[str, tuple[str, list[int], bytes]]]:
    spec = CODE_SPECS[code]
    unit = float(struct.unpack(">f", struct.pack(">I", spec.default_unit_hex))[0])
    streams = np.frombuffer(
        _det_bytes(f"streams:{name}", (K // 16) * (N // 16) * spec.W * 4), dtype="<u4"
    ).reshape(K // 16, N // 16, spec.W)
    s_raw = np.frombuffer(_det_bytes(f"srow:{name}", N * 4), dtype="<u4")
    s_row = (np.float32(0.01) + np.float32(0.03) * ((s_raw & 0xFFFF).astype(np.float32) / 65535.0)).astype("<f4")
    parts: dict[str, tuple[str, list[int], bytes]] = {
        "streams": (f"{name}.streams", "U32", [K // 16, N // 16, spec.W], streams.tobytes()),
        "s_row": (f"{name}.s_row", "F32", [N], s_row.tobytes()),
    }
    if rot_out > 1:
        osig = np.frombuffer(_det_bytes(f"osig:{name}", (N // 32) * 4), dtype="<u4")
        parts["out_signs"] = (f"{name}.out_signs", "U32", [N // 32], osig.tobytes())
    rec = {
        "kind": "packed",
        "layer": layer,
        "role": role,
        "shape": [N, K],
        "code": code,
        "effort": "1x",
        "unit": unit,
        "rot_in": rot_in,
        "rot_out": rot_out,
        "sign_in": sign_in,
        "tile_order": "input_major",
    }
    return name, rec, parts


def _make_plain8_entry(
    name: str,
    layer: int,
    role: str,
    N: int,
    K: int,
    sign_in: str | None,
    rot_in: int = 128,
    rot_out: int = 128,
) -> tuple[str, dict[str, Any], dict[str, tuple[str, list[int], bytes]]]:
    q_u8 = np.frombuffer(_det_bytes(f"p8q:{name}", N * K), dtype=np.uint8).reshape(N, K)
    s_raw = np.frombuffer(_det_bytes(f"p8s:{name}", N * 4), dtype="<u4")
    s_row = (np.float32(0.002) + np.float32(0.005) * ((s_raw & 0xFFFF).astype(np.float32) / 65535.0)).astype("<f4")
    parts: dict[str, tuple[str, list[int], bytes]] = {
        "u8": (f"{name}.q", "U8", [N, K], q_u8.tobytes()),
        "s_row": (f"{name}.s_row", "F32", [N], s_row.tobytes()),
    }
    if rot_out > 1:
        osig = np.frombuffer(_det_bytes(f"p8os:{name}", (N // 32) * 4), dtype="<u4")
        parts["out_signs"] = (f"{name}.out_signs", "U32", [N // 32], osig.tobytes())
    rec = {
        "kind": "plain8",
        "layer": layer,
        "role": role,
        "shape": [N, K],
        "rot_in": rot_in,
        "rot_out": rot_out,
        "sign_in": sign_in,
    }
    return name, rec, parts


def _make_sign_entry(name: str, layer: int, n: int, block: int = 128):
    bits = np.frombuffer(_det_bytes(f"sign:{name}", (n // 32) * 4), dtype="<u4")
    return (
        name,
        {"kind": "signs", "layer": layer, "role": "signs", "shape": [n], "n": n, "block": block},
        {"bits": (f"{name}.signs", "U32", [n // 32], bits.tobytes())},
    )


def _make_exact_bf16(name: str, layer: int, role: str, shape: list[int], fill: float | None = None):
    if fill is not None:
        t = torch.full(shape, fill, dtype=torch.bfloat16)
    else:
        g = torch.Generator(device="cpu").manual_seed(abs(hash(name)) % (1 << 31))
        t = (torch.randn(shape, generator=g, dtype=torch.float32) * 0.02).to(torch.bfloat16)
    raw = t.view(torch.uint16).numpy().tobytes()
    return (
        name,
        {"kind": "exact", "layer": layer, "role": role, "shape": shape, "dtype": "BF16"},
        {"data": (name, "BF16", shape, raw)},
    )


def _build_tiny_dense_llama_fitq2(ckpt_dir: Path) -> None:
    vocab, H, I, n_layers = 256, 256, 512, 2
    hf_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": vocab,
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    raw: list[Any] = []
    # int8row embedding table (tests FitqEmbeddingMethod end-to-end!)
    emb_q = np.frombuffer(_det_bytes("emb:q", vocab * H), dtype=np.uint8).reshape(vocab, H)
    emb_sc = np.full((vocab,), 0.002, dtype="<f2")
    raw.append((
        "model.embed_tokens.weight",
        {"kind": "int8row", "layer": -1, "role": "embedding", "shape": [vocab, H]},
        {
            "u8": ("model.embed_tokens.weight.q", "U8", [vocab, H], emb_q.tobytes()),
            "scale": ("model.embed_tokens.weight.scales", "F16", [vocab], emb_sc.tobytes()),
        },
    ))
    raw.append(_make_exact_bf16("model.norm.weight", -1, "norm", [H], fill=1.0))
    # packedrow ParallelLMHead (tests FitqEmbeddingMethod packedrow + apply() end-to-end!)
    spec_pr = CODE_SPECS["fq3"]
    rw = packedrow_word_count(H, spec_pr)
    pr_streams = np.frombuffer(_det_bytes("lm_head:pr", vocab * rw * 4), dtype="<u4").reshape(vocab, rw)
    pr_scales = np.full((vocab,), 0.02, dtype="<f2")
    pr_unit = float(struct.unpack(">f", struct.pack(">I", spec_pr.default_unit_hex))[0])
    raw.append((
        "lm_head.weight",
        {
            "kind": "packedrow",
            "layer": -1,
            "role": "head",
            "shape": [vocab, H],
            "code": "fq3",
            "effort": "1x",
            "unit": pr_unit,
        },
        {
            "streams": ("lm_head.weight.streams", "U32", [vocab, rw], pr_streams.tobytes()),
            "scale": ("lm_head.weight.scales", "F16", [vocab], pr_scales.tobytes()),
        },
    ))

    for l in range(n_layers):
        s_attn = f"L{l}.in.attn"
        s_o = f"L{l}.in.o"
        s_mlp = f"L{l}.in.mlp"
        s_down = f"L{l}.in.down"
        raw.extend([
            _make_sign_entry(s_attn, l, H, 128),
            _make_sign_entry(s_o, l, H, 128),
            _make_sign_entry(s_mlp, l, H, 128),
            _make_sign_entry(s_down, l, I, 128),
            _make_exact_bf16(f"model.layers.{l}.input_layernorm.weight", l, "norm", [H], fill=1.0),
            _make_exact_bf16(f"model.layers.{l}.post_attention_layernorm.weight", l, "norm", [H], fill=1.0),
            # Layer 0 tests recon_guard mixed QKV (packed fq4 + exact BF16 + plain8)
            # and mixed-rot_out gate_up (fq3 rot_out=128 vs fq4 rot_out=1)!
            # Layer 1 tests heterogeneous QKV (fq4/fq3/fq5) + uniform gate_up (fq2)!
            _make_packed_entry(f"model.layers.{l}.self_attn.q_proj.weight", l, "attn", H, H, "fq4", s_attn, 128, 128),
            (
                _make_exact_bf16(f"model.layers.{l}.self_attn.k_proj.weight", l, "attn", [H, H])
                if l == 0
                else _make_packed_entry(f"model.layers.{l}.self_attn.k_proj.weight", l, "attn", H, H, "fq3", s_attn, 128, 128)
            ),
            (
                _make_plain8_entry(f"model.layers.{l}.self_attn.v_proj.weight", l, "attn", H, H, s_attn, 128, 128)
                if l == 0
                else _make_packed_entry(f"model.layers.{l}.self_attn.v_proj.weight", l, "attn", H, H, "fq5", s_attn, 128, 128)
            ),
            _make_packed_entry(f"model.layers.{l}.self_attn.o_proj.weight", l, "attn", H, H, "fq3", s_o, 128, 1),
            _make_packed_entry(f"model.layers.{l}.mlp.gate_proj.weight", l, "mlp", I, H, "fq3" if l == 0 else "fq2", s_mlp, 128, 128 if l == 0 else 1),
            _make_packed_entry(f"model.layers.{l}.mlp.up_proj.weight", l, "mlp", I, H, "fq4" if l == 0 else "fq2", s_mlp, 128, 1),
            _make_packed_entry(f"model.layers.{l}.mlp.down_proj.weight", l, "mlp", H, I, "fq4", s_down, 128, 128),
        ])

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


def _build_tiny_moe_mixtral_fitq2(ckpt_dir: Path) -> None:
    vocab, H, I, n_layers, n_experts = 256, 256, 256, 2, 4
    hf_cfg = {
        "architectures": ["MixtralForCausalLM"],
        "model_type": "mixtral",
        "vocab_size": vocab,
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_local_experts": n_experts,
        "num_experts_per_tok": 2,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
    }
    raw: list[Any] = []
    # MixtralModel in stock vLLM does not pass quant_config to VocabParallelEmbedding,
    # so keep embed_tokens exact BF16 here (packedrow embedding is tested on Llama).
    raw.append(_make_exact_bf16("model.embed_tokens.weight", -1, "embedding", [vocab, H]))
    raw.append(_make_exact_bf16("model.norm.weight", -1, "norm", [H], fill=1.0))
    raw.append(_make_exact_bf16("lm_head.weight", -1, "head", [vocab, H]))

    for l in range(n_layers):
        s_attn = f"L{l}.in.attn"
        s_o = f"L{l}.in.o"
        s_w13 = f"L{l}.in.moe_w13"
        raw.extend([
            _make_sign_entry(s_attn, l, H, 128),
            _make_sign_entry(s_o, l, H, 128),
            _make_exact_bf16(f"model.layers.{l}.input_layernorm.weight", l, "norm", [H], fill=1.0),
            _make_exact_bf16(f"model.layers.{l}.post_attention_layernorm.weight", l, "norm", [H], fill=1.0),
            _make_exact_bf16(f"model.layers.{l}.block_sparse_moe.gate.weight", l, "router", [n_experts, H]),
            _make_packed_entry(f"model.layers.{l}.self_attn.q_proj.weight", l, "attn", H, H, "fq4", s_attn, 128, 128),
            _make_packed_entry(f"model.layers.{l}.self_attn.k_proj.weight", l, "attn", H, H, "fq4", s_attn, 128, 128),
            _make_packed_entry(f"model.layers.{l}.self_attn.v_proj.weight", l, "attn", H, H, "fq4", s_attn, 128, 128),
            _make_packed_entry(f"model.layers.{l}.self_attn.o_proj.weight", l, "attn", H, H, "fq4", s_o, 128, 1),
        ])
        if l == 0:
            # Layer 0: realistic official FITQ 2.0 MoE layout!
            # - M2 mixed expert codes (fq2, fq3, fq5, plain8)
            # - Per-expert distinct w2 sign_in vectors (`L0.in.moe.{e}.down`)
            # - rot_in=128, rot_out=128
            raw.append(_make_sign_entry(s_w13, l, H, 128))
            m2_kinds = ("fq2", "fq3", "fq5", "plain8")
            for e in range(n_experts):
                s_w2_e = f"L{l}.in.moe.{e}.down"
                raw.append(_make_sign_entry(s_w2_e, l, I, 128))
                ek = m2_kinds[e]
                if ek == "plain8":
                    raw.append(_make_plain8_entry(f"model.layers.{l}.block_sparse_moe.experts.{e}.w1.weight", l, "expert", I, H, s_w13, 128, 128))
                    raw.append(_make_plain8_entry(f"model.layers.{l}.block_sparse_moe.experts.{e}.w3.weight", l, "expert", I, H, s_w13, 128, 128))
                    raw.append(_make_plain8_entry(f"model.layers.{l}.block_sparse_moe.experts.{e}.w2.weight", l, "expert", H, I, s_w2_e, 128, 128))
                else:
                    raw.append(_make_packed_entry(f"model.layers.{l}.block_sparse_moe.experts.{e}.w1.weight", l, "expert", I, H, ek, s_w13, 128, 128))
                    raw.append(_make_packed_entry(f"model.layers.{l}.block_sparse_moe.experts.{e}.w3.weight", l, "expert", I, H, ek, s_w13, 128, 128))
                    raw.append(_make_packed_entry(f"model.layers.{l}.block_sparse_moe.experts.{e}.w2.weight", l, "expert", H, I, ek, s_w2_e, 128, 128))
        else:
            # Layer 1: unrotated rot_in=1, rot_out=1 (strict FORMAT.md §4 A16 path!)
            for e in range(n_experts):
                raw.append(_make_packed_entry(f"model.layers.{l}.block_sparse_moe.experts.{e}.w1.weight", l, "expert", I, H, "fq3", None, 1, 1))
                raw.append(_make_packed_entry(f"model.layers.{l}.block_sparse_moe.experts.{e}.w3.weight", l, "expert", I, H, "fq3", None, 1, 1))
                raw.append(_make_packed_entry(f"model.layers.{l}.block_sparse_moe.experts.{e}.w2.weight", l, "expert", H, I, "fq3", None, 1, 1))

    _write_fitq2_checkpoint(
        ckpt_dir,
        hf_cfg,
        raw,
        {
            "embedding": "model.embed_tokens.weight",
            "experts": "block_sparse_moe.experts",
            "head": "lm_head.weight",
            "layers": "model.layers.",
        },
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_vllm_dense_llama_zero_patch_with_cuda_graph(tmp_path: Path):
    from vllm import LLM, SamplingParams

    ckpt_dir = tmp_path / "tiny_llama_fitq2"
    _build_tiny_dense_llama_fitq2(ckpt_dir)

    llm = LLM(
        model=str(ckpt_dir),
        dtype="bfloat16",
        max_model_len=128,
        gpu_memory_utilization=0.08,
        enforce_eager=False,
    )
    try:
        outs = llm.generate(
            ["hello world", "hello world hello"],
            SamplingParams(temperature=0.0, max_tokens=8),
        )
        assert len(outs) == 2
        for o in outs:
            assert len(o.outputs[0].token_ids) > 0
    finally:
        del llm
        torch.cuda.empty_cache()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_vllm_moe_mixtral_zero_patch_with_cuda_graph(tmp_path: Path):
    from vllm import LLM, SamplingParams

    ckpt_dir = tmp_path / "tiny_mixtral_fitq2"
    _build_tiny_moe_mixtral_fitq2(ckpt_dir)

    llm = LLM(
        model=str(ckpt_dir),
        dtype="bfloat16",
        max_model_len=128,
        gpu_memory_utilization=0.08,
        enforce_eager=False,
    )
    try:
        outs = llm.generate(
            ["hello world", "world hello world"],
            SamplingParams(temperature=0.0, max_tokens=8),
        )
        assert len(outs) == 2
        for o in outs:
            assert len(o.outputs[0].token_ids) > 0
    finally:
        del llm
        torch.cuda.empty_cache()


def _build_tiny_tied_llama_fitq2(ckpt_dir: Path) -> None:
    """Tiny Llama with tie_word_embeddings=True and int8row embed_tokens (no lm_head in manifest)."""
    vocab, H, I, n_layers = 256, 256, 512, 1
    hf_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": vocab,
        "hidden_size": H,
        "intermediate_size": I,
        "num_hidden_layers": n_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "max_position_embeddings": 512,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16",
    }
    emb_q = np.frombuffer(_det_bytes("tied_emb:q", vocab * H), dtype=np.uint8).reshape(vocab, H)
    emb_sc = np.full((vocab,), 0.002, dtype="<f2")
    raw: list[Any] = [
        (
            "model.embed_tokens.weight",
            {"kind": "int8row", "layer": -1, "role": "embedding", "shape": [vocab, H]},
            {
                "u8": ("model.embed_tokens.weight.q", "U8", [vocab, H], emb_q.tobytes()),
                "scale": ("model.embed_tokens.weight.scales", "F16", [vocab], emb_sc.tobytes()),
            },
        ),
        _make_exact_bf16("model.norm.weight", -1, "norm", [H], fill=1.0),
        _make_sign_entry("L0.in.attn", 0, H, 128),
        _make_sign_entry("L0.in.o", 0, H, 128),
        _make_sign_entry("L0.in.mlp", 0, H, 128),
        _make_sign_entry("L0.in.down", 0, I, 128),
        _make_exact_bf16("model.layers.0.input_layernorm.weight", 0, "norm", [H], fill=1.0),
        _make_exact_bf16("model.layers.0.post_attention_layernorm.weight", 0, "norm", [H], fill=1.0),
        _make_packed_entry("model.layers.0.self_attn.q_proj.weight", 0, "attn", H, H, "fq4", "L0.in.attn", 128, 128),
        _make_packed_entry("model.layers.0.self_attn.k_proj.weight", 0, "attn", H, H, "fq4", "L0.in.attn", 128, 128),
        _make_packed_entry("model.layers.0.self_attn.v_proj.weight", 0, "attn", H, H, "fq4", "L0.in.attn", 128, 128),
        _make_packed_entry("model.layers.0.self_attn.o_proj.weight", 0, "attn", H, H, "fq3", "L0.in.o", 128, 1),
        _make_packed_entry("model.layers.0.mlp.gate_proj.weight", 0, "mlp", I, H, "fq3", "L0.in.mlp", 128, 1),
        _make_packed_entry("model.layers.0.mlp.up_proj.weight", 0, "mlp", I, H, "fq3", "L0.in.mlp", 128, 1),
        _make_packed_entry("model.layers.0.mlp.down_proj.weight", 0, "mlp", H, I, "fq4", "L0.in.down", 128, 128),
    ]
    _write_fitq2_checkpoint(
        ckpt_dir,
        hf_cfg,
        raw,
        {
            "embedding": "model.embed_tokens.weight",
            "experts": "mlp",
            "head": "model.embed_tokens.weight",
            "layers": "model.layers.",
        },
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_vllm_tied_embedding_llama_with_cuda_graph(tmp_path: Path):
    from vllm import LLM, SamplingParams

    ckpt_dir = tmp_path / "tiny_tied_llama_fitq2"
    _build_tiny_tied_llama_fitq2(ckpt_dir)

    llm = LLM(
        model=str(ckpt_dir),
        dtype="bfloat16",
        max_model_len=128,
        gpu_memory_utilization=0.08,
        enforce_eager=False,
    )
    try:
        outs = llm.generate(
            ["hello world"],
            SamplingParams(temperature=0.0, max_tokens=6),
        )
        assert len(outs) == 1
        assert len(outs[0].outputs[0].token_ids) > 0
    finally:
        del llm
        torch.cuda.empty_cache()


def test_config_mla_mapper_gqa_and_vocab_packed_loaders(tmp_path: Path):
    """Unit tests for DeepSeek MLA fused_qkv_a_proj, apply_vllm_mapper, GQA KV replication, and vocab packed loader."""
    from types import SimpleNamespace
    from vllm.model_executor.layers.linear import QKVParallelLinear
    from vllm.model_executor.models.utils import WeightsMapper
    from vllm_fitq.config import FitqConfig
    from vllm_fitq.linear import FitqLinearMethod

    ckpt_dir = tmp_path / "mla_mapper_ckpt"
    H = 256
    hf_cfg = {
        "model_type": "deepseek_v2",
        "vocab_size": 256,
        "hidden_size": H,
    }
    raw = [
        _make_sign_entry("L0.in.qkv_a", 0, H, 128),
        _make_packed_entry("language_model.model.layers.0.self_attn.q_a_proj.weight", 0, "attn", 128, H, "fq4", "L0.in.qkv_a", 128, 1),
        _make_packed_entry("language_model.model.layers.0.self_attn.kv_a_proj_with_mqa.weight", 0, "attn", 128, H, "fq3", "L0.in.qkv_a", 128, 1),
        _make_packed_entry("lm_head.weight", -1, "head", 256, H, "fq4", "L0.in.qkv_a", 128, 128),
    ]
    _write_fitq2_checkpoint(
        ckpt_dir,
        hf_cfg,
        raw,
        {
            "embedding": "language_model.model.embed_tokens.weight",
            "experts": "mlp.experts",
            "head": "lm_head.weight",
            "layers": "language_model.model.layers.",
        },
    )

    cfg = FitqConfig()
    cfg.maybe_update_config(str(ckpt_dir))

    # 1. apply_vllm_mapper remaps HF prefix -> vLLM prefix
    mapper = WeightsMapper(orig_to_new_prefix={"language_model.model.": "vllm_lm."})
    cfg.apply_vllm_mapper(mapper)
    recs = cfg.resolve_linear_records("vllm_lm.layers.0.self_attn.fused_qkv_a_proj")
    assert recs is not None and len(recs) == 2
    assert recs[0].code == "fq4" and recs[1].code == "fq3"

    # 2. GQA hetero loader with tp_size=4, num_kv_head_replicas=2 (no OOB on tp_rank=2,3!)
    q_rec, kv_rec = recs[0], recs[1]
    method = FitqLinearMethod(cfg, [q_rec, kv_rec, kv_rec], "test.qkv")

    class _DummyQKV(QKVParallelLinear):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.tp_size = 4
            self.tp_rank = 3
            self.num_kv_head_replicas = 2
            self._fitq_is_replicated = False
            self._fitq_is_row_parallel = False

    dummy_qkv = _DummyQKV()
    # Full k weight has only 2 TP shards (4 // 2 = 2 replicas); tp_rank=3 must select kv shard 3//2 = 1!
    full_k_streams = torch.arange(16 * 8 * CODE_SPECS["fq3"].W, dtype=torch.int32).view(16, 8, CODE_SPECS["fq3"].W).to(torch.uint32)
    dummy_qkv.register_parameter("streams_1", torch.nn.Parameter(torch.empty(16, 4, CODE_SPECS["fq3"].W, dtype=torch.uint32), requires_grad=False))
    loader = method._make_hetero_loader(dummy_qkv, "streams")
    loader(torch.nn.Parameter(torch.empty(0), requires_grad=False), full_k_streams, "k")
    assert torch.equal(dummy_qkv.streams_1.data, full_k_streams[:, 4:8, :])

    # 3. ParallelLMHead packed streams & out_signs custom vocab loaders with vocab padding
    lm_rec = cfg._lookup_record("lm_head")
    assert lm_rec is not None
    lm_method = FitqLinearMethod(cfg, [lm_rec], "lm_head")
    dummy_lm = torch.nn.Module()
    dummy_lm.shard_indices = SimpleNamespace(org_vocab_start_index=128, org_vocab_end_index=256)
    p_streams = torch.nn.Parameter(torch.full((16, 12, CODE_SPECS["fq4"].W), 99, dtype=torch.uint32), requires_grad=False)
    full_lm_streams = torch.arange(16 * 16 * CODE_SPECS["fq4"].W, dtype=torch.int32).view(16, 16, CODE_SPECS["fq4"].W).to(torch.uint32)
    lm_method._make_vocab_streams_loader(dummy_lm)(p_streams, full_lm_streams)
    assert torch.equal(p_streams.data[:, :8, :], full_lm_streams[:, 8:16, :])
    assert torch.all(p_streams.data[:, 8:, :] == 0)

    p_os = torch.nn.Parameter(torch.full((6,), 77, dtype=torch.uint32), requires_grad=False)
    full_os = torch.arange(8, dtype=torch.int32).to(torch.uint32)
    lm_method._make_vocab_out_signs_loader(dummy_lm)(p_os, full_os)
    assert torch.equal(p_os.data[:4], full_os[4:8])
    assert torch.all(p_os.data[4:] == 0)
