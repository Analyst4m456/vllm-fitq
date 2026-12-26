# SPDX-License-Identifier: Apache-2.0
"""Normative FITQ 2.0 FORMAT.md manifest refusal and hash verification test suite."""
from __future__ import annotations

import copy
import hashlib
import json
import struct
from pathlib import Path
from typing import Any

import pytest

from vllm_fitq.codes import CODE_SPECS, LEGACY_V1_CODES, RETIRED_KINDS
from vllm_fitq.manifest import (
    FitqManifest,
    FitqManifestError,
    canonical_json,
    compute_weights_sha256_v2,
    verify_manifest_signature,
)


def _sign_and_write_manifest(ckpt_dir: Path, doc: dict[str, Any]) -> bytes:
    """Recompute weights_sha256 (when tensors/tensor_sha256 exist) and meta.signature."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    doc = copy.deepcopy(doc)
    meta = doc.get("meta")
    if isinstance(meta, dict):
        meta["signature"] = "0" * 64
    raw = canonical_json(doc).encode("ascii")
    pat = b'"signature":"' + (b"0" * 64) + b'"'
    idx = raw.find(pat)
    if idx >= 0:
        sig = hashlib.sha256(raw).hexdigest().encode("ascii")
        raw = raw[: idx + len(b'"signature":"')] + sig + raw[idx + len(b'"signature":"') + 64 :]
    (ckpt_dir / "fitq_manifest.json").write_bytes(raw)
    return raw


def _make_valid_checkpoint(ckpt_dir: Path) -> tuple[dict[str, Any], bytes]:
    """Create a minimal valid FITQ 2.0 manifest + source file on disk (no safetensors needed)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg_bytes = b'{"model_type":"llama","hidden_size":128}\n'
    (ckpt_dir / "config.json").write_bytes(cfg_bytes)
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()

    spec = CODE_SPECS["fq4"]
    unit = float(struct.unpack(">f", struct.pack(">I", spec.default_unit_hex))[0])

    tensors: dict[str, dict[str, Any]] = {
        "L0.in.attn": {
            "block": 128,
            "kind": "signs",
            "layer": 0,
            "n": 128,
            "parts": {"bits": "L0.in.attn.signs"},
            "role": "signs",
            "shape": [128],
            "shard": 0,
        },
        "model.layers.0.self_attn.q_proj.weight": {
            "code": "fq4",
            "effort": "1x",
            "kind": "packed",
            "layer": 0,
            "parts": {
                "out_signs": "model.layers.0.self_attn.q_proj.weight.out_signs",
                "s_row": "model.layers.0.self_attn.q_proj.weight.s_row",
                "streams": "model.layers.0.self_attn.q_proj.weight.streams",
            },
            "role": "attn",
            "rot_in": 128,
            "rot_out": 128,
            "shape": [128, 128],
            "shard": 0,
            "sign_in": "L0.in.attn",
            "tile_order": "input_major",
            "unit": unit,
        },
        "model.embed_tokens.weight": {
            "kind": "int8row",
            "layer": -1,
            "parts": {
                "scale": "model.embed_tokens.weight.scales",
                "u8": "model.embed_tokens.weight.q",
            },
            "role": "embedding",
            "shape": [32, 128],
            "shard": 0,
        },
        "lm_head.weight": {
            "code": "fq4",
            "effort": "1x",
            "kind": "packedrow",
            "layer": -1,
            "parts": {
                "scale": "lm_head.weight.scales",
                "streams": "lm_head.weight.streams",
            },
            "role": "head",
            "shape": [32, 128],
            "shard": 0,
            "unit": unit,
        },
        "model.norm.weight": {
            "dtype": "bf16",
            "kind": "exact",
            "layer": -1,
            "parts": {"data": "model.norm.weight"},
            "role": "norms",
            "shape": [128],
            "shard": 0,
        },
    }
    tsha = {
        k: hashlib.sha256(f"fake-payload:{k}".encode("ascii")).hexdigest()
        for k in tensors
    }
    wsha = compute_weights_sha256_v2(tsha, tensors)

    doc: dict[str, Any] = {
        "format": "FITQ",
        "meta": {
            "a8_block_size": 128,
            "names": {
                "embedding": "model.embed_tokens.weight",
                "experts": "mlp.experts",
                "head": "lm_head.weight",
                "layers": "model.layers.",
            },
            "partial": None,
            "shards": [
                {
                    "bytes": 16384,
                    "data_offset": 256,
                    "file": "model.safetensors",
                    "sha256": "a" * 64,
                }
            ],
            "signature": "0" * 64,
            "source_files": {
                "config.json": {"bytes": len(cfg_bytes), "sha256": cfg_sha}
            },
            "tensor_sha256": tsha,
            "weights_sha256": wsha,
        },
        "tensors": tensors,
        "tile_order": "input_major",
        "version": 2,
    }
    raw = _sign_and_write_manifest(ckpt_dir, doc)
    return doc, raw


def _resign_with_wsha(ckpt_dir: Path, doc: dict[str, Any]) -> None:
    doc = copy.deepcopy(doc)
    meta = doc["meta"]
    if isinstance(meta.get("tensor_sha256"), dict) and isinstance(doc.get("tensors"), dict):
        if set(meta["tensor_sha256"].keys()) == set(doc["tensors"].keys()):
            try:
                meta["weights_sha256"] = compute_weights_sha256_v2(
                    meta["tensor_sha256"], doc["tensors"]
                )
            except FitqManifestError:
                pass
    _sign_and_write_manifest(ckpt_dir, doc)


def test_valid_manifest_loads_and_resolves_a8_block_size(tmp_path: Path):
    doc, _ = _make_valid_checkpoint(tmp_path)
    man = FitqManifest.from_dir(tmp_path)
    assert man.version == 2
    assert man.tile_order == "input_major"
    assert man.a8_block_size == 128
    assert man.weights_sha256 == doc["meta"]["weights_sha256"]
    assert man.resolve_a8_block_size(256) == 128
    assert man.resolve_a8_block_size(192) == 64
    assert man.resolve_a8_block_size(48) == 16


def test_signature_tamper_and_malformed_refused(tmp_path: Path):
    _, raw = _make_valid_checkpoint(tmp_path)
    # Flip 1 byte in an innocent field without re-signing.
    tampered = raw.replace(b'"effort":"1x"', b'"effort":"2x"', 1)
    assert tampered != raw
    (tmp_path / "fitq_manifest.json").write_bytes(tampered)
    with pytest.raises(FitqManifestError, match="meta.signature mismatch"):
        FitqManifest.from_dir(tmp_path)

    with pytest.raises(FitqManifestError, match="Malformed meta.signature"):
        verify_manifest_signature(raw, "not-a-hex64")


@pytest.mark.parametrize(
    "mutator,err_pat",
    [
        (lambda d: d.update({"format": "GGUF"}), "Invalid manifest format"),
        (lambda d: d.update({"version": 1}), "Unsupported FITQ container version"),
        (lambda d: d.update({"version": True}), "Unsupported FITQ container version"),
        (lambda d: d.update({"tile_order": "output_major"}), "Unsupported tile_order"),
        (lambda d: d.update({"extra_root": 1}), "Invalid top-level manifest keys"),
    ],
)
def test_top_level_schema_refusals(tmp_path: Path, mutator, err_pat: str):
    doc, _ = _make_valid_checkpoint(tmp_path)
    mutator(doc)
    _sign_and_write_manifest(tmp_path, doc)
    with pytest.raises(FitqManifestError, match=err_pat):
        FitqManifest.from_dir(tmp_path)


@pytest.mark.parametrize("bad_meta_key", ["sizes", "stats"])
def test_forbidden_meta_keys_refused(tmp_path: Path, bad_meta_key: str):
    doc, _ = _make_valid_checkpoint(tmp_path)
    doc["meta"][bad_meta_key] = {}
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="Forbidden meta key"):
        FitqManifest.from_dir(tmp_path)


@pytest.mark.parametrize("bad_tensor_key", ["L", "kS", "V", "centre", "s_row_dtype"])
def test_forbidden_compact_v2_tensor_keys_refused(tmp_path: Path, bad_tensor_key: str):
    doc, _ = _make_valid_checkpoint(tmp_path)
    doc["tensors"]["model.layers.0.self_attn.q_proj.weight"][bad_tensor_key] = 1
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="forbidden v2 compact-record key"):
        FitqManifest.from_dir(tmp_path)


def test_required_features_hard_fail(tmp_path: Path):
    doc, _ = _make_valid_checkpoint(tmp_path)
    doc["meta"]["required_features"] = []
    _resign_with_wsha(tmp_path, doc)
    FitqManifest.from_dir(tmp_path)

    doc["meta"]["required_features"] = ["future_quant_ext_v99"]
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="unsupported FITQ features"):
        FitqManifest.from_dir(tmp_path)

    doc["meta"]["required_features"] = [""]
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="Malformed meta.required_features"):
        FitqManifest.from_dir(tmp_path)


def test_partial_and_trim_refusal_and_opt_in(tmp_path: Path):
    doc, _ = _make_valid_checkpoint(tmp_path)
    del doc["meta"]["partial"]
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="Missing required meta.partial"):
        FitqManifest.from_dir(tmp_path)

    # Non-null partial refused by default, allowed with allow_partial=True.
    doc["meta"]["partial"] = {"layers": [0, 2]}
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="Refusing partial"):
        FitqManifest.from_dir(tmp_path)
    FitqManifest.from_dir(tmp_path, allow_partial=True)

    # Unsorted or duplicate layers refused even with allow_partial=True.
    doc["meta"]["partial"] = {"layers": [2, 0]}
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="sorted distinct non-negative ints"):
        FitqManifest.from_dir(tmp_path, allow_partial=True)

    # Non-null trim refused by default, allowed with allow_trim=True.
    doc["meta"]["partial"] = None
    doc["meta"]["trim"] = {"layers": 1}
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="Refusing trimmed"):
        FitqManifest.from_dir(tmp_path)
    FitqManifest.from_dir(tmp_path, allow_trim=True)


@pytest.mark.parametrize("bad_a8", [8, 96, True, "128"])
def test_a8_block_size_validation(tmp_path: Path, bad_a8: Any):
    doc, _ = _make_valid_checkpoint(tmp_path)
    doc["meta"]["a8_block_size"] = bad_a8
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="Malformed meta.a8_block_size"):
        FitqManifest.from_dir(tmp_path)


def test_a8_block_size_none_disables_a8(tmp_path: Path):
    doc, _ = _make_valid_checkpoint(tmp_path)
    doc["meta"]["a8_block_size"] = None
    _resign_with_wsha(tmp_path, doc)
    man = FitqManifest.from_dir(tmp_path)
    assert man.a8_block_size is None
    assert man.resolve_a8_block_size(256) is None


def test_weights_sha256_layout_invariance_and_corruption_refusal(tmp_path: Path):
    doc, _ = _make_valid_checkpoint(tmp_path)
    orig_wsha = doc["meta"]["weights_sha256"]

    # Re-sharding (different shard indices and safetensors part names) MUST keep weights_sha256 identical.
    resharded = copy.deepcopy(doc)
    resharded["meta"]["shards"].append(
        {"bytes": 16384, "data_offset": 256, "file": "model-00002.safetensors", "sha256": "b" * 64}
    )
    qrec = resharded["tensors"]["model.layers.0.self_attn.q_proj.weight"]
    qrec["shard"] = 1
    qrec["parts"] = {
        "streams": "renamed/q.streams",
        "s_row": "renamed/q.s_row",
        "out_signs": "renamed/q.out_signs",
    }
    recomputed = compute_weights_sha256_v2(
        resharded["meta"]["tensor_sha256"], resharded["tensors"]
    )
    assert recomputed == orig_wsha
    _sign_and_write_manifest(tmp_path, resharded)
    assert FitqManifest.from_dir(tmp_path).weights_sha256 == orig_wsha

    # Corrupting weights_sha256 (even with valid meta.signature) MUST fail.
    bad_wsha_doc = copy.deepcopy(doc)
    bad_wsha_doc["meta"]["weights_sha256"] = ("0" if orig_wsha[0] != "0" else "1") + orig_wsha[1:]
    _sign_and_write_manifest(tmp_path, bad_wsha_doc)
    with pytest.raises(FitqManifestError, match="meta.weights_sha256 mismatch"):
        FitqManifest.from_dir(tmp_path)


def test_source_files_integrity_and_path_traversal_refusal(tmp_path: Path):
    doc, _ = _make_valid_checkpoint(tmp_path)

    # Tampered config.json must be caught unless verify_source_files=False.
    (tmp_path / "config.json").write_bytes(b'{"model_type":"llama","hidden_size":256}\n')
    with pytest.raises(FitqManifestError, match="integrity mismatch"):
        FitqManifest.from_dir(tmp_path, verify_source_files=True)
    FitqManifest.from_dir(tmp_path, verify_source_files=False)

    # Path traversal and forbidden filenames in meta.source_files must be refused even without byte checks.
    for illegal_name in ("../etc/passwd", "sub/config.json", "fitq_manifest.json", "model.safetensors"):
        bad = copy.deepcopy(doc)
        bad["meta"]["source_files"] = {
            illegal_name: {"bytes": 1, "sha256": "c" * 64}
        }
        _resign_with_wsha(tmp_path, bad)
        with pytest.raises(FitqManifestError, match="Illegal meta.source_files entry name"):
            FitqManifest.from_dir(tmp_path, verify_source_files=False)


@pytest.mark.parametrize("legacy_code", sorted(LEGACY_V1_CODES))
def test_legacy_v1_codes_refused(tmp_path: Path, legacy_code: str):
    doc, _ = _make_valid_checkpoint(tmp_path)
    doc["tensors"]["model.layers.0.self_attn.q_proj.weight"]["code"] = legacy_code
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="illegal FITQ 1.0 code"):
        FitqManifest.from_dir(tmp_path)


@pytest.mark.parametrize("retired_kind", sorted(RETIRED_KINDS))
def test_retired_kinds_refused(tmp_path: Path, retired_kind: str):
    doc, _ = _make_valid_checkpoint(tmp_path)
    doc["tensors"]["model.norm.weight"]["kind"] = retired_kind
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="retired storage kind"):
        FitqManifest.from_dir(tmp_path)


def test_tensor_invariants_and_sign_in_cross_validation(tmp_path: Path):
    # 1. Missing out_signs when rot_out > 1
    doc, _ = _make_valid_checkpoint(tmp_path)
    del doc["tensors"]["model.layers.0.self_attn.q_proj.weight"]["parts"]["out_signs"]
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="parts mismatch"):
        FitqManifest.from_dir(tmp_path)

    # 2. Dangling sign_in reference
    doc, _ = _make_valid_checkpoint(tmp_path)
    doc["tensors"]["model.layers.0.self_attn.q_proj.weight"]["sign_in"] = "L99.in.missing"
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="invalid sign_in"):
        FitqManifest.from_dir(tmp_path)

    # 3. sign_in width mismatch (n != K)
    doc, _ = _make_valid_checkpoint(tmp_path)
    doc["tensors"]["L0.in.attn"]["n"] = 256
    doc["tensors"]["L0.in.attn"]["shape"] = [256]
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="sign_in .* mismatch"):
        FitqManifest.from_dir(tmp_path)

    # 4. rot_in == 1 with non-null sign_in
    doc, _ = _make_valid_checkpoint(tmp_path)
    doc["tensors"]["model.layers.0.self_attn.q_proj.weight"]["rot_in"] = 1
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="rot_in=1 but non-null sign_in"):
        FitqManifest.from_dir(tmp_path)

    # 5. Non-multiple-of-16 packed shape
    doc, _ = _make_valid_checkpoint(tmp_path)
    doc["tensors"]["model.layers.0.self_attn.q_proj.weight"]["shape"] = [120, 128]
    doc["tensors"]["model.layers.0.self_attn.q_proj.weight"]["rot_out"] = 1
    del doc["tensors"]["model.layers.0.self_attn.q_proj.weight"]["parts"]["out_signs"]
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="2D multiples of 16"):
        FitqManifest.from_dir(tmp_path)

    # 6. Out-of-range shard index
    doc, _ = _make_valid_checkpoint(tmp_path)
    doc["tensors"]["model.norm.weight"]["shard"] = 3
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="invalid shard index"):
        FitqManifest.from_dir(tmp_path)

    # 7. Non-positive unit
    doc, _ = _make_valid_checkpoint(tmp_path)
    doc["tensors"]["model.layers.0.self_attn.q_proj.weight"]["unit"] = 0.0
    _resign_with_wsha(tmp_path, doc)
    with pytest.raises(FitqManifestError, match="invalid unit"):
        FitqManifest.from_dir(tmp_path)
