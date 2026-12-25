# SPDX-License-Identifier: Apache-2.0
"""Normative FITQ 2.0 conformance tests against Morrowmake/fitq vectors_v2."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors import safe_open

from vllm_fitq import ops
from vllm_fitq.codes import ALL_15_CODE_NAMES, CODE_SPECS
from vllm_fitq.manifest import FitqManifest, FitqManifestError, compute_weights_sha256_v2

VECTORS_DIR_ENV = os.environ.get("FITQ_VECTORS_V2_DIR", "").strip()
VECTORS_DIR = Path(VECTORS_DIR_ENV) if VECTORS_DIR_ENV else None


def _require_vectors_dir() -> Path:
    if VECTORS_DIR is None or not VECTORS_DIR.is_dir():
        pytest.skip(
            "Set FITQ_VECTORS_V2_DIR to a Morrowmake/fitq vectors_v2 directory "
            "to run conformance tests."
        )
    return VECTORS_DIR


def _rowwise_margin(got: np.ndarray, ref: np.ndarray) -> float:
    a = np.asarray(got, dtype=np.float64).reshape(-1, got.shape[-1])
    r = np.asarray(ref, dtype=np.float64).reshape(-1, ref.shape[-1])
    d = np.abs(a - r).max(axis=1)
    m = np.abs(r).max(axis=1)
    assert not np.any(d[m == 0] > 0)
    nz = m > 0
    return float((d[nz] / (2.0**-22 * m[nz])).max()) if np.any(nz) else 0.0


def test_manifest_single_sharded_and_normative_vector():
    vdir = _require_vectors_dir()
    m_single = FitqManifest.from_dir(vdir / "single")
    m_sharded = FitqManifest.from_dir(vdir / "sharded")
    assert m_single.weights_sha256 == m_sharded.weights_sha256

    expected = json.loads((vdir / "EXPECTED.json").read_text(encoding="utf-8"))
    assert m_single.weights_sha256 == expected["files"]["single"]["weights_sha256"]
    assert m_sharded.weights_sha256 == expected["files"]["sharded"]["weights_sha256"]

    # Normative FORMAT.md §1.2 float-free weights_sha256 test vector
    import struct

    u_f32 = struct.unpack(">f", bytes.fromhex("3f40bff2"))[0]
    got_wsha = compute_weights_sha256_v2(
        {
            "L0.in.q": "11" * 32,
            "model.layers.0.self_attn.q_proj.weight": "22" * 32,
        },
        {
            "L0.in.q": {
                "block": 16,
                "kind": "signs",
                "layer": 0,
                "n": 16,
                "parts": {"bits": "L0.in.q.signs"},
                "role": "signs",
                "shape": [16],
                "shard": 0,
            },
            "model.layers.0.self_attn.q_proj.weight": {
                "code": "fq0p5",
                "effort": "1x",
                "kind": "packed",
                "layer": 0,
                "parts": {"s_row": "x", "streams": "y"},
                "role": "attn",
                "rot_in": 16,
                "rot_out": 1,
                "shape": [16, 16],
                "sign_in": "L0.in.q",
                "tile_order": "input_major",
                "unit": u_f32,
                "shard": 1,
            },
        },
    )
    assert got_wsha == "a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_e2e_256x512_all_15_codes():
    vdir = _require_vectors_dir()
    e2e_dir = vdir / "e2e_256x512"
    manifest = FitqManifest.from_dir(e2e_dir)
    exp = json.loads((e2e_dir / "e2e_expected.json").read_text(encoding="utf-8"))
    ref = np.load(e2e_dir / exp["reference_npz"])

    device = torch.device("cuda")
    st_path = e2e_dir / "model.safetensors"

    with safe_open(str(st_path), framework="numpy") as sf:
        sign_in_np = sf.get_tensor(f"{exp['sign_in']}.signs")
        sign_in = torch.from_numpy(sign_in_np.view(np.int32).copy()).to(device)
        X = torch.from_numpy(ref["X"].copy()).to(device)

        # Stage 1: sign_in + FWHT-128 + Block-128 A8 + S_tok
        a_i8, scale, s_tok, block_sum = ops.rot_a8_quant(X, sign_in, rot_in=128, a8_block_size=128)
        assert np.array_equal(a_i8.cpu().numpy(), ref["X_q"]), "Stage 1 X_q bit-exact mismatch"
        assert np.array_equal(
            block_sum.cpu().numpy(), ref["X_block_sum"]
        ), "Stage 1 X_block_sum bit-exact mismatch"
        # Scale should match within 1 ULP (or bit-exact with __fdiv_rn)
        sc_got = scale.cpu().numpy()
        sc_ref = ref["X_scale"]
        assert np.allclose(sc_got, sc_ref, rtol=1e-6, atol=0.0), "Stage 1 X_scale mismatch"

        for code in ALL_15_CODE_NAMES:
            spec = CODE_SPECS[code]
            tname = exp["codes"][code]["tensor"]
            rec = manifest.tensors[tname]
            streams = torch.from_numpy(
                sf.get_tensor(rec.parts["streams"]).view(np.int32).copy()
            ).to(device)
            s_row = torch.from_numpy(sf.get_tensor(rec.parts["s_row"]).copy()).to(device)
            out_signs = torch.from_numpy(
                sf.get_tensor(rec.parts["out_signs"]).view(np.int32).copy()
            ).to(device)

            # 1. Exact int32 block-128 dots (0-diff bit-exact!)
            dots = ops.packed_block_dots(a_i8, streams, spec.code_id, 128).cpu().numpy()
            if spec.needs_s8_xor:
                dot_ref = ref[f"dot_s8__{code}"]
                assert np.array_equal(dots, dot_ref), f"{code}: dot_s8 int32 mismatch"
                dot_u8_recovered = dots + 128 * ref["X_block_sum"][:, None, :]
                assert np.array_equal(dot_u8_recovered, ref[f"dot_u8__{code}"])
            else:
                dot_ref = ref[f"dot_u8__{code}"]
                assert np.array_equal(dots, dot_ref), f"{code}: dot_u8 int32 mismatch"
                got_sha = hashlib.sha256(np.ascontiguousarray(dots, dtype="<i4").tobytes()).hexdigest()
                assert got_sha == exp["codes"][code]["dot_u8_sha256"]

            # 2. Full Stage 2+3+4 via BOTH Regime A (GEMV) and Regime B (MMA)
            for regime in ("gemv", "mma"):
                y_rot = ops.packed_matmul(
                    a_i8,
                    scale,
                    s_tok,
                    streams,
                    s_row,
                    spec.code_id,
                    rec.unit,
                    a8_block_size=128,
                    out_dtype=torch.float32,
                    regime=regime,
                )
                y_out = ops.inv_rot_out(y_rot, out_signs, rot_out=128, out_dtype=torch.float32)

                y_rot_np = y_rot.cpu().numpy()
                y_out_np = y_out.cpu().numpy()

                ref_y_rot = ref[f"y_rot_a8__{code}"]
                ref_y_a8 = ref[f"y_a8__{code}"]
                ref_y_fp32 = ref[f"y_fp32__{code}"]

                assert np.allclose(y_rot_np, ref_y_rot, rtol=1e-5, atol=1e-5), (
                    f"{code} ({regime}): y_rot_a8 max diff = {np.abs(y_rot_np - ref_y_rot).max()}"
                )
                assert np.allclose(y_out_np, ref_y_a8, rtol=1e-5, atol=1e-5), (
                    f"{code} ({regime}): y_a8 max diff = {np.abs(y_out_np - ref_y_a8).max()}"
                )
                rot_margin = _rowwise_margin(y_rot_np, ref_y_rot)
                out_margin = _rowwise_margin(y_out_np, ref_y_a8)
                assert rot_margin <= 8.0, f"{code} ({regime}): y_rot_a8 rowwise margin = {rot_margin}"
                assert out_margin <= 8.0, f"{code} ({regime}): y_a8 rowwise margin = {out_margin}"
                rel_fp32 = float(
                    np.linalg.norm(y_out_np - ref_y_fp32)
                    / max(1e-12, float(np.linalg.norm(ref_y_fp32)))
                )
                assert rel_fp32 < 0.05, f"{code} ({regime}): rel error vs y_fp32 = {rel_fp32}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_vectors_v2_single_all_kinds_dequant_and_tables():
    """Verify packed, plain8, int8row, and short-ring packedrow against vectors_v2/single."""
    vdir = _require_vectors_dir()
    single_dir = vdir / "single"
    manifest = FitqManifest.from_dir(single_dir)
    expected = json.loads((vdir / "EXPECTED.json").read_text(encoding="utf-8"))
    exp_tensors = expected["files"]["single"]["tensors"]
    device = torch.device("cuda")

    with safe_open(str(single_dir / "model.safetensors"), framework="numpy") as sf:
        for tname, rec in manifest.tensors.items():
            if tname not in exp_tensors:
                continue
            et = exp_tensors[tname]
            if rec.kind == "packed":
                spec = CODE_SPECS[rec.code]
                streams = torch.from_numpy(
                    sf.get_tensor(rec.parts["streams"]).view(np.int32).copy()
                ).to(device)
                s_row = torch.from_numpy(sf.get_tensor(rec.parts["s_row"]).copy()).to(device)
                w_rot = ops.dequant_packed_weight(streams, s_row, spec.code_id, rec.unit).cpu().numpy()
                got_sha = hashlib.sha256(
                    np.ascontiguousarray(w_rot, dtype="<f4").tobytes()
                ).hexdigest()
                assert got_sha == et["rotated_f32_sha256"], f"packed {tname} rotated_f32_sha256 mismatch"

            elif rec.kind == "int8row":
                q_u8 = torch.from_numpy(sf.get_tensor(rec.parts["u8"]).copy()).to(device)
                scales = torch.from_numpy(sf.get_tensor(rec.parts["scale"]).copy()).to(device)
                idx = torch.arange(rec.shape[0], device=device, dtype=torch.int64)
                vals = ops.embedding_int8row(idx, q_u8, scales, torch.float32).cpu().numpy()
                got_sha = hashlib.sha256(
                    np.ascontiguousarray(vals, dtype="<f4").tobytes()
                ).hexdigest()
                assert got_sha == et["values_f32_sha256"], f"int8row {tname} values_f32_sha256 mismatch"

            elif rec.kind == "packedrow":
                spec = CODE_SPECS[rec.code]
                streams = torch.from_numpy(
                    sf.get_tensor(rec.parts["streams"]).view(np.int32).copy()
                ).to(device)
                scales = torch.from_numpy(sf.get_tensor(rec.parts["scale"]).copy()).to(device)
                vals = ops.dequant_packedrow(
                    streams, scales, rec.shape[1], spec.code_id, rec.unit, torch.float32
                ).cpu().numpy()
                got_sha = hashlib.sha256(
                    np.ascontiguousarray(vals, dtype="<f4").tobytes()
                ).hexdigest()
                assert got_sha == et["values_f32_sha256"], f"packedrow {tname} values_f32_sha256 mismatch"
                # Also verify indexed embedding_packedrow matches row-for-row
                idx = torch.arange(rec.shape[0], device=device, dtype=torch.int64)
                emb = ops.embedding_packedrow(
                    idx, streams, scales, rec.shape[1], spec.code_id, rec.unit, torch.float32
                ).cpu().numpy()
                assert np.array_equal(emb, vals), f"embedding_packedrow {tname} mismatch"
