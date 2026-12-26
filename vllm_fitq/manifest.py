# SPDX-License-Identifier: Apache-2.0
"""FITQ 2.0 `fitq_manifest.json` parser and normative integrity verifier."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vllm_fitq.codes import (
    LEGACY_V1_CODES,
    RETIRED_KINDS,
    VALID_KINDS_V2,
    get_code_spec,
    packedrow_word_count,
)

KNOWN_REQUIRED_FEATURES_V2: frozenset[str] = frozenset()
_REQUIRED_META_NAMES_KEYS: frozenset[str] = frozenset(
    {"embedding", "experts", "head", "layers"}
)
_FORBIDDEN_META_KEYS: frozenset[str] = frozenset({"sizes", "stats"})
_FORBIDDEN_V2_TENSOR_KEYS: frozenset[str] = frozenset(
    {"L", "kS", "V", "centre", "s_row_dtype"}
)
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SOURCE_FILE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_COMMON_TENSOR_KEYS: frozenset[str] = frozenset(
    {"kind", "layer", "parts", "role", "shape", "shard"}
)


class FitqManifestError(ValueError):
    """Raised when a FITQ 2.0 manifest violates FORMAT.md v2.0 invariants."""


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def canonical_json(obj: Any) -> str:
    """Serialize JSON in canonical ASCII form (FORMAT.md §1.1 / §1.2)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )


def compute_weights_sha256_v2(
    tensor_sha256: dict[str, str], tensors: dict[str, dict[str, Any]]
) -> str:
    """Normative layout-invariant, float-free v2 `weights_sha256` (FORMAT.md §1.2)."""
    logical_tensors: dict[str, dict[str, Any]] = {}
    for name, rec in tensors.items():
        ent: dict[str, Any] = {}
        for k, v in rec.items():
            if k in ("parts", "shard"):
                continue
            if k == "unit" and isinstance(v, (int, float)) and not isinstance(v, bool):
                fv = float(v)
                if not math.isfinite(fv):
                    raise FitqManifestError(f"Non-finite unit in tensor {name!r}: {v!r}")
                ent[k] = struct.pack(">f", fv).hex()
            else:
                ent[k] = v
        logical_tensors[name] = ent
    payload = canonical_json(
        {"tensor_sha256": tensor_sha256, "tensors": logical_tensors}
    ).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def verify_manifest_signature(raw_bytes: bytes, declared_sig: str) -> None:
    """Verify `meta.signature` against the stored canonical manifest bytes."""
    if not isinstance(declared_sig, str) or not _HEX64_RE.match(declared_sig):
        raise FitqManifestError(f"Malformed meta.signature: {declared_sig!r}")
    pat = f'"signature":"{declared_sig}"'.encode("ascii")
    idx = raw_bytes.find(pat)
    if idx < 0:
        raise FitqManifestError("Could not locate meta.signature inside manifest bytes")
    if raw_bytes.find(pat, idx + 1) >= 0:
        raise FitqManifestError("Ambiguous duplicate meta.signature pattern")
    zeroed = (
        raw_bytes[:idx]
        + b'"signature":"'
        + (b"0" * 64)
        + b'"'
        + raw_bytes[idx + len(pat) :]
    )
    got = hashlib.sha256(zeroed).hexdigest()
    if got != declared_sig:
        raise FitqManifestError(
            f"meta.signature mismatch: expected {declared_sig}, computed {got}"
        )


def _sha256_file(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            total += len(chunk)
            h.update(chunk)
    return total, h.hexdigest()


@dataclass(frozen=True, slots=True)
class FitqTensorRecord:
    name: str
    kind: str
    layer: int
    role: str
    shape: tuple[int, ...]
    shard: int
    parts: dict[str, str]
    # Kind-specific optional fields
    code: str | None = None
    effort: str | None = None
    unit: float | None = None
    rot_in: int = 1
    rot_out: int = 1
    sign_in: str | None = None
    tile_order: str | None = None
    dtype: str | None = None
    block: int | None = None
    n: int | None = None

    @property
    def is_quantized_linear(self) -> bool:
        return self.kind in ("packed", "plain8")

    @property
    def is_quantized_table(self) -> bool:
        return self.kind in ("int8row", "packedrow")


class FitqManifest:
    """Validated FITQ 2.0 manifest loaded from a checkpoint directory."""

    def __init__(
        self,
        checkpoint_dir: Path,
        raw_doc: dict[str, Any],
        *,
        allow_partial: bool = False,
        allow_trim: bool = False,
        verify_source_files: bool = True,
    ) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.raw_doc = raw_doc
        self.version: int = 2
        self.tile_order: str = "input_major"
        self.meta: dict[str, Any] = raw_doc["meta"]
        self.a8_block_size: int | None = 128
        self.names: dict[str, str] = {}
        self.shards: list[dict[str, Any]] = []
        self.weights_sha256: str = ""
        self.tensor_sha256: dict[str, str] = {}
        self.tensors: dict[str, FitqTensorRecord] = {}
        self.signs: dict[str, FitqTensorRecord] = {}
        self._by_prefix: dict[str, FitqTensorRecord] = {}

        self._validate_and_index(
            allow_partial=allow_partial,
            allow_trim=allow_trim,
            verify_source_files=verify_source_files,
        )

    @classmethod
    def from_dir(
        cls,
        checkpoint_dir: str | Path,
        manifest_filename: str = "fitq_manifest.json",
        *,
        allow_partial: bool = False,
        allow_trim: bool = False,
        verify_source_files: bool | None = None,
    ) -> "FitqManifest":
        root = Path(checkpoint_dir)
        man_path = root / manifest_filename
        if not man_path.is_file():
            raise FitqManifestError(f"FITQ 2.0 manifest not found: {man_path}")

        raw_bytes = man_path.read_bytes()
        try:
            raw_doc = json.loads(raw_bytes.decode("ascii"))
        except Exception as exc:
            raise FitqManifestError(f"Failed to parse ASCII JSON manifest: {exc}") from exc

        if not isinstance(raw_doc, dict):
            raise FitqManifestError("Manifest root must be a JSON object")

        expected_top = {"format", "meta", "tensors", "tile_order", "version"}
        if set(raw_doc.keys()) != expected_top:
            raise FitqManifestError(
                f"Invalid top-level manifest keys: {sorted(raw_doc.keys())}"
            )
        if raw_doc["format"] != "FITQ":
            raise FitqManifestError(f"Invalid manifest format: {raw_doc['format']!r}")
        if raw_doc["version"] != 2 or isinstance(raw_doc["version"], bool):
            raise FitqManifestError(
                f"Unsupported FITQ container version {raw_doc['version']!r}; only version 2 is supported"
            )
        if raw_doc["tile_order"] != "input_major":
            raise FitqManifestError(
                f"Unsupported tile_order {raw_doc['tile_order']!r}; expected 'input_major'"
            )
        if not isinstance(raw_doc["meta"], dict) or not isinstance(raw_doc["tensors"], dict):
            raise FitqManifestError("Manifest 'meta' and 'tensors' must be JSON objects")

        verify_manifest_signature(raw_bytes, raw_doc["meta"].get("signature", ""))

        if verify_source_files is None:
            verify_source_files = os.environ.get("VLLM_FITQ_SKIP_SOURCE_HASH", "0") != "1"

        return cls(
            root,
            raw_doc,
            allow_partial=allow_partial,
            allow_trim=allow_trim,
            verify_source_files=verify_source_files,
        )

    def _validate_and_index(
        self,
        *,
        allow_partial: bool,
        allow_trim: bool,
        verify_source_files: bool,
    ) -> None:
        meta = self.meta

        # Forbidden meta keys
        for bad_key in _FORBIDDEN_META_KEYS:
            if bad_key in meta:
                raise FitqManifestError(f"Forbidden meta key in FITQ 2.0 manifest: {bad_key!r}")

        # required_features hard-fail check
        req_feats = meta.get("required_features")
        if req_feats is not None:
            if not isinstance(req_feats, list) or any(
                not isinstance(x, str) or not x for x in req_feats
            ):
                raise FitqManifestError(f"Malformed meta.required_features: {req_feats!r}")
            unknown = [f for f in req_feats if f not in KNOWN_REQUIRED_FEATURES_V2]
            if unknown:
                raise FitqManifestError(
                    f"Checkpoint requires unsupported FITQ features: {unknown}"
                )

        # meta.names required
        names = meta.get("names")
        if (
            not isinstance(names, dict)
            or set(names.keys()) != _REQUIRED_META_NAMES_KEYS
            or any(not isinstance(v, str) or not v for v in names.values())
        ):
            raise FitqManifestError(
                f"meta.names must be an object with exact non-empty string keys {sorted(_REQUIRED_META_NAMES_KEYS)}"
            )
        self.names = dict(names)

        # meta.partial required; non-null refused by default
        if "partial" not in meta:
            raise FitqManifestError("Missing required meta.partial key")
        partial = meta["partial"]
        if partial is not None:
            if not isinstance(partial, dict) or not isinstance(partial.get("layers"), list):
                raise FitqManifestError(f"Malformed meta.partial: {partial!r}")
            layers = partial["layers"]
            if (
                any(not isinstance(x, int) or isinstance(x, bool) or x < 0 for x in layers)
                or layers != sorted(set(layers))
            ):
                raise FitqManifestError(f"meta.partial.layers must be sorted distinct non-negative ints: {layers!r}")
            if not allow_partial:
                raise FitqManifestError("Refusing partial FITQ 2.0 checkpoint (meta.partial is not null)")

        # meta.trim optional; non-null refused by default
        trim = meta.get("trim")
        if trim is not None and not (allow_trim or allow_partial):
            raise FitqManifestError("Refusing trimmed FITQ 2.0 checkpoint (meta.trim is not null)")

        # meta.a8_block_size
        if "a8_block_size" in meta:
            a8b = meta["a8_block_size"]
            if a8b is not None:
                if (
                    not isinstance(a8b, int)
                    or isinstance(a8b, bool)
                    or a8b < 16
                    or not _is_pow2(a8b)
                ):
                    raise FitqManifestError(f"Malformed meta.a8_block_size: {a8b!r}")
            self.a8_block_size = a8b
        else:
            self.a8_block_size = 128

        # meta.shards
        shards = meta.get("shards")
        if not isinstance(shards, list) or not shards:
            raise FitqManifestError("meta.shards must be a non-empty list")
        self.shards = shards
        num_shards = len(shards)

        # meta.tensor_sha256 & layout-invariant meta.weights_sha256
        tsha = meta.get("tensor_sha256")
        wsha = meta.get("weights_sha256")
        raw_tensors: dict[str, dict[str, Any]] = self.raw_doc["tensors"]
        if not isinstance(tsha, dict) or set(tsha.keys()) != set(raw_tensors.keys()):
            raise FitqManifestError("meta.tensor_sha256 keys must match manifest tensors")
        for tn, hv in tsha.items():
            if not isinstance(hv, str) or not _HEX64_RE.match(hv):
                raise FitqManifestError(f"Malformed tensor_sha256 for {tn!r}")
        if not isinstance(wsha, str) or not _HEX64_RE.match(wsha):
            raise FitqManifestError(f"Malformed meta.weights_sha256: {wsha!r}")
        computed_wsha = compute_weights_sha256_v2(tsha, raw_tensors)
        if computed_wsha != wsha:
            raise FitqManifestError(
                f"meta.weights_sha256 mismatch: declared {wsha}, computed {computed_wsha}"
            )
        self.tensor_sha256 = dict(tsha)
        self.weights_sha256 = wsha

        # Optional meta.source_files verification
        source_files = meta.get("source_files")
        if source_files is not None:
            if not isinstance(source_files, dict):
                raise FitqManifestError("meta.source_files must be a JSON object")
            for fname, desc in source_files.items():
                self._validate_source_file_entry(fname, desc, verify_bytes=verify_source_files)

        # Validate every tensor record
        for tname, rec in raw_tensors.items():
            parsed = self._parse_tensor_record(tname, rec, num_shards)
            self.tensors[tname] = parsed
            if parsed.kind == "signs":
                self.signs[tname] = parsed
            if tname.endswith(".weight"):
                self._by_prefix[tname[: -len(".weight")]] = parsed

        # Cross-validate sign_in references
        for tname, rec in self.tensors.items():
            if rec.kind in ("packed", "plain8"):
                if rec.rot_in > 1:
                    if rec.sign_in is None or rec.sign_in not in self.signs:
                        raise FitqManifestError(
                            f"Tensor {tname!r} has rot_in={rec.rot_in} but invalid sign_in={rec.sign_in!r}"
                        )
                    srec = self.signs[rec.sign_in]
                    if srec.n != rec.shape[1] or srec.block != rec.rot_in:
                        raise FitqManifestError(
                            f"Tensor {tname!r} sign_in {rec.sign_in!r} mismatch: "
                            f"sign(n={srec.n}, block={srec.block}) vs tensor(K={rec.shape[1]}, rot_in={rec.rot_in})"
                        )
                elif rec.sign_in is not None:
                    raise FitqManifestError(
                        f"Tensor {tname!r} has rot_in=1 but non-null sign_in={rec.sign_in!r}"
                    )

    def _validate_source_file_entry(
        self, fname: str, desc: Any, *, verify_bytes: bool
    ) -> None:
        if (
            not isinstance(fname, str)
            or fname in (".", "..", "fitq_manifest.json")
            or not _SOURCE_FILE_NAME_RE.match(fname)
            or fname.endswith((".safetensors", ".safetensors.index.json", ".fitq", ".fitq.shard"))
        ):
            raise FitqManifestError(f"Illegal meta.source_files entry name: {fname!r}")
        if (
            not isinstance(desc, dict)
            or set(desc.keys()) != {"bytes", "sha256"}
            or not isinstance(desc["bytes"], int)
            or isinstance(desc["bytes"], bool)
            or desc["bytes"] < 0
            or not isinstance(desc["sha256"], str)
            or not _HEX64_RE.match(desc["sha256"])
        ):
            raise FitqManifestError(f"Malformed meta.source_files descriptor for {fname!r}")
        if verify_bytes:
            fpath = self.checkpoint_dir / fname
            if not fpath.is_file():
                raise FitqManifestError(f"Missing source file declared in manifest: {fpath}")
            nbytes, digest = _sha256_file(fpath)
            if nbytes != desc["bytes"] or digest != desc["sha256"]:
                raise FitqManifestError(
                    f"Source file {fname!r} integrity mismatch: "
                    f"got ({nbytes}, {digest}), expected ({desc['bytes']}, {desc['sha256']})"
                )

    def _parse_tensor_record(
        self, name: str, rec: Any, num_shards: int
    ) -> FitqTensorRecord:
        if not isinstance(rec, dict):
            raise FitqManifestError(f"Tensor record {name!r} must be a JSON object")
        for forbidden in _FORBIDDEN_V2_TENSOR_KEYS:
            if forbidden in rec:
                raise FitqManifestError(
                    f"Tensor {name!r} contains forbidden v2 compact-record key {forbidden!r}"
                )
        missing = _COMMON_TENSOR_KEYS - set(rec.keys())
        if missing:
            raise FitqManifestError(f"Tensor {name!r} missing common keys: {sorted(missing)}")

        kind = rec["kind"]
        if kind in RETIRED_KINDS:
            raise FitqManifestError(f"Tensor {name!r} uses retired storage kind {kind!r}")
        if kind not in VALID_KINDS_V2:
            raise FitqManifestError(f"Tensor {name!r} uses unknown storage kind {kind!r}")

        layer = rec["layer"]
        role = rec["role"]
        shape = rec["shape"]
        shard = rec["shard"]
        parts = rec["parts"]

        if not isinstance(layer, int) or isinstance(layer, bool):
            raise FitqManifestError(f"Tensor {name!r} has non-int layer {layer!r}")
        if not isinstance(role, str) or not role:
            raise FitqManifestError(f"Tensor {name!r} has invalid role {role!r}")
        if not isinstance(shape, list) or any(
            not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in shape
        ):
            raise FitqManifestError(f"Tensor {name!r} has invalid shape {shape!r}")
        if (
            not isinstance(shard, int)
            or isinstance(shard, bool)
            or not (0 <= shard < num_shards)
        ):
            raise FitqManifestError(f"Tensor {name!r} has invalid shard index {shard!r}")
        if not isinstance(parts, dict) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in parts.items()
        ):
            raise FitqManifestError(f"Tensor {name!r} has invalid parts map")

        shape_t = tuple(shape)

        if kind == "packed":
            code = rec.get("code")
            if code in LEGACY_V1_CODES:
                raise FitqManifestError(f"Tensor {name!r} uses illegal FITQ 1.0 code {code!r}")
            spec = get_code_spec(str(code))
            if rec.get("tile_order") != "input_major":
                raise FitqManifestError(
                    f"Tensor {name!r} must have tile_order='input_major', got {rec.get('tile_order')!r}"
                )
            if len(shape_t) != 2 or (shape_t[0] % 16) != 0 or (shape_t[1] % 16) != 0:
                raise FitqManifestError(
                    f"Packed tensor {name!r} shape {shape_t} must be 2D multiples of 16"
                )
            N, K = shape_t
            rot_in = int(rec["rot_in"])
            rot_out = int(rec["rot_out"])
            if not _is_pow2(rot_in) or (K % rot_in) != 0:
                raise FitqManifestError(f"Packed tensor {name!r} invalid rot_in={rot_in} for K={K}")
            if not _is_pow2(rot_out) or (N % rot_out) != 0:
                raise FitqManifestError(f"Packed tensor {name!r} invalid rot_out={rot_out} for N={N}")
            unit = float(rec["unit"])
            if not math.isfinite(unit) or unit <= 0.0:
                raise FitqManifestError(f"Packed tensor {name!r} invalid unit={unit}")
            expected_parts = {"streams", "s_row"}
            if rot_out > 1:
                expected_parts.add("out_signs")
            if set(parts.keys()) != expected_parts:
                raise FitqManifestError(
                    f"Packed tensor {name!r} parts mismatch: got {sorted(parts.keys())}, expected {sorted(expected_parts)}"
                )
            return FitqTensorRecord(
                name=name,
                kind=kind,
                layer=layer,
                role=role,
                shape=shape_t,
                shard=shard,
                parts=dict(parts),
                code=spec.name,
                effort=str(rec.get("effort", "")),
                unit=unit,
                rot_in=rot_in,
                rot_out=rot_out,
                sign_in=rec.get("sign_in"),
                tile_order="input_major",
            )

        if kind == "plain8":
            if len(shape_t) != 2 or (shape_t[0] % 16) != 0 or (shape_t[1] % 16) != 0:
                raise FitqManifestError(
                    f"Plain8 tensor {name!r} shape {shape_t} must be 2D multiples of 16"
                )
            N, K = shape_t
            rot_in = int(rec["rot_in"])
            rot_out = int(rec["rot_out"])
            if not _is_pow2(rot_in) or (K % rot_in) != 0:
                raise FitqManifestError(f"Plain8 tensor {name!r} invalid rot_in={rot_in} for K={K}")
            if not _is_pow2(rot_out) or (N % rot_out) != 0:
                raise FitqManifestError(f"Plain8 tensor {name!r} invalid rot_out={rot_out} for N={N}")
            expected_parts = {"u8", "s_row"}
            if rot_out > 1:
                expected_parts.add("out_signs")
            if set(parts.keys()) != expected_parts:
                raise FitqManifestError(
                    f"Plain8 tensor {name!r} parts mismatch: got {sorted(parts.keys())}, expected {sorted(expected_parts)}"
                )
            return FitqTensorRecord(
                name=name,
                kind=kind,
                layer=layer,
                role=role,
                shape=shape_t,
                shard=shard,
                parts=dict(parts),
                rot_in=rot_in,
                rot_out=rot_out,
                sign_in=rec.get("sign_in"),
            )

        if kind == "int8row":
            if len(shape_t) != 2:
                raise FitqManifestError(f"int8row tensor {name!r} must be 2D")
            if set(parts.keys()) != {"scale", "u8"}:
                raise FitqManifestError(f"int8row tensor {name!r} parts mismatch: {sorted(parts.keys())}")
            return FitqTensorRecord(
                name=name,
                kind=kind,
                layer=layer,
                role=role,
                shape=shape_t,
                shard=shard,
                parts=dict(parts),
            )

        if kind == "packedrow":
            if len(shape_t) != 2:
                raise FitqManifestError(f"packedrow tensor {name!r} must be 2D")
            code = rec.get("code")
            if code in LEGACY_V1_CODES:
                raise FitqManifestError(f"packedrow tensor {name!r} uses illegal FITQ 1.0 code {code!r}")
            spec = get_code_spec(str(code))
            packedrow_word_count(shape_t[1], spec)
            unit = float(rec["unit"])
            if not math.isfinite(unit) or unit <= 0.0:
                raise FitqManifestError(f"packedrow tensor {name!r} invalid unit={unit}")
            if set(parts.keys()) != {"scale", "streams"}:
                raise FitqManifestError(f"packedrow tensor {name!r} parts mismatch: {sorted(parts.keys())}")
            return FitqTensorRecord(
                name=name,
                kind=kind,
                layer=layer,
                role=role,
                shape=shape_t,
                shard=shard,
                parts=dict(parts),
                code=spec.name,
                effort=str(rec.get("effort", "")),
                unit=unit,
            )

        if kind == "exact":
            if set(parts.keys()) != {"data"}:
                raise FitqManifestError(f"exact tensor {name!r} parts mismatch: {sorted(parts.keys())}")
            return FitqTensorRecord(
                name=name,
                kind=kind,
                layer=layer,
                role=role,
                shape=shape_t,
                shard=shard,
                parts=dict(parts),
                dtype=str(rec["dtype"]),
            )

        # kind == "signs"
        if set(parts.keys()) != {"bits"}:
            raise FitqManifestError(f"signs tensor {name!r} parts mismatch: {sorted(parts.keys())}")
        n = int(rec["n"])
        block = int(rec["block"])
        if len(shape_t) != 1 or shape_t[0] != n or not _is_pow2(block) or (n % block) != 0:
            raise FitqManifestError(f"signs tensor {name!r} invalid shape/n/block")
        return FitqTensorRecord(
            name=name,
            kind=kind,
            layer=layer,
            role=role,
            shape=shape_t,
            shard=shard,
            parts=dict(parts),
            block=block,
            n=n,
        )

    def get_by_prefix(self, prefix: str) -> FitqTensorRecord | None:
        """Look up a weight tensor record by its vLLM module prefix (with or without `.weight`)."""
        rec = self._by_prefix.get(prefix)
        if rec is not None:
            return rec
        rec = self.tensors.get(f"{prefix}.weight")
        if rec is not None:
            return rec
        return self.tensors.get(prefix)

    def get_sign_part_path(self, sign_name: str) -> tuple[Path, str]:
        """Return ``(shard_path, safetensors_key)`` for a `signs` vector."""
        rec = self.signs[sign_name]
        shard_file = self.shards[rec.shard]["file"]
        return self.checkpoint_dir / shard_file, rec.parts["bits"]

    def resolve_a8_block_size(self, K: int) -> int | None:
        """Normative effective A8 block size for width K (FORMAT.md §4)."""
        if self.a8_block_size is None:
            return None
        largest_pow2_div = K & -K
        return min(self.a8_block_size, largest_pow2_div)
