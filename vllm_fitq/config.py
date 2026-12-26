# SPDX-License-Identifier: Apache-2.0
"""FitqConfig(QuantizationConfig) and vLLM plugin registration for FITQ 2.0."""
from __future__ import annotations

import logging
import re
import weakref
from collections.abc import Hashable, Iterable
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import torch
from safetensors import safe_open

from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    ReplicatedLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import register_quantization_config
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.utils import WeightsMapper

from vllm_fitq.manifest import FitqManifest, FitqManifestError, FitqTensorRecord

if TYPE_CHECKING:
    from transformers import PreTrainedConfig

logger = logging.getLogger(__name__)

# Standard vLLM fused linear module name -> underlying HF checkpoint projection names.
_MERGED_LINEAR_SUBPROJS: dict[str, tuple[str, ...]] = {
    "qkv_proj": ("q_proj", "k_proj", "v_proj"),
    "gate_up_proj": ("gate_proj", "up_proj"),
    "w13": ("w1", "w3"),
    "fused_qkv_a_proj": ("q_a_proj", "kv_a_proj_with_mqa"),
    "in_proj_qkvz": ("in_proj_qkv", "in_proj_z"),
    "in_proj_ba": ("in_proj_b", "in_proj_a"),
    "kv_proj": ("key_proj", "value_proj"),
}

# Common HF <-> vLLM MoE expert projection aliases (e.g., Mixtral w1/w2/w3 vs gate_proj/down_proj/up_proj).
_EXPERT_PROJ_ALIASES: dict[str, tuple[str, ...]] = {
    "w1": ("w1", "gate_proj"),
    "w3": ("w3", "up_proj"),
    "w2": ("w2", "down_proj"),
    "gate_proj": ("gate_proj", "w1"),
    "up_proj": ("up_proj", "w3"),
    "down_proj": ("down_proj", "w2"),
}


def _resolve_checkpoint_dir(model_name: str, revision: str | None = None) -> Path:
    p = Path(model_name)
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    downloaded = snapshot_download(
        repo_id=model_name,
        revision=revision,
        allow_patterns=["fitq_manifest.json", "config.json", "*.safetensors*"],
    )
    return Path(downloaded)


class FitqConfig(QuantizationConfig):
    """vLLM QuantizationConfig for FITQ 2.0 (`version = 2`) checkpoints."""

    # Live FitqConfig instances grouped by (resolved_ckpt_dir, weights_sha256).
    # Needed when vLLM instantiates a separate draft FitqConfig for MTP layers while
    # the draft model's AutoWeightsLoader pulls get_checkpoint_weight_mapper() from
    # the parent/target FitqConfig instance.
    _LIVE_BY_MANIFEST: ClassVar[dict[tuple[str, str], weakref.WeakSet["FitqConfig"]]] = {}

    def __init__(
        self,
        version: str = "2.0",
        tile_order: str = "input_major",
        manifest_filename: str = "fitq_manifest.json",
        allow_partial: bool = False,
        allow_trim: bool = False,
    ) -> None:
        super().__init__()
        if not str(version).startswith("2."):
            raise FitqManifestError(
                f"Unsupported FITQ version {version!r}; vllm-fitq supports FITQ 2.0 only."
            )
        if tile_order != "input_major":
            raise FitqManifestError(
                f"Unsupported FITQ tile_order {tile_order!r}; expected 'input_major'."
            )
        self.fitq_version = str(version)
        self.tile_order = tile_order
        self.manifest_filename = manifest_filename
        self.allow_partial = allow_partial
        self.allow_trim = allow_trim

        self.manifest: FitqManifest | None = None
        self._manifest_key: tuple[str, str] | None = None
        self._model_dtype: torch.dtype = torch.bfloat16
        self._hf_to_vllm_mapper: WeightsMapper | None = None
        self._vllm_prefix_to_record: dict[str, FitqTensorRecord] = {}
        self._sign_cpu_cache: dict[str, torch.Tensor] = {}
        self._sign_gpu_cache: dict[tuple[str, torch.device], torch.Tensor] = {}
        self._signs_by_shard: dict[int, list[tuple[str, str]]] | None = None
        self._preloaded_sign_shards: set[int] = set()
        self._claimed_tensors: set[str] = set()
        self._fused_gate_up_st_map: dict[str, tuple[str, str, str]] = {}
        self._fused_down_st_map: dict[str, str] = {}

    def get_name(self) -> str:
        return "fitq"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return ["fitq_manifest.json"]

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "FitqConfig":
        version = cls.get_from_keys_or(config, ["version"], "2.0")
        tile_order = cls.get_from_keys_or(config, ["tile_order"], "input_major")
        manifest_filename = cls.get_from_keys_or(
            config, ["manifest"], "fitq_manifest.json"
        )
        return cls(
            version=str(version),
            tile_order=str(tile_order),
            manifest_filename=str(manifest_filename),
        )

    def maybe_update_config(
        self,
        model_name: str,
        hf_config: PreTrainedConfig | None = None,
        revision: str | None = None,
    ) -> None:
        if hf_config is not None:
            tc = (
                hf_config.get_text_config()
                if hasattr(hf_config, "get_text_config")
                else hf_config
            )
            dt = getattr(tc, "dtype", None) or getattr(tc, "torch_dtype", None)
            if isinstance(dt, torch.dtype) and dt in (torch.bfloat16, torch.float16):
                self._model_dtype = dt
            elif isinstance(dt, str):
                if dt in ("float16", "fp16"):
                    self._model_dtype = torch.float16
                elif dt in ("bfloat16", "bf16"):
                    self._model_dtype = torch.bfloat16
        ckpt_dir = _resolve_checkpoint_dir(model_name, revision=revision)
        self.manifest = FitqManifest.from_dir(
            ckpt_dir,
            manifest_filename=self.manifest_filename,
            allow_partial=self.allow_partial,
            allow_trim=self.allow_trim,
        )
        mkey = (str(ckpt_dir.resolve()), self.manifest.weights_sha256)
        self._manifest_key = mkey
        self._signs_by_shard = None
        self._preloaded_sign_shards.clear()
        FitqConfig._LIVE_BY_MANIFEST.setdefault(mkey, weakref.WeakSet()).add(self)
        self._rebuild_vllm_prefix_map()
        logger.info(
            "Loaded FITQ 2.0 manifest from %s (%d tensors, a8_block_size=%s, weights_sha256=%s)",
            ckpt_dir,
            len(self.manifest.tensors),
            self.manifest.a8_block_size,
            self.manifest.weights_sha256[:16],
        )

    def _dequantize_unclaimed_tensor(
        self, rec: FitqTensorRecord, parts: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Dequantize an unclaimed FITQ 2.0 quantized tensor to dense model_dtype on CPU.

        Used transparently when an upstream vLLM model constructs an auxiliary linear or
        embedding with `quant_config=None` (e.g. unquantized `VocabParallelEmbedding` or
        hyper-connection mixers) while the FITQ 2.0 checkpoint stores that weight quantized.
        """
        from vllm_fitq import _C, ops
        from vllm_fitq.codes import CODE_SPECS

        dev = (
            torch.device("cuda", torch.cuda.current_device())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        out_dtype = self._model_dtype

        if rec.kind == "packed":
            assert rec.code is not None and rec.unit is not None
            spec = CODE_SPECS[rec.code]
            w = _C.dequant_packed_weight(
                parts["streams"].to(dev, non_blocking=True).contiguous(),
                parts["s_row"].to(dev, non_blocking=True).contiguous(),
                spec.code_id,
                float(rec.unit),
            )
            if rec.rot_in > 1:
                assert rec.sign_in is not None
                sign_in = self.load_sign_tensor(rec.sign_in, dev)
                w = ops.inv_rot_out(w, sign_in, rec.rot_in, torch.float32)
            if rec.rot_out > 1:
                out_signs = parts["out_signs"].to(dev, non_blocking=True).contiguous()
                w = ops.inv_rot_out(
                    w.t().contiguous(), out_signs, rec.rot_out, torch.float32
                ).t().contiguous()
            return w.to(out_dtype).cpu()

        if rec.kind == "plain8":
            w = (
                parts["u8"].to(dev, dtype=torch.float32, non_blocking=True) - 128.0
            ) * parts["s_row"].to(dev, dtype=torch.float32, non_blocking=True).unsqueeze(1)
            if rec.rot_in > 1:
                assert rec.sign_in is not None
                sign_in = self.load_sign_tensor(rec.sign_in, dev)
                w = ops.inv_rot_out(w, sign_in, rec.rot_in, torch.float32)
            if rec.rot_out > 1:
                out_signs = parts["out_signs"].to(dev, non_blocking=True).contiguous()
                w = ops.inv_rot_out(
                    w.t().contiguous(), out_signs, rec.rot_out, torch.float32
                ).t().contiguous()
            return w.to(out_dtype).cpu()

        if rec.kind == "int8row":
            n_rows, d = rec.shape
            out = torch.empty((n_rows, d), dtype=out_dtype, device="cpu")
            u8_t = parts["u8"]
            sc_t = parts["scale"]
            chunk = 16384
            for i in range(0, n_rows, chunk):
                j = min(i + chunk, n_rows)
                q_c = u8_t[i:j].to(dev, dtype=torch.float32)
                s_c = sc_t[i:j].to(dev, dtype=torch.float32).unsqueeze(1)
                out[i:j].copy_(((q_c - 128.0) * s_c).to(out_dtype).cpu())
            return out

        if rec.kind == "packedrow":
            assert rec.code is not None and rec.unit is not None
            spec = CODE_SPECS[rec.code]
            n_rows, d = rec.shape
            out = torch.empty((n_rows, d), dtype=out_dtype, device="cpu")
            st_t = parts["streams"]
            sc_t = parts["scale"]
            chunk = 16384
            for i in range(0, n_rows, chunk):
                j = min(i + chunk, n_rows)
                w_c = ops.dequant_packedrow(
                    st_t[i:j].to(dev).contiguous(),
                    sc_t[i:j].to(dev).contiguous(),
                    d,
                    spec.code_id,
                    float(rec.unit),
                    out_dtype,
                )
                out[i:j].copy_(w_c.cpu())
            return out

        raise FitqManifestError(f"Cannot dequantize unsupported kind={rec.kind!r} for {rec.name!r}")

    def _fitq_checkpoint_transform(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """Stream transform bridging FITQ 2.0 safetensors parts onto vLLM loaders.

        1. Splits FITQ 2.0 native per-expert fused `experts.<e>.gate_up.<part>` into
           zero-copy gate/up halves matching each model's `RoutedExperts` checkpoint names,
           and renames `experts.<e>.down.<part>` accordingly.
        2. Dequantizes unclaimed quantized tensors (modules constructed with `quant_config=None`
           by upstream vLLM models) on-the-fly into dense `model_dtype` weights.
        3. Idempotent across nested `AutoWeightsLoader` passes.
        """
        man = self.manifest
        siblings = (
            list(FitqConfig._LIVE_BY_MANIFEST.get(self._manifest_key, ()))
            if self._manifest_key is not None
            else [self]
        )
        if self not in siblings:
            siblings.append(self)

        claimed: set[str] = set()
        fused_gu: dict[str, tuple[str, str, str]] = {}
        fused_dn: dict[str, str] = {}
        for cfg in siblings:
            claimed.update(cfg._claimed_tensors)
            fused_gu.update(cfg._fused_gate_up_st_map)
            fused_dn.update(cfg._fused_down_st_map)

        # Some vLLM MTP loaders (e.g. Qwen4ExpMTP) remap `mtp.*` -> `model.*` before
        # AutoWeightsLoader applies quant_config.get_checkpoint_weight_mapper().
        # Expose `model.*` aliases for `mtp.*` entries whenever no real `model.*` entry exists.
        for st_name, (g_st, u_st, pkey) in list(fused_gu.items()):
            if st_name.startswith("mtp."):
                alias_st = "model." + st_name[len("mtp.") :]
                if alias_st not in fused_gu:
                    g_al = "model." + g_st[len("mtp.") :] if g_st.startswith("mtp.") else g_st
                    u_al = "model." + u_st[len("mtp.") :] if u_st.startswith("mtp.") else u_st
                    fused_gu[alias_st] = (g_al, u_al, pkey)
        for st_name, dn_t in list(fused_dn.items()):
            if st_name.startswith("mtp."):
                alias_st = "model." + st_name[len("mtp.") :]
                if alias_st not in fused_dn:
                    fused_dn[alias_st] = (
                        "model." + dn_t[len("mtp.") :] if dn_t.startswith("mtp.") else dn_t
                    )

        # Build reverse lookup for unclaimed quantized tensors (skip unused MTP when MTP is off).
        mtp_claimed = any(
            t.startswith(("mtp.", "language_model.mtp.")) for t in claimed
        )
        unclaimed_st_map: dict[str, tuple[FitqTensorRecord, str, str]] = {}
        if man is not None:
            for tname, rec in man.tensors.items():
                if rec.kind not in ("packed", "plain8", "int8row", "packedrow"):
                    continue
                if tname in claimed:
                    continue
                if not mtp_claimed and (
                    rec.role in ("mtp", "mtp_experts")
                    or tname.startswith(("mtp.", "language_model.mtp."))
                ):
                    continue
                for part_key, st_name in rec.parts.items():
                    unclaimed_st_map[st_name] = (rec, part_key, rec.name)
                if rec.name.startswith("mtp."):
                    alias_rec_name = "model." + rec.name[len("mtp.") :]
                    if alias_rec_name not in man.tensors:
                        for part_key, st_name in rec.parts.items():
                            alias_st = (
                                "model." + st_name[len("mtp.") :]
                                if st_name.startswith("mtp.")
                                else st_name
                            )
                            unclaimed_st_map.setdefault(
                                alias_st, (rec, part_key, alias_rec_name)
                            )

        pending_unclaimed: dict[str, dict[str, torch.Tensor]] = {}

        for name, data in weights:
            # 1. Native FITQ 2.0 fused routed expert gate_up -> zero-copy (gate, up) halves.
            gu_info = fused_gu.get(name)
            if gu_info is not None:
                gate_st_name, up_st_name, part_key = gu_info
                if part_key == "streams":
                    half = data.shape[1] // 2
                    yield gate_st_name, data[:, :half, :]
                    yield up_st_name, data[:, half:, :]
                elif part_key in ("u8", "s_row", "out_signs"):
                    half = data.shape[0] // 2
                    yield gate_st_name, data[:half]
                    yield up_st_name, data[half:]
                else:
                    raise FitqManifestError(
                        f"Unexpected part_key={part_key!r} on fused expert tensor {name!r}"
                    )
                continue

            # 2. Native FITQ 2.0 routed expert down -> model's ckpt_down_proj_name.
            dn_target = fused_dn.get(name)
            if dn_target is not None:
                yield dn_target, data
                continue

            # 3. Unclaimed quantized tensor -> buffer parts, dequantize on-the-fly, yield dense weight.
            unc_info = unclaimed_st_map.get(name)
            if unc_info is not None:
                rec, part_key, yield_name = unc_info
                buf = pending_unclaimed.setdefault(yield_name, {})
                buf[part_key] = data
                if len(buf) == len(rec.parts):
                    parts = pending_unclaimed.pop(yield_name)
                    logger.debug(
                        "On-the-fly dequantizing unclaimed FITQ tensor %s -> %s (kind=%s, shape=%s)",
                        rec.name,
                        yield_name,
                        rec.kind,
                        rec.shape,
                    )
                    yield yield_name, self._dequantize_unclaimed_tensor(rec, parts)
                continue

            yield name, data

    def get_checkpoint_weight_mapper(self) -> WeightsMapper:
        """Remap FITQ 2.0 safetensors part names onto vLLM module parameters.

        Also drops alignment pad tensors (`__fitq_pad_*`, `__fitq_shard_pad`) and
        standalone `*.signs` vectors (which FitqConfig loads directly via the manifest).
        """
        return WeightsMapper(
            weights_transforms=[self._fitq_checkpoint_transform],
            orig_to_new_regex={
                re.compile(r"^__fitq_"): None,
                re.compile(r"\.signs$"): None,
            },
            orig_to_new_suffix={
                ".weight.streams": ".streams",
                ".weight.s_row": ".s_row",
                ".weight.out_signs": ".out_signs",
                ".weight.q": ".q",
                ".weight.scales": ".scales",
            },
        )

    def apply_vllm_mapper(self, hf_to_vllm_mapper: WeightsMapper) -> None:
        self._hf_to_vllm_mapper = hf_to_vllm_mapper
        self._rebuild_vllm_prefix_map()

    def _rebuild_vllm_prefix_map(self) -> None:
        self._vllm_prefix_to_record.clear()
        if self.manifest is None or self._hf_to_vllm_mapper is None:
            return
        map_fn = getattr(self._hf_to_vllm_mapper, "map_name", None) or getattr(
            self._hf_to_vllm_mapper, "_map_name", None
        )
        if map_fn is None:
            raise AttributeError(
                f"WeightsMapper {type(self._hf_to_vllm_mapper).__name__} provides "
                "neither map_name nor _map_name"
            )
        for tname, rec in self.manifest.tensors.items():
            if rec.kind == "signs":
                continue
            mapped = map_fn(tname)
            if not mapped:
                continue
            if tname.endswith(".weight") and mapped.endswith(".weight"):
                mapped_prefix = mapped[: -len(".weight")]
            elif mapped.endswith(".weight"):
                mapped_prefix = mapped[: -len(".weight")]
            else:
                mapped_prefix = mapped
            self._vllm_prefix_to_record[mapped_prefix] = rec

    # ---- Manifest lookup helpers ----

    def _require_manifest(self) -> FitqManifest:
        if self.manifest is None:
            raise RuntimeError(
                "FitqConfig.manifest is not initialized; maybe_update_config() was not called."
            )
        return self.manifest

    def _lookup_record(self, prefix: str) -> FitqTensorRecord | None:
        man = self._require_manifest()
        mapped_rec = self._vllm_prefix_to_record.get(prefix)
        if mapped_rec is not None:
            return mapped_rec
        rec = man.get_by_prefix(prefix)
        if rec is not None:
            return rec
        # Handle multimodal / language-model / vision prefix variations between vLLM and HF checkpoints.
        alt_prefixes: list[str] = []
        if prefix.startswith("language_model.model."):
            rest = prefix[len("language_model.model.") :]
            alt_prefixes.extend([f"model.language_model.{rest}", f"model.{rest}"])
        elif prefix.startswith("language_model."):
            rest = prefix[len("language_model.") :]
            alt_prefixes.extend([rest, f"model.language_model.{rest}", f"model.{prefix}"])
        elif prefix.startswith("model.") and not prefix.startswith("model.language_model."):
            alt_prefixes.append("model.language_model." + prefix[len("model.") :])
        elif prefix.startswith("visual."):
            alt_prefixes.append("model." + prefix)
        elif prefix.startswith("mtp.layers."):
            # vLLM numbers MTP layers starting at num_hidden_layers (e.g. mtp.layers.40.*),
            # while checkpoints store them 0-indexed (mtp.layers.0.*).
            parts = prefix.split(".", 3)
            if len(parts) == 4 and parts[2].isdigit() and parts[2] != "0":
                alt_prefixes.append(f"mtp.layers.0.{parts[3]}")

        for alt in alt_prefixes:
            rec = man.get_by_prefix(alt)
            if rec is not None:
                return rec
        return None

    def resolve_linear_records(
        self, prefix: str, layer: torch.nn.Module | None = None
    ) -> list[FitqTensorRecord] | None:
        """Return manifest record(s) for a single or fused vLLM LinearBase module."""
        direct = self._lookup_record(prefix)
        if direct is not None:
            return [direct]

        parent, sep, leaf = prefix.rpartition(".")
        candidates: list[tuple[str, ...]] = []

        # Fused QKV + QSA indexer projection (e.g. Qwen4ExpQSAQKVIndexerLinear, 4 output partitions).
        if (
            leaf == "qkv_proj"
            and layer is not None
            and len(getattr(layer, "output_sizes", ())) == 4
        ):
            candidates.append(("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"))

        packed_map = getattr(self, "packed_modules_mapping", None)
        if isinstance(packed_map, dict) and leaf in packed_map:
            mapped_subs = packed_map[leaf]
            if isinstance(mapped_subs, (list, tuple)) and mapped_subs:
                t_subs = tuple(mapped_subs)
                if t_subs not in candidates:
                    candidates.append(t_subs)
        if leaf in _MERGED_LINEAR_SUBPROJS:
            fallback_subs = _MERGED_LINEAR_SUBPROJS[leaf]
            if fallback_subs not in candidates:
                candidates.append(fallback_subs)

        for sub_names in candidates:
            recs: list[FitqTensorRecord] = []
            for sub in sub_names:
                sub_prefix = f"{parent}{sep}{sub}" if sep else sub
                rec = self._lookup_record(sub_prefix)
                if rec is None:
                    break
                recs.append(rec)
            else:
                return recs
        return None

    def get_linear_format(self, prefix: str) -> Hashable:
        """vLLM main/0.36+ linear format key for mixed-format merged-linear checks."""
        if self.manifest is None:
            return None
        recs = self.resolve_linear_records(prefix)
        if not recs:
            return None
        if len(recs) == 1:
            r = recs[0]
            if not r.is_quantized_linear:
                return None
            return (r.kind, r.code, r.rot_in, r.rot_out, r.sign_in)
        keys = tuple(
            (r.kind, r.code, r.rot_in, r.rot_out, r.sign_in)
            if r.is_quantized_linear
            else None
            for r in recs
        )
        return keys

    def _ensure_signs_by_shard(self) -> dict[int, list[tuple[str, str]]]:
        if self._signs_by_shard is None:
            man = self._require_manifest()
            by_shard: dict[int, list[tuple[str, str]]] = {}
            for sname, srec in man.signs.items():
                by_shard.setdefault(srec.shard, []).append((sname, srec.parts["bits"]))
            self._signs_by_shard = by_shard
        return self._signs_by_shard

    def _preload_sign_shard(self, shard_idx: int) -> None:
        if shard_idx in self._preloaded_sign_shards:
            return
        man = self._require_manifest()
        shard_path = man.checkpoint_dir / man.shards[shard_idx]["file"]
        entries = self._ensure_signs_by_shard().get(shard_idx, ())
        with safe_open(str(shard_path), framework="pt") as sf:
            avail = set(sf.keys()) if self.allow_partial else None
            for sname, st_key in entries:
                if sname in self._sign_cpu_cache:
                    continue
                if avail is not None and st_key not in avail:
                    continue
                self._sign_cpu_cache[sname] = sf.get_tensor(st_key).contiguous()
        self._preloaded_sign_shards.add(shard_idx)

    def load_sign_tensor_cpu(self, sign_name: str) -> torch.Tensor:
        """Load and cache a `signs` U32 bit vector on CPU, preloading its shard once."""
        cpu_t = self._sign_cpu_cache.get(sign_name)
        if cpu_t is not None:
            return cpu_t

        if self._manifest_key is not None:
            for sib in FitqConfig._LIVE_BY_MANIFEST.get(self._manifest_key, ()):
                if sib is not self:
                    sib_t = sib._sign_cpu_cache.get(sign_name)
                    if sib_t is not None:
                        self._sign_cpu_cache[sign_name] = sib_t
                        return sib_t

        man = self._require_manifest()
        rec = man.signs[sign_name]
        self._preload_sign_shard(rec.shard)
        cpu_t = self._sign_cpu_cache.get(sign_name)
        if cpu_t is None:
            shard_path, st_key = man.get_sign_part_path(sign_name)
            with safe_open(str(shard_path), framework="pt") as sf:
                cpu_t = sf.get_tensor(st_key).contiguous()
            self._sign_cpu_cache[sign_name] = cpu_t
        return cpu_t

    def load_sign_tensor(self, sign_name: str, device: torch.device) -> torch.Tensor:
        """Load and cache a `signs` U32 bit vector from the safetensors checkpoint."""
        cache_key = (sign_name, device)
        cached = self._sign_gpu_cache.get(cache_key)
        if cached is not None:
            return cached

        cpu_t = self.load_sign_tensor_cpu(sign_name)
        dev_t = cpu_t.to(device=device, non_blocking=True)
        self._sign_gpu_cache[cache_key] = dev_t
        return dev_t

    def _resolve_moe_expert_records(
        self, layer: RoutedExperts, prefix: str
    ) -> tuple[list[FitqTensorRecord], list[FitqTensorRecord], list[FitqTensorRecord]] | None:
        """Resolve per-expert `(gate_recs, up_recs, down_recs)` for a RoutedExperts layer."""
        num_experts = layer.global_num_experts
        gate_aliases = _EXPERT_PROJ_ALIASES.get(
            layer.ckpt_gate_proj_name, (layer.ckpt_gate_proj_name,)
        )
        down_aliases = _EXPERT_PROJ_ALIASES.get(
            layer.ckpt_down_proj_name, (layer.ckpt_down_proj_name,)
        )
        up_aliases = (
            _EXPERT_PROJ_ALIASES.get(layer.ckpt_up_proj_name, (layer.ckpt_up_proj_name,))
            if layer.ckpt_up_proj_name is not None
            else ()
        )

        # Prefix may end with `.experts` or be the MoE parent; handle both.
        cand_prefixes = [prefix]
        if not prefix.endswith(".experts"):
            cand_prefixes.append(f"{prefix}.experts")

        def find_proj(ep_prefix: str, e: int, aliases: tuple[str, ...]) -> FitqTensorRecord | None:
            for alias in aliases:
                rec = self._lookup_record(f"{ep_prefix}.{e}.{alias}")
                if rec is not None:
                    return rec
            return None

        for ep_prefix in cand_prefixes:
            # 1. Native FITQ 2.0 per-expert fused gate_up + down records (no `.weight` suffix).
            gu0 = self._lookup_record(f"{ep_prefix}.0.gate_up")
            dn0 = self._lookup_record(f"{ep_prefix}.0.down")
            if gu0 is not None and dn0 is not None:
                gate_recs = []
                up_recs = []
                down_recs = []
                gate_name = layer.ckpt_gate_proj_name
                up_name = layer.ckpt_up_proj_name
                down_name = layer.ckpt_down_proj_name
                for e in range(num_experts):
                    gu = self._lookup_record(f"{ep_prefix}.{e}.gate_up")
                    dn = self._lookup_record(f"{ep_prefix}.{e}.down")
                    if gu is None or dn is None:
                        raise FitqManifestError(
                            f"Incomplete FITQ MoE manifest for {prefix}: missing expert {e} gate_up/down"
                        )
                    self._claimed_tensors.add(gu.name)
                    self._claimed_tensors.add(dn.name)
                    if up_name is not None:
                        if len(gu.shape) != 2 or (gu.shape[0] % 2) != 0:
                            raise FitqManifestError(
                                f"FITQ MoE {gu.name!r} has invalid fused gate_up shape {gu.shape}"
                            )
                        half_n = gu.shape[0] // 2
                        half_rec = replace(gu, shape=(half_n, gu.shape[1]))
                        gate_recs.append(half_rec)
                        up_recs.append(half_rec)
                        gu_base = (
                            gu.name[: -len(".gate_up")]
                            if gu.name.endswith(".gate_up")
                            else gu.name
                        )
                        for pkey, st_name in gu.parts.items():
                            st_suf = st_name[len(gu.name) :]
                            self._fused_gate_up_st_map[st_name] = (
                                f"{gu_base}.{gate_name}{st_suf}",
                                f"{gu_base}.{up_name}{st_suf}",
                                pkey,
                            )
                    else:
                        gate_recs.append(gu)
                        gu_base = (
                            gu.name[: -len(".gate_up")]
                            if gu.name.endswith(".gate_up")
                            else gu.name
                        )
                        for _pkey, st_name in gu.parts.items():
                            st_suf = st_name[len(gu.name) :]
                            self._fused_down_st_map[st_name] = f"{gu_base}.{gate_name}{st_suf}"

                    down_recs.append(dn)
                    dn_base = (
                        dn.name[: -len(".down")]
                        if dn.name.endswith(".down")
                        else dn.name
                    )
                    for _pkey, st_name in dn.parts.items():
                        st_suf = st_name[len(dn.name) :]
                        self._fused_down_st_map[st_name] = f"{dn_base}.{down_name}{st_suf}"
                return gate_recs, up_recs, down_recs

            # 2. Separate per-projection expert records (e.g. w1/w3/w2 or gate_proj/up_proj/down_proj).
            g0 = find_proj(ep_prefix, 0, gate_aliases)
            d0 = find_proj(ep_prefix, 0, down_aliases)
            if g0 is None or d0 is None:
                continue
            gate_recs = []
            up_recs = []
            down_recs = []
            for e in range(num_experts):
                gr = find_proj(ep_prefix, e, gate_aliases)
                dr = find_proj(ep_prefix, e, down_aliases)
                if gr is None or dr is None:
                    raise FitqManifestError(
                        f"Incomplete FITQ MoE manifest for {prefix}: missing expert {e}"
                    )
                gate_recs.append(gr)
                down_recs.append(dr)
                self._claimed_tensors.add(gr.name)
                self._claimed_tensors.add(dr.name)
                if up_aliases:
                    ur = find_proj(ep_prefix, e, up_aliases)
                    if ur is None:
                        raise FitqManifestError(
                            f"Incomplete FITQ MoE manifest for {prefix}: missing expert {e} up_proj"
                        )
                    up_recs.append(ur)
                    self._claimed_tensors.add(ur.name)
            return gate_recs, up_recs, down_recs
        return None

    def _linear_tp_compatible(
        self, layer: LinearBase, recs: list[FitqTensorRecord]
    ) -> tuple[bool, str]:
        """Check whether quantized records satisfy FITQ 2.0 TP divisibility on `layer`."""
        k_part = getattr(layer, "input_size_per_partition", None)
        out_parts = getattr(layer, "output_partition_sizes", None)
        tp_size = getattr(layer, "tp_size", 1)
        is_row = isinstance(layer, RowParallelLinear)
        is_rep = isinstance(layer, ReplicatedLinear)
        if k_part is None or out_parts is None:
            return True, ""

        if len(out_parts) == len(recs):
            part_sizes = list(out_parts)
        elif (
            len(out_parts) == 1
            and is_rep
            and sum(r.shape[0] for r in recs) == out_parts[0]
        ):
            part_sizes = [r.shape[0] for r in recs]
        elif (
            not is_row
            and not is_rep
            and all((r.shape[0] % tp_size) == 0 for r in recs)
            and sum(r.shape[0] // tp_size for r in recs) == sum(out_parts)
        ):
            part_sizes = [r.shape[0] // tp_size for r in recs]
        else:
            part_sizes = list(out_parts)

        for idx, rec in enumerate(recs):
            if not rec.is_quantized_linear:
                continue
            if (k_part % 16) != 0:
                return False, f"K_part={k_part} not divisible by 16"
            if rec.rot_in > 1 and (k_part % rec.rot_in) != 0:
                return False, f"K_part={k_part} not divisible by rot_in={rec.rot_in}"
            if is_row and tp_size > 1 and rec.rot_in > 1 and (k_part % 32) != 0:
                return False, f"RowParallel K_part={k_part} not divisible by 32 for sign_in"
            if idx < len(part_sizes):
                part_n = part_sizes[idx]
                if (part_n % 16) != 0:
                    return False, f"N_part={part_n} not divisible by 16"
                if rec.rot_out > 1 and (part_n % rec.rot_out) != 0:
                    return False, f"N_part={part_n} not divisible by rot_out={rec.rot_out}"
                if (
                    rec.rot_out > 1
                    and not is_row
                    and not is_rep
                    and (len(part_sizes) > 1 or tp_size > 1)
                    and (part_n % 32) != 0
                ):
                    return False, f"N_part={part_n} not divisible by 32 for out_signs"
        return True, ""

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        from vllm_fitq.embedding import FitqEmbeddingMethod
        from vllm_fitq.linear import FitqLinearMethod
        from vllm_fitq.moe import FitqMoEMethod

        if isinstance(layer, LinearBase):
            recs = self.resolve_linear_records(prefix, layer=layer)
            if not recs or not any(r.is_quantized_linear for r in recs):
                return UnquantizedLinearMethod()
            ok, reason = self._linear_tp_compatible(layer, recs)
            if not ok:
                logger.info(
                    "FITQ 2.0 TP fallback on %s (%s): loading via on-the-fly dense dequant",
                    prefix,
                    reason,
                )
                return UnquantizedLinearMethod()
            for r in recs:
                self._claimed_tensors.add(r.name)
            return FitqLinearMethod(self, recs, prefix)

        if isinstance(layer, RoutedExperts):
            resolved = self._resolve_moe_expert_records(layer, prefix)
            if resolved is None:
                return UnquantizedFusedMoEMethod(layer.moe_config)
            gate_recs, up_recs, down_recs = resolved
            if not any(r.is_quantized_linear for r in gate_recs + up_recs + down_recs):
                return UnquantizedFusedMoEMethod(layer.moe_config)
            return FitqMoEMethod(
                self,
                layer.moe_config,
                gate_recs=gate_recs,
                up_recs=up_recs,
                down_recs=down_recs,
                prefix=prefix,
            )

        if isinstance(layer, VocabParallelEmbedding):
            rec = self._lookup_record(prefix)
            if (
                rec is None
                and isinstance(layer, ParallelLMHead)
                and self.manifest is not None
            ):
                emb_name = self.manifest.names.get("embedding", "")
                if emb_name:
                    rec = self.manifest.tensors.get(emb_name)
                    if rec is None:
                        emb_prefix = (
                            emb_name[: -len(".weight")]
                            if emb_name.endswith(".weight")
                            else emb_name
                        )
                        rec = self._lookup_record(emb_prefix)
            if rec is None or rec.kind == "exact":
                return UnquantizedEmbeddingMethod()
            if rec.is_quantized_table:
                self._claimed_tensors.add(rec.name)
                return FitqEmbeddingMethod(self, rec, prefix)
            if isinstance(layer, ParallelLMHead) and rec.is_quantized_linear:
                self._claimed_tensors.add(rec.name)
                return FitqLinearMethod(self, [rec], prefix)
            return UnquantizedEmbeddingMethod()

        return None


def register_fitq_config() -> None:
    register_quantization_config("fitq")(FitqConfig)
