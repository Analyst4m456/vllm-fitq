# SPDX-License-Identifier: Apache-2.0
"""FitqConfig(QuantizationConfig) and vLLM plugin registration for FITQ 2.0."""
from __future__ import annotations

import logging
import re
from collections.abc import Hashable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from safetensors import safe_open

from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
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
        self._hf_to_vllm_mapper: WeightsMapper | None = None
        self._vllm_prefix_to_record: dict[str, FitqTensorRecord] = {}
        self._sign_cpu_cache: dict[str, torch.Tensor] = {}
        self._sign_gpu_cache: dict[tuple[str, torch.device], torch.Tensor] = {}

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
        ckpt_dir = _resolve_checkpoint_dir(model_name, revision=revision)
        self.manifest = FitqManifest.from_dir(
            ckpt_dir,
            manifest_filename=self.manifest_filename,
            allow_partial=self.allow_partial,
            allow_trim=self.allow_trim,
        )
        self._rebuild_vllm_prefix_map()
        logger.info(
            "Loaded FITQ 2.0 manifest from %s (%d tensors, a8_block_size=%s, weights_sha256=%s)",
            ckpt_dir,
            len(self.manifest.tensors),
            self.manifest.a8_block_size,
            self.manifest.weights_sha256[:16],
        )

    @staticmethod
    def get_checkpoint_weight_mapper() -> WeightsMapper:
        """Remap FITQ 2.0 safetensors part names onto vLLM module parameters.

        Also drops alignment pad tensors (`__fitq_pad_*`, `__fitq_shard_pad`) and
        standalone `*.signs` vectors (which FitqConfig loads directly via the manifest).
        """
        return WeightsMapper(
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
        # Handle models whose HF weights live under `model.language_model.` vs `model.`
        if prefix.startswith("model.") and not prefix.startswith("model.language_model."):
            alt = "model.language_model." + prefix[len("model.") :]
            rec = man.get_by_prefix(alt)
            if rec is not None:
                return rec
        if prefix.startswith("language_model."):
            alt = "model." + prefix
            rec = man.get_by_prefix(alt)
            if rec is not None:
                return rec
        return None

    def resolve_linear_records(self, prefix: str) -> list[FitqTensorRecord] | None:
        """Return manifest record(s) for a single or fused vLLM LinearBase module."""
        direct = self._lookup_record(prefix)
        if direct is not None:
            return [direct]

        parent, sep, leaf = prefix.rpartition(".")
        candidates: list[tuple[str, ...]] = []
        packed_map = getattr(self, "packed_modules_mapping", None)
        if isinstance(packed_map, dict) and leaf in packed_map:
            mapped_subs = packed_map[leaf]
            if isinstance(mapped_subs, (list, tuple)) and mapped_subs:
                candidates.append(tuple(mapped_subs))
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

    def load_sign_tensor(self, sign_name: str, device: torch.device) -> torch.Tensor:
        """Load and cache a `signs` U32 bit vector from the safetensors checkpoint."""
        cache_key = (sign_name, device)
        cached = self._sign_gpu_cache.get(cache_key)
        if cached is not None:
            return cached

        cpu_t = self._sign_cpu_cache.get(sign_name)
        if cpu_t is None:
            man = self._require_manifest()
            shard_path, st_key = man.get_sign_part_path(sign_name)
            with safe_open(str(shard_path), framework="pt") as sf:
                cpu_t = sf.get_tensor(st_key).contiguous()
            self._sign_cpu_cache[sign_name] = cpu_t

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
            g0 = find_proj(ep_prefix, 0, gate_aliases)
            d0 = find_proj(ep_prefix, 0, down_aliases)
            if g0 is None or d0 is None:
                continue
            gate_recs: list[FitqTensorRecord] = []
            up_recs: list[FitqTensorRecord] = []
            down_recs: list[FitqTensorRecord] = []
            for e in range(num_experts):
                gr = find_proj(ep_prefix, e, gate_aliases)
                dr = find_proj(ep_prefix, e, down_aliases)
                if gr is None or dr is None:
                    raise FitqManifestError(
                        f"Incomplete FITQ MoE manifest for {prefix}: missing expert {e}"
                    )
                gate_recs.append(gr)
                down_recs.append(dr)
                if up_aliases:
                    ur = find_proj(ep_prefix, e, up_aliases)
                    if ur is None:
                        raise FitqManifestError(
                            f"Incomplete FITQ MoE manifest for {prefix}: missing expert {e} up_proj"
                        )
                    up_recs.append(ur)
            return gate_recs, up_recs, down_recs
        return None

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> QuantizeMethodBase | None:
        from vllm_fitq.embedding import FitqEmbeddingMethod
        from vllm_fitq.linear import FitqLinearMethod
        from vllm_fitq.moe import FitqMoEMethod

        if isinstance(layer, LinearBase):
            recs = self.resolve_linear_records(prefix)
            if not recs or not any(r.is_quantized_linear for r in recs):
                return UnquantizedLinearMethod()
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
                return FitqEmbeddingMethod(self, rec, prefix)
            if isinstance(layer, ParallelLMHead) and rec.is_quantized_linear:
                return FitqLinearMethod(self, [rec], prefix)
            return UnquantizedEmbeddingMethod()

        return None


def register_fitq_config() -> None:
    register_quantization_config("fitq")(FitqConfig)
