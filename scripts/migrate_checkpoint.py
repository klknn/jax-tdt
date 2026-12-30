"""Convert legacy flat-key TDT checkpoints (.msgpack) to the composed module param tree.

Usage:
    python scripts/migrate_checkpoint.py old/best.msgpack new/best.msgpack
    python scripts/migrate_checkpoint.py checkpoints/ls100_streaming/best.msgpack --in-place
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, cast

import flax.serialization as serialization
import jax
import jax.numpy as jnp

from jax_tdt.features import FeatureConfig
from jax_tdt.model import TDTConfig, build_tdt_model


def _remap_ffn(layer: dict[str, Any], prefix: str) -> dict[str, Any]:
    return {
        "norm": layer[f"{prefix}_norm"],
        "in_proj": layer[f"{prefix}_in"],
        "out_proj": layer[f"{prefix}_out"],
    }


def _remap_encoder(
    enc: dict[str, Any], encoder_type: str, num_layers: int
) -> dict[str, Any]:
    if "frontend" in enc:
        return enc  # Already migrated
    out: dict[str, Any] = {
        "frontend": enc["subsampling"],
        "final_norm": enc["final_norm"],
    }
    for i in range(num_layers):
        old_l = enc[f"layer_{i}"]
        attn = {
            "norm": old_l["attn_norm"],
            "qkv_proj": old_l["self_attn"]["qkv_proj"],
            "out_proj": old_l["self_attn"]["out_proj"],
        }
        if encoder_type == "transformer":
            out[f"blocks_{i}"] = {"attn": attn, "ffn": _remap_ffn(old_l, "ffn")}
        elif encoder_type == "conformer":
            out[f"blocks_{i}"] = {
                "ffn1": _remap_ffn(old_l, "ffn1"),
                "attn": attn,
                "conv": old_l["conv_module"],
                "ffn2": _remap_ffn(old_l, "ffn2"),
                "out_norm": old_l["out_norm"],
            }
        else:
            raise ValueError(f"Unsupported encoder_type={encoder_type!r}")
    return out


def _remap_predictor(
    pred: dict[str, Any], predictor_type: str, num_layers: int
) -> dict[str, Any]:
    if predictor_type == "v2_embed" and "pooler" not in pred:
        return {
            "token_embed": pred["token_embed"],
            "pooler": {
                "pos_vectors": pred["pos_vectors"],
                "out_proj": pred["out_proj"],
                "norm": pred["norm"],
            },
        }
    if predictor_type == "local_transformer":
        out = dict(pred)
        for i in range(num_layers):
            layer_key = f"layer_{i}"
            old_l = dict(out[layer_key])
            if "ffn" not in old_l and "ffn_norm" in old_l:
                old_l["ffn"] = _remap_ffn(old_l, "ffn")
                for k in ("ffn_norm", "ffn_in", "ffn_out"):
                    old_l.pop(k)
                out[layer_key] = old_l
        return out
    return pred


def migrate_checkpoint(src: Path, dst: Path) -> None:
    meta_src = src.with_suffix(".json")
    with open(meta_src, encoding="utf-8") as f:
        meta = json.load(f)

    mcfg_dict = dict(meta["model_config"])
    mcfg_dict["durations"] = tuple(int(d) for d in mcfg_dict["durations"])
    model_cfg = TDTConfig(**mcfg_dict)
    feature_cfg = FeatureConfig(**meta["feature_config"])

    # Decode raw msgpack dict (preserves exact nested structure & array leaves)
    with open(src, "rb") as f:
        raw_params = cast(
            dict[str, Any], serialization.msgpack_restore(f.read())
        )

    migrated = {
        "encoder": _remap_encoder(
            raw_params["encoder"], model_cfg.encoder_type, model_cfg.num_layers
        ),
        "predictor": _remap_predictor(
            raw_params["predictor"],
            model_cfg.predictor_type,
            model_cfg.pred_num_layers,
        ),
        "joiner": raw_params["joiner"],
    }

    # Validate exact pytree structure and tensor shapes against the new composed model
    model = build_tdt_model(model_cfg)
    template = model.init(
        jax.random.PRNGKey(0),
        jnp.zeros((1, 32, feature_cfg.n_mels), dtype=jnp.float32),
        jnp.array([32], dtype=jnp.int32),
        jnp.ones((1, 4), dtype=jnp.int32),
        deterministic=True,
    )["params"]
    validated = serialization.from_state_dict(template, migrated)

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_bin = dst.with_name(dst.name + ".tmp")
    with open(tmp_bin, "wb") as f:
        f.write(serialization.to_bytes(validated))
    os.replace(tmp_bin, dst)

    if dst.resolve() != src.resolve():
        tmp_meta = dst.with_suffix(".json.tmp")
        with open(tmp_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        os.replace(tmp_meta, dst.with_suffix(".json"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Migrate legacy TDT checkpoint to composed layout"
    )
    parser.add_argument(
        "src", type=Path, help="Path to source .msgpack checkpoint"
    )
    parser.add_argument(
        "dst", type=Path, nargs="?", default=None, help="Output .msgpack path"
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite src checkpoint atomically",
    )
    args = parser.parse_args()

    dst = args.src if args.in_place else args.dst
    if dst is None:
        parser.error("Provide dst path or --in-place")
    migrate_checkpoint(args.src, dst)
    print(f"Migrated {args.src} -> {dst} (validated against composed TDTModel)")


if __name__ == "__main__":
    main()
