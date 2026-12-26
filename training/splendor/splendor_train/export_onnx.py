"""Export a trained Splendor PyTorch checkpoint to ONNX + server metadata JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx
import torch

from splendor_train.model import OnnxExportWrapper, load_checkpoint


def export_to_onnx(
    checkpoint_path: str,
    onnx_output_path: str | None = None,
    description: str | None = None,
    opset: int = 17,
) -> Path:
    core, ckpt = load_checkpoint(checkpoint_path, torch.device("cpu"))
    num_players = int(ckpt.get("config", {}).get("num_players", 2))
    out_path = Path(onnx_output_path or f"../../models/splendor_ppo_{num_players}.onnx")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wrapper = OnnxExportWrapper(core).eval()
    dummy_obs = torch.randn(1, core.obs_dim, dtype=torch.float32)

    # Static batch=1 maximizes graph optimization in pure-Rust `tract-onnx`
    torch.onnx.export(
        wrapper,
        (dummy_obs,),
        str(out_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["logits", "value"],
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(out_path)))

    meta = {
        "game": "Splendor",
        "num_players": num_players,
        "obs_dim": core.obs_dim,
        "action_dim": core.action_dim,
        "value_dim": core.value_dim,
        "parameters": core.count_parameters(),
        "stage": ckpt.get("stage", "unknown"),
        "total_hero_steps": ckpt.get("total_hero_steps", 0),
        "description": description or f"Splendor {num_players}P Neural+MCTS · Maskable PPO",
        "eval": ckpt.get("eval", {}),
    }
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[ONNX] Exported {out_path} ({out_path.stat().st_size / 1024:.1f} KB, {core.count_parameters():,} params) + {meta_path}")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Export Splendor PyTorch checkpoint to ONNX")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--description", type=str, default=None)
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()
    export_to_onnx(args.checkpoint, args.output, args.description, args.opset)


if __name__ == "__main__":
    main()
