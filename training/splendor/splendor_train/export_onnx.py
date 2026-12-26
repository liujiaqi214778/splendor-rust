"""Export a trained Splendor PyTorch checkpoint to ONNX + server metadata JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx
import torch

from splendor_train.model import (
    ACTION_DIM,
    OBS_DIM,
    OnnxExportWrapper,
    SplendorActorCritic,
)


def export_to_onnx(
    checkpoint_path: str,
    onnx_output_path: str,
    description: str | None = None,
    opset: int = 17,
) -> Path:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = ckpt.get("config", {})
    core = SplendorActorCritic(
        obs_dim=cfg.get("obs_dim", OBS_DIM),
        action_dim=cfg.get("action_dim", ACTION_DIM),
        hidden_dim=cfg.get("hidden_dim", 256),
        num_blocks=cfg.get("num_blocks", 2),
    )
    core.load_state_dict(ckpt["model_state"])
    core.eval()

    wrapper = OnnxExportWrapper(core)
    wrapper.eval()

    out_path = Path(onnx_output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    dummy_obs = torch.randn(1, core.obs_dim, dtype=torch.float32)

    # Export with static batch=1 for maximum compatibility & optimization inside Rust `tract-onnx`
    # (and dynamic-free graph folding). Using legacy TorchScript exporter ensures opset 17 parity.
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

    # Validate ONNX protobuf structure
    model_proto = onnx.load(str(out_path))
    onnx.checker.check_model(model_proto)

    # Write companion metadata JSON read by `boardgame-server` BotCatalog
    eval_info = ckpt.get("eval", {})
    if description is None:
        if "vs_heuristic_win_rate" in eval_info:
            wr_h = eval_info["vs_heuristic_win_rate"] * 100.0
            wr_s = eval_info.get("vs_strong_win_rate", 0.0) * 100.0
            description = (
                f"Splendor Neural+MCTS · Maskable PPO "
                f"({wr_h:.0f}% vs Heuristic, {wr_s:.0f}% vs 1-ply)"
            )
        else:
            description = "Splendor Neural+MCTS · Maskable PPO"

    meta = {
        "game": "Splendor",
        "obs_dim": core.obs_dim,
        "action_dim": core.action_dim,
        "parameters": core.count_parameters(),
        "stage": ckpt.get("stage", "unknown"),
        "total_hero_steps": ckpt.get("total_hero_steps", 0),
        "description": description,
        "eval": eval_info,
    }
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    size_kb = out_path.stat().st_size / 1024.0
    print(f"[ONNX] Exported {out_path} ({size_kb:.1f} KB, {core.count_parameters():,} params)")
    print(f"[ONNX] Wrote metadata -> {meta_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Splendor PyTorch checkpoint to ONNX")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, default="../../models/splendor_ppo.onnx")
    parser.add_argument("--description", type=str, default=None)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    export_to_onnx(
        checkpoint_path=args.checkpoint,
        onnx_output_path=args.output,
        description=args.description,
        opset=args.opset,
    )


if __name__ == "__main__":
    main()
