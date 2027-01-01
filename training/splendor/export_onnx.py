"""Export a trained Splendor Entity Transformer checkpoint to ONNX + server metadata JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import onnx
import torch

from common.utils import REPO_ROOT, atomic_write_text, atomic_write_via_temp, file_sha256
from model import OnnxExportWrapper, default_onnx_filename, load_checkpoint


def export_to_onnx(
    checkpoint_path: str | Path,
    onnx_output_path: str | Path | None = None,
    description: str | None = None,
    opset: int = 17,
) -> Path:
    core, ckpt = load_checkpoint(checkpoint_path, torch.device("cpu"))
    num_players = int(ckpt.get("config", {}).get("num_players", 2))
    default_name = default_onnx_filename(num_players, core.count_parameters())
    out_path = Path(onnx_output_path or (REPO_ROOT / "models" / "splendor" / default_name))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wrapper = OnnxExportWrapper(core).eval()
    dummy_obs = torch.randn(1, core.obs_dim, dtype=torch.float32)

    # Dynamic batch axis lets `tract-onnx` specialize both [1, obs_dim] and [K, obs_dim] GEMM plans.
    # Export and validate via a same-directory temp file before atomic swap.
    with atomic_write_via_temp(out_path) as tmp_onnx:
        torch.onnx.export(
            wrapper,
            (dummy_obs,),
            str(tmp_onnx),
            export_params=True,
            opset_version=opset,
            do_constant_folding=True,
            input_names=["obs"],
            output_names=["logits", "value"],
            dynamic_axes={"obs": {0: "batch"}, "logits": {0: "batch"}, "value": {0: "batch"}},
            dynamo=False,
        )
        onnx.checker.check_model(onnx.load(str(tmp_onnx)))

    meta = {
        "game": "Splendor",
        "arch": "entity_transformer",
        "num_players": num_players,
        "obs_dim": core.obs_dim,
        "action_dim": core.action_dim,
        "value_dim": core.value_dim,
        "d_model": core.d_model,
        "num_layers": core.num_layers,
        "parameters": core.count_parameters(),
        "stage": ckpt.get("stage", "gumbel_az"),
        "profile": ckpt.get("profile", "unknown"),
        "total_games": ckpt.get("total_games", 0),
        "total_steps": ckpt.get("total_steps", 0),
        "description": description
        or f"Splendor {num_players}P Gumbel AlphaZero · Entity Transformer ({core.count_parameters() / 1e6:.2f}M)",
        "eval": ckpt.get("eval", {}),
        "sha256": file_sha256(out_path),
        "size_bytes": out_path.stat().st_size,
    }
    meta_path = out_path.with_suffix(".meta.json")
    atomic_write_text(meta_path, json.dumps(meta, indent=2) + "\n")

    print(
        f"[ONNX] Exported {out_path} ({out_path.stat().st_size / 1024:.1f} KB, "
        f"{core.count_parameters():,} params) + {meta_path}"
    )
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Export Splendor Entity Transformer checkpoint to ONNX")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--description", type=str, default=None)
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()
    export_to_onnx(args.checkpoint, args.output, args.description, args.opset)


if __name__ == "__main__":
    main()
