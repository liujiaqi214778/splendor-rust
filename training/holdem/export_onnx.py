"""Export a trained Texas Hold'em R-NaD checkpoint to ONNX + server metadata JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import onnx
import torch

_TRAINING_ROOT = str(Path(__file__).resolve().parent.parent)
if _TRAINING_ROOT not in sys.path:
    sys.path.insert(0, _TRAINING_ROOT)

from common import file_sha256  # noqa: E402
from model import OnnxExportWrapper, default_onnx_filename, load_checkpoint


def export_to_onnx(
    checkpoint_path: str | Path,
    onnx_output_path: str | Path | None = None,
    description: str | None = None,
    temperature: float = 1.0,
    opset: int = 17,
) -> Path:
    core, ckpt = load_checkpoint(checkpoint_path, torch.device("cpu"))
    num_players = int(ckpt.get("config", {}).get("num_players", 2))
    default_name = default_onnx_filename(num_players, core.count_parameters())
    out_path = Path(onnx_output_path or (Path("../../models/holdem") / default_name))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    wrapper = OnnxExportWrapper(core).eval()
    dummy_obs = torch.randn(1, core.obs_dim, dtype=torch.float32)

    torch.onnx.export(
        wrapper,
        (dummy_obs,),
        str(out_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["logits", "value"],
        dynamic_axes={"obs": {0: "batch"}, "logits": {0: "batch"}, "value": {0: "batch"}},
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(out_path)))

    meta = {
        "game": "TexasHoldem",
        "arch": "rnad_res_swiglu",
        "inference_mode": "policy_sample",
        "temperature": temperature,
        "num_players": num_players,
        "obs_dim": core.obs_dim,
        "action_dim": core.action_dim,
        "d_model": core.d_model,
        "num_blocks": core.num_blocks,
        "parameters": core.count_parameters(),
        "stage": ckpt.get("stage", "rnad"),
        "profile": ckpt.get("profile", "unknown"),
        "total_hands": ckpt.get("total_hands", 0),
        "total_steps": ckpt.get("total_steps", 0),
        "description": description
        or f"Hold'em {num_players}P R-NaD ({core.count_parameters() / 1e6:.2f}M)",
        "eval": ckpt.get("eval", {}),
        "sha256": file_sha256(out_path),
        "size_bytes": out_path.stat().st_size,
    }
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    print(
        f"[ONNX] Exported {out_path} ({out_path.stat().st_size / 1024:.1f} KB, "
        f"{core.count_parameters():,} params, mode=policy_sample) + {meta_path}"
    )
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Export Texas Hold'em R-NaD checkpoint to ONNX")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--output", type=str, default=None)
    p.add_argument("--description", type=str, default=None)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()
    export_to_onnx(args.checkpoint, args.output, args.description, args.temperature, args.opset)


if __name__ == "__main__":
    main()
