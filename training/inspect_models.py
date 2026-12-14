"""Inspect local training/inference weight checkpoints offline (not imported by web backend)."""
from pathlib import Path
import json
import torch


def main():
    root = Path(__file__).resolve().parents[1] / "backend" / "models"
    report = {}
    checkpoint_path = root / "resnet_training/checkpoint.pth"
    if checkpoint_path.is_file():
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state = checkpoint.get("model_state_dict", checkpoint)
        report["checkpoint_keys"] = list(checkpoint)
        report["metadata"] = {}
        for key, value in checkpoint.items():
            if key not in ("model_state_dict", "optimizer_state_dict", "scheduler_state_dict"):
                if hasattr(value, "tolist"):
                    value = value.tolist()
                if isinstance(value, (str, int, float, list, tuple, type(None), bool)):
                    report["metadata"][key] = value
        report["important_shapes"] = {
            k: list(v.shape)
            for k, v in state.items()
            if hasattr(v, "shape") and (k.endswith("conv1.weight") or "fc." in k or "head" in k or "classifier" in k)
        }
    best_path = root / "resnet_training/best_model.pth"
    best = torch.load(best_path, map_location="cpu", weights_only=True)
    report["best_keys_tail"] = list(best)[-15:]
    report["best_head_shapes"] = {
        k: list(v.shape)
        for k, v in best.items()
        if hasattr(v, "shape") and not k.startswith("backbone.layer") and not k.startswith("backbone.bn")
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
