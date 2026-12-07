"""Train a super-resolution model from a YAML config.

Usage (from src/):
    python train.py --config configs/fast_x2.yaml
    python train.py --config configs/quality_x2.yaml --max-steps 200   # quick smoke test

Outputs:
    <output_dir>/<name>/            training log (train_log.jsonl), best state dict, final metrics
    ../weights/<name>.pt            self-contained bundle used by inference / evaluation
"""

import argparse
import json
from pathlib import Path

import yaml

from dataset.collator import sr_collate_fn
from dataset.sr_dataset import SREvalDataset, SRTrainDataset, VideoClipTrainDataset, VideoEvalDataset
from models import build_model, count_parameters
from utils.checkpoint import load_bundle, save_bundle
from utils.trainer import SRTrainer, TrainConfig


def load_config(path: str) -> dict:
    with open(path) as file:
        return yaml.safe_load(file)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an SR model from a YAML config.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-steps", type=int, default=None, help="Override train.max_steps")
    parser.add_argument("--weights-dir", default="../weights")
    args = parser.parse_args()

    cfg = load_config(args.config)
    name = cfg["name"]
    model_cfg = cfg["model"]
    data_cfg = cfg["data"]
    train_cfg = cfg["train"]
    scale = int(model_cfg["scale"])
    if args.max_steps is not None:
        train_cfg["max_steps"] = args.max_steps

    output_dir = Path(cfg.get("output_dir", "../checkpoints")) / name
    output_dir.mkdir(parents=True, exist_ok=True)

    if data_cfg.get("type", "image") == "video":
        train_dataset = VideoClipTrainDataset(
            root=data_cfg["train_dirs"],
            scale=scale,
            crop_size=data_cfg.get("crop_size", 128),
            degradation=data_cfg.get("degradation"),
            frames=data_cfg.get("frames", 3),
        )
        eval_dataset = VideoEvalDataset(root=data_cfg["eval_video_dir"], scale=scale,
                                        max_frames=data_cfg.get("eval_max_frames", 10),
                                        clips=data_cfg.get("eval_clips"))
    else:
        train_dataset = SRTrainDataset(
            hr_dir=data_cfg["train_dirs"],
            scale=scale,
            crop_size=data_cfg.get("crop_size", 96),
            repeats=data_cfg.get("repeats", 1),
            degradation=data_cfg.get("degradation"),
            cache_images=data_cfg.get("cache_images", False),
        )
        eval_dataset = SREvalDataset(hr_dir=data_cfg["eval_hr_dir"], lr_dir=data_cfg.get("eval_lr_dir"), scale=scale,
                                     degradation=data_cfg.get("eval_degradation"))

    model = build_model(model_cfg["arch"], scale, **(model_cfg.get("kwargs") or {}))
    if model_cfg.get("init_from"):
        # fine-tuning: start from an already trained bundle of the same architecture
        source, source_info = load_bundle(model_cfg["init_from"])
        if source_info["arch"] != model_cfg["arch"] or source_info["scale"] != scale:
            raise ValueError(f"init_from {model_cfg['init_from']} is {source_info['arch']} x{source_info['scale']}")
        model.load_state_dict(source.state_dict())
        print(f"Initialised from {model_cfg['init_from']}")
    print(f"[{name}] {model_cfg['arch']} x{scale} | params: {count_parameters(model):,}")
    print(f"Train samples: {len(train_dataset)} | Eval samples: {len(eval_dataset)}")

    trainer = SRTrainer(
        model=model,
        cfg=TrainConfig.from_dict(train_cfg),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        collate_fn=sr_collate_fn,
        output_dir=output_dir,
    )
    print(f"Device: {trainer.device}")
    print(f"Bicubic-equivalent start: {trainer.evaluate()}")

    print("Starting training...")
    final_metrics = trainer.train()

    bundle_path = save_bundle(Path(args.weights_dir) / f"{name}.pt", trainer.model, model_cfg, name, final_metrics,
                              description=cfg.get("description", ""))
    (output_dir / "final_metrics.json").write_text(json.dumps(final_metrics, indent=2))
    print(f"Training finished. Eval: {final_metrics}")
    print(f"Inference bundle saved to {bundle_path}")


if __name__ == "__main__":
    main()
