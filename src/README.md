# Using the models

This page explains how to run and use the models. [docs/MODELS.md](../docs/MODELS.md) explains what
they are and how well they work. Run all commands from this folder.

## Layout

| Path | Purpose |
|---|---|
| `models/` | Model architectures and the registry |
| `inference/` | The inference engine and the model selector |
| `configs/` | One training config per model |
| `train.py`, `train_all.sh` | Training |
| `prepare_data.py`, `prepare_teleop.py` | Dataset preparation |
| `evaluate.py`, `evaluate_video.py`, `benchmark.py` | Quality and speed tests |
| `model_zoo.py` | Builds `weights/zoo.json` and selects models |
| `upscale.py`, `export.py` | File upscaling and model export |

## Setup

```bash
pip install -r ../requirements.txt     # add `av` for HIW-500 video and `lpips` for LPIPS
python prepare_data.py                  # about 5.5 GB; use --minimal for about 0.7 GB
python prepare_teleop.py                # needs HIW-500 videos in ../data/_dl/hiw500/
```

## Using a model

```python
from inference import load_engine

engine = load_engine("../weights/teleop_x2.pt")         # "bicubic_x2" gives the baseline
sr = engine.upscale_bgr(frame)                           # BGR uint8 frame in, 2x frame out
left_sr, right_sr = engine.upscale_stereo(left, right)   # both eyes in one batch
engine.reset()                                           # temporal models: call on a scene cut
print(engine.last_latency_ms)
```

The engine picks CUDA, Apple MPS or CPU automatically. Temporal models keep a separate state for each eye.

To pick a model for a requirement:

```python
from inference.zoo import select_models
chain = select_models(scale=2, budget_ms=11.1, input_size=(640, 360), stereo=True,
                      device="mps", priority="quality")   # quality, robust, temporal, teleop or speed
```

`chain[0]` is the best model that fits the budget. The rest of the chain lists faster fallbacks.
`input_size` is the low-resolution size of one eye.

Other tasks:

```bash
python upscale.py --model ../weights/balanced_x2.pt --input img.png --output out.png --compare
python export.py --model ../weights/fast_x2.pt          # TorchScript, plus ONNX if `onnx` is installed
cd ../sr-webcam-demo && python test_ours_cam.py         # live demo; add --scenario robot-vr for the robot case
```

Exported models take and return float32 RGB tensors in [0, 1]. A temporal model exports as one step
that takes `(lr, prev_lr, hidden)` and returns `(sr, hidden)`.

## Training

```bash
./train_all.sh --status                 # shows which models are trained
./train_all.sh                          # trains the missing models
python train.py --config configs/teleop_x2.yaml
```

To add a model, register its class in `models/__init__.py` and write a config. Set `model.init_from`
to fine-tune an existing model.

## Evaluation

```bash
python evaluate.py                      # images -> ../results/eval.md
python evaluate_video.py                # Vid4; use --video-root for the robot clips
python benchmark.py --stereo            # speed -> ../results/benchmark.md
python model_zoo.py build               # updates the selector data
```

The tests in `../tests/` stay local and are not in the repository. Run them with `python -m pytest ../tests -q`.
