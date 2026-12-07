# Models

This document explains the super-resolution (SR) models, how we trained and tested them, and what we
found. [src/README.md](../src/README.md) explains how to use them. Raw numbers are in [results/](../results).

**Contents:** [Overview](#overview) · [Models](#models) · [Data](#data) · [Training](#training) ·
[Evaluation](#evaluation) · [Robot teleoperation](#robot-teleoperation) · [Limitations](#limitations)

## Overview

The models enhance low-resolution camera frames before a VR headset shows them. They must be fast:
a stereo frame has 11.1 ms at 90 Hz and 33.3 ms at 30 FPS. We trained 11 small models for different
needs. A selector picks the best model for a given budget, resolution, stereo mode and device.

Main findings:
1. Every model beats bicubic on every test set.
2. Re-parameterized convolutions give the best quality per millisecond.
3. The temporal model gives the most stable video.
4. On degraded streams, robustness matters more than architecture.
5. Robust models blur clean input, so the right model depends on link quality.
6. Fine-tuning on one robot's footage also helps on another robot.

## Models

Each model predicts a correction that is added to a bicubic upscale. The last layer starts at zero,
so an untrained model equals bicubic.

| Model | Architecture | Params | Use |
|---|---|---|---|
| `tiny_x2` | `fast_sr`, 16 ch x 3 conv | 6.9 K | High-resolution 90 Hz stereo, or CPU only |
| `fast_x2` | `fast_sr`, 32 ch x 4 conv | 32 K | Default for real-time stereo VR |
| `balanced_x2` | `rep_sr`, 40 ch x 6 blocks | 92 K | Best quality per ms |
| `real_x2` | `rep_sr`, strong degradations | 92 K | Noisy or compressed streams |
| `teleop_x2` | `real_x2` fine-tuned on robot video | 92 K | Robot head camera to VR |
| `temporal_x2` | `recurrent_sr`, 48 ch x 6 | 299 K | Stable video |
| `teleop_temporal_x2` | `temporal_x2` fine-tuned on robot video | 299 K | Stable robot video |
| `quality_x2` | `simple_sr`, 64 ch x 16 (EDSR size) | 1.23 M | Best quality on a GPU or offline |
| `fast_x4`, `balanced_x4`, `quality_x4` | Same designs at 4x | 43 K, 105 K, 1.25 M | 4x upscaling |
| `bicubic_x2`, `bicubic_x4` | Bicubic interpolation | 0 | Baseline and last fallback |

The four architectures live in `src/models/`:
- `fast_sr` is a few 3x3 convolutions and one PixelShuffle.
- `rep_sr` trains each convolution as four parallel branches. At load time it merges them into one
  3x3 convolution with the same output. This gives the accuracy of a wider model at the speed of a small one.
- `simple_sr` uses EDSR-style residual blocks.
- `recurrent_sr` uses the current frame, the previous frame and a hidden state. It never needs future
  frames, so it adds no delay. In stereo, each eye keeps its own state.

Robust models (`real_x2`, `teleop_x2`) blur clean input. `temporal_x2` is 2.5x slower than
`balanced_x2`. `quality_x2` is not real time on Apple MPS.

## Data

| Dataset | Use | Amount used |
|---|---|---|
| DIV2K (800 train + 100 valid) | Image training | 9,860 crops of 480x480 |
| Vimeo-90k (mini) | Video training | 2,961 frame triplets |
| Set5, Set14, BSD100, Urban100 | Image tests | 219 images |
| Vid4 | Video test | 4 clips |
| HIW-500 head camera (CC BY 4.0) | Robot training and test | 6 files for training, 1 held-out file for testing |
| Fourier ActionNet head camera (CC BY-NC-SA 4.0) | Unseen-robot test only | 12 clips |

HIW-500 shows a Unitree G1 humanoid in real homes. Its head camera is stereo, 640x480 per eye, 30 FPS.
ActionNet shows a different robot (Fourier GR1) in a lab. We never train on ActionNet.

Training inputs are made on the fly. Each high-resolution crop is downscaled, and random blur, noise,
JPEG compression and brightness changes are added. Most models use mild settings. `real_x2` uses strong
settings (noise up to sigma 12, JPEG down to quality 35).

The "degraded" test condition uses fixed settings: blur sigma 1, noise sigma 5 and JPEG quality 60.
It imitates a low-bandwidth video link.

## Training

Training uses plain PyTorch with Adam, L1 loss and a cosine learning-rate schedule. It runs on CUDA,
Apple MPS or CPU. We keep the checkpoint with the best validation PSNR. Each model is saved as one file
in `weights/`, and its settings are in `src/configs/`.

| Model | Data | Steps | Batch | LR |
|---|---|---|---|---|
| tiny, fast | DIV2K, mild | 30 k | 32 | 1e-3 |
| balanced | DIV2K, mild | 20 k | 32 | 5e-4 |
| real_x2 | DIV2K, strong | 20 k | 32 | 5e-4 |
| quality | DIV2K, mild | 20 k | 16 | 2e-4 |
| temporal_x2 | Vimeo-90k, mild | 25 k | 8 | 3e-4 |
| teleop_x2 | Starts from real_x2; HIW-500 + DIV2K | 8 k | 32 | 2e-4 |
| teleop_temporal_x2 | Starts from temporal_x2; HIW-500 + Vimeo | 8 k | 8 | 1e-4 |

Each model trains in 10 to 30 minutes on an Apple M4 Pro.

## Evaluation

We report PSNR and SSIM on the luminance channel, LPIPS for perceived quality, and flicker for video
stability. Lower LPIPS and lower flicker are better.

**Images** (PSNR in dB, 2x):

| Model | Set5 | Set14 | BSD100 | Urban100 | Urban100 degraded |
|---|---|---|---|---|---|
| bicubic | 33.97 | 30.56 | 29.74 | 27.07 | 24.54 |
| tiny_x2 | 36.65 | 32.47 | 31.33 | 29.50 | 24.97 |
| fast_x2 | 36.99 | 32.75 | 31.56 | 30.12 | 24.97 |
| balanced_x2 | 37.19 | 32.89 | 31.70 | 30.54 | 25.01 |
| real_x2 | 35.27 | 31.79 | 30.82 | 29.30 | **25.64** |
| teleop_x2 | 35.92 | 32.17 | 31.19 | 29.60 | 25.60 |
| temporal_x2 | 37.30 | 32.93 | 31.68 | 30.31 | 25.09 |
| quality_x2 | **37.37** | **33.06** | **31.87** | **30.98** | 25.20 |

At 4x, Set5 PSNR is 28.63 for bicubic, 30.87 for `fast_x4`, 31.21 for `balanced_x4` and 31.61 for `quality_x4`.

**Video** (PSNR in dB, flicker in brackets):

| Model | Vid4, clean | Robot stereo, degraded | Unseen robot, degraded |
|---|---|---|---|
| bicubic | 28.75 (8.53) | 32.97 (5.36) | 30.11 (5.06) |
| fast_x2 | 30.95 (7.09) | 33.20 (5.41) | 30.54 (5.23) |
| balanced_x2 | 31.36 (6.94) | 33.32 (5.31) | 30.64 (5.13) |
| real_x2 | 30.30 (7.71) | 34.59 (4.44) | 31.79 (4.32) |
| teleop_x2 | 30.70 (7.41) | **34.84 (4.33)** | **31.85** (4.34) |
| temporal_x2 | **31.77 (6.72)** | 33.97 (4.69) | 31.17 (4.62) |
| teleop_temporal_x2 | 31.62 (6.81) | 34.40 (4.41) | 31.58 (4.36) |
| quality_x2 | 31.54 (6.85) | 33.91 (4.75) | 31.03 (4.70) |

Both eyes stay consistent. The left-right quality gap is 0.24 to 0.32 dB for every model, including bicubic.

**Speed** (Apple M4 Pro, both eyes in one call):

| Model | 2 x 320x240 | 2 x 640x360 | 2 x 640x480 |
|---|---|---|---|
| tiny_x2 | 1.7 ms | 4.2 ms | 5.7 ms |
| fast_x2 | 3.2 ms | 8.6 ms | 11.6 ms |
| balanced, real, teleop | 8.0 ms | 23.3 ms | 30.9 ms |
| temporal_x2 | 21.4 ms | 64.0 ms | 85.5 ms |
| quality_x2 | 62.9 ms | 188 ms | 251 ms |

CPU times are in `results/cpu/benchmark.md`.

**Selector picks** on this machine:

| Requirement | Model |
|---|---|
| 90 Hz stereo, 640x360 per eye | `fast_x2` |
| 72 Hz stereo, 640x480 per eye | `tiny_x2` |
| Noisy stream, 30 FPS stereo | `real_x2` |
| Robot head camera to VR, 30 FPS stereo | `teleop_x2` |
| Stable webcam video | `temporal_x2` |
| Live 4x | `balanced_x4` |
| Offline 2x or 4x | `quality_x2`, `quality_x4` |

## Robot teleoperation

The team chose this direction on Oct 26, 2026. A humanoid robot's head camera streams to the
operator's VR headset. The stream quality is lowered to keep latency low, and our models restore the
detail on the receiving PC. The plan sends video from a Quest 3 through Unity and WebRTC to a GPU PC,
and then back to the headset. A smaller model may later run on the headset itself.

We built robot training and test sets from HIW-500, and we fine-tuned two models on them. We used
ActionNet only for testing.

Results:
- `teleop_x2` gains 1.9 dB over bicubic on degraded robot video and has the least flicker. It needs
  8 ms per stereo frame.
- It still gains 1.7 dB on the unseen ActionNet robot.
- Most of the gain comes from training on degraded input. Fine-tuning on robot video adds 0.25 to 0.43 dB.
- On clean video, `temporal_x2` and `balanced_x2` are better. The system should switch models based on
  link quality.

### Next steps
1. Build a PC server that receives frames over the network and returns enhanced frames.
2. Record clean, uncompressed footage with the team's stereo camera.
3. Switch models automatically based on measured link quality.
4. Test at full Quest 3 resolution, and enhance only the region the user looks at.
5. Export `tiny_x2` or `fast_x2` to ONNX and test it on the headset.

## Limitations
- We measured speed only on an Apple M4 Pro. We did not test a CUDA GPU or the headset.
- We measured processing time, not the full delay inside a headset.
- The robot datasets are already compressed, so the measured gains are lower than the true gains.
- Only HIW-500 has real stereo test data.
- The test sets are small, so differences below 0.1 dB are not meaningful.
- ONNX export is not tested. TorchScript export is tested.
