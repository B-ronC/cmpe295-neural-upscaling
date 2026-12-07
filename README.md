# cmpe295-neural-upscaling

This project enhances low-resolution video in real time for VR and robot teleoperation.

A humanoid robot lifts a pillow. Its stereo head camera reaches the VR headset at half resolution
over a weak link (top). Our `teleop_x2` model restores both eyes in about 10 ms (bottom). The overlay
shows the live metrics of the demo.

![Demo screen: received stereo frames (top) and both eyes enhanced by teleop_x2 (bottom), with live metrics](docs/assets/robot_vr_screen.png)

The zoom below shows the gripper and the pillow. Bicubic keeps the noise and the compression blocks.
Our model removes them and comes closer to the original camera frame.

![Zoom on the gripper: received, bicubic, teleop_x2 and the original frame](docs/assets/robot_vr_zoom.png)

A [5-second video](docs/assets/robot_vr_demo.mp4) shows the motion. Run the live demo with
`python sr-webcam-demo/test_ours_cam.py --scenario robot-vr`.

| Folder | Contents |
|---|---|
| `src/` | Model code ([src/README.md](src/README.md)) |
| `docs/MODELS.md` | Model documentation and results |
| `weights/` | 11 trained models and `zoo.json` |
| `results/` | Evaluation and benchmark tables |
| `sr-webcam-demo/` | Webcam demos; `test_ours_cam.py` runs our models |
| `meetings/` | Meeting notes |

## Models

We trained 11 small super-resolution models. A selector picks the best one for a latency budget,
resolution and device.

| Need | Model | Result (Apple M4 Pro) |
|---|---|---|
| 90 Hz stereo VR | `fast_x2` | 3.0 dB better than bicubic; 8.6 ms for two 640x360 eyes |
| Best quality per ms | `balanced_x2` | Within 0.4 dB of a model 13 times larger |
| Noisy stream | `real_x2` | Best on degraded input |
| Stable video | `temporal_x2` | Best video quality and least flicker |
| Robot camera to VR | `teleop_x2` | 1.9 dB better than bicubic on degraded robot video; 8 ms |
| Best quality offline | `quality_x2`, `quality_x4` | Highest scores on every clean test |

Every model beats bicubic on every test set. See [docs/MODELS.md](docs/MODELS.md) for details and
[src/README.md](src/README.md) for usage.

## Quick start

```bash
pip install -r requirements.txt
cd sr-webcam-demo
python test_ours_cam.py                       # webcam demo
python test_ours_cam.py --scenario robot-vr   # robot head camera to VR demo
```
