| Requirement | Budget | Input per eye | Device | Selected model (predicted ms) | Fallback chain |
|---|---|---|---|---|---|
| VR headset 90 Hz, stereo, 2x | 11.1 ms | 640x360 | cpu | **bicubic_x2** (0.7) | - |
| VR headset 72 Hz, stereo, 2x | 13.9 ms | 640x480 | cpu | **bicubic_x2** (0.9) | - |
| Teleop webcam 30 FPS, stereo, 2x, noisy stream | 33.3 ms | 640x360 | cpu | **bicubic_x2** (0.7) | - |
| Teleop webcam 30 FPS, mono, 2x, temporal stability | 33.3 ms | 320x240 | cpu | **tiny_x2** (12.9) | bicubic_x2 |
| Robot head camera to VR, stereo 30 FPS, 2x (HIW-500 style) | 33.3 ms | 320x240 | cpu | **tiny_x2** (25.7) | bicubic_x2 |
| Live 30 FPS, mono, 4x | 33.3 ms | 320x240 | cpu | **bicubic_x4** (0.4) | - |
| Offline evaluation, 2x (2 s per frame) | 2000.0 ms | 960x540 | cpu | **balanced_x2** (383.4) | fast_x2 -> tiny_x2 -> bicubic_x2 |
| Offline evaluation, 4x (2 s per frame) | 2000.0 ms | 480x270 | cpu | **quality_x4** (678.3) | balanced_x4 -> fast_x4 -> bicubic_x4 |
| VR headset 90 Hz, stereo, 2x | 11.1 ms | 640x360 | mps | **fast_x2** (8.7) | tiny_x2 -> bicubic_x2 |
| VR headset 72 Hz, stereo, 2x | 13.9 ms | 640x480 | mps | **tiny_x2** (5.7) | bicubic_x2 |
| Teleop webcam 30 FPS, stereo, 2x, noisy stream | 33.3 ms | 640x360 | mps | **real_x2** (23.4) | balanced_x2 -> fast_x2 -> tiny_x2 -> bicubic_x2 |
| Teleop webcam 30 FPS, mono, 2x, temporal stability | 33.3 ms | 320x240 | mps | **temporal_x2** (10.7) | balanced_x2 -> fast_x2 -> tiny_x2 -> bicubic_x2 |
| Robot head camera to VR, stereo 30 FPS, 2x (HIW-500 style) | 33.3 ms | 320x240 | mps | **teleop_x2** (8.0) | real_x2 -> balanced_x2 -> tiny_x2 -> bicubic_x2 |
| Live 30 FPS, mono, 4x | 33.3 ms | 320x240 | mps | **balanced_x4** (5.2) | fast_x4 -> bicubic_x4 |
| Offline evaluation, 2x (2 s per frame) | 2000.0 ms | 960x540 | mps | **quality_x2** (211.3) | balanced_x2 -> fast_x2 -> tiny_x2 -> bicubic_x2 |
| Offline evaluation, 4x (2 s per frame) | 2000.0 ms | 480x270 | mps | **quality_x4** (55.5) | balanced_x4 -> fast_x4 -> bicubic_x4 |
