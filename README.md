# mini-autopilot: End-to-End Autonomous Driving with a Generative World Model

**Vision-only self-driving stack in PyTorch: an end-to-end multimodal trajectory planner and an action-conditioned flow-matching world model for closed-loop neural simulation, trained on real highway driving (comma2k19).**

A camera-only driving stack in three layers, each checked against what real drivers did on real highways:

1. **End-to-end planner**: two dashcam frames and the car's speed in, five candidate paths for the next 10 seconds out, each with a confidence. Learned from 3.3 hours of comma2k19 driving.
2. **Action-conditioned world model**: a learned driving simulator. Given 0.8 s of video and how the car will move, it generates the next frame; fed its own output, it dreams the road ahead, and the planner can drive inside it.
3. **Hand-built perception**: road segmentation lifted to a labelled 3D scene and a bird's-eye map, kept as the baseline the learned planner is measured against.

**[See it in your browser](https://rkparikh77.github.io/mini-autopilot/)**: the planner on a night drive it never saw, world-model dreams, and 3D scenes you can orbit.

## Highlights

- **End-to-end planning (imitation learning):** ResNet-18 policy predicts 5 trajectory hypotheses over a 10 s horizon with a winner-takes-all (multi-hypothesis) loss; 0.38 m lateral error at 2 s vs 1.62 m for a constant-heading baseline, and 0.84 median correlation with the real CAN steering on 15 held-out drives.
- **Generative world model:** a 14.9M-parameter U-Net trained with conditional flow matching (rectified flow) in TAESD latent space, with FiLM action conditioning (DIAMOND-style); scored against real camera frames with [wm-bench](https://github.com/rkparikh77/wm-bench) on held-out drives, it beats a copy-last-frame baseline at 1 s (+1.66 dB) and 5 s (+1.01 dB) and ties it one step ahead; 91% of counterfactual steering pairs come out in the commanded order.
- **Closed-loop evaluation:** the planner drives inside the learned neural simulator from generated frames only.
- **3D perception:** semantic segmentation (88.2% mIoU) lifted to labelled point clouds and a bird's-eye view (BEV) with inverse perspective mapping and monocular metric depth (Depth Anything V2); 278 FPS with ONNX Runtime + Core ML.
- **Evaluation rigor:** splits held out by drive, leakage audited, every bug root-caused with a regression test.

## End-to-end planner

`planner.py`: a ResNet-18 (ImageNet weights) with a 6-channel stem takes the frames at t - 0.2 s and t; a head adds speed and outputs K = 5 paths of 10 points (0.5 s to 10 s ahead, metres in the car's frame) plus a confidence per path. Trained winner-takes-all: only the candidate closest to what the driver did is pulled toward it, and the confidence head learns to pick it, so the model keeps distinct options (keep lane, curve, change lane) instead of averaging them. Targets come from the car's own future positions (ECEF pose to the car's frame, `paths.py`). Mirror augmentation flips the image and the path together.

Validation is on **24 segments from 15 whole drives the model never saw** (every 8th drive held out; segments of one drive are consecutive minutes, so a segment split would leak). Scored on the most confident path, not the best of five:

| | Planner | Drive straight at current speed |
|---|---|---|
| Sideways error, 2 s ahead | **0.38 m** | 1.62 m |
| Sideways error, 4 s ahead | **1.15 m** | 4.24 m |
| Sideways error, 10 s ahead | **5.81 m** | 18.32 m |
| Mean position error, all horizons | **3.43 m** | 7.12 m |
| Correlation with the steering wheel (median per segment) | **0.84** | |

On the three night clips the hand-built pipeline was scored on (curvature from the 2 s point vs the CAN steering angle, same time, 10 fps):

| Clip | Planner | Hand-built v1 |
|---|---|---|
| hwy0 | **0.96** | 0.29 |
| hwy1 | **0.94** | 0.56 |
| hwy2 | 0.88* | 0.06 |

\* hwy2 comes from a drive that is in the planner's training set, so its number is not a clean test. hwy0 and hwy1 are from drives it never saw.

## World model

`worldmodel.py`, evaluated by `wm_eval.py` on the held-out drives.

- **Latent space**: frames are compressed 58x by TAESD (a distilled Stable Diffusion autoencoder; about 31 dB reconstruction PSNR on held-out frames, measured by wm-bench) into 4x15x20 latents; the dynamics model never touches pixels.
- **Dynamics**: a 14.9M-parameter U-Net with self-attention denoises the next latent. The 4 context latents (0.8 s) are stacked as input channels; the action (forward, sideways, yaw over the next 0.2 s) and the flow time enter through FiLM, as in DIAMOND (Alonso et al., 2024).
- **Objective**: conditional flow matching (rectified flow), 8 Euler steps to sample.
- **Long dreams**: context latents are noised during training at a level the model is told, so it learns to repair its own small errors; 10% of actions are hidden so it also learns an unconditional prior; EMA weights.

Scored in the autoencoder's own picture space (`wm_eval.py`: the target and the copy-last baseline are both passed through TAESD, so the autoencoder's error cancels and only the dynamics model is measured):

| | World model | Copy the last frame |
|---|---|---|
| PSNR one step (0.2 s) ahead, TAESD-decoded target | **31.2 dB** | 29.4 dB |
| PSNR after 5 s of dreaming, TAESD-decoded target | **23.6 dB** | 22.5 dB |

Scored against the real camera frames ([wm-bench](https://github.com/rkparikh77/wm-bench), 64 episodes from the 15 held-out drives, 95% intervals resampling drives):

| Horizon | World model vs copying the last real frame | vs a blurred last frame |
|---|---|---|
| 0.2 s | +0.20 dB [-0.50, +0.81]: a tie | -0.11 dB [-0.78, +0.41] |
| 1 s | **+1.66 dB** [+0.80, +2.41] | +0.86 dB [-0.08, +1.66] |
| 5 s | **+1.01 dB** [+0.16, +2.09] | +0.28 dB [-0.65, +1.38] |

So the dynamics model predicts the next latent better than repeating the current one, but as a predictor of the real next frame the whole system only pulls ahead of copy-last from about 1 s, and it does not clearly beat a blurred last frame: the autoencoder round trip alone reaches only about 31 dB. In `results/wm_psnr.png` the axis label "vs the real video" means the TAESD-decoded real video.

Action control: from the same start, dreams steered left and right for 2 s should shift the scene opposite ways. Steered 0.1 rad left vs right over 2 s, **91%** of 64 held-out starts turn the commanded way (median 9.5 px of image shift between the two).

![Same start, three steering commands](results/wm_actions.png)
![Real vs dreamed, 5 s](results/wm_rollout.png)

Closed loop: the planner drives inside the dream for 10 s, seeing only generated frames (`results/wm_closed_loop.gif`).

The design follows what Tesla has described publicly (Ashok Elluswamy, ICCV 2025): one end-to-end network from cameras to driving, and a learned world simulator to test it closed-loop. This is a laptop-scale study of those two ideas, not a reproduction of any Tesla system.

## Hand-built perception (v1)

**Segmentation** (U-Net, ResNet-34 encoder pretrained on ImageNet, 6 epochs on comma10k): **88.2% mean IoU** on the 977-image validation split.

| Road | Lane markings | Undrivable | Vehicles and people | Own car |
|---|---|---|---|---|
| 92.5% | 69.7% | 97.2% | 83.4% | 98.3% |

**Speed** (512x384, batch 1, M-series Mac; accuracy re-checked for every runtime, unchanged):

| Runtime | Frames/s |
|---|---|
| ONNX Runtime, Core ML | **278** |
| PyTorch, Apple GPU, fp16 | 89 |
| PyTorch, Apple GPU, fp32 | 71 |
| ONNX Runtime, CPU | 26 |
| Full 3D pipeline (segmentation + depth + ground plane + BEV + steering) | 11 |

**Depth, debugged.** The first release fitted a road plane to Depth Anything V2's metric depth and rescaled all depth by one factor (about 2.8x). That was wrong: the model's depth was fine far away and wrong only near the hood, so one global factor broke distant geometry. The road model now uses flat-road geometry instead: with the camera 1.22 m above the road and the horizon row estimated from the segmentation, a road pixel at row v is z = f * 1.22 / (v - v_horizon) metres away. Learned depth is kept only for things off the road.

**Steering vs the real driver (v1).** On three one-minute night drives on I-280 (comma2k19, never seen in training), the curvature predicted from each frame is compared with the steering-wheel angle on the car's CAN bus:

| Clip | Speed | Correlation with the steering wheel |
|---|---|---|
| hwy0 | 101 km/h | 0.32 |
| hwy1 | 100 km/h | **0.58** |
| hwy2 | 84 km/h | 0.06 |

![Predicted curvature vs the steering wheel](results/steering.png)

It tracks gentle steering, but on the sharp curves the prediction drops to zero: at night the pipeline cannot find road 20 m ahead, and with no road it predicts straight ahead. After the flat-road fix, pure pursuit scored 0.48 / -0.08 / 0.33 and a road-curvature fit 0.06 / 0.53 / -0.31 (same-time correlation): better on some clips, worse on others, never consistent. That is why steering is now learned end to end.

Getting this comparison right needed one fix: the CAN steering angle is positive for left turns, while the pipeline's x axis points right. Checked by eye on the frames of largest left and right steering, then converted in `drive.py`.

## How it works

1. **Segmentation** (`train_seg.py`): `segmentation_models_pytorch` U-Net, cross-entropy + Dice loss, flips and colour jitter, data memory-mapped so training never decodes PNGs.
2. **Road geometry** (`scene3d.py`): horizon row from the top of the segmented road, then flat-road lifting, z = f * h / (v - v_horizon).
3. **Off-road depth**: Depth Anything V2 Metric Outdoor Small (Hugging Face Transformers) for everything that is not road, back-projected with the comma EON focal length (910 px at 1164x874).
4. **Ground plane**: a RANSAC plane through the road points, kept as a check on the camera height.
5. **Bird's-eye view**: points rotated so the road is flat, binned into 0.25 m cells.
6. **Steering**: the lane centre 20 m ahead (from lane markings, falling back to the road's middle), turned into a curvature by pure pursuit, kappa = 2y / L^2.
7. **Speed** (`bench.py`): the same network in PyTorch fp32/fp16, ONNX Runtime CPU and Core ML.

## Run it

```bash
pip install -r requirements.txt
python prep.py --raw /path/to/comma10k
python train_seg.py --encoder resnet34 --epochs 25 --out ckpt/seg_resnet34.pt
python drive.py --seg ckpt/seg_resnet34.pt --encoder resnet34      # needs comma2k19 segments in ../ml-data/comma2k19/hwy*
python bench.py
python render.py --seg ckpt/seg_resnet34.pt --encoder resnet34     # videos, figures, web/scenes
python fetch_comma2k19.py                                          # 200 highway segments from comma2k19 (HTTP range reads, ~6.5 GB)
python planner.py --epochs 20 && python planner_night.py
python worldmodel.py encode && python worldmodel.py train --epochs 40 && python worldmodel.py eval
python -m pytest tests -q
```

To train an existing model for more epochs: `python train_seg.py --encoder resnet34 --init ckpt/seg_resnet34.pt --epochs 10 --out ckpt/seg_resnet34.pt`.

## Caveats

- Trained 6 epochs (2, then 4 more from that checkpoint) to fit a time budget; a longer run should raise lane-marking IoU most.
- All three test drives are at night, which is hard for both segmentation and depth.
- Correlation is a simple measure; the camera sees the road ahead while the driver reacts to it, so the best alignment is searched over a few seconds of lead.
- The planner and world model are trained on 200 highway segments (3.3 hours); city driving is out of scope.
- The world model works at 160x120; dreams get blurry over seconds, as small autoregressive models do.
- Not a driving system. A research study on recorded data.

## Data and references

- [comma10k](https://github.com/commaai/comma10k) (MIT) and [comma2k19](https://github.com/commaai/comma2k19) (MIT), comma.ai
- [Depth Anything V2](https://arxiv.org/abs/2406.09414) (Yang et al., 2024)
- [U-Net](https://arxiv.org/abs/1505.04597), [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)
- [DIAMOND](https://arxiv.org/abs/2405.12399) (Alonso et al., 2024), [flow matching](https://arxiv.org/abs/2210.02747) (Lipman et al., 2023), [rectified flow](https://arxiv.org/abs/2209.03003) (Liu et al., 2023), [TAESD](https://github.com/madebyollin/taesd)
- Multiple-hypothesis trajectory prediction with winner-takes-all loss: [MTP](https://arxiv.org/abs/1809.10732) (Cui et al., 2019)
- Pure pursuit: Coulter, *Implementation of the Pure Pursuit Path Tracking Algorithm* (CMU, 1992)

Project idea from Volkan's "5 AI projects I'd build if I was actually serious".
