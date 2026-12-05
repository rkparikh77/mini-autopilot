# mini-autopilot

One dashcam frame in; a labelled 3D scene, a bird's-eye map and a steering command out. A road segmentation network and a metric depth model are combined with the camera's known geometry, the depth model's scale error is caught and corrected by fitting the road plane, and the result is checked against what a real driver did on the highway.

**[Explore the 3D scenes in your browser](https://rkparikh77.github.io/mini-autopilot/)**: orbit around point clouds lifted from single frames, and watch the pipeline run on a minute of night highway driving.

![Segmentation on comma10k validation images](results/segmentation.png)

## Results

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

**Depth scale, caught and fixed.** Depth Anything V2's metric outdoor model puts the road 3.44 m below the camera (median over 900 highway frames). comma devices sit about 1.22 m above the road, so its depths are about 2.8x too large on this camera. The pipeline fits a RANSAC plane to the road points and rescales depth so the plane sits at the true height.

**Steering vs the real driver.** On three one-minute night drives on I-280 (comma2k19, never seen in training), the curvature predicted from each frame is compared with the steering-wheel angle on the car's CAN bus:

| Clip | Speed | Correlation with the steering wheel |
|---|---|---|
| hwy0 | 101 km/h | 0.32 |
| hwy1 | 100 km/h | **0.58** |
| hwy2 | 84 km/h | 0.06 |

![Predicted curvature vs the steering wheel](results/steering.png)

It tracks gentle steering, but on the sharp curves the prediction drops to zero: at night the pipeline cannot find road 20 m ahead, and with no road it predicts straight ahead. Lane markings were detected in under 6% of frames. This is the main thing to improve.

Getting this comparison right needed one fix: the CAN steering angle is positive for left turns, while the pipeline's x axis points right. Checked by eye on the frames of largest left and right steering, then converted in `drive.py`.

## How it works

1. **Segmentation** (`train_seg.py`): `segmentation_models_pytorch` U-Net, cross-entropy + Dice loss, flips and colour jitter, data memory-mapped so training never decodes PNGs.
2. **Metric depth** (`scene3d.py`): Depth Anything V2 Metric Outdoor Small via Hugging Face Transformers.
3. **Back-projection**: the comma EON camera's focal length (910 px at 1164x874) turns each pixel and depth into a 3D point, labelled with its segmentation class.
4. **Ground plane**: RANSAC through the road points; its distance from the camera is the camera height, which fixes the depth scale.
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
python -m pytest tests -q
```

To train an existing model for more epochs: `python train_seg.py --encoder resnet34 --init ckpt/seg_resnet34.pt --epochs 10 --out ckpt/seg_resnet34.pt`.

## Caveats

- Trained 6 epochs (2, then 4 more from that checkpoint) to fit a time budget; a longer run should raise lane-marking IoU most.
- All three test drives are at night, which is hard for both segmentation and depth.
- Correlation is a simple measure; the camera sees the road ahead while the driver reacts to it, so the best alignment is searched over a few seconds of lead.
- Not a driving system. A one-afternoon perception study.

## Data and references

- [comma10k](https://github.com/commaai/comma10k) (MIT) and [comma2k19](https://github.com/commaai/comma2k19) (MIT), comma.ai
- [Depth Anything V2](https://arxiv.org/abs/2406.09414) (Yang et al., 2024)
- [U-Net](https://arxiv.org/abs/1505.04597), [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)
- Pure pursuit: Coulter, *Implementation of the Pure Pursuit Path Tracking Algorithm* (CMU, 1992)

Project idea from Volkan's "5 AI projects I'd build if I was actually serious".
