# LiDAR + camera fusion for object detection on KITTI

This project tests whether a simple LiDAR check can remove false positives from a camera-based detector. It projects KITTI LiDAR point clouds into the camera image, builds a sparse depth map and a 4-channel RGBD tensor, and then uses the amount of LiDAR coverage inside each box to filter detections from a pretrained DETR-ResNet-50.

Dropping boxes with little LiDAR coverage cut false positives in half (373 → 185) and raised precision from 26.9% to 33.9%. Recall fell from 77.4% to 53.7%, though, so F1 improved by only 1.7 points. An oracle experiment puts the most that a depth-consistency check could add at 5.6 F1 points.

![Precision, recall and F1 across the three pipelines](ablation_bars.png)

## Results

50 KITTI training frames; classes Car, Pedestrian, Cyclist; DETR confidence ≥ 0.7; a match needs IoU ≥ 0.5.

| Pipeline | Precision | Recall | F1 | Mean IoU (TP) | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| Camera-only (DETR-ResNet-50, COCO-pretrained) | 0.269 | 0.774 | 0.399 | 0.784 | 137 | 373 | 40 |
| **+ LiDAR coverage gate** (drop boxes with < 5% LiDAR coverage) | **0.339** | **0.537** | **0.416** | 0.797 | 95 | 185 | 82 |
| + Depth-consistency gate, *oracle* (see note) | 0.394 | 0.537 | 0.455 | 0.797 | 95 | 146 | 82 |

> Note on the oracle row: the third pipeline keeps a box only if its LiDAR depth is within 8 m of a ground-truth object's depth. Because it uses the test labels, it can't run in a real system. I include it only as an upper bound on what a learned depth check could add on top of the coverage gate.

Where LiDAR returns exist, the depth is accurate. The median LiDAR depth inside a detected box is within 0.98 m of the ground-truth depth on average, across 29 matched detections (`depth_accuracy.png`).

## How it works

1. Project each LiDAR point to pixel coordinates by chaining the KITTI calibration matrices (`P2 · R0_rect · Tr_velo_to_cam`), and drop points that fall behind the camera or outside the image.
2. Write the projected depths into a sparse depth map (the closest point wins when several land on one pixel), normalize to [0, 1] at 60 m, and stack it with RGB into an H×W×4 tensor.
3. Run `facebook/detr-resnet-50` from Hugging Face and map its COCO classes to KITTI classes.
4. For each box, compute the share of pixels that have a LiDAR return and the median depth. Boxes under 5% coverage are dropped.
5. Match detections to KITTI labels greedily in order of confidence at IoU 0.5, and total the results over 50 frames for each pipeline.

## Quickstart

```bash
# 1. Get KITTI 3D object detection data (free registration):
#    left color images, Velodyne point clouds, calibration files, training labels
#    https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d
export KITTI_ROOT=/path/to/kitti   # contains data_object_image_2/, data_object_velodyne/, data_object_calib/, training/

# 2. Install
pip install -r requirements.txt

# 3. Run the evaluation (about 10–15 min on CPU for 50 frames)
jupyter nbconvert --to notebook --execute evaluation.ipynb
```

`sampleframes.py` (data loading), `cameraonly.py` (the DETR baseline) and `sensorfusion.py` (projection, depth map, filtering) can be imported as modules. The notebooks walk through the same steps and produced the figures.

## Limitations and next steps

- The coverage gate trades recall for precision. It removes real objects that are far away or small enough that LiDAR barely hits them. A threshold that depends on class or distance, or a learned gate, should win some of that recall back.
- The detector was never adapted to KITTI. DETR is pretrained on COCO, and the camera-only baseline is weak (26.9% precision). Fine-tuning on KITTI would raise the baseline and would probably shrink the gain from gating.
- The oracle gate needs ground truth. To make it usable, the system would have to predict each box's depth from the image (or regress a 3D box) and compare that prediction with LiDAR.
- The evaluation is small: 50 frames, about 177 ground-truth objects, one run. At this size, differences of a few F1 points are within noise.
- The RGBD tensor is built but no model uses it yet. The next step would be a detector that takes depth as a fourth input channel.

## Data

[KITTI Vision Benchmark](https://www.cvlibs.net/datasets/kitti/) (Geiger, Lenz & Urtasun, CVPR 2012), licensed CC BY-NC-SA 3.0. The data isn't included in this repo; download it from the KITTI site.

Built as the final project for STATS 507 (University of Michigan, Winter 2026).

## License

MIT for the code in this repository. KITTI data remains under its own license.
