# LiDAR + camera fusion for object detection on KITTI

Can a cheap LiDAR check clean up a camera detector's false positives? This project projects KITTI LiDAR point clouds into the camera image, builds a sparse depth map and a 4-channel RGBD tensor, and uses LiDAR coverage inside each box to gate detections from a pretrained DETR-ResNet-50.

**Result:** gating detections on LiDAR coverage **halves false positives (373 → 185)** and raises precision from 26.9% to 33.9%, but recall drops from 77.4% to 53.7%, so F1 moves only +1.7 points. An oracle analysis puts the ceiling for a depth-consistency gate at +5.6 F1 points.

![Precision, recall and F1 across the three pipelines](ablation_bars.png)

## Results

50 KITTI training frames; classes Car, Pedestrian, Cyclist; DETR confidence ≥ 0.7; a match needs IoU ≥ 0.5.

| Pipeline | Precision | Recall | F1 | Mean IoU (TP) | TP | FP | FN |
|---|---|---|---|---|---|---|---|
| Camera-only (DETR-ResNet-50, COCO-pretrained) | 0.269 | 0.774 | 0.399 | 0.784 | 137 | 373 | 40 |
| **+ LiDAR coverage gate** (drop boxes with < 5% LiDAR coverage) | **0.339** | **0.537** | **0.416** | 0.797 | 95 | 185 | 82 |
| + Depth-consistency gate, *oracle* (see note) | 0.394 | 0.537 | 0.455 | 0.797 | 95 | 146 | 82 |

> **About the oracle row:** the third pipeline keeps a box only if its LiDAR depth is within 8 m of a *ground-truth* object's depth. It uses test labels, so it cannot run in a real system. It is reported as an upper bound on what a learned depth-consistency check could add on top of the coverage gate, not as an achievable result.

**LiDAR depth is accurate where it exists:** the median LiDAR depth inside a detected box matches ground-truth depth with a mean absolute error of 0.98 m over 29 matched detections (`depth_accuracy.png`).

## How it works

1. **Projection:** chain the KITTI calibration matrices, `P2 · R0_rect · Tr_velo_to_cam`, to map each LiDAR point to pixel coordinates; drop points behind the camera or outside the image.
2. **Depth map + RGBD:** paint projected depths onto a sparse depth map (the closest point wins per pixel), normalize to [0, 1] at 60 m, and stack it with RGB into an H×W×4 tensor.
3. **Detection:** run `facebook/detr-resnet-50` (Hugging Face) and map COCO classes to KITTI classes.
4. **Gating:** for each box, compute the share of pixels with a LiDAR return and the median depth. Boxes under 5% coverage are flagged depth-uncertain and dropped.
5. **Evaluation:** greedy, confidence-ordered matching against KITTI labels at IoU 0.5, accumulated over 50 frames for all three pipelines.

## Quickstart

```bash
# 1. Get KITTI 3D object detection data (free registration):
#    left color images, Velodyne point clouds, calibration files, training labels
#    https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d
export KITTI_ROOT=/path/to/kitti   # contains data_object_image_2/, data_object_velodyne/, data_object_calib/, training/

# 2. Install
pip install -r requirements.txt

# 3. Run the ablation (≈10–15 min on CPU for 50 frames)
jupyter nbconvert --to notebook --execute evaluation.ipynb
```

`sampleframes.py` (data loading), `cameraonly.py` (the DETR baseline) and `sensorfusion.py` (projection, depth map, gating) are importable modules; the notebooks are the narrated walkthroughs that produced the figures.

## Limitations and what I'd do next

- **The coverage gate trades recall for precision.** It removes real but distant or small objects that LiDAR barely hits. A per-class or distance-aware threshold, or a learned gate, should recover some of that recall.
- **The detector was never adapted to KITTI.** DETR is COCO-pretrained and the camera-only baseline is weak (26.9% precision). Fine-tuning on KITTI would raise the baseline and probably shrink the gain from gating.
- **The oracle gate needs ground truth.** Making it real means predicting a depth for each box from the image (or regressing a 3D box) and checking that prediction against LiDAR.
- **Small evaluation.** 50 frames, about 177 ground-truth objects, a single run. Differences of a few F1 points are within noise at this size.
- **The RGBD tensor is built but not yet consumed by a model.** The obvious next step is a detector that takes depth as a fourth input channel.

## Data

[KITTI Vision Benchmark](https://www.cvlibs.net/datasets/kitti/) (Geiger, Lenz & Urtasun, CVPR 2012), licensed CC BY-NC-SA 3.0. The data is not included in this repo; download it from the KITTI site.

Built as the final project for STATS 507 (University of Michigan, Winter 2026).

## License

MIT for the code in this repository. KITTI data remains under its own license.
