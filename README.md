# Beyond Static Frames: Temporal Aggregate-and-Restore Vision Transformer for Human Pose Estimation

## News
- **2026-04-09**: :star2:TAR-ViTPose has been selected as a **CVPR 2026 Highlight**.

- **2026-02-21**: :tada:This repo is the official implementation for **Beyond Static Frames: Temporal Aggregate-and-Restore Vision Transformer for Human Pose Estimation**[[arXiv](https://arxiv.org/abs/2603.05929)]. The paper has been accepted to [CVPR 2026](https://cvpr.thecvf.com/Conferences/2026).



## Introduction

Vision Transformers (ViTs) have recently achieved stateof-the-art performance in 2D human pose estimation due to their strong global modeling capability. However, existing ViT-based pose estimators are designed for static images and process each frame independently, thereby ignoring the temporal coherence that exists in video sequences. This limitation often results in unstable predictions, especially in challenging scenes involving motion blur, occlusion, or defocus. In this paper, we propose TAR-ViTPose, a novel Temporal Aggregate-and-Restore Vision Transformer tailored for video-based 2D human pose estimation. TAR-ViTPose enhances static ViT representations by aggregating temporal cues across frames in a plug-and-play manner, leading to more robust and accurate pose estimation. To effectively aggregate joint-specific features that are temporally aligned across frames, we introduce a joint-centric temporal aggregation (JTA) that assigns each joint a learnable query token to selectively attend to its corresponding regions from neighboring frames. Furthermore, we develop a global restoring attention (GRA) to restore the aggregated temporal features back into the token sequence of the current frame, enriching its pose representation while fully preserving global context for precise keypoint localization. Extensive experiments demonstrate that TAR-ViTPose substantially improves upon the single-frame baseline ViTPose, achieving a +2.3 mAP gain on the PoseTrack2017 benchmark. Moreover, our approach outperforms existing stateof-the-art video-based methods, while also achieving a noticeably higher runtime frame rate in real-world applications.

![TAR-ViTPose](./demo/tarvitpose.jpg)

## Weights Download
We provide the model weights trained by the method in this paper, which can be downloaded here.
https://drive.google.com/drive/folders/1zmQaK56IHOJIf1AQ8ZWZbq0UtBRmsPuI?usp=drive_link

## Visualizations
Here are some qualitative results from both the PoseTrack dataset and real-world scenarios:
![TAR-ViTPose](./demo/qualitative.jpg)

## Video Demo
![TAR-ViTPose](./demo/compare_demo.gif)
![TAR-ViTPose](./demo/football.gif)

## Environment

The code is developed and tested under the following environment:

- Python 3.11.6
- PyTorch 2.0.1
- CUDA 11.8

```
conda create -n tarvitpose pyhton=3.11.6
conda activate tarvitpose
conda install pytorch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 pytorch-cuda=11.8 -c pytorch -c nvidia
cd tarvitpose
conda env update --file environment.yml
```

## Usage
To download some auxiliary materials, please refer to [DCPose](https://github.com/Pose-Group/DCPose).

Follow the [**MMPose instruction**](https://mmpose.readthedocs.io/en/latest/installation.html) to install the mmpose.

### Training
```
cd tools
python train.py --config ../configs/posetrack17/tarvitpose.yaml 
```
### Evaluation
```
cd tools
python val.py --config ../configs/posetrack17/tarvitpose.yaml --weights_path /path/to/weights.pt
```
### Video Inference
```
cd tools
python inference.py -c ../configs/posetrack17/tarvitpose.yaml -w /path/to/weights.pt -i input_video.mp4

```

### Batch Video Inference (nested recording folders)

For datasets laid out like `aligment_recorded_data` or `raw_video_test`:

```
<parent_dir>/
  <session>/              # level 1, e.g. 20260518_1
    <recording>/          # level 2, e.g. 20260511_192008
      cam0_*.mp4
      cam1_*.mp4
```

Only `*.mp4` files **directly inside** the level-2 `<recording>/` folder are considered.
Files in deeper subfolders, fisheye videos, and other names are ignored unless matched by `--patterns`.

Outputs are written under each input video's directory:

- `pose_video/<stem>_pose.mp4` — annotated video (H.264, playable in Cursor)
- `<stem>_pose.json` — COCO-format keypoints (same folder as the source `.mp4`)

**Example — `raw_video_test` (cam0 / cam1, one subdir level):**

```bash
cd tools
python batch_inference.py \
  -d /nas/3D头环/raw_video_test \
  --subdir-depth 1 \
  --patterns "cam0_*.mp4,cam1_*.mp4" \
  -c ../configs/posetrack17/configTARViTPoseVitH.yaml \
  -w ../checkpoints/tarvitpose_h_17.pt \
  --frame_batch_size 16 --time --skip-existing
```

**Example — `aligment_recorded_data` (aligned stereo cams, two subdir levels):**

```bash
cd tools
python batch_inference.py \
  -d /nas/3D头环/aligment_recorded_data \
  --patterns "aligned_cam0_*.mp4,aligned_cam1_*.mp4" \
  --include-sessions 20260518_1,20260519_1 \
  -c ../configs/posetrack17/configTARViTPoseVitH.yaml \
  -w ../checkpoints/tarvitpose_h_17.pt \
  --frame_batch_size 16 --skip-existing --time
```

**Useful flags:**

| Flag | Description |
|------|-------------|
| `-d / --parent-dir` | Parent directory (repeatable for multiple roots) |
| `--patterns` | Comma-separated globs on basename (default: `cam0_*.mp4,cam1_*.mp4`) |
| `--subdir-depth` | `1` or `2` — how many folder levels under parent (default: `2`) |
| `--include-sessions` | Only process listed level-1 session folder names |
| `--skip-existing` | Skip if `pose_video/<stem>_pose.mp4` already exists |
| `--dry-run` | List matched videos without running inference |
| `--limit N` | Process at most N videos (for testing) |
| `--output-suffix` | Output suffix (default: `_pose`) |
| `-g / --gpu` | Single CUDA device index (default: `0`; used when `--gpus` is not set) |
| `--gpus` | Comma-separated CUDA indices for multi-GPU parallel inference (videos assigned round-robin; overrides `--gpu`) |

All `inference.py` performance options (`--frame_batch_size`, `--prefetch_frames`, `--no-pipeline`, etc.) are also supported.

- **Single GPU:** the model is loaded **once** and reused for every video in the batch.
- **Multi GPU (`--gpus`):** one worker process per GPU; each GPU loads its own model and processes its assigned videos in parallel. Videos are assigned round-robin (video 0 → GPU 0, video 1 → GPU 1, …).

**Multi-GPU example (3 cards, round-robin):**

```bash
cd tools
python batch_inference.py \
  -d /nas/3D头环/aligment_recorded_data \
  --patterns "aligned_cam0_*.mp4,aligned_cam1_*.mp4" \
  --include-sessions 20260518_1,20260519_1 \
  -c ../configs/posetrack17/configTARViTPoseVitH.yaml \
  -w ../checkpoints/tarvitpose_h_17.pt \
  --gpus 0,1,2 \
  --frame_batch_size 16 --skip-existing --time
```

**Dry-run (preview matches and GPU assignment):**

```bash
python batch_inference.py -d /nas/3D头环/aligment_recorded_data \
  --patterns "aligned_cam0_*.mp4,aligned_cam1_*.mp4" \
  --gpus 0,1,2 --dry-run
```

## Citations

If you find our paper useful in your research, please consider citing:

```bibtex
@InProceedings{fang_2026_tarvitpose,
    author    = {Fang, Hongwei and Cai, Jiahang and Wang, Xun and Yang, Wenwu},
    title     = {Beyond Static Frames: Temporal Aggregate-and-Restore Vision Transformer for Human Pose Estimation},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year      = {2026},
}
```

## Acknowledgment

Our codes are mainly based on [Poseidon](https://github.com/CesareDavidePace/poseidon) and [MMPose](https://mmpose.readthedocs.io/en/latest). Many thanks to the authors!