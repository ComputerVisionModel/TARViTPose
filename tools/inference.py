#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Poseidon multi-frame inference 
------------------------------
"""
import argparse
import fcntl
import gc
import multiprocessing as mp
import os
import random
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from queue import Empty, Queue

import cv2
import numpy as np
import torch
import yaml
from torchvision import transforms
from ultralytics import YOLO
import json
import sys
path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = path
DEFAULT_YOLO_WEIGHTS = os.path.join(PROJECT_ROOT, "yolo_weights", "yolo11x.pt")
print(path)
sys.path.insert(0, path)
from models import TAR_ViTPose

# ─────────────────────── Utility ───────────────────────
USED_KP_IDX = [0, 1, 2, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
USED_KP_COLORS = [
    (180, 105, 255),  # 0 nose
    (255, 144, 30),   # 1 head_bottom
    (205, 90, 106),   # 2 head_top
    (209, 206, 0),    # 3 left_shoulder
    (34, 139, 34),    # 4 right_shoulder
    (255, 255, 0),    # 5 left_elbow
    (50, 205, 50),    # 6 right_elbow
    (238, 238, 175),  # 7 left_wrist
    (144, 238, 144),  # 8 right_wrist
    (63, 133, 205),   # 9 left_hip
    (0, 140, 255),    # 10 right_hip
    (122, 160, 255),  # 11 left_knee
    (0, 165, 255),    # 12 right_knee
    (0, 69, 255),     # 13 left_ankle
    (0, 215, 255),    # 14 right_ankle
]
USED_SKELETON_PAIRS = [
    [1, 2, (64, 214, 85)],
    [1, 4, (64, 214, 85)],
    [1, 3, (64, 214, 85)],
    [4, 6, (87, 180, 211)],
    [6, 8, (87, 180, 211)],
    [3, 5, (87, 180, 211)],
    [5, 7, (87, 180, 211)],
    [4, 10, (147, 72, 172)],
    [3, 9, (147, 72, 172)],
    [10, 12, (171, 113, 47)],
    [12, 14, (171, 113, 47)],
    [9, 11, (171, 113, 47)],
    [11, 13, (171, 113, 47)],
]
COCO_ORDER = [
    0,  # nose  (missing → 0,0,0)
    1,  # head_bottom   ↓
    2,  # head_top  ↓      these three indices are *absent*
    3,  # left_ear   ↓      from PoseTrack-minus-eyes so they
    4,  # right_ear  ↓      will be padded.
    5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16   # same as COCO
]

def to_coco(keypoints15: np.ndarray, conf: float = 2.0) -> list[int]:
    """
    Map the 14 predicted (x,y) pairs to a 17-*3* COCO list.
    The three missing keypoints are zero-filled.
    Visibility is always `conf` (2 = "visible") for predicted points.
    """
    coco = [0]*17*3
    available = {
        0:0, 1:1, 2:2, 5:3, 6:4, 7:5, 8:6, 9:7,
        10:8, 11:9, 12:10, 13:11, 14:12, 15:13, 16:14
    }
    for coco_id, src_pos in available.items():
        x, y = keypoints15[src_pos]
        off = coco_id*3
        coco[off:off+3] = [float(x), float(y), conf]
    return coco

def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)


def default_load_workers() -> int:
    """CPU preprocess worker count for background crop loading."""
    ncpu = os.cpu_count() or 4
    return max(2, min(8, ncpu // 2))


def resolve_num_workers(args) -> int:
    nw = getattr(args, "num_workers", None)
    if nw is None:
        return default_load_workers()
    return max(0, int(nw))


def make_preprocess_pool(num_workers: int, image_size: tuple[int, int]):
    if num_workers <= 0:
        return None
    return ProcessPoolExecutor(
        max_workers=num_workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_preprocess_worker,
        initargs=(image_size,),
    )


def parse_args():
    p = argparse.ArgumentParser("Poseidon multi-frame inference")
    p.add_argument("-c", "--config", required=True, help="path to YAML config")
    p.add_argument("-w", "--weights", required=True, help=".pt checkpoint")
    p.add_argument("-i", "--video_in", required=True, help="input video path")
    p.add_argument("-o", "--video_out", default="output.mp4",
                   help="where to write annotated video")
    p.add_argument("-n", "--window", type=int, default=5,
                   help="number of frames per inference window")
    p.add_argument("-s", "--step", type=int, default=1,
                   help="frame stride between samples")
    p.add_argument("--coco_json", default="sample/predictions.json",
               help="file to store COCO-format results")
    p.add_argument("-g", "--gpu", type=int, default=0, help="CUDA device index")
    p.add_argument("--num_workers", type=int, default=None,
                   help="CPU worker processes for parallel crop preprocessing "
                        f"(default: {default_load_workers()})")
    p.add_argument("--batch_size", type=int, default=8,
                   help="max persons per model forward pass")
    p.add_argument("--max_persons", type=int, default=1,
                   help="max persons to track per frame (by detection confidence)")
    p.add_argument("--frame_batch_size", type=int, default=8,
                   help="number of temporal windows per model forward pass")
    p.add_argument("--prefetch_frames", type=int, default=64,
                   help="background-read frames ahead to overlap decode with GPU")
    p.add_argument("--no-pipeline", action="store_true",
                   help="disable CPU/GPU pipeline overlap")
    p.add_argument("--no-video", action="store_true",
                   help="skip annotated video output; write COCO JSON only")
    p.add_argument("--time", action="store_true",
                   help="print execution time breakdown")
    p.add_argument("--no-progress", action="store_true",
                   help="disable per-video frame progress logging")
    p.add_argument("--progress-interval", type=float, default=10.0,
                   help="seconds between progress log lines (0 = every batch)")
    return p.parse_args()


def format_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.2f}s"
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{int(hours)}h{int(minutes)}m{sec:.1f}s"
    return f"{int(minutes)}m{sec:.1f}s"


def probe_video_frame_count(video_path: str) -> int:
    """Best-effort total frame count for progress display."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return 0
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n > 0:
            return n
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        if fps > 0 and frame_count > 0:
            return int(frame_count)
    finally:
        cap.release()
    return 0


class VideoProgressLogger:
    """Periodic frame progress for long video inference."""

    def __init__(
        self,
        *,
        enabled: bool,
        interval_s: float,
        prefix: str = "",
        total_frames: int = 0,
    ):
        self.enabled = enabled
        self.interval_s = max(0.0, interval_s)
        self.prefix = prefix
        self.total_frames = max(0, total_frames)
        self._t0 = time.perf_counter()
        self._last_log = self._t0

    def update(self, done_frames: int, *, force: bool = False) -> None:
        if not self.enabled or done_frames <= 0:
            return
        now = time.perf_counter()
        due = (
            force
            or self.interval_s == 0.0
            or (now - self._last_log) >= self.interval_s
        )
        if not due:
            return
        elapsed = now - self._t0
        fps = done_frames / elapsed if elapsed > 0 else 0.0
        if self.total_frames > 0:
            pct = min(100.0, 100.0 * done_frames / self.total_frames)
            msg = (
                f"{self.prefix}进度 {done_frames}/{self.total_frames} "
                f"({pct:.1f}%) | {fps:.1f} fps"
            )
        else:
            msg = f"{self.prefix}进度 {done_frames} 帧 | {fps:.1f} fps"
        print(msg, flush=True)
        self._last_log = now


# ─────────────────────── Config ───────────────────────
def load_cfg(path: str):
    data = yaml.safe_load(open(path, "r"))

    class C:
        pass
    cfg = C()
    cfg.SEED = data.get("SEED", 42)

    cfg.MODEL = C()
    cfg.MODEL.METHOD = data["MODEL"]["METHOD"]
    cfg.MODEL.NUM_JOINTS = data["MODEL"]["NUM_JOINTS"]
    cfg.MODEL.IMAGE_SIZE = tuple(data["MODEL"]["IMAGE_SIZE"])
    cfg.MODEL.CONFIG_FILE = data["MODEL"].get("CONFIG_FILE")
    cfg.MODEL.CHECKPOINT_FILE = data["MODEL"].get("CHECKPOINT_FILE")
    cfg.MODEL.EMBED_DIM = data["MODEL"].get("EMBED_DIM")
    cfg.WINDOWS_SIZE = data["MODEL"].get("WINDOWS_SIZE", 5)
    cfg.MODEL.HEATMAP_SIZE = data["MODEL"].get("HEATMAP_SIZE", (96, 72))
    cfg.MODEL.MASK_THRESHOLD = data["MODEL"].get("MASK_THRESHOLD", 0.2)
    cfg.MODEL.NUM_LAYERS = data["MODEL"].get("NUM_LAYERS", 6)
    cfg.MODEL.USE_FEATURE_FUSION = data["MODEL"]["USE_FEATURE_FUSION"]
    cfg.MODEL.USE_MASK = data["MODEL"]["USE_MASK"]

    cfg.DATASET = C()
    cfg.DATASET.BBOX_ENLARGE_FACTOR = data["DATASET"].get(
        "BBOX_ENLARGE_FACTOR", 1.25)
    return cfg


# ─────────────────────── Video IO ───────────────────────
def _needs_browser_compatible_mp4(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in {".mp4", ".m4v"}


def make_writer(path: str, fps: float, size: tuple[int, int], is_color=True):
    """Return a cv2.VideoWriter whose codec matches the container."""
    ext = os.path.splitext(path)[1].lower()
    if ext in {".mp4", ".m4v"}:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")   # very safe
    elif ext in {".avi"}:
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
    elif ext in {".mov"}:
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
    else:
        raise ValueError(f"Unsupported video container: “{ext}”")

    writer = cv2.VideoWriter(path, fourcc, fps, size, is_color)
    if not writer.isOpened():
        raise RuntimeError(
            f"Could not open VideoWriter for {path!r}. "
            "Your OpenCV build may lack the requested codec."
        )
    return writer


def finalize_video_for_playback(src_path: str, dst_path: str) -> None:
    """Re-encode OpenCV output to H.264 MP4 for Cursor/VS Code/browser playback."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("⚠ ffmpeg not found; keeping OpenCV-encoded file (may not play in Cursor).")
        if src_path != dst_path:
            shutil.move(src_path, dst_path)
        return

    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-i", src_path,
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-threads", "2",
        "-an",
        dst_path,
    ]
    lock_path = os.path.join(tempfile.gettempdir(), "tarvitpose_ffmpeg.lock")
    lock_file = open(lock_path, "w")
    try:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        result = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=3600,
        )
    finally:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        lock_file.close()

    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg re-encode failed:\n{result.stderr.strip()}"
        )
    if src_path != dst_path and os.path.exists(src_path):
        os.remove(src_path)


def _make_preprocess_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


_PREPROCESS_IMAGE_SIZE = None
_PREPROCESS_TFM = None


def _init_preprocess_worker(image_size):
    global _PREPROCESS_IMAGE_SIZE, _PREPROCESS_TFM
    _PREPROCESS_IMAGE_SIZE = image_size
    _PREPROCESS_TFM = _make_preprocess_transform()


def _preprocess_bgr_crop(crop_bgr: np.ndarray) -> torch.Tensor:
    frame = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, _PREPROCESS_IMAGE_SIZE)
    return _PREPROCESS_TFM(frame)


def _preprocess_crops_task(raw_crops: list[np.ndarray]) -> torch.Tensor:
    return torch.stack([_preprocess_bgr_crop(crop) for crop in raw_crops])


def preprocess_frame(frame, size):
    tfm = _make_preprocess_transform()
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, size)
    return tfm(frame)


def preprocess_persons_parallel(
    raw_crop_lists: list[list[np.ndarray]],
    image_size: tuple[int, int],
    num_workers: int,
    executor: ProcessPoolExecutor | None = None,
) -> list[torch.Tensor]:
    """Preprocess per-person frame crops; identical ops to sequential preprocess_frame."""
    if not raw_crop_lists:
        return []

    if num_workers <= 0:
        tfm = _make_preprocess_transform()
        results = []
        for raw_crops in raw_crop_lists:
            tensors = []
            for crop in raw_crops:
                frame = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                frame = cv2.resize(frame, image_size)
                tensors.append(tfm(frame))
            results.append(torch.stack(tensors))
        return results

    if executor is not None:
        return list(executor.map(_preprocess_crops_task, raw_crop_lists))

    if len(raw_crop_lists) == 1:
        tfm = _make_preprocess_transform()
        return [torch.stack([
            tfm(cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2RGB), image_size))
            for c in raw_crop_lists[0]
        ])]

    with ProcessPoolExecutor(
            max_workers=num_workers,
            mp_context=mp.get_context("spawn"),
            initializer=_init_preprocess_worker,
            initargs=(image_size,),
        ) as pool:
            return list(pool.map(_preprocess_crops_task, raw_crop_lists))

    return list(executor.map(_preprocess_crops_task, raw_crop_lists))


def extract_kps(heatmaps, h_crop, w_crop):
    return extract_kps_batch(heatmaps, [(h_crop, w_crop)])[0]


def extract_kps_batch(
    heatmaps: torch.Tensor,
    crop_sizes: list[tuple[int, int]],
) -> list[np.ndarray]:
    """Extract keypoints for each batch item from heatmaps (B, J, H, W)."""
    _, _, H, W = heatmaps.shape
    hm = heatmaps[:, USED_KP_IDX].reshape(len(crop_sizes), len(USED_KP_IDX), -1)
    results = []
    for b, (h_crop, w_crop) in enumerate(crop_sizes):
        maxv, idx = hm[b].max(dim=1)
        ys = (idx // W).float() * (h_crop / H)
        xs = (idx % W).float() * (w_crop / W)
        results.append(torch.stack([xs, ys], dim=1).cpu().numpy())
    return results


def build_person_specs(dets, cfg, W_img, H_img, max_persons=None):
    specs = []
    for box in dets.boxes:
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        w = (x2 - x1) * cfg.DATASET.BBOX_ENLARGE_FACTOR
        h = (y2 - y1) * cfg.DATASET.BBOX_ENLARGE_FACTOR

        x1c = int(max(cx - w / 2, 0))
        y1c = int(max(cy - h / 2, 0))
        x2c = int(min(cx + w / 2, W_img))
        y2c = int(min(cy + h / 2, H_img))
        w_crop, h_crop = x2c - x1c, y2c - y1c
        if w_crop <= 0 or h_crop <= 0:
            continue

        specs.append({
            "x1c": x1c,
            "y1c": y1c,
            "w_crop": w_crop,
            "h_crop": h_crop,
            "conf": float(box.conf[0].cpu().numpy()),
        })

    if max_persons is not None and len(specs) > max_persons:
        specs.sort(key=lambda s: s["conf"], reverse=True)
        specs = specs[:max_persons]
    return specs


def infer_pose_batch(
    model,
    person_tensors: list[torch.Tensor],
    crop_sizes: list[tuple[int, int]],
    device,
    batch_size: int,
) -> list[np.ndarray]:
    if not person_tensors:
        return []

    use_cuda = isinstance(device, str) and device.startswith("cuda")
    all_kps: list[np.ndarray] = []
    for start in range(0, len(person_tensors), batch_size):
        chunk_tensors = person_tensors[start:start + batch_size]
        chunk_sizes = crop_sizes[start:start + batch_size]
        inp = torch.stack(chunk_tensors)
        if use_cuda:
            inp = inp.pin_memory()
        inp = inp.to(device, non_blocking=use_cuda)
        with torch.no_grad():
            heatmaps = model(inp)
        all_kps.extend(extract_kps_batch(heatmaps, chunk_sizes))
    return all_kps


class VideoPrefetcher:
    """Decode video frames on a background thread."""

    def __init__(self, video_path: str, prefetch: int):
        self._queue: Queue = Queue(maxsize=max(prefetch, 1))
        self._eof = threading.Event()
        self._error: Exception | None = None
        self._thread = threading.Thread(
            target=self._reader, args=(video_path,), daemon=True
        )
        self._thread.start()

    def _reader(self, video_path: str):
        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                raise RuntimeError(f"Could not open input video {video_path!r}")
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                self._queue.put(frame)
        except Exception as exc:
            self._error = exc
        finally:
            cap.release()
            self._eof.set()

    def read(self):
        if self._error is not None:
            raise self._error
        if self._eof.is_set() and self._queue.empty():
            return False, None
        try:
            frame = self._queue.get(timeout=0.1)
            return True, frame
        except Empty:
            if self._error is not None:
                raise self._error
            if self._eof.is_set():
                return False, None
            return self.read()

    @property
    def eof(self) -> bool:
        return self._eof.is_set() and self._queue.empty() and self._error is None


def max_processable_windows(buf_len: int, window: int, step: int) -> int:
    if buf_len < window * step:
        return 0
    return (buf_len - window * step) // step + 1


def extract_window(buf, win_idx: int, window: int, step: int):
    start = win_idx * step
    sampled = buf[start:start + window * step:step]
    center = sampled[len(sampled) // 2].copy()
    return sampled, center


def prepare_windows_batch(
    windows,
    detector,
    cfg,
    args,
    preprocess_pool,
    W_img,
    H_img,
    device,
):
    """CPU/GPU detect + CPU preprocess; no pose model forward yet."""
    centers = [center for _, center in windows]
    dets_list = detector.predict(
        centers, verbose=False, classes=0, device=device,
    )
    if not isinstance(dets_list, list):
        dets_list = [dets_list]

    window_jobs = []
    for (sampled, center), dets in zip(windows, dets_list):
        person_specs = build_person_specs(
            dets, cfg, W_img, H_img, max_persons=args.max_persons
        )
        raw_crop_lists = []
        crop_sizes = []
        for spec in person_specs:
            raw_crop_lists.append([
                f[spec["y1c"]:spec["y1c"] + spec["h_crop"],
                     spec["x1c"]:spec["x1c"] + spec["w_crop"]].copy()
                for f in sampled
            ])
            crop_sizes.append((spec["h_crop"], spec["w_crop"]))
        window_jobs.append({
            "center": center,
            "person_specs": person_specs,
            "raw_crop_lists": raw_crop_lists,
            "crop_sizes": crop_sizes,
        })

    flat_raw = []
    flat_sizes = []
    flat_map = []
    for win_idx, job in enumerate(window_jobs):
        for person_idx, raw_crops in enumerate(job["raw_crop_lists"]):
            flat_raw.append(raw_crops)
            flat_sizes.append(job["crop_sizes"][person_idx])
            flat_map.append((win_idx, person_idx))

    person_tensors = []
    if flat_raw:
        person_tensors = preprocess_persons_parallel(
            flat_raw,
            cfg.MODEL.IMAGE_SIZE,
            args.num_workers,
            executor=preprocess_pool,
        )

    return {
        "window_jobs": window_jobs,
        "flat_map": flat_map,
        "person_tensors": person_tensors,
        "flat_sizes": flat_sizes,
        "preprocess_pool": preprocess_pool,
    }


def execute_windows_batch(
    prepared,
    model,
    device,
    args,
    annotations,
    image_id,
    ann_id,
    out,
):
    """GPU pose inference + draw/write for one prepared batch."""
    window_jobs = prepared["window_jobs"]
    flat_map = prepared["flat_map"]
    person_tensors = prepared["person_tensors"]
    flat_sizes = prepared["flat_sizes"]

    if person_tensors:
        all_kps = infer_pose_batch(
            model, person_tensors, flat_sizes, device, args.batch_size
        )
        for (win_idx, person_idx), kps in zip(flat_map, all_kps):
            job = window_jobs[win_idx]
            center = job["center"]
            spec = job["person_specs"][person_idx]
            x1c, y1c = spec["x1c"], spec["y1c"]
            w_crop, h_crop = spec["w_crop"], spec["h_crop"]

            if out is not None:
                for pair in USED_SKELETON_PAIRS:
                    p1, p2, color = pair
                    px1, py1 = kps[p1]
                    px2, py2 = kps[p2]
                    cv2.line(center, (int(px1) + x1c, int(py1) + y1c),
                             (int(px2) + x1c, int(py2) + y1c), color, 3)

            annotations.append({
                "id": ann_id,
                "image_id": image_id + win_idx,
                "category_id": 1,
                "keypoints": to_coco(kps),
                "num_keypoints": 17,
                "bbox": [float(x1c), float(y1c), float(w_crop), float(h_crop)],
                "area": float(w_crop * h_crop),
                "iscrowd": 0,
            })
            ann_id += 1

    for job in window_jobs:
        if out is not None:
            out.write(job["center"])
        image_id += 1

    return ann_id, image_id


def process_windows_batch(
    windows,
    model,
    detector,
    cfg,
    args,
    device,
    preprocess_pool,
    W_img,
    H_img,
    annotations,
    image_id,
    ann_id,
    out,
):
    """Run detection + pose on multiple temporal windows; results match sequential processing."""
    prepared = prepare_windows_batch(
        windows, detector, cfg, args, preprocess_pool, W_img, H_img, device,
    )
    preprocess_pool = prepared["preprocess_pool"]
    ann_id, image_id = execute_windows_batch(
        prepared, model, device, args, annotations, image_id, ann_id, out
    )
    for job in prepared["window_jobs"]:
        center = job["center"]
        assert center.shape[0] == H_img and center.shape[1] == W_img
    return ann_id, image_id, preprocess_pool


def resolve_device(gpu: int = 0) -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available() and gpu >= 0:
        torch.cuda.set_device(gpu)
        torch.backends.cudnn.benchmark = True
        return f"cuda:{gpu}"
    return "cpu"


def cuda_device_index(device: str) -> int | None:
    if isinstance(device, str) and device.startswith("cuda:"):
        return int(device.split(":")[1])
    return None


def is_cuda_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "cuda" in msg or "cudnn" in msg


def safe_cuda_cleanup(device: str) -> None:
    """Best-effort GPU cleanup; never raises (safe after CUDA errors)."""
    dev_idx = cuda_device_index(device)
    if dev_idx is None:
        return
    try:
        torch.cuda.synchronize(dev_idx)
    except Exception:
        pass
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    gc.collect()


def load_pose_models(
    cfg,
    weights: str,
    device: str,
    yolo_weights: str | None = None,
):
    if isinstance(device, str) and device.startswith("cuda:"):
        torch.cuda.set_device(int(device.split(":")[1]))
    model = TAR_ViTPose(cfg, phase="test", device=device)
    ckpt = torch.load(weights, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    yolo_path = yolo_weights or DEFAULT_YOLO_WEIGHTS
    detector = YOLO(yolo_path)
    if isinstance(device, str) and device.startswith("cuda"):
        detector.to(device)
    return model, detector


def reload_pose_models(
    cfg,
    weights: str,
    device: str,
    model,
    detector,
    yolo_weights: str | None = None,
):
    """Drop and reload models after a CUDA error poisons the device context."""
    del model, detector
    safe_cuda_cleanup(device)
    return load_pose_models(cfg, weights, device, yolo_weights=yolo_weights)


# ─────────────────────── Main loop ───────────────────────
def _collect_windows_batch(buf, eof, reader, args):
    while (
        not eof
        and max_processable_windows(len(buf), args.window, args.step)
        < args.frame_batch_size
    ):
        ok, frame = reader.read()
        if not ok:
            eof = True
            break
        buf.append(frame)

    n_avail = max_processable_windows(len(buf), args.window, args.step)
    if n_avail == 0:
        return buf, eof, None, 0

    n_batch = min(args.frame_batch_size, n_avail)
    windows = [
        extract_window(buf, i, args.window, args.step)
        for i in range(n_batch)
    ]
    return buf, eof, windows, n_batch


def process_video(model, detector, device, cfg, args):
    image_id = 0
    reencode_elapsed = 0.0
    no_video = getattr(args, "no_video", False)
    args.num_workers = resolve_num_workers(args)
    reader = VideoPrefetcher(args.video_in, args.prefetch_frames)
    cap_probe = cv2.VideoCapture(args.video_in)
    if not cap_probe.isOpened():
        raise RuntimeError(f"Could not open input video {args.video_in!r}")

    fps = 30.0
    raw_out = args.video_out
    out = None
    try:
        fps = cap_probe.get(cv2.CAP_PROP_FPS) or fps
        W_img = int(cap_probe.get(cv2.CAP_PROP_FRAME_WIDTH))
        H_img = int(cap_probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if W_img == 0 or H_img == 0:
            raise RuntimeError("Failed to read frame dimensions from input video")
    finally:
        cap_probe.release()

    total_frames = probe_video_frame_count(args.video_in)
    progress = VideoProgressLogger(
        enabled=not getattr(args, "no_progress", False),
        interval_s=getattr(args, "progress_interval", 10.0),
        prefix=getattr(args, "progress_prefix", ""),
        total_frames=total_frames,
    )
    if progress.enabled:
        name = os.path.basename(args.video_in)
        if total_frames > 0:
            print(
                f"{progress.prefix}开始处理 {name}（约 {total_frames} 帧）",
                flush=True,
            )
        else:
            print(f"{progress.prefix}开始处理 {name}", flush=True)

    try:
        if not no_video:
            final_out = args.video_out
            if _needs_browser_compatible_mp4(final_out):
                fd, raw_out = tempfile.mkstemp(suffix=".mp4", prefix="tarvitpose_")
                os.close(fd)
            else:
                raw_out = final_out
            out = make_writer(raw_out, fps, (W_img, H_img))

        annotations = []
        image_id = 0
        ann_id = 0
        buf: list[np.ndarray] = []
        preprocess_pool = make_preprocess_pool(
            args.num_workers, cfg.MODEL.IMAGE_SIZE,
        )
        eof = False
        prepare_executor = (
            ThreadPoolExecutor(max_workers=2)
            if not args.no_pipeline else None
        )

        try:
            buf, eof, windows, n_batch = _collect_windows_batch(
                buf, eof, reader, args
            )
            pending_prepare = None

            while windows is not None:
                if not args.no_pipeline and prepare_executor is not None:
                    if pending_prepare is not None:
                        prepared = pending_prepare.result()
                    else:
                        prepared = prepare_windows_batch(
                            windows, detector, cfg, args,
                            preprocess_pool, W_img, H_img, device,
                        )
                    preprocess_pool = prepared["preprocess_pool"]

                    buf = buf[n_batch * args.step:]
                    buf, eof, windows, n_batch = _collect_windows_batch(
                        buf, eof, reader, args
                    )
                    if windows is not None:
                        pending_prepare = prepare_executor.submit(
                            prepare_windows_batch,
                            windows, detector, cfg, args,
                            preprocess_pool, W_img, H_img, device,
                        )
                    else:
                        pending_prepare = None

                    ann_id, image_id = execute_windows_batch(
                        prepared, model, device, args,
                        annotations, image_id, ann_id, out,
                    )
                    progress.update(image_id)
                else:
                    ann_id, image_id, preprocess_pool = process_windows_batch(
                        windows, model, detector, cfg, args, device,
                        preprocess_pool, W_img, H_img,
                        annotations, image_id, ann_id, out,
                    )
                    progress.update(image_id)
                    buf = buf[n_batch * args.step:]
                    buf, eof, windows, n_batch = _collect_windows_batch(
                        buf, eof, reader, args
                    )

        finally:
            if prepare_executor is not None:
                prepare_executor.shutdown(wait=False)
            if preprocess_pool is not None:
                preprocess_pool.shutdown(wait=True)

        progress.update(image_id, force=True)

        coco_dict = {
            "info": {"description": "Poseidon predictions"},
            "images": [
                {"id": i, "file_name": f"frame_{i:06d}.jpg"}
                for i in range(image_id)
            ],
            "annotations": annotations,
            "categories": [
                {
                    "id": 1,
                    "name": "person",
                    "keypoints": [
                        "nose","head_bottom","head_top","left_ear","right_ear",
                        "left_shoulder","right_shoulder","left_elbow","right_elbow",
                        "left_wrist","right_wrist","left_hip","right_hip",
                        "left_knee","right_knee","left_ankle","right_ankle"
                    ],
                    "skeleton": []   # fill if you need it
                }
            ]
        }
        with open(args.coco_json, "w") as f:
            json.dump(coco_dict, f, indent=4)
        print(f"✔ COCO file saved to {args.coco_json}")
        
    finally:
        if out is not None:
            out.release()
            if _needs_browser_compatible_mp4(args.video_out) and raw_out != args.video_out:
                print("→ Re-encoding video to H.264 for Cursor playback …")
                t_reencode = time.perf_counter()
                try:
                    if isinstance(device, str) and device.startswith("cuda"):
                        safe_cuda_cleanup(device)
                    finalize_video_for_playback(raw_out, args.video_out)
                except Exception as exc:
                    print(
                        f"⚠ H.264 re-encode failed ({exc}); "
                        "keeping OpenCV mp4v output …"
                    )
                    if os.path.exists(raw_out):
                        shutil.move(raw_out, args.video_out)
                reencode_elapsed = time.perf_counter() - t_reencode

    if not no_video:
        print(f"✔ Finished writing annotated video to “{args.video_out}”")
    return {
        "frames": image_id,
        "reencode_seconds": reencode_elapsed,
    }
    
# ─────────────────────── Entrypoint ───────────────────────
def main():
    args = parse_args()
    total_start = time.perf_counter()

    cfg = load_cfg(args.config)
    set_seed(cfg.SEED)
    
    # based on the args output create the output directory
    if not args.no_video:
        os.makedirs(os.path.dirname(args.video_out), exist_ok=True)
    os.makedirs(os.path.dirname(args.coco_json), exist_ok=True)

    device = resolve_device(args.gpu)
    args.num_workers = resolve_num_workers(args)
    print("→ Using device:", device)
    if not args.no_pipeline:
        print("→ Pipeline overlap: on (prefetch + async batch prep)")
    print(
        f"→ frame_batch_size={args.frame_batch_size}, "
        f"prefetch_frames={args.prefetch_frames}, "
        f"load_workers={args.num_workers}"
    )
    
    t_load = time.perf_counter()
    model, detector = load_pose_models(cfg, args.weights, device)
    load_seconds = time.perf_counter() - t_load

    t_infer = time.perf_counter()
    stats = process_video(model, detector, device, cfg, args)
    infer_seconds = time.perf_counter() - t_infer
    total_seconds = time.perf_counter() - total_start

    frames = stats.get("frames", 0)
    reencode_seconds = stats.get("reencode_seconds", 0.0)
    fps = frames / infer_seconds if infer_seconds > 0 and frames > 0 else 0.0

    print("✓ Done!")
    print(f"⏱  Total: {format_duration(total_seconds)}")
    if args.time:
        print(f"   Model load : {load_seconds:.2f}s")
        print(f"   Inference  : {infer_seconds:.2f}s ({frames} frames, {fps:.2f} fps)")
        if reencode_seconds > 0:
            print(f"   Re-encode  : {reencode_seconds:.2f}s")
        other = total_seconds - load_seconds - infer_seconds - reencode_seconds
        if other > 0.05:
            print(f"   Other      : {other:.2f}s")
    
    
if __name__ == "__main__":
    main()