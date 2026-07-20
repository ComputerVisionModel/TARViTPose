#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CPU-only pose visualization from COCO JSON + source video."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2

_TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_TOOLS_DIR))
import inference as inf  # noqa: E402

# COCO joint index -> 15-keypoint model index (inverse of inference.to_coco mapping)
COCO_TO_SRC = {
    0: 0, 1: 1, 2: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7,
    10: 8, 11: 9, 12: 10, 13: 11, 14: 12, 15: 13, 16: 14,
}


def parse_coco_keypoints_to_image(
    kps51: list[float], bbox: list[float],
) -> list[tuple[int, int] | None]:
    """Map stored crop-local COCO keypoints to full-image coordinates."""
    x0, y0 = float(bbox[0]), float(bbox[1])
    points: list[tuple[int, int] | None] = [None] * 15
    for coco_id, src_idx in COCO_TO_SRC.items():
        off = coco_id * 3
        x, y, v = kps51[off], kps51[off + 1], kps51[off + 2]
        if v > 0:
            points[src_idx] = (int(x + x0), int(y + y0))
    return points


def draw_skeleton(frame, points: list[tuple[int, int] | None]) -> None:
    for p1, p2, color in inf.USED_SKELETON_PAIRS:
        a, b = points[p1], points[p2]
        if a is None or b is None:
            continue
        cv2.line(frame, a, b, color, 3)


def load_annotations_by_image(coco_json_path: str | Path) -> dict[int, list[dict]]:
    with open(coco_json_path, encoding="utf-8") as f:
        data = json.load(f)
    by_image: dict[int, list[dict]] = {}
    for ann in data.get("annotations", []):
        by_image.setdefault(int(ann["image_id"]), []).append(ann)
    return by_image


def draw_pose_video(
    video_in: str | Path,
    coco_json: str | Path,
    video_out: str | Path,
    *,
    progress_prefix: str = "",
    progress_interval: float = 10.0,
) -> dict:
    """Render skeleton overlay video; CPU/OpenCV only (no GPU)."""
    video_in = Path(video_in)
    coco_json = Path(coco_json)
    video_out = Path(video_out)
    if not video_in.is_file():
        raise FileNotFoundError(f"Input video not found: {video_in}")
    if not coco_json.is_file():
        raise FileNotFoundError(f"COCO JSON not found: {coco_json}")

    anns_by_image = load_annotations_by_image(coco_json)
    cap = cv2.VideoCapture(str(video_in))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_in}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    video_out.parent.mkdir(parents=True, exist_ok=True)
    final_out = str(video_out)
    raw_out = final_out
    if inf._needs_browser_compatible_mp4(final_out):
        fd, raw_out = tempfile.mkstemp(suffix=".mp4", prefix="tarvitpose_vis_")
        os.close(fd)

    writer = inf.make_writer(raw_out, fps, (width, height))
    progress = inf.VideoProgressLogger(
        enabled=True,
        interval_s=progress_interval,
        prefix=f"{progress_prefix}[vis] ",
        total_frames=total_frames,
    )
    if progress_prefix:
        name = video_in.name
        if total_frames > 0:
            print(f"{progress_prefix}[vis] 开始绘制 {name}（约 {total_frames} 帧）", flush=True)
        else:
            print(f"{progress_prefix}[vis] 开始绘制 {name}", flush=True)

    t0 = time.perf_counter()
    frame_idx = 0
    written = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            for ann in anns_by_image.get(frame_idx, []):
                pts = parse_coco_keypoints_to_image(
                    ann["keypoints"], ann["bbox"],
                )
                draw_skeleton(frame, pts)
            writer.write(frame)
            frame_idx += 1
            written += 1
            progress.update(frame_idx)
    finally:
        cap.release()
        writer.release()

    if raw_out != final_out:
        try:
            inf.finalize_video_for_playback(raw_out, final_out)
        except Exception as exc:
            if os.path.exists(raw_out):
                os.replace(raw_out, final_out)
            else:
                raise RuntimeError(f"H.264 re-encode failed: {exc}") from exc

    progress.update(written, force=True)
    elapsed = time.perf_counter() - t0
    fps_out = written / elapsed if elapsed > 0 else 0.0
    print(
        f"{progress_prefix}[vis] ✔ {written} 帧 → {video_out.name} "
        f"({elapsed:.1f}s, {fps_out:.1f} fps)",
        flush=True,
    )
    return {"frames": written, "elapsed": elapsed, "video_out": str(video_out)}


def _worker_entry(
    video_in: str,
    coco_json: str,
    video_out: str,
    progress_prefix: str,
    progress_interval: float,
) -> dict:
    return draw_pose_video(
        video_in, coco_json, video_out,
        progress_prefix=progress_prefix,
        progress_interval=progress_interval,
    )


def parse_args():
    p = argparse.ArgumentParser(description="Draw TAR-ViTPose skeleton video from COCO JSON")
    p.add_argument("-i", "--video-in", required=True)
    p.add_argument("-j", "--coco-json", required=True)
    p.add_argument("-o", "--video-out", required=True)
    p.add_argument("--progress-prefix", default="")
    p.add_argument("--progress-interval", type=float, default=10.0)
    return p.parse_args()


def main():
    args = parse_args()
    draw_pose_video(
        args.video_in, args.coco_json, args.video_out,
        progress_prefix=args.progress_prefix,
        progress_interval=args.progress_interval,
    )


if __name__ == "__main__":
    main()
