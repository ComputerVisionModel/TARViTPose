#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch pose inference for nested recording directories.

Expected layout (videos only in second-level subdirectories):

    <parent_dir>/
      <session>/
        <recording>/
          cam0_*.mp4
          cam1_*.mp4

Outputs are written next to each input video:
  <stem>_pose.mp4
  <stem>_pose.json
"""
from __future__ import annotations

import argparse
import fnmatch
import os
import sys
import time
import types
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _TOOLS_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_TOOLS_DIR))

import inference as inf


BATCH_ONLY_KEYS = frozenset({
    "parent_dir",
    "patterns",
    "include_sessions",
    "subdir_depth",
    "skip_existing",
    "dry_run",
    "limit",
    "yolo_weights",
    "output_suffix",
})


def parse_args():
    p = argparse.ArgumentParser(
        description="Batch TAR-ViTPose inference on cam0/cam1 videos in nested folders",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "-d", "--parent-dir",
        action="append",
        required=True,
        help="parent directory (repeatable). Videos must be in <parent>/<session>/<recording>/",
    )
    p.add_argument(
        "--patterns",
        default="cam0_*.mp4,cam1_*.mp4",
        help="comma-separated glob patterns matched on file basename only",
    )
    p.add_argument(
        "--include-sessions",
        default="",
        help="optional comma-separated level-1 session folder names to include",
    )
    p.add_argument(
        "--subdir-depth",
        type=int,
        default=2,
        choices=[1, 2],
        help="1: <parent>/<session>/*.mp4  2: <parent>/<session>/<recording>/*.mp4",
    )
    p.add_argument(
        "--output-suffix",
        default="_pose",
        help="suffix for outputs: <stem><suffix>.mp4 / .json",
    )
    p.add_argument(
        "--yolo-weights",
        default=None,
        help=f"YOLO weights path (default: {inf.DEFAULT_YOLO_WEIGHTS})",
    )
    p.add_argument("--skip-existing", action="store_true",
                   help="skip when <stem><suffix>.mp4 already exists")
    p.add_argument("--dry-run", action="store_true",
                   help="list matched videos without running inference")
    p.add_argument("--limit", type=int, default=0,
                   help="process at most N videos (0 = no limit)")

    p.add_argument("-c", "--config", required=True, help="path to YAML config")
    p.add_argument("-w", "--weights", required=True, help=".pt checkpoint")
    p.add_argument("-n", "--window", type=int, default=5)
    p.add_argument("-s", "--step", type=int, default=1)
    p.add_argument("-g", "--gpu", type=int, default=0)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_persons", type=int, default=1)
    p.add_argument("--frame_batch_size", type=int, default=8)
    p.add_argument("--prefetch_frames", type=int, default=64)
    p.add_argument("--no-pipeline", action="store_true")
    p.add_argument("--time", action="store_true")
    return p.parse_args()


def parse_patterns(patterns: str) -> list[str]:
    return [p.strip() for p in patterns.split(",") if p.strip()]


def parse_sessions(sessions: str) -> set[str] | None:
    if not sessions.strip():
        return None
    return {s.strip() for s in sessions.split(",") if s.strip()}


def matches_patterns(name: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in patterns)


def discover_videos(
    parent_dir: Path,
    patterns: list[str],
    include_sessions: set[str] | None = None,
    subdir_depth: int = 2,
) -> list[Path]:
    """
    Collect videos under <parent> without scanning unrelated deep paths.

    subdir_depth=1: <parent>/<session>/*.mp4
    subdir_depth=2: <parent>/<session>/<recording>/*.mp4
    """
    parent_dir = parent_dir.resolve()
    if not parent_dir.is_dir():
        raise FileNotFoundError(f"Parent directory not found: {parent_dir}")

    videos: list[Path] = []
    for session_dir in sorted(parent_dir.iterdir()):
        if not session_dir.is_dir() or session_dir.name.startswith("."):
            continue
        if include_sessions is not None and session_dir.name not in include_sessions:
            continue

        if subdir_depth == 1:
            candidate_dirs = [session_dir]
        else:
            candidate_dirs = [
                d for d in sorted(session_dir.iterdir())
                if d.is_dir() and not d.name.startswith(".")
            ]

        for folder in candidate_dirs:
            for entry in sorted(folder.iterdir()):
                if not entry.is_file():
                    continue
                if entry.suffix.lower() != ".mp4":
                    continue
                if matches_patterns(entry.name, patterns):
                    videos.append(entry)

    return videos


def output_paths(video_path: Path, suffix: str) -> tuple[Path, Path]:
    stem = video_path.stem
    parent = video_path.parent
    return (
        parent / f"{stem}{suffix}.mp4",
        parent / f"{stem}{suffix}.json",
    )


def relative_display(video: Path, parent_dirs: list[str]) -> str:
    for parent in parent_dirs:
        try:
            return str(video.resolve().relative_to(Path(parent).resolve()))
        except ValueError:
            continue
    return str(video)


def build_video_args(batch_args, video_path: Path) -> types.SimpleNamespace:
    video_out, coco_json = output_paths(video_path, batch_args.output_suffix)
    fields = {
        k: v for k, v in vars(batch_args).items()
        if k not in BATCH_ONLY_KEYS
    }
    fields["video_in"] = str(video_path)
    fields["video_out"] = str(video_out)
    fields["coco_json"] = str(coco_json)
    return types.SimpleNamespace(**fields)


def main():
    args = parse_args()
    patterns = parse_patterns(args.patterns)
    include_sessions = parse_sessions(args.include_sessions)

    all_videos: list[Path] = []
    for parent in args.parent_dir:
        found = discover_videos(
            Path(parent), patterns, include_sessions, args.subdir_depth
        )
        print(f"→ {parent}: matched {len(found)} video(s)")
        all_videos.extend(found)

    all_videos = sorted(set(all_videos))
    if args.limit > 0:
        all_videos = all_videos[:args.limit]

    if not all_videos:
        print("No videos matched. Check --parent-dir and --patterns.")
        return

    print(f"→ Patterns: {patterns}")
    print(f"→ Total videos to process: {len(all_videos)}")

    if args.dry_run:
        for video in all_videos:
            vout, jout = output_paths(video, args.output_suffix)
            print(f"  IN  {video}")
            print(f"  OUT {vout}")
            print(f"      {jout}")
        return

    total_start = time.perf_counter()
    cfg = inf.load_cfg(args.config)
    inf.set_seed(cfg.SEED)
    device = inf.resolve_device(args.gpu)
    print("→ Using device:", device)

    t_load = time.perf_counter()
    model, detector = inf.load_pose_models(
        cfg, args.weights, device, yolo_weights=args.yolo_weights
    )
    load_seconds = time.perf_counter() - t_load
    print(f"→ Model loaded in {load_seconds:.2f}s")

    done = 0
    skipped = 0
    failed = 0
    total_frames = 0
    total_infer_seconds = 0.0

    for idx, video_path in enumerate(all_videos, start=1):
        video_out, coco_json = output_paths(video_path, args.output_suffix)
        rel = relative_display(video_path, args.parent_dir)

        if args.skip_existing and video_out.is_file():
            print(f"[{idx}/{len(all_videos)}] SKIP (exists) {rel}")
            skipped += 1
            continue

        print(f"\n[{idx}/{len(all_videos)}] {rel}")
        video_args = build_video_args(args, video_path)
        os.makedirs(video_out.parent, exist_ok=True)

        t0 = time.perf_counter()
        try:
            stats = inf.process_video(model, detector, device, cfg, video_args)
            elapsed = time.perf_counter() - t0
            frames = stats.get("frames", 0)
            total_frames += frames
            total_infer_seconds += elapsed
            done += 1
            fps = frames / elapsed if elapsed > 0 and frames > 0 else 0.0
            print(f"   ✔ {frames} frames in {elapsed:.1f}s ({fps:.2f} fps)")
            print(f"   → {video_out.name}")
        except Exception as exc:
            failed += 1
            print(f"   ✘ Failed: {exc}")

    total_seconds = time.perf_counter() - total_start
    print("\n" + "=" * 60)
    print(f"Batch finished in {inf.format_duration(total_seconds)}")
    print(f"  Processed : {done}")
    print(f"  Skipped   : {skipped}")
    print(f"  Failed    : {failed}")
    if done > 0 and total_infer_seconds > 0:
        print(
            f"  Inference : {total_infer_seconds:.1f}s, "
            f"{total_frames} frames, {total_frames / total_infer_seconds:.2f} fps avg"
        )


if __name__ == "__main__":
    main()
