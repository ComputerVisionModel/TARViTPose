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

Outputs:
  <recording>/<output-subdir>/<stem>_pose.mp4   — annotated video
  <recording>/<output-subdir or parent>/<stem>_pose.json — COCO-format keypoints
"""
from __future__ import annotations

import argparse
import fnmatch
import multiprocessing as mp
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _TOOLS_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_TOOLS_DIR))

import inference as inf


DEFAULT_OUTPUT_SUBDIR = "pose_video"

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
    "output_subdir",
    "json_in_output_subdir",
    "gpus",
    "gpu_start_delay",
    "vis_workers",
    "vis_only",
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
        "--output-subdir",
        default=DEFAULT_OUTPUT_SUBDIR,
        help="subdirectory under each recording folder for pose video output",
    )
    p.add_argument(
        "--json-in-output-subdir",
        action="store_true",
        help="write COCO JSON into --output-subdir (default: same dir as input video)",
    )
    p.add_argument(
        "--yolo-weights",
        default=None,
        help=f"YOLO weights path (default: {inf.DEFAULT_YOLO_WEIGHTS})",
    )
    p.add_argument("--skip-existing", action="store_true",
                   help="skip when output already exists "
                        "(pose video, or JSON with --no-video)")
    p.add_argument("--dry-run", action="store_true",
                   help="list matched videos without running inference")
    p.add_argument("--limit", type=int, default=0,
                   help="process at most N videos (0 = no limit)")

    p.add_argument("-c", "--config", required=True, help="path to YAML config")
    p.add_argument("-w", "--weights", required=True, help=".pt checkpoint")
    p.add_argument("-n", "--window", type=int, default=5)
    p.add_argument("-s", "--step", type=int, default=1)
    p.add_argument("-g", "--gpu", type=int, default=0,
                   help="CUDA device index (used when --gpus is not set)")
    p.add_argument(
        "--gpus",
        default="",
        help="comma-separated CUDA device indices for multi-GPU parallel "
             "(videos assigned round-robin). Overrides --gpu when set.",
    )
    p.add_argument(
        "--gpu-start-delay",
        type=float,
        default=-1,
        help="seconds between launching each GPU worker (-1=auto: 8s multi-GPU, 0 single)",
    )
    p.add_argument("--num_workers", type=int, default=None,
                   help="CPU worker processes for parallel crop preprocessing "
                        "(default: auto from CPU count)")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--max_persons", type=int, default=1)
    p.add_argument("--frame_batch_size", type=int, default=8)
    p.add_argument("--prefetch_frames", type=int, default=64)
    p.add_argument("--no-pipeline", action="store_true")
    p.add_argument("--no-video", action="store_true",
                   help="skip annotated video output; write COCO JSON only")
    p.add_argument("--no-progress", action="store_true",
                   help="disable per-video frame progress logging")
    p.add_argument("--progress-interval", type=float, default=10.0,
                   help="seconds between progress log lines (0 = every batch)")
    p.add_argument(
        "--vis-workers",
        type=int,
        default=2,
        help="separate CPU processes for skeleton video rendering (0=inline during inference)",
    )
    p.add_argument(
        "--vis-only",
        action="store_true",
        help="only render pose videos from existing COCO JSON (skip inference)",
    )
    p.add_argument("--time", action="store_true")
    return p.parse_args()


def parse_patterns(patterns: str) -> list[str]:
    return [p.strip() for p in patterns.split(",") if p.strip()]


def parse_sessions(sessions: str) -> set[str] | None:
    if not sessions.strip():
        return None
    return {s.strip() for s in sessions.split(",") if s.strip()}


def parse_gpu_ids(gpus: str, gpu: int) -> list[int]:
    if gpus.strip():
        ids = [int(x.strip()) for x in gpus.split(",") if x.strip()]
        if not ids:
            raise ValueError("--gpus must list at least one device index")
        return ids
    return [gpu]


def effective_gpu_start_delay(delay: float, num_gpus: int) -> float:
    if delay >= 0:
        return delay
    return 8.0 if num_gpus > 1 else 0.0


def partition_round_robin(items: list, num_buckets: int) -> list[list]:
    buckets: list[list] = [[] for _ in range(num_buckets)]
    for i, item in enumerate(items):
        buckets[i % num_buckets].append(item)
    return buckets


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


def output_paths(
    video_path: Path,
    suffix: str,
    output_subdir: str = DEFAULT_OUTPUT_SUBDIR,
    json_in_output_subdir: bool = False,
) -> tuple[Path, Path]:
    """Video → <output_subdir>/; JSON → output subdir or input video dir."""
    stem = video_path.stem
    parent = video_path.parent
    result_dir = parent / output_subdir
    json_parent = result_dir if json_in_output_subdir else parent
    return (
        result_dir / f"{stem}{suffix}.mp4",
        json_parent / f"{stem}{suffix}.json",
    )


def relative_display(video: Path, parent_dirs: list[str]) -> str:
    for parent in parent_dirs:
        try:
            return str(video.resolve().relative_to(Path(parent).resolve()))
        except ValueError:
            continue
    return str(video)


def build_video_args(batch_args, video_path: Path) -> types.SimpleNamespace:
    video_out, coco_json = output_paths(
        video_path,
        batch_args.output_suffix,
        batch_args.output_subdir,
        batch_args.json_in_output_subdir,
    )
    fields = {
        k: v for k, v in vars(batch_args).items()
        if k not in BATCH_ONLY_KEYS
    }
    fields["video_in"] = str(video_path)
    fields["video_out"] = str(video_out)
    fields["coco_json"] = str(coco_json)
    return types.SimpleNamespace(**fields)


def _vis_worker_entry(
    video_in: str,
    coco_json: str,
    video_out: str,
    progress_prefix: str,
    progress_interval: float,
) -> dict:
    """CPU-only visualization worker (separate process, no GPU)."""
    import draw_pose_video as dpv

    return dpv.draw_pose_video(
        video_in,
        coco_json,
        video_out,
        progress_prefix=progress_prefix,
        progress_interval=progress_interval,
    )


def _submit_vis_job(
    vis_pool: ProcessPoolExecutor | None,
    *,
    video_in: Path,
    coco_json: Path,
    video_out: Path,
    progress_prefix: str,
    progress_interval: float,
    skip_existing: bool,
    futures: list[tuple[str, object]],
    rel: str,
) -> bool:
    if vis_pool is None:
        return False
    if skip_existing and video_out.is_file():
        return False
    if not coco_json.is_file():
        return False
    os.makedirs(video_out.parent, exist_ok=True)
    fut = vis_pool.submit(
        _vis_worker_entry,
        str(video_in),
        str(coco_json),
        str(video_out),
        progress_prefix,
        progress_interval,
    )
    futures.append((rel, fut))
    return True


def _wait_vis_jobs(tag: str, futures: list[tuple[str, object]]) -> tuple[int, int]:
    done = 0
    failed = 0
    for rel, fut in futures:
        try:
            fut.result()
            done += 1
        except Exception as exc:
            failed += 1
            print(f"{tag} [vis] ✘ {rel}: {exc}", flush=True)
    return done, failed


def process_videos_on_gpu(
    gpu_id: int,
    video_paths: list[str],
    args_dict: dict,
) -> dict:
    """Load models on one GPU and process an assigned video list."""
    batch_args = types.SimpleNamespace(**args_dict)
    parent_dirs = batch_args.parent_dir
    device = inf.resolve_device(gpu_id)
    tag = f"[GPU {gpu_id}]"

    print(f"{tag} Processing {len(video_paths)} video(s) on {device}", flush=True)
    load_workers = inf.resolve_num_workers(batch_args)
    batch_args.num_workers = load_workers
    vis_workers = max(0, int(getattr(batch_args, "vis_workers", 0) or 0))
    vis_only = bool(getattr(batch_args, "vis_only", False))
    separate_vis = vis_workers > 0 and not batch_args.no_video
    if separate_vis:
        batch_args.no_video = True
    print(
        f"{tag} inference load_workers={load_workers}, "
        f"prefetch_frames={batch_args.prefetch_frames}, "
        f"vis_workers={vis_workers}"
        + (" (visualization in separate processes)" if separate_vis else ""),
        flush=True,
    )

    vis_pool: ProcessPoolExecutor | None = None
    vis_futures: list[tuple[str, object]] = []
    if vis_workers > 0:
        vis_pool = ProcessPoolExecutor(
            max_workers=vis_workers,
            mp_context=mp.get_context("spawn"),
        )

    cfg = inf.load_cfg(batch_args.config)
    inf.set_seed(cfg.SEED)

    model = None
    detector = None
    load_seconds = 0.0
    if not vis_only:
        t_load = time.perf_counter()
        model, detector = inf.load_pose_models(
            cfg, batch_args.weights, device, yolo_weights=batch_args.yolo_weights
        )
        load_seconds = time.perf_counter() - t_load
        print(f"{tag} Model loaded in {load_seconds:.2f}s", flush=True)

    done = 0
    skipped = 0
    failed = 0
    total_frames = 0
    total_infer_seconds = 0.0
    cuda_unrecoverable = False

    for idx, video_str in enumerate(video_paths, start=1):
        if cuda_unrecoverable and not vis_only:
            failed += 1
            continue

        video_path = Path(video_str)
        video_out, coco_json = output_paths(
            video_path,
            batch_args.output_suffix,
            batch_args.output_subdir,
            batch_args.json_in_output_subdir,
        )
        rel = relative_display(video_path, parent_dirs)
        prefix = f"{tag} [{idx}/{len(video_paths)}] "
        has_json = coco_json.is_file()
        has_mp4 = video_out.is_file()

        if vis_only:
            if not has_json:
                print(f"{tag} [{idx}/{len(video_paths)}] SKIP (no json) {rel}", flush=True)
                skipped += 1
                continue
            if batch_args.skip_existing and has_mp4:
                print(f"{tag} [{idx}/{len(video_paths)}] SKIP (vis exists) {rel}", flush=True)
                skipped += 1
                continue
            print(f"\n{tag} [{idx}/{len(video_paths)}] [vis-only] {rel}", flush=True)
            if not _submit_vis_job(
                vis_pool,
                video_in=video_path,
                coco_json=coco_json,
                video_out=video_out,
                progress_prefix=prefix,
                progress_interval=batch_args.progress_interval,
                skip_existing=batch_args.skip_existing,
                futures=vis_futures,
                rel=rel,
            ):
                skipped += 1
            continue

        if batch_args.skip_existing:
            if has_json and (not separate_vis or has_mp4):
                print(f"{tag} [{idx}/{len(video_paths)}] SKIP (exists) {rel}", flush=True)
                skipped += 1
                continue
            if has_json and separate_vis and not has_mp4:
                print(
                    f"{tag} [{idx}/{len(video_paths)}] SKIP infer (json exists), queue vis {rel}",
                    flush=True,
                )
                _submit_vis_job(
                    vis_pool,
                    video_in=video_path,
                    coco_json=coco_json,
                    video_out=video_out,
                    progress_prefix=prefix,
                    progress_interval=batch_args.progress_interval,
                    skip_existing=False,
                    futures=vis_futures,
                    rel=rel,
                )
                continue

        print(f"\n{tag} [{idx}/{len(video_paths)}] {rel}", flush=True)
        video_args = build_video_args(batch_args, video_path)
        video_args.progress_prefix = prefix
        if not batch_args.no_video:
            os.makedirs(video_out.parent, exist_ok=True)
        os.makedirs(coco_json.parent, exist_ok=True)

        t0 = time.perf_counter()
        try:
            stats = inf.process_video(model, detector, device, cfg, video_args)
            elapsed = time.perf_counter() - t0
            frames = stats.get("frames", 0)
            total_frames += frames
            total_infer_seconds += elapsed
            done += 1
            fps = frames / elapsed if elapsed > 0 and frames > 0 else 0.0
            print(
                f"{tag}    ✔ infer {frames} frames in {elapsed:.1f}s ({fps:.2f} fps)",
                flush=True,
            )
            print(f"{tag}    → {coco_json.name}", flush=True)
            if separate_vis:
                _submit_vis_job(
                    vis_pool,
                    video_in=video_path,
                    coco_json=coco_json,
                    video_out=video_out,
                    progress_prefix=prefix,
                    progress_interval=batch_args.progress_interval,
                    skip_existing=False,
                    futures=vis_futures,
                    rel=rel,
                )
            elif not batch_args.no_video:
                print(f"{tag}    → {video_out.relative_to(video_path.parent)}", flush=True)
        except Exception as exc:
            failed += 1
            print(f"{tag}    ✘ Failed: {exc}", flush=True)
            if inf.is_cuda_error(exc):
                print(f"{tag}    ↻ Reloading models after CUDA error …", flush=True)
                try:
                    model, detector = inf.reload_pose_models(
                        cfg,
                        batch_args.weights,
                        device,
                        model,
                        detector,
                        yolo_weights=batch_args.yolo_weights,
                    )
                    print(f"{tag}    ✔ Models reloaded", flush=True)
                except Exception as reload_exc:
                    cuda_unrecoverable = True
                    print(
                        f"{tag}    ✘ Model reload failed: {reload_exc}; "
                        f"skipping remaining videos on this GPU",
                        flush=True,
                    )
        finally:
            inf.safe_cuda_cleanup(device)

    vis_done, vis_failed = 0, 0
    if vis_futures:
        print(f"{tag} Waiting for {len(vis_futures)} visualization job(s) …", flush=True)
        vis_done, vis_failed = _wait_vis_jobs(tag, vis_futures)
        print(
            f"{tag} Visualization finished: {vis_done} ok, {vis_failed} failed",
            flush=True,
        )
    if vis_pool is not None:
        vis_pool.shutdown(wait=True)

    return {
        "gpu_id": gpu_id,
        "done": done,
        "skipped": skipped,
        "failed": failed,
        "vis_done": vis_done,
        "vis_failed": vis_failed,
        "total_frames": total_frames,
        "total_infer_seconds": total_infer_seconds,
        "load_seconds": load_seconds,
    }


def _gpu_worker_entry(
    gpu_id: int,
    video_paths: list[str],
    args_dict: dict,
    result_queue: mp.Queue,
) -> None:
    """Run on an independent Process so one GPU crash cannot kill the others."""
    try:
        result_queue.put(process_videos_on_gpu(gpu_id, video_paths, args_dict))
    except Exception as exc:
        print(f"[GPU {gpu_id}] Worker error: {exc}", flush=True)
        result_queue.put({
            "gpu_id": gpu_id,
            "done": 0,
            "skipped": 0,
            "failed": len(video_paths),
            "total_frames": 0,
            "total_infer_seconds": 0.0,
            "load_seconds": 0.0,
            "error": str(exc),
        })


def _failed_gpu_stats(gpu_id: int, part_size: int, error: str = "") -> dict:
    stats = {
        "gpu_id": gpu_id,
        "done": 0,
        "skipped": 0,
        "failed": part_size,
        "total_frames": 0,
        "total_infer_seconds": 0.0,
        "load_seconds": 0.0,
    }
    if error:
        stats["error"] = error
    return stats


def run_multi_gpu(args, gpu_ids: list[int], all_videos: list[Path]) -> dict:
    """
    Launch one independent process per GPU.

    Unlike ProcessPoolExecutor, a crash on one GPU does not terminate the others.
    """
    partitions = partition_round_robin(all_videos, len(gpu_ids))
    args_dict = vars(args)
    results: list[dict] = []
    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue()
    jobs: list[tuple[int, int, mp.Process]] = []
    start_delay = effective_gpu_start_delay(args.gpu_start_delay, len(gpu_ids))
    if start_delay > 0:
        print(f"→ Staggering GPU worker startup by {start_delay:.0f}s", flush=True)

    for launch_idx, (gpu_id, videos) in enumerate(
        zip(gpu_ids, partitions)
    ):
        if not videos:
            continue
        if launch_idx > 0 and start_delay > 0:
            time.sleep(start_delay)
        proc = ctx.Process(
            target=_gpu_worker_entry,
            args=(gpu_id, [str(v) for v in videos], args_dict, result_queue),
            daemon=False,
        )
        proc.start()
        jobs.append((gpu_id, len(videos), proc))

    for gpu_id, part_size, proc in jobs:
        proc.join()
        if proc.exitcode == 0:
            try:
                results.append(result_queue.get(timeout=30))
            except Exception:
                print(
                    f"[GPU {gpu_id}] Worker finished but returned no stats",
                    flush=True,
                )
                results.append(_failed_gpu_stats(
                    gpu_id, part_size, "worker returned no stats"
                ))
            continue

        print(
            f"[GPU {gpu_id}] Worker exited abnormally (code {proc.exitcode}); "
            f"other GPUs continue unaffected",
            flush=True,
        )
        try:
            results.append(result_queue.get_nowait())
        except Exception:
            results.append(_failed_gpu_stats(
                gpu_id,
                part_size,
                f"worker terminated (exit code {proc.exitcode})",
            ))

    return {
        "done": sum(r["done"] for r in results),
        "skipped": sum(r["skipped"] for r in results),
        "failed": sum(r["failed"] for r in results),
        "vis_done": sum(r.get("vis_done", 0) for r in results),
        "vis_failed": sum(r.get("vis_failed", 0) for r in results),
        "total_frames": sum(r["total_frames"] for r in results),
        "total_infer_seconds": sum(r["total_infer_seconds"] for r in results),
        "load_seconds": sum(r["load_seconds"] for r in results),
    }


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

    gpu_ids = parse_gpu_ids(args.gpus, args.gpu)

    print(f"→ Patterns: {patterns}")
    print(f"→ Total videos to process: {len(all_videos)}")
    if args.vis_only:
        print("→ Mode: visualization only (from existing JSON)")
    elif args.vis_workers > 0 and not args.no_video:
        print(f"→ Inference: JSON only; visualization: {args.vis_workers} CPU worker(s)")
    elif args.no_video:
        print("→ Video output: disabled (JSON only)")
    if len(gpu_ids) > 1:
        print(f"→ Multi-GPU round-robin: {gpu_ids}")
        for gpu_id, part in zip(gpu_ids, partition_round_robin(all_videos, len(gpu_ids))):
            print(f"   GPU {gpu_id}: {len(part)} video(s)")

    if args.dry_run:
        if len(gpu_ids) > 1:
            for i, video in enumerate(all_videos):
                gpu_id = gpu_ids[i % len(gpu_ids)]
                vout, jout = output_paths(
                    video,
                    args.output_suffix,
                    args.output_subdir,
                    args.json_in_output_subdir,
                )
                print(f"  GPU {gpu_id}")
                print(f"  IN  {video}")
                if not args.no_video:
                    print(f"  OUT {vout}")
                print(f"      {jout}")
        else:
            for video in all_videos:
                vout, jout = output_paths(
                    video,
                    args.output_suffix,
                    args.output_subdir,
                    args.json_in_output_subdir,
                )
                print(f"  IN  {video}")
                if not args.no_video:
                    print(f"  OUT {vout}")
                print(f"      {jout}")
        return

    total_start = time.perf_counter()

    if len(gpu_ids) == 1:
        print("→ Using device:", inf.resolve_device(gpu_ids[0]))
        stats = process_videos_on_gpu(
            gpu_ids[0],
            [str(v) for v in all_videos],
            vars(args),
        )
        done = stats["done"]
        skipped = stats["skipped"]
        failed = stats["failed"]
        vis_done = stats.get("vis_done", 0)
        vis_failed = stats.get("vis_failed", 0)
        total_frames = stats["total_frames"]
        total_infer_seconds = stats["total_infer_seconds"]
    else:
        stats = run_multi_gpu(args, gpu_ids, all_videos)
        done = stats["done"]
        skipped = stats["skipped"]
        failed = stats["failed"]
        vis_done = stats.get("vis_done", 0)
        vis_failed = stats.get("vis_failed", 0)
        total_frames = stats["total_frames"]
        total_infer_seconds = stats["total_infer_seconds"]

    total_seconds = time.perf_counter() - total_start
    print("\n" + "=" * 60)
    print(f"Batch finished in {inf.format_duration(total_seconds)}")
    print(f"  Processed : {done}")
    print(f"  Skipped   : {skipped}")
    print(f"  Failed    : {failed}")
    if vis_done or vis_failed:
        print(f"  Vis done  : {vis_done}")
        print(f"  Vis failed: {vis_failed}")
    if done > 0 and total_infer_seconds > 0:
        print(
            f"  Inference : {total_infer_seconds:.1f}s, "
            f"{total_frames} frames, {total_frames / total_infer_seconds:.2f} fps avg"
        )


if __name__ == "__main__":
    main()
