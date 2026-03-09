import argparse
import json
import os
import subprocess
from typing import Any, Dict, List


def run(cmd: List[str]) -> None:
    subprocess.run(cmd, check=True)


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def cut_clip(video_path: str, out_path: str, t0: float, t1: float) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    # -ss before -i is faster for many cases; ok for MVP
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{t0:.3f}",
        "-to",
        f"{t1:.3f}",
        "-i",
        video_path,
        "-c",
        "copy",
        out_path,
    ]
    run(cmd)


def save_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def export_items(
    kind: str,
    items: List[Dict[str, Any]],
    video_path: str,
    duration: float,
    out_dir: str,
    pad_pre: float,
    pad_post: float,
) -> None:
    for idx, e in enumerate(items, start=1):
        t_start = float(e["t_start"])
        t_end = float(e["t_end"])
        t0 = clamp(t_start - pad_pre, 0.0, duration)
        t1 = clamp(t_end + pad_post, 0.0, duration)

        base = f"{kind.lower()}_{idx:03d}_t{t_start:.2f}-{t_end:.2f}"
        clip_path = os.path.join(out_dir, kind, f"{base}.mp4")
        meta_path = os.path.join(out_dir, kind, f"{base}.json")

        meta = {
            "kind": kind,
            "source_event": e,
            "clip": {"t0": t0, "t1": t1},
            "video_path": video_path,
        }

        if video_path and os.path.exists(video_path):
            cut_clip(video_path, clip_path, t0, t1)

        save_json(meta_path, meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True, help="Path to benchmark report.json")
    ap.add_argument("--video", required=True, help="Path to source video")
    ap.add_argument(
        "--duration", type=float, required=True, help="Video duration seconds"
    )
    ap.add_argument("--out_dir", default="outputs/fpfn", help="Output folder")
    ap.add_argument("--pad_pre", type=float, default=2.0)
    ap.add_argument("--pad_post", type=float, default=2.0)
    args = ap.parse_args()

    with open(args.report, "r", encoding="utf-8") as f:
        report = json.load(f)

    fps = report["matching"]["false_positives"]
    fns = report["matching"]["false_negatives"]

    export_items(
        "FP", fps, args.video, args.duration, args.out_dir, args.pad_pre, args.pad_post
    )
    export_items(
        "FN", fns, args.video, args.duration, args.out_dir, args.pad_pre, args.pad_post
    )

    print(f"Exported FP={len(fps)} FN={len(fns)} to {args.out_dir}")


if __name__ == "__main__":
    main()
