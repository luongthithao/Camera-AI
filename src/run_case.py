from __future__ import annotations

import argparse
import os
import subprocess


def run(cmd: list[str]) -> None:
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", required=True, help="Example: data/sample/test_1")
    ap.add_argument("--duration", type=float, required=True)
    args = ap.parse_args()

    stem = args.stem
    video = f"{stem}.mp4"
    gt = f"{stem}.gt.json"
    pred = f"{stem}.pred.json"

    base_name = os.path.basename(stem)
    report = f"outputs/reports/{base_name}.report.json"
    out_dir = f"outputs/fpfn/{base_name}"

    if not os.path.exists(video):
        raise FileNotFoundError(f"Missing video: {video}")
    if not os.path.exists(gt):
        raise FileNotFoundError(f"Missing GT: {gt}")
    if not os.path.exists(pred):
        raise FileNotFoundError(f"Missing prediction: {pred}")

    run(
        [
            "python",
            "src/eval_event.py",
            "--gt",
            gt,
            "--pred",
            pred,
            "--duration",
            str(args.duration),
            "--out",
            report,
        ]
    )

    run(
        [
            "python",
            "src/export_fpfn.py",
            "--report",
            report,
            "--video",
            video,
            "--duration",
            str(args.duration),
            "--out_dir",
            out_dir,
        ]
    )

    print(f"Done for case: {base_name}")
    print(f"Report: {report}")
    print(f"FP/FN package: {out_dir}")


if __name__ == "__main__":
    main()
