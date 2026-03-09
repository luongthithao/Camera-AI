from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple


@dataclass(frozen=True)
class Event:
    t_start: float
    t_end: float
    pair_id: str
    decision: str


def load_events(path: str) -> List[Event]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected a JSON list in {path}")

    out: List[Event] = []
    for i, x in enumerate(data):
        try:
            out.append(
                Event(
                    t_start=float(x["t_start"]),
                    t_end=float(x["t_end"]),
                    pair_id=str(x.get("pair_id", "global")),
                    decision=str(x["decision"]),
                )
            )
        except Exception as e:
            raise ValueError(f"Bad event at index {i} in {path}: {x}") from e

    # sort by time for stability
    out.sort(key=lambda e: (e.t_start, e.t_end))
    return out


def iou_1d(a: Event, b: Event) -> float:
    inter = max(0.0, min(a.t_end, b.t_end) - max(a.t_start, b.t_start))
    union = max(a.t_end, b.t_end) - min(a.t_start, b.t_start)
    return inter / union if union > 0 else 0.0


def greedy_match(
    gt: List[Event], pred: List[Event], iou_threshold: float, decision: str = "violence"
) -> Tuple[List[Tuple[int, int, float]], List[int], List[int]]:
    """
    One-to-one greedy matching by IoU desc.
    Returns: matches (gt_idx, pred_idx, iou), false_negatives gt_idx, false_positives pred_idx.
    """
    gt_ids = [i for i, e in enumerate(gt) if e.decision == decision]
    pr_ids = [j for j, e in enumerate(pred) if e.decision == decision]

    candidates: List[Tuple[int, int, float]] = []
    for i in gt_ids:
        for j in pr_ids:
            s = iou_1d(gt[i], pred[j])
            if s >= iou_threshold:
                candidates.append((i, j, s))

    candidates.sort(key=lambda x: x[2], reverse=True)

    used_gt, used_pr = set(), set()
    matches: List[Tuple[int, int, float]] = []
    for i, j, s in candidates:
        if i in used_gt or j in used_pr:
            continue
        used_gt.add(i)
        used_pr.add(j)
        matches.append((i, j, s))

    fn = [i for i in gt_ids if i not in used_gt]
    fp = [j for j in pr_ids if j not in used_pr]
    return matches, fn, fp


def safe_div(a: float, b: float) -> float:
    return a / b if b > 0 else 0.0


def compute_latency_sec(
    matches: List[Tuple[int, int, float]], gt: List[Event], pred: List[Event]
) -> float:
    lat: List[float] = []
    for gi, pj, _ in matches:
        lat.append(max(0.0, pred[pj].t_start - gt[gi].t_start))
    return sum(lat) / len(lat) if lat else 0.0


def ensure_dir_for_file(path: str) -> None:
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Event-level benchmark for violence detection"
    )
    ap.add_argument(
        "--gt", required=True, help="Path to GT events JSON (list of events)"
    )
    ap.add_argument(
        "--pred", required=True, help="Path to predicted events JSON (list of events)"
    )
    ap.add_argument(
        "--duration",
        type=float,
        required=True,
        help="Video duration in seconds (for FP/hour)",
    )
    ap.add_argument("--iou", type=float, default=0.3, help="IoU threshold for matching")
    ap.add_argument(
        "--out", default="outputs/reports/report.json", help="Output report path"
    )
    args = ap.parse_args()

    gt = load_events(args.gt)
    pred = load_events(args.pred)

    matches, fn_idx, fp_idx = greedy_match(
        gt, pred, iou_threshold=args.iou, decision="violence"
    )

    tp = len(matches)
    fn = len(fn_idx)
    fp = len(fp_idx)

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)

    avg_latency = compute_latency_sec(matches, gt, pred)
    fp_per_hour = safe_div(fp, args.duration / 3600.0)

    report: Dict[str, Any] = {
        "counts": {"tp": tp, "fp": fp, "fn": fn},
        "metrics": {
            "event_precision": precision,
            "event_recall": recall,
            "event_f1": f1,
            "fp_per_hour": fp_per_hour,
            "avg_detection_latency_sec": avg_latency,
        },
        "matching": {
            "iou_threshold": args.iou,
            "matches": [
                {
                    "gt": {
                        "t_start": gt[i].t_start,
                        "t_end": gt[i].t_end,
                        "pair_id": gt[i].pair_id,
                    },
                    "pred": {
                        "t_start": pred[j].t_start,
                        "t_end": pred[j].t_end,
                        "pair_id": pred[j].pair_id,
                    },
                    "iou": s,
                }
                for i, j, s in matches
            ],
            "false_positives": [
                {
                    "t_start": pred[j].t_start,
                    "t_end": pred[j].t_end,
                    "pair_id": pred[j].pair_id,
                }
                for j in fp_idx
            ],
            "false_negatives": [
                {
                    "t_start": gt[i].t_start,
                    "t_end": gt[i].t_end,
                    "pair_id": gt[i].pair_id,
                }
                for i in fn_idx
            ],
        },
    }

    ensure_dir_for_file(args.out)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=== Benchmark Report ===")
    print(f"TP={tp} FP={fp} FN={fn}")
    print(f"P={precision:.4f} R={recall:.4f} F1={f1:.4f}")
    print(f"FP/hour={fp_per_hour:.4f}")
    print(f"Avg latency (sec)={avg_latency:.4f}")
    print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
