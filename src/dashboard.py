from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_text(path: str, content: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def write_json(path: str, obj: Any) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def format_float(x: Any, nd: int = 4) -> str:
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


def top_pair_ids(events: List[Dict[str, Any]], k: int = 5) -> List[Dict[str, Any]]:
    # simple frequency count
    freq: Dict[str, int] = {}
    for e in events:
        pid = str(e.get("pair_id", "global"))
        freq[pid] = freq.get(pid, 0) + 1
    items = [{"pair_id": pid, "count": c} for pid, c in freq.items()]
    items.sort(key=lambda x: x["count"], reverse=True)
    return items[:k]


def build_markdown(summary: Dict[str, Any]) -> str:
    m = summary["metrics"]
    c = summary["counts"]
    lines = []
    lines.append("# Benchmark Summary\n")
    lines.append("## Metrics\n")
    lines.append(f"- TP: **{c['tp']}**, FP: **{c['fp']}**, FN: **{c['fn']}**\n")
    lines.append(f"- Event Precision: **{format_float(m['event_precision'])}**\n")
    lines.append(f"- Event Recall: **{format_float(m['event_recall'])}**\n")
    lines.append(f"- Event F1: **{format_float(m['event_f1'])}**\n")
    lines.append(f"- FP/hour: **{format_float(m['fp_per_hour'])}**\n")
    lines.append(
        f"- Avg latency (sec): **{format_float(m['avg_detection_latency_sec'])}**\n"
    )

    lines.append("\n## Error slices\n")
    lines.append(f"- #FP events: **{summary['num_fp']}**\n")
    lines.append(f"- #FN events: **{summary['num_fn']}**\n")

    lines.append("\n### Top pair_id by FP frequency\n")
    for x in summary["top_fp_pair_ids"]:
        lines.append(f"- {x['pair_id']}: {x['count']}\n")

    lines.append("\n### Top pair_id by FN frequency\n")
    for x in summary["top_fn_pair_ids"]:
        lines.append(f"- {x['pair_id']}: {x['count']}\n")

    lines.append("\n## Next actions\n")
    lines.append("- Review 5–10 FP clips and tag root cause categories.\n")
    lines.append(
        "- Review 5–10 FN clips and tag missed-motion / occlusion / distance issues.\n"
    )
    return "".join(lines)


def build_html(summary: Dict[str, Any]) -> str:
    m = summary["metrics"]
    c = summary["counts"]

    # simple HTML (no external libs)
    rows = f"""
      <tr><th>TP</th><td>{c["tp"]}</td></tr>
      <tr><th>FP</th><td>{c["fp"]}</td></tr>
      <tr><th>FN</th><td>{c["fn"]}</td></tr>
      <tr><th>Event Precision</th><td>{format_float(m["event_precision"])}</td></tr>
      <tr><th>Event Recall</th><td>{format_float(m["event_recall"])}</td></tr>
      <tr><th>Event F1</th><td>{format_float(m["event_f1"])}</td></tr>
      <tr><th>FP/hour</th><td>{format_float(m["fp_per_hour"])}</td></tr>
      <tr><th>Avg latency (sec)</th><td>{format_float(m["avg_detection_latency_sec"])}</td></tr>
    """

    fp_list = "".join(
        f"<li>pair_id={e.get('pair_id')} | {e.get('t_start'):.2f}-{e.get('t_end'):.2f}</li>"
        for e in summary["sample_fp"][:10]
    )
    fn_list = "".join(
        f"<li>pair_id={e.get('pair_id')} | {e.get('t_start'):.2f}-{e.get('t_end'):.2f}</li>"
        for e in summary["sample_fn"][:10]
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Benchmark Dashboard</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 24px; }}
    h1 {{ margin-block-end: 8px; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    .card {{ border: 1px solid #ddd; border-radius: 12px; padding: 16px; }}
    table {{ inline-size: 100%; border-collapse: collapse; }}
    th, td {{ text-align: start; padding: 8px; border-block-end: 1px solid #eee; }}
    ul {{ margin: 8px 0 0 18px; }}
    code {{ background: #f6f6f6; padding: 2px 6px; border-radius: 6px; }}
  </style>
</head>
<body>
  <h1>Benchmark Dashboard</h1>
  <p>Generated from <code>report.json</code></p>

  <div class="grid">
    <div class="card">
      <h2>Metrics</h2>
      <table>{rows}</table>
    </div>

    <div class="card">
      <h2>Error slices</h2>
      <p>#FP = <b>{summary["num_fp"]}</b>, #FN = <b>{summary["num_fn"]}</b></p>

      <h3>Sample FP (first 10)</h3>
      <ul>{fp_list or "<li>None</li>"}</ul>

      <h3>Sample FN (first 10)</h3>
      <ul>{fn_list or "<li>None</li>"}</ul>
    </div>
  </div>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--report", required=True, help="Path to report.json from eval_event.py"
    )
    ap.add_argument(
        "--out_dir",
        default="outputs/dashboard",
        help="Output directory for dashboard artifacts",
    )
    args = ap.parse_args()

    report = load_json(args.report)
    metrics = report["metrics"]
    counts = report["counts"]
    fps = report["matching"]["false_positives"]
    fns = report["matching"]["false_negatives"]

    summary: Dict[str, Any] = {
        "counts": counts,
        "metrics": metrics,
        "num_fp": len(fps),
        "num_fn": len(fns),
        "top_fp_pair_ids": top_pair_ids(fps, k=5),
        "top_fn_pair_ids": top_pair_ids(fns, k=5),
        "sample_fp": fps,
        "sample_fn": fns,
    }

    ensure_dir(args.out_dir)
    write_json(os.path.join(args.out_dir, "summary.json"), summary)
    write_text(os.path.join(args.out_dir, "summary.md"), build_markdown(summary))
    write_text(os.path.join(args.out_dir, "index.html"), build_html(summary))

    print(f"Dashboard written to: {args.out_dir}")
    print(f"- {os.path.join(args.out_dir, 'index.html')}")
    print(f"- {os.path.join(args.out_dir, 'summary.md')}")
    print(f"- {os.path.join(args.out_dir, 'summary.json')}")


if __name__ == "__main__":
    main()
