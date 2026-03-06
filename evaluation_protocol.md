# Evaluation Protocol (Week 1)

## 0. Scope

This protocol defines the benchmark used to evaluate violence detection modules in a fair and consistent way.

Single source of truth:

- One repo
- One dataset split
- One benchmark definition (this document)
- One evaluation script (`src/eval_event.py`)

Primary evaluation focus:

- Event-level quality (Precision/Recall/F1)
- Production metrics (FP/hour, detection latency)
- Runtime metrics (FPS, latency breakdown) are tracked by Runtime Owner

## 1. Definitions

### 1.1 Label definitions

- **violence**: behavior with clear physical aggression (e.g., punching, kicking, strong pushing, hitting with objects).
- **play**: physical interaction without aggression (e.g., friendly grappling, hugging, joking pushes).
- **non_violence**: all other cases.

Week 1 evaluation:

- Event metrics are computed for **decision = "violence"** only.
- `play` is defined for annotation consistency but may be ignored in scoring until the dataset is ready.

### 1.2 Time convention

- All timestamps are in **seconds** from the start of the video.
- Event interval is **[t_start, t_end]** with `t_end > t_start`.

## 2. Output Contract

All modules must output one or both of the following formats.

### 2.1 Score format (optional in Week 1)

A score represents a per-frame or per-window signal.

Required fields:

- `timestamp` (float, seconds)
- `pair_id` (string)
- `score` (float, recommended range 0..1)
- `source` (string)

Example:

```json
{
  "timestamp": 12.04,
  "pair_id": "p1",
  "score": 0.83,
  "source": "pose_scorer"
}
